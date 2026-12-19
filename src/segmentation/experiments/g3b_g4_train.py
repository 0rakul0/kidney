"""G3b/G4: matched F5/F8 training with local Multi-Atlas and optional feature fusion."""
import argparse
import json
import time
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
import cv2
from . import distill_native_inner as d, human_consensus as human
from .family_f import FamilyF
from .anatomical_fusion import GuidedFamily, pack_guides
from . import multiatlas_guides as maps

o=d.oof
ROOT=Path("results/family_g_03")
SOURCE=Path("results/native_capsule_04")
PARENTS=Path("results/native_parents_01")
BASE=Path("results/distill_native_07")


class EarlyStop:
    def __init__(self,patience=5,delta=.001):
        self.patience,self.delta=patience,delta
        self.anchor=-1.
        self.stale=0

    def update(self,value):
        if value>=self.anchor+self.delta:
            self.anchor=value
            self.stale=0
        else:
            self.stale+=1
        return self.stale>=self.patience


def train(arm,root,seed=42,alpha=.5,variant="G3b",k=3,deformable=True,shared=None):
    if arm not in (5,8) or variant not in ("G3b","G4") or not np.isfinite(alpha) or alpha < 0 or k<1:
        raise ValueError("Expected F5/F8, G3b/G4, k>=1 and finite nonnegative alpha")
    if not torch.cuda.is_available():
        raise RuntimeError("The matched F training protocol requires CUDA")
    stabilize=False
    extended=True
    tag=f"{variant}_F{arm}_k{k}_{'deform' if deformable else 'affine'}_a{alpha:g}"
    out=root/f"{tag}_s{seed}"
    if (out/"summary.json").exists():
        saved=json.loads((out/"summary.json").read_text())
        protocol=json.loads((out/"protocol.json").read_text())
        if saved["sha256"] != d.digest(out/"best.pth"):
            raise ValueError("Existing checkpoint checksum mismatch")
        if any(protocol.get(key)!=value for key,value in
               dict(arm=arm,seed=seed,variant=variant,k=k,deformable=deformable,atlas_alpha=alpha).items()):
            raise ValueError("Existing run protocol mismatch; choose a new --root")
        if not all((out/f"{prefix}_{saved['epoch']}.csv").exists() for prefix in ("val","reader2","soft")):
            raise ValueError("Existing run metrics incomplete")
        print("Already completed:",out,flush=True)
        return
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    o.set_seed(42)
    if shared is not None and "dataset" in shared:
        cases,inputs,geometry=shared["dataset"]
    else:
        cases,inputs,geometry=d.read_native(SOURCE,check_student=False)
        if shared is not None:
            shared["dataset"]=cases,inputs,geometry
    guide_key=(str(root.resolve()),k,deformable)
    if shared is not None and guide_key in shared:
        guides,guide_folder=shared[guide_key]
    else:
        guides,guide_folder=maps.prepare_guides(root,cases,inputs,k,deformable)
        if shared is not None:
            shared[guide_key]=guides,guide_folder
    o.write_csv(out/"geometry.csv",geometry)
    extra,paired=human.prepare(cases,out)
    files=[*d.teacher_paths(PARENTS),SOURCE/"folds.csv",out/"geometry.csv",out/"annotations.csv",
           Path(human.__file__),Path(d.__file__),Path(__file__),Path(__file__).with_name("family_f.py")]
    if arm>=3:
        files.extend(Path(__file__).with_name(f) for f in ("family_hybrid.py","scale_experts.py"))
    if arm>=11:
        files.append(Path(__file__).with_name("cortex_trials.py"))
    hashes={p.name:d.digest(p) for p in files}
    control=json.loads((BASE/"protocol.json").read_text())["sha256"]
    for path in files[:6]:
        if hashes[path.name]!=control[path.name]:
            raise ValueError(path)
    meta=dict(arm=arm,resolution="native",batch=2,epochs=5,lr=.0003,weight_decay=.01,
              seed=42,initialization="random",optimizer="AdamW",clip_norm=1.,temperature=2,
              human="soft",unpaired="reader1",selection="reader1 mean_foreground_iou, epochs 1-5",
              distillation_weight=.5,expert_weight=.1 if arm>=5 else 0,
              anatomy_weight=.1 if arm==6 else 0,source=str(SOURCE),parents=str(PARENTS),
              sha256=hashes,device=torch.cuda.get_device_name(),scales=[256,384,512,"native"] if arm>=3 else ["native"],
              packages={k:importlib.metadata.version(k) for k in ("torch","torchvision","timm","transformers")})
    stop=EarlyStop()
    if extended:
        meta.update(seed=seed,epochs=30,patience=stop.patience,min_delta=stop.delta,
                    selection="reader1 mean_foreground_iou, trained epochs",
                    balance_weight=.05 if arm in (7,10) else 0.,
                    router_weight=.1 if arm in (8,10) or arm>=11 else 0.,
                    native_encoder="hrnet_w18_small_v2" if arm in (9,10) else "cnn")
        meta.update(cortex_edge_weight=.1 if arm in (12,14) else 0.,
                    distance_weight=.2 if arm in (13,14) else 0.,
                    wider_cortex=arm in (11,14))
    if stabilize:
        assert arm==2 and torch.cuda.is_bf16_supported()
        meta.update(lr=.0001,precision="bfloat16",input_range=[-1,1],variant=tag)
    meta.update(variant=variant,k=k,deformable=deformable,atlas_alpha=alpha,atlas_crossfit=True,
                atlas_type="local_multiatlas",atlas_channels=7,atlas_feature_fusion=variant=="G4",
                test_access=False,guide_folder=guide_folder.name,
                atlas_sha256=d.digest(guide_folder/"guides.npz"),
                atlas_protocol_sha256=d.digest(guide_folder/"protocol.json"),
                router_sha256=d.digest(Path(__file__).with_name("anatomical_router.py")),
                fusion_sha256=d.digest(Path(__file__).with_name("anatomical_fusion.py")),
                guide_code_sha256=d.digest(Path(maps.__file__)))
    (out/"protocol.json").write_text(json.dumps(meta,indent=2))
    if shared is not None and "cache" in shared:
        from shutil import copyfile
        cache=shared["cache"]
        for f in ("ensemble_val.csv","unet_val.csv","deeplab_val.csv","teachers.csv"):
            copyfile(shared["source"]/f,out/f)
    else:
        cache=d.prepare_teachers(cases,inputs,out,PARENTS)
        if shared is not None:
            shared.update(cache=cache,source=out)
    for f in ("ensemble_val.csv","unet_val.csv","deeplab_val.csv"):
        assert d.digest(out/f)==d.digest(BASE/f)
    train=[g[i:i+2] for g in o.group_cases(cases,"train") for i in range(0,len(g),2)]
    val=[i for g in o.group_cases(cases,"val") for i in g]
    assert set(cache)=={i for group in train for i in group} and not set(cache).intersection(val)
    if arm in (13,14):
        from .cortex_trials import distance_map,distance_batch
        distances={i:distance_map(inputs[i],extra[i]) for i in cache}
    sdf={i:torch.from_numpy(o.distances(inputs[i][3].numpy()))[None] for i in val}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    o.set_seed(seed)
    net=GuidedFamily(FamilyF(arm).cuda(),variant,alpha).cuda()
    print("Parameters",sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=meta["lr"],weight_decay=meta["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",init_scale=1024,enabled=not stabilize)
    rng=torch.Generator().manual_seed(seed)
    history=[]
    best=-1
    for epoch in range(meta["epochs"]+1):
        net.train()
        total=[]
        skips=0
        torch.cuda.synchronize()
        start=time.perf_counter()
        if epoch:
            for j in torch.randperm(len(train),generator=rng).tolist():
                ids=train[j]
                flip=torch.rand(1,generator=rng).item()<.5
                x,y,valid=o.collate([inputs[i] for i in ids],flip)
                b=human.pack([extra[i] for i in ids],y.shape,flip,"cuda")
                soft=d.batch_targets([cache[i] for i in ids],valid,flip)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16 if stabilize else torch.float16):
                    guide=pack_guides([guides[i] for i in ids],x.shape[-2:],x.device,flip)
                    logits,aux=net(x,[tuple(inputs[i].shape[1:]) for i in ids],return_aux=True,guide=guide)
                z=logits.float()
                dice=human.human_dice(z,y,b,valid,"soft")
                kd=d.masked_kd(z,soft,valid)
                tv=d.cortical_tversky(z,y,valid,.65,b)
                pieces=dict(train_dice_loss=dice,train_kl=kd,train_cortex_tversky=tv)
                loss=dice+.5*kd
                if arm>=5:
                    from .family_hybrid import specialist_losses
                    terms=specialist_losses(aux,z,y,b,valid,x[:,2]>0,arm)
                    pieces.update(terms)
                    loss=loss+.1*terms["train_experts"]
                    if arm==6:
                        loss=loss+.1*terms["train_anatomy"]
                    if arm>=7:
                        loss=loss+meta["balance_weight"]*terms["train_balance"]+meta["router_weight"]*terms["train_router_ce"]
                    if arm in (12,13,14):
                        from .cortex_trials import cortex_losses
                        target=distance_batch(distances,ids,y.shape[-2:],flip) if arm in (13,14) else None
                        cortex=cortex_losses(aux,y,b,valid,target)
                        pieces.update(cortex)
                        loss=loss+meta["cortex_edge_weight"]*cortex.get("train_cortex_edge",0)
                        loss=loss+meta["distance_weight"]*cortex.get("train_distance",0)
                if "atlas_attention" in aux:
                    pieces["atlas_attention_mean"]=aux["atlas_attention"].float().mean()
                pieces["train_objective"]=loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                before=scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skips+=int(scaler.get_scale()<before)
                total.append(torch.stack(list(pieces.values())).detach()*len(ids))
                if torch.cuda.memory_reserved()>4600*2**20:
                    torch.cuda.empty_cache()
        torch.cuda.synchronize()
        duration=time.perf_counter()-start
        scores,rows=maps.evaluate(net,cases,inputs,val,sdf,extra,paired,out,epoch,guides)
        record=dict(epoch=epoch,train_seconds=duration if epoch else 0,skipped_batches=skips,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,**scores)
        if total:
            record.update(zip(pieces,(torch.stack(total).sum(0)/len(cache)).tolist()))
        assert np.isfinite(list(record.values())).all()
        stopped=extended and epoch>0 and stop.update(scores["mean_foreground_iou"])
        if extended:
            record.update(stale=stop.stale,early_stop=int(stopped))
        history.append(record)
        if not extended:
            torch.save(net.state_dict(),out/f"epoch_{epoch}.pth")
        from .report_human_consensus import save
        save("history.csv",history,out)
        o.write_csv(out/f"val_{epoch}.csv",rows)
        print(epoch,round(record["mean_foreground_iou"],6),round(record["cortex_iou"],6),
              round(duration,1),"s",round(record["peak_mib"]),"MiB",skips,"skips",flush=True)
        if epoch and record["mean_foreground_iou"]>best:
            best=record["mean_foreground_iou"]
            chosen=record.copy()
            torch.save(net.state_dict(),out/"best.pth")
        if stopped:
            break
    net.load_state_dict(torch.load(out/"best.pth",map_location="cpu",weights_only=True))
    maps.export_best(net,cases,inputs,val,guides,extra,out,o.read_csv(out/f"val_{chosen['epoch']}.csv"))
    chosen.update(maps.benchmark(net,inputs,val,guides))
    preparation=[float(r["preparation_ms"]) for r in o.read_csv(guide_folder/"registration.csv") if r["split"]=="val"]
    chosen.update(atlas_preparation_median_ms=float(np.median(preparation)),
                  atlas_preparation_p90_ms=float(np.percentile(preparation,90)))
    chosen.update(total_train_seconds=sum(r["train_seconds"] for r in history),
                  parameters=sum(p.numel() for p in net.parameters()),sha256=d.digest(out/"best.pth"))
    if extended:
        chosen.update(epochs_run=epoch,stopped_early=bool(stopped),seed=seed,
                      peak_mib=max(r["peak_mib"] for r in history),
                      skipped_total=sum(r["skipped_batches"] for r in history))
    (out/"best.meta.json").write_text(json.dumps(dict(architecture=tag,protocol=meta,validation=chosen),indent=2))
    (out/"summary.json").write_text(json.dumps(chosen,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",type=int,choices=(5,8),default=8)
    parser.add_argument("--variant",choices=("G3b","G4","both"),default="both")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--alpha",type=float,default=.5)
    parser.add_argument("--k",type=int,default=3)
    parser.add_argument("--affine-only",action="store_true")
    parser.add_argument("--seed",type=int,choices=(42,123,2026),default=42)
    parser.add_argument("--all-seeds",action="store_true")
    args=parser.parse_args()
    if args.k<1 or not np.isfinite(args.alpha) or args.alpha<0:
        parser.error("Require k>=1 and finite nonnegative alpha")
    shared={}
    for seed in ((42,123,2026) if args.all_seeds else (args.seed,)):
        for variant in (("G3b","G4") if args.variant=="both" else (args.variant,)):
            train(args.arm,args.root,seed,args.alpha,variant,args.k,not args.affine_only,shared)

"""Controlled F0-F6 trials. Run from project root with python -m."""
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

o=d.oof
ROOT=Path("results/family_f_01")
SOURCE=Path("results/native_capsule_04")
PARENTS=Path("results/native_parents_01")
BASE=Path("results/distill_native_07")


def train(arm,root,stabilize=False):
    tag=f"F{arm}"+("b" if stabilize else "")
    out=root/tag
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    o.set_seed(42)
    cases,inputs,geometry=d.read_native(SOURCE,check_student=False)
    o.write_csv(out/"geometry.csv",geometry)
    extra,paired=human.prepare(cases,out)
    files=[*d.teacher_paths(PARENTS),SOURCE/"folds.csv",out/"geometry.csv",out/"annotations.csv",
           Path(human.__file__),Path(d.__file__),Path(__file__),Path(__file__).with_name("family_f.py")]
    if arm>=3:
        files.extend(Path(__file__).with_name(f) for f in ("family_hybrid.py","scale_experts.py"))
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
    if stabilize:
        assert arm==2 and torch.cuda.is_bf16_supported()
        meta.update(lr=.0001,precision="bfloat16",input_range=[-1,1],variant=tag)
    (out/"protocol.json").write_text(json.dumps(meta,indent=2))
    cache=d.prepare_teachers(cases,inputs,out,PARENTS)
    for f in ("ensemble_val.csv","unet_val.csv","deeplab_val.csv"):
        assert d.digest(out/f)==d.digest(BASE/f)
    train=[g[i:i+2] for g in o.group_cases(cases,"train") for i in range(0,len(g),2)]
    val=[i for g in o.group_cases(cases,"val") for i in g]
    assert set(cache)=={i for group in train for i in group} and not set(cache).intersection(val)
    sdf={i:torch.from_numpy(o.distances(inputs[i][3].numpy()))[None] for i in val}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    o.set_seed(42)
    net=FamilyF(arm,stabilize=stabilize).cuda()
    print("Parameters",sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=meta["lr"],weight_decay=meta["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",init_scale=1024,enabled=not stabilize)
    rng=torch.Generator().manual_seed(42)
    history=[]
    best=-1
    for epoch in range(6):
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
                    logits,aux=net(x,[tuple(inputs[i].shape[1:]) for i in ids],return_aux=True)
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
        scores,rows=d.evaluate(net,cases,inputs,val,sdf,(extra,paired,out,epoch,[],[]))
        record=dict(epoch=epoch,train_seconds=duration if epoch else 0,skipped_batches=skips,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,**scores)
        if total:
            record.update(zip(pieces,(torch.stack(total).sum(0)/len(cache)).tolist()))
        assert np.isfinite(list(record.values())).all()
        history.append(record)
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
    net.load_state_dict(torch.load(out/"best.pth",map_location="cpu",weights_only=True))
    chosen.update(o.benchmark(net,[[i] for i in val],inputs))
    chosen.update(total_train_seconds=sum(r["train_seconds"] for r in history),
                  parameters=sum(p.numel() for p in net.parameters()),sha256=d.digest(out/"best.pth"))
    (out/"best.meta.json").write_text(json.dumps(dict(architecture=tag,protocol=meta,validation=chosen),indent=2))
    (out/"summary.json").write_text(json.dumps(chosen,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",type=int,choices=range(7))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--stabilize",action="store_true")
    args=parser.parse_args()
    train(args.arm,args.root,args.stabilize)

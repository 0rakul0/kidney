"""Distill intrarenal teachers on the original pixel grid of each OOF crop."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from . import train_oof_resolutions as oof
from . import human_consensus as human
from .train_distilled_inner_unet import (
    DEFAULT_DEEPLAB_TEACHER, DEFAULT_UNET_TEACHER, DEFAULT_STUDENT,
    load_unet_teacher, multiclass_distillation_loss,
)

DEVICE = oof.DEVICE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_native(src,check_student=True):
    oof.audit()
    manifest = oof.read_csv(src / "folds.csv")
    protocol = json.loads((src / "protocol.json").read_text())
    for path in [src / "folds.csv", oof.ROOT / "manifest.csv"]+([DEFAULT_STUDENT] if check_student else []):
        if digest(path) != protocol["sha256"][path.name]:
            raise ValueError(f"Changed input: {path}")
    sizes = {r["filename"]: r for r in oof.read_csv(src / "sizes.csv")}
    expected = {r["filename"]: r["split"] for r in oof.read_csv(oof.ROOT / "manifest.csv")
                if r["split"] in ("train", "val")}
    assert {r["filename"]: r["split"] for r in manifest} == expected
    assert len(manifest) == len(expected) == 284
    cases, inputs, geometry = [], [], []
    for row in manifest:
        name = row["filename"]
        image = oof.pipe.read_gray(oof.FULL/"images"/name)
        if hashlib.sha256(image.tobytes()).hexdigest() != row["full_sha256"]:
            raise ValueError(name)
        kidney = oof.pipe.read_gray(src/row["split"]/name)>0
        truth = oof.labels(name)[0]
        crop, shape = oof.dimensions(kidney)
        case = (row, image, kidney, truth, crop)
        item = oof.preprocess(case, side=0)
        assert tuple(item.shape[1:]) == shape == (int(sizes[name]["height"]),int(sizes[name]["width"]))
        cases.append(case)
        inputs.append(item)
        geometry.append(dict(filename=name,split=row["split"],height=shape[0],width=shape[1],
                             input_hash=hashlib.sha256(item.numpy().tobytes()).hexdigest()))
    return cases, inputs, geometry


def teacher_paths(parent_dir=None):
    if parent_dir is None:
        return DEFAULT_UNET_TEACHER, DEFAULT_DEEPLAB_TEACHER
    paths = []
    for name in ("unet", "deeplab"):
        path = Path(parent_dir) / name / f"{name}.pth"
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        if meta["config"]["resolution"] != "native" or meta["validation"]["sha256"] != digest(path):
            raise ValueError(f"Unexpected teacher checkpoint: {path}")
        paths.append(path)
    return tuple(paths)


def teachers(parent_dir=None):
    unet_path, deeplab_path = teacher_paths(parent_dir)
    unet = load_unet_teacher(unet_path, DEVICE)
    deeplab = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None, weights_backbone=None, aux_loss=True, num_classes=4)
    deeplab.load_state_dict(torch.load(deeplab_path, map_location="cpu", weights_only=True))
    return [m.eval().requires_grad_(False).to(DEVICE, memory_format=torch.channels_last)
            for m in (unet, deeplab)]


def hard_mask(prob, kidney):
    result = prob.masked_fill(~kidney.unsqueeze(0),0)
    result[0,~kidney] = 1
    return result


def full_labels(prob,case):
    _,_,kidney,truth,crop = case
    if tuple(prob.shape[1:]) != truth[crop].shape:
        raise ValueError("Prediction is not at native resolution")
    out = np.zeros_like(truth)
    out[crop] = prob.argmax(0).cpu().numpy()
    out[~kidney] = 0
    return out


def avg(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key!="filename"}


@torch.no_grad()
def prepare_teachers(cases, inputs, out, parent_dir=None):
    unet, deeplab = teachers(parent_dir)
    cache = {}
    results = {name:[] for name in ("unet","deeplab","ensemble")}
    for i,(case,item) in enumerate(zip(cases,inputs)):
        x,_,_ = oof.collate([item])
        h,w = item.shape[1:]
        p = unet(x)[0,:,:h,:w].softmax(0)
        q = deeplab(x)["out"][0,:,:h,:w].softmax(0)
        assert p.shape == q.shape == (4,h,w)
        fused = hard_mask((p+q)/2, x[0,2,:h,:w] > 0)
        if case[0]["split"]=="train":
            cache[i] = fused.half().cpu()
        else:
            for name,prob in zip(results,(p,q,fused)):
                scores = oof.pipe.metrics(full_labels(prob,case),case[3])
                results[name].append(dict(filename=case[0]["filename"],**scores))
        if (i+1)%50==0:
            print("native teacher predictions",i+1,flush=True)
    assert len(cache)==234
    for name,rows in results.items():
        assert len(rows)==50
        oof.write_csv(out/f"{name}_val.csv",rows)
    summaries = [dict(model=name,**avg(rows)) for name,rows in results.items()]
    oof.write_csv(out/"teachers.csv",summaries)
    print([(r["model"],r["mean_foreground_iou"]) for r in summaries],flush=True)
    return cache


def batch_targets(soft, valid, flip):
    target = torch.zeros((len(soft),4,*valid.shape[-2:]),dtype=torch.float16)
    for j,t in enumerate(soft):
        h,w = t.shape[1:]
        target[j,:,:h,:w] = t.flip(2) if flip else t
    return target.to(valid.device)


def confidence(ref):
    p = ref.float().clamp_min(1e-7)
    p = p / p.sum(1,keepdim=True)
    return (1 + (p*p.log()).sum(1)/np.log(4)).clamp(0,1)


def masked_kd(z,teacher,valid,kidney=None):
    # Project all real pixels into one pixel list; the project KL uses dimension 1 for classes.
    pred = z.float().permute(0,2,3,1)[valid]
    ref = teacher.float().permute(0,2,3,1)[valid]
    if kidney is not None:
        # Keep the original balance of inside/outside pixels and the same KL scale.
        inside = kidney[valid].float()
        weight = .1 + .9*confidence(ref)
        scale = inside.sum()/(inside*weight).sum().clamp_min(1e-7)
        weight = 1-inside + inside*weight*scale
        target = (ref.clamp_min(1e-5).log()/2).softmax(1)
        kl = torch.nn.functional.kl_div((pred/2).log_softmax(1),target,reduction="none")
        return 4*(weight*kl.sum(1)).mean()
    return multiclass_distillation_loss(pred,ref,2.0)


def cortical_tversky(z,y,valid,beta=.65,second=None):
    """Penalize missed cortex more heavily than spurious cortex, ignoring padding."""
    p = z.float().softmax(1)[:,1]*valid
    ref = ((y==1)&valid).float()
    if second is not None:
        ref = .5*(ref+((second==1)&valid).float())
    tp = (ref*p).sum()
    return 1-(tp+1e-6)/((1-beta)*p.sum()+beta*ref.sum()+1e-6)


@torch.no_grad()
def evaluate(net,cases,inputs,val,sdf,comparison=None):
    net.eval()
    rows = []
    for i in val:
        x,y,_ = oof.collate([inputs[i]])
        h,w = inputs[i].shape[1:]
        logits=net(x,[(h,w)]) if hasattr(net,"context") else net(x)
        z = logits[:,:,:h,:w]
        pred = full_labels(z[0].softmax(0),cases[i])
        if comparison:
            extra,paired,out,epoch,second,soft_rows=comparison
            b,bc=extra[i]
            name=cases[i][0]['filename']
            mask=pred==1
            hits=(mask&(b==1)).sum()
            record=dict(filename=name,paired=int(paired[i]),cortex_dice=oof.pipe.binary_dice(mask,b==1),
                cortex_iou=hits/max(1,(mask|(b==1)).sum()),cortex_recall=hits/max(1,(b==1).sum()),
                cortex_precision=hits/max(1,mask.sum()))
            if paired[i]:
                record.update(oof.pipe.metrics(pred,b))
                yt=torch.from_numpy(bc)[None].to(DEVICE).long()
                dist=torch.from_numpy(oof.distances(bc))[None].to(DEVICE)
                record.update(zip(oof.NAMES,oof.losses(z,yt,dist).tolist()))
                record['cortex_tversky']=cortical_tversky(z,yt,torch.ones_like(yt,dtype=torch.bool)).item()
                soft_rows.append(dict(filename=name,**human.score_pair(pred,cases[i][3],b)))
            second.append(record)
        values = oof.losses(z,y[:,:h,:w],sdf[i].to(DEVICE))
        tv = cortical_tversky(z,y[:,:h,:w],torch.ones_like(y[:,:h,:w],dtype=torch.bool))
        truth = cases[i][3]==1
        cortical = pred==1
        hits = int((truth & cortical).sum())
        rows.append(dict(filename=cases[i][0]["filename"],cortex_tversky=tv.item(),
                         cortex_recall=hits/max(1,int(truth.sum())),
                         cortex_precision=hits/max(1,int(cortical.sum())),
                         **oof.pipe.metrics(pred,cases[i][3]),
                         **dict(zip(oof.NAMES,values.tolist()))))
    if comparison:
        second.sort(key=lambda r:-r["paired"])
        oof.write_csv(out/f"reader2_{epoch}.csv",second)
        oof.write_csv(out/f"soft_{epoch}.csv",soft_rows)
    return avg(rows),rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("results/cortex_full_oof"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--parents",type=Path,help="Use a matched pair of native fine-tuned teachers")
    parser.add_argument("--confidence",action="store_true")
    parser.add_argument("--cortex-weight",type=float,default=0.)
    parser.add_argument("--new-capsule",action="store_true")
    parser.add_argument("--human", choices=["soft","agreement"])
    parser.add_argument("--tversky-fn",type=float,default=.65)
    parser.add_argument("--architecture",type=int,choices=range(6),default=0)
    args = parser.parse_args()
    if args.architecture and (args.human!='soft' or args.confidence or args.cortex_weight or not args.new_capsule):
        parser.error("E1-E5 require matched native soft supervision")
    if not 0 < args.tversky_fn < 1:
        parser.error("Use 0 < tversky-fn < 1")
    paths = teacher_paths(args.parents)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    oof.set_seed(42)
    cases,inputs,geometry = read_native(args.source)
    oof.write_csv(out/"geometry.csv",geometry)
    if args.new_capsule:
        if not args.parents or digest(args.source/"folds.csv") != digest(Path("results/cortex_full_oof/folds.csv")):
            raise ValueError("Expected the original exam folds and frozen native parents")
        if [r["filename"] for r in oof.read_csv(args.parents/"geometry.csv")] != [r["filename"] for r in geometry]:
            raise ValueError("Changed dataset order")
    elif args.parents and digest(args.parents/"geometry.csv") != digest(out/"geometry.csv"):
        raise ValueError("Different training inputs for teachers and student")
    meta = dict(resolution="native",batch=4,epochs=5,lr=2e-5,weight_decay=1e-5,seed=42,
                temperature=2,distillation_weight=.5,supervision="foreground Dice",torch=torch.__version__,
                device=torch.cuda.get_device_name(),sha256={p.name:digest(p) for p in (
                    *paths,DEFAULT_STUDENT,
                    args.source/"folds.csv",out/"geometry.csv",Path(__file__))})
    meta["parents"] = str(args.parents.resolve()) if args.parents else None
    meta.update(confidence=args.confidence,source=str(args.source),new_capsule=args.new_capsule)
    use_soft_tv = args.human=="soft" and args.cortex_weight>0
    meta.update(cortex_weight=args.cortex_weight,tversky_fp=1-args.tversky_fn,tversky_fn=args.tversky_fn,
                tversky_target="soft" if use_soft_tv else "reader1",validation_tversky_fn=.65)
    if args.human:
        control=json.loads(Path("results/distill_native_05/protocol.json").read_text())
        for key in ("geometry.csv","folds.csv",DEFAULT_STUDENT.name,paths[0].name,paths[1].name):
            assert control["sha256"][key]==meta["sha256"][key]
        extra,paired=human.prepare(cases,out)
        meta.update(human=args.human,unpaired="reader1",selection="reader1 mean_foreground_iou")
        for f in (Path(human.__file__),out/"annotations.csv"):
            meta["sha256"][f.name]=digest(f)
        if use_soft_tv or args.architecture:
            baseline=json.loads(Path("results/distill_native_07/protocol.json").read_text())
            for k,v in baseline["sha256"].items():
                if k!="distill_native_inner.py" and meta["sha256"][k]!=v:
                    raise ValueError(f"Unmatched control input: {k}")
    if args.architecture:
        from .native_architectures import build
        meta.update(arm=args.architecture,base_channels=48,edge_weight=.1 if args.architecture==5 else 0.,
                    new_branch_lr=.0002 if args.architecture>=2 else None,
                    scales=[256,384,512,"native"] if args.architecture>=2 else ["native"])
        for f in ["native_architectures"]+(["scale_experts"] if args.architecture>=2 else []):
            path=Path(__file__).with_name(f+".py")
            meta["sha256"][path.name]=digest(path)
    (out/"protocol.json").write_text(json.dumps(meta,indent=2))
    start = time.perf_counter()
    cache = prepare_teachers(cases,inputs,out,args.parents)
    meta["teacher_seconds"] = time.perf_counter()-start
    meta["teacher_peak_mib"] = torch.cuda.max_memory_allocated()/2**20
    (out/"protocol.json").write_text(json.dumps(meta,indent=2))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    oof.set_seed(42)
    train = oof.group_cases(cases,"train")
    val = [i for group in oof.group_cases(cases,"val") for i in group]
    assert set(cache)=={i for group in train for i in group} and not set(cache).intersection(val)
    sdf = {i:torch.from_numpy(oof.distances(inputs[i][3].numpy()))[None] for i in val}
    net = oof.student().to(memory_format=torch.channels_last)
    if args.architecture:
        state=torch.get_rng_state()
        torch.manual_seed(42)
        net=build(args.architecture,net.cpu()).to(DEVICE,memory_format=torch.channels_last)
        torch.set_rng_state(state)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    params=net.parameters()
    if args.architecture>=2:
        params=[dict(params=net.core.parameters()),
                dict(params=[p for name,p in net.named_parameters() if not name.startswith("core.")],
                     lr=meta["new_branch_lr"])]
    opt = torch.optim.AdamW(params,lr=meta["lr"],weight_decay=meta["weight_decay"])
    scaler = torch.amp.GradScaler(DEVICE)
    history = []
    best = -1
    for epoch in range(6):
        net.train()
        total = []
        edges=[]
        torch.cuda.synchronize()
        start = time.perf_counter()
        if epoch:
            for j in torch.randperm(len(train)).tolist():
                ids = train[j]
                flip = torch.rand(1).item()<.5
                x,y,valid = oof.collate([inputs[i] for i in ids],flip)
                soft = batch_targets([cache[i] for i in ids],valid,flip)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(DEVICE):
                    if args.architecture>=2:
                        z,edge=net(x,[tuple(inputs[i].shape[1:]) for i in ids],return_aux=True)
                    else:
                        z = net(x)
                if args.human:
                    b=human.pack([extra[i] for i in ids],y.shape,flip,DEVICE)
                    dice=human.human_dice(z,y,b,valid,args.human)
                else:
                    dice = oof.masked_dice(z,y,valid)
                kd = masked_kd(z,soft,valid,x[:,2]>0 if args.confidence else None)
                tv = cortical_tversky(z,y,valid,args.tversky_fn,b if use_soft_tv else None)
                objective = dice + .5*kd + args.cortex_weight*tv
                if args.architecture==5:
                    from .scale_experts import edge_loss
                    aux=edge_loss(edge,y,b,valid)
                    objective=objective+.1*aux
                    edges.append(aux.detach()*len(ids))
                scaler.scale(objective).backward()
                scaler.step(opt)
                scaler.update()
                total.append(torch.stack((dice,kd,objective,tv)).detach()*len(ids))
                # Native crops change shape every batch. Release cached blocks
                # before Windows starts paging CUDA allocations to shared RAM.
                if args.architecture and torch.cuda.memory_reserved() > 4600*2**20:
                    torch.cuda.empty_cache()
        torch.cuda.synchronize()
        duration = time.perf_counter()-start
        means = (torch.stack(total).sum(0)/len(cache)).tolist() if total else [None]*4
        comp=(extra,paired,out,epoch,[],[]) if args.human else None
        scores,rows = evaluate(net,cases,inputs,val,sdf,comp)
        if args.human:
            torch.save(net.state_dict(),out/f"epoch_{epoch}.pth")
        record = dict(epoch=epoch,train_seconds=duration,train_dice_loss=means[0],train_kl=means[1],
                      train_objective=means[2],peak_mib=torch.cuda.max_memory_allocated()/2**20,**scores)
        assert np.isfinite(list(scores.values())).all() and (not epoch or np.isfinite(means).all())
        record["train_cortex_tversky"]=means[3]
        if edges:
            record["train_edge_loss"]=torch.stack(edges).sum().item()/len(cache)
            assert np.isfinite(record["train_edge_loss"])
        elif args.architecture==5:
            record["train_edge_loss"]=None
        history.append(record)
        oof.write_csv(out/"history.csv",history)
        oof.write_csv(out/f"val_{epoch}.csv",rows)
        print("epoch",epoch,"IoU",scores["mean_foreground_iou"],"Dice",scores["mean_foreground_dice"],
              "seconds",round(duration,2),flush=True)
        if epoch and scores["mean_foreground_iou"]>best:
            best = scores["mean_foreground_iou"]
            chosen = record.copy()
            torch.save(net.state_dict(),out/"best.pth")
    net.load_state_dict(torch.load(out/"best.pth",map_location=DEVICE,weights_only=True))
    chosen.update(oof.benchmark(net,[[i] for i in val],inputs))
    chosen.update(total_train_seconds=sum(row["train_seconds"] for row in history[1:]),
                  peak_mib=max(r["peak_mib"] for r in history),parameters=sum(t.numel() for t in net.parameters()),
                  sha256=digest(out/"best.pth"))
    (out/"summary.json").write_text(json.dumps(chosen,indent=2))
    width=48 if args.architecture else 32
    (out/"best.meta.json").write_text(json.dumps(dict(architecture=f"E{args.architecture} native" if args.architecture else "Distilled U-Net",
        task="intrarenal_multiclass_roi",config=dict(resolution="native",base_channels=width),
        model_kwargs=dict(in_channels=3,out_channels=4,base_channels=width),
        validation=chosen,protocol=meta),indent=2))


if __name__=="__main__":
    main()

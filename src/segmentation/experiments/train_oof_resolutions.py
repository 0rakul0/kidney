"""Controlled resolution experiment on fixed out-of-fold capsule masks.

Run from the project root after crossfit_capsule. Test pixels are never loaded.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch


from .crossfit_capsule import FULL
from .refine_inner_iou import (DEVICE, NAMES, ROOT, audit, distances, losses, pipe,
                               restore, roi_bounds, set_seed, student, write_csv)
from .report_inner_iou import read_csv
from .review_cortex_oof import labels


def dimensions(mask):
    box = roi_bounds(mask)
    if box is None:
        return np.s_[:,:], mask.shape
    x,y,r,b = box
    return np.s_[y:b,x:r], (b-y,r-x)


def load_cases(src):
    rows = read_csv(src/"folds.csv")
    assert len(rows) == 284 and len({r["filename"] for r in rows}) == len(rows)
    assert {r["split"] for r in rows} == {"train", "val"}
    assert len({r["exam_id"] for r in rows}) == len({(r["exam_id"],r["held_out_fold"]) for r in rows})
    cases, sizes = [], []
    for row in rows:
        name = row["filename"]
        image = pipe.read_gray(FULL/"images"/name)
        kidney = pipe.read_gray(src/row["split"]/name)>0
        target = labels(name)[0]
        assert image.shape == kidney.shape == target.shape
        crop, (h,w) = dimensions(kidney)
        sizes.append(dict(filename=name, split=row["split"], height=h, width=w,
                          full_height=image.shape[0], full_width=image.shape[1],
                          missed_cortex=float(((target==1)&~kidney).sum()/max(1,(target==1).sum()))))
        cases.append((row,image,kidney,target,crop))
    write_csv(src/"sizes.csv", sizes)
    return cases


def preprocess(case, side):
    row,img,kidney,truth,crop = case
    a,k,y = img[crop],kidney[crop].astype(np.uint8),truth[crop].copy()
    if side:
        a = cv2.resize(a,(side,side))
        k = cv2.resize(k,(side,side),interpolation=cv2.INTER_NEAREST)
        y = cv2.resize(y,(side,side),interpolation=cv2.INTER_NEAREST)
    a = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(a)
    y[k==0] = 0
    return torch.from_numpy(np.stack([a,a*k,255*k,y]))


def group_cases(cases, split):
    ids = [i for i,c in enumerate(cases) if c[0]["split"] == split]
    # Group by native shape for padding efficiency. Fixed across all four arms.
    ids.sort(key=lambda i: (cases[i][1][cases[i][4]].shape[0]//64, cases[i][1][cases[i][4]].shape[1]))
    return [ids[i:i+4] for i in range(0,len(ids),4)]


def collate(items, flip=False):
    height,width = [((max(i.shape[d] for i in items)+15)//16)*16 for d in (1,2)]
    batch = torch.zeros((len(items),4,height,width),dtype=torch.uint8)
    valid = torch.zeros((len(items),height,width),dtype=torch.bool)
    for i,t in enumerate(items):
        h,w = t.shape[1:]
        batch[i,:,:h,:w] = t.flip(2) if flip else t
        valid[i,:h,:w] = True
    x = batch[:,:3].to(DEVICE,memory_format=torch.channels_last).float()/255
    return x, batch[:,3].to(DEVICE).long(), valid.to(DEVICE)


def masked_dice(z,y,valid):
    p = z.float().softmax(1)[:,1:]*valid[:,None]
    one = torch.stack([y==c for c in (1,2,3)],dim=1).float()*valid[:,None]
    dims = (0,2,3)
    return 1-((2*(p*one).sum(dims)+1e-6)/(p.sum(dims)+one.sum(dims)+1e-6)).mean()


@torch.no_grad()
def validate(net, cases, inputs, groups, sdf):
    net.eval()
    rows = []
    for ids in groups:
        x,y,_ = collate([inputs[i] for i in ids])
        z = net(x)
        prob = z.softmax(1).cpu().numpy()
        for j,i in enumerate(ids):
            row,_,kidney,truth,crop = cases[i]
            h,w = inputs[i].shape[1:]
            out = restore(prob[j,:,:h,:w],truth,kidney,crop)
            values = losses(z[j:j+1,:,:h,:w], y[j:j+1,:h,:w],sdf[i].to(DEVICE))
            rows.append({"filename":row["filename"], **pipe.metrics(out,truth),
                         **dict(zip(NAMES,values.tolist()))})
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="filename"}, rows


def benchmark(net, groups, inputs):
    net.eval()
    times = []
    with torch.inference_mode():
        for i in [g[0] for g in groups[:3]] + [i for g in groups for i in g]:
            x,_,_ = collate([inputs[i]])
            torch.cuda.synchronize()
            start = time.perf_counter()
            if hasattr(net,"context"):
                net(x,[tuple(inputs[i].shape[1:])])
            else:
                net(x)
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-start))
    return {"median_ms":float(np.median(times[3:])), "p90_ms":float(np.percentile(times[3:],90))}


def experiment(src,cases,side):
    set_seed(42)
    tag = str(side or "native")
    out = src/tag
    out.mkdir(exist_ok=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inputs = [preprocess(case,side) for case in cases]
    train = group_cases(cases,"train")
    val = [[i] for g in group_cases(cases,"val") for i in g]  # inference padding must not depend on other images
    sdf = {i:torch.from_numpy(distances(inputs[i][3].numpy()))[None] for group in val for i in group}
    net = student().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=2e-5,weight_decay=1e-5)
    scaler = torch.amp.GradScaler(DEVICE)
    best = -1
    history = []
    for epoch in range(6):
        net.train()
        total = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        if epoch:
            for j in torch.randperm(len(train)).tolist():
                ids = train[j]
                x,y,valid = collate([inputs[i] for i in ids],torch.rand(1).item()<.5)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(DEVICE):
                    z = net(x)
                loss = masked_dice(z,y,valid)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total.append(loss.detach()*len(ids))
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        train_loss = torch.stack(total).sum().item()/sum(map(len,train)) if total else None
        metrics, rows = validate(net,cases,inputs,val,sdf)
        record = dict(resolution=tag,epoch=epoch,train_seconds=seconds,train_dice_loss=train_loss,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20,**metrics)
        assert np.isfinite(list(metrics.values())).all()
        history.append(record)
        write_csv(out/"history.csv",history)
        write_csv(out/f"val_{epoch}.csv",rows)
        print(tag,epoch,metrics["mean_foreground_iou"],round(seconds,2),record["peak_mib"],flush=True)
        if epoch and metrics["mean_foreground_iou"]>best:
            best = metrics["mean_foreground_iou"]
            chosen = record.copy()
            torch.save(net.state_dict(),out/"best.pth")
    net.load_state_dict(torch.load(out/"best.pth",map_location=DEVICE,weights_only=True))
    chosen.update(benchmark(net,val,inputs))
    chosen["total_train_seconds"] = sum(r["train_seconds"] for r in history[1:])
    chosen["peak_mib"] = max(r["peak_mib"] for r in history)
    chosen["initial_iou"] = history[0]["mean_foreground_iou"]
    chosen["checkpoint_bytes"] = (out/"best.pth").stat().st_size
    (out/"summary.json").write_text(json.dumps(chosen,indent=2))
    return chosen


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("src", type=Path)
    cli.add_argument("--sizes",nargs="+",type=int,default=[256,384,512,0])
    args = cli.parse_args()
    assert DEVICE=="cuda"
    audit()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cases = load_cases(args.src)
    protocol = {"seed":42,"batch":4,"loss":"foreground Dice","lr":2e-5,"epochs":5,
                "torch":torch.__version__,"gpu":torch.cuda.get_device_name(),"sha256":{
                f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                [pipe.DEFAULT_INNER,ROOT/"manifest.csv",args.src/"folds.csv",Path(__file__),
                 Path(__file__).with_name("crossfit_capsule.py")]}}
    (args.src/"protocol.json").write_text(json.dumps(protocol,indent=2))
    for side in args.sizes:
        experiment(args.src,cases,side)


if __name__=="__main__":
    main()


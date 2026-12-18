"""Cross-fit fresh capsule networks using only the inner training exams."""
import argparse
import csv
import hashlib

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .refine_inner_iou import ROOT, DEVICE, audit, pipe, set_seed, write_csv


FULL = ROOT.parents[1] / "intermediario/kidneyus_regions"

def folds(rows, count=3):
    exams = sorted({r["exam_id"] for r in rows})
    np.random.default_rng(42).shuffle(exams)
    assignment = {name: i % count for i, name in enumerate(exams)}
    return np.array([assignment[r["exam_id"]] for r in rows])


def fit(x, y, train, fold, out):
    set_seed(42 + fold)
    net = pipe.UNet(in_channels=3, out_channels=1, base_channels=16)
    net.to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE=="cuda")
    history = []
    start = time.perf_counter()
    for epoch in range(25):
        net.train()
        losses = []
        for batch in train[torch.randperm(len(train))].split(8):
            a, b = x[batch], y[batch]
            if torch.rand(1).item() < .5:
                a, b = a.flip(3), b.flip(3)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=DEVICE=="cuda"):
                z = net(a.contiguous(memory_format=torch.channels_last)).float()
            prob = z.sigmoid()
            dice = (2*(prob*b).sum()+1)/(prob.sum()+b.sum()+1)
            loss = F.binary_cross_entropy_with_logits(z, b) + 1-dice
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach()*len(batch))
        value = torch.stack(losses).sum().item()/len(train)
        if not np.isfinite(value):
            raise ValueError("nonfinite loss")
        history.append(dict(epoch=epoch+1, loss=value, seconds=time.perf_counter()-start))
        write_csv(out/f"fold_{fold}_history.csv", history)
        if (epoch+1)%5==0:
            print(fold,history[-1],flush=True)
    torch.save(net.state_dict(), out/f"fold_{fold}.pth")
    return net.eval()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    out = cli.parse_args().out
    audit()
    set_seed(42)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    with (ROOT/"manifest.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("train","val")]
    ids = np.empty(len(rows), dtype=int)
    for split in ("train","val"):
        subset = [i for i,r in enumerate(rows) if r["split"]==split]
        ids[subset] = folds([rows[i] for i in subset])
    eligible = np.array([r["split"]=="train" for r in rows])
    data = []
    seen = {}
    for row, fold in zip(rows, ids):
        name = row["filename"]
        img = pipe.read_gray(FULL/"images"/name)
        mask = pipe.read_gray(FULL/"full_masks/annotator_1/capsule"/name)
        assert img.shape == mask.shape
        h = hashlib.sha256(img.tobytes()).hexdigest()
        assert seen.setdefault(h,(fold,row["split"]))==(fold,row["split"])
        row["full_sha256"]=h
        data.append((img,mask))
    write_csv(out/"folds.csv", [dict(**r, held_out_fold=int(k)) for r,k in zip(rows,ids)])
    x = torch.cat([pipe.prepare_tensor(img,256,DEVICE,clahe=True) for img,_ in data])
    y = torch.from_numpy(np.stack([cv2.resize(m,(256,256),interpolation=cv2.INTER_NEAREST)>0
                                  for _,m in data])).float().unsqueeze(1).to(DEVICE)
    report = []
    (out/"train").mkdir()
    (out/"val").mkdir()
    for k in range(3):
        train = torch.from_numpy(np.flatnonzero((ids!=k) & eligible))
        held = np.flatnonzero(ids==k)
        assert not ({rows[i]["exam_id"] for i in train} & {rows[i]["exam_id"] for i in held})
        net = fit(x,y,train,k,out)
        with torch.inference_mode():
            for i in held:
                img,mask = data[i]
                pred = net(x[i:i+1]).sigmoid()[0,0].cpu().numpy()
                pred = cv2.resize(pred, img.shape[::-1])
                m = pipe.keep_largest_component(pred>=.5)
                name = rows[i]["filename"]
                assert cv2.imwrite(str(out/rows[i]["split"]/name), (m>0).astype(np.uint8)*255)
                report.append(dict(filename=name,split=rows[i]["split"],fold=k,dice=pipe.binary_dice(m,mask),
                                   iou=float(np.logical_and(m,mask).sum()/np.logical_or(m,mask).sum()),
                                   empty=int(not m.any())))
        write_csv(out/"capsule.csv",report)
    print("OOF",len(report),np.mean([r["dice"] for r in report]),flush=True)


if __name__=="__main__":
    main()


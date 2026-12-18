"""Fine tune both intrarenal teachers on unchanged native OOF crops."""
import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import distill_native_inner as native
from . import train_oof_resolutions as oof

SOURCES = {"unet": native.DEFAULT_UNET_TEACHER, "deeplab": native.DEFAULT_DEEPLAB_TEACHER}


class MainHead(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        outputs = self.net(x)
        return outputs["out"] if isinstance(outputs, dict) else outputs


def objective(output, y, valid):
    z = (output["out"] if isinstance(output, dict) else output).float()
    target = y.masked_fill(~valid, -100)
    ce = F.cross_entropy(z, target)
    dice = oof.masked_dice(z, y, valid)
    aux = F.cross_entropy(output["aux"].float(), target) if isinstance(output, dict) else z.new_zeros(())
    return torch.stack([ce, dice, aux, ce + dice + .4*aux])


def microgroups(ids, inputs, max_pixels):
    # Bound the activation memory without shrinking or dropping any region.
    start = 0
    while start < len(ids):
        group = []
        h = w = 0
        for i in ids[start:]:
            h = max(h, (inputs[i].shape[1]+15)//16*16)
            w = max(w, (inputs[i].shape[2]+15)//16*16)
            if group and h*w*(len(group)+1)>max_pixels:
                break
            group.append(i)
        yield group
        start += len(group)


def train_epoch(net, opt, scaler, train, inputs, order, limit):
    net.train()
    # Small and variable microbatches, including DeepLab's 1x1 pooling branch.
    for layer in net.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    totals = []
    skips = 0
    for j,flip in order:
        ids = train[j]
        opt.zero_grad(set_to_none=True)
        for group in microgroups(ids, inputs, limit):
            x,y,valid = oof.collate([inputs[i] for i in group],flip)
            with torch.autocast("cuda"):
                output = net(x)
            values = objective(output,y,valid)
            scaler.scale(values[-1] * (len(group)/len(ids))).backward()
            totals.append(values.detach()*len(group))
            del x, y, valid, output, values
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skips += int(scaler.get_scale()<scale)
    return (torch.stack(totals).sum(0)/sum(map(len,train))).tolist(), skips


def fit(name, out, cases, inputs, train, val, sdf, epochs):
    folder = out/name
    folder.mkdir(exist_ok=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    oof.set_seed(42)
    net = native.teachers()[list(SOURCES).index(name)].requires_grad_(True)
    wrapped = MainHead(net)
    limit = 820000 if name=="unet" else 460000
    opt = torch.optim.AdamW(net.parameters(),lr=2e-5,weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    history = []
    best = -1
    rng = torch.Generator().manual_seed(42)
    for epoch in range(epochs+1):
        costs = [None]*4
        skips = 0
        torch.cuda.synchronize()
        start = time.perf_counter()
        if epoch:
            order = [(j,torch.rand(1,generator=rng).item()<.5)
                     for j in torch.randperm(len(train),generator=rng).tolist()]
            costs, skips = train_epoch(net,opt,scaler,train,inputs,order,limit)
        torch.cuda.synchronize()
        duration = time.perf_counter()-start
        scores, rows = native.evaluate(wrapped,cases,inputs,val,sdf)
        record = dict(epoch=epoch,train_seconds=duration,train_ce=costs[0],train_dice=costs[1],
                      train_aux=costs[2],train_loss=costs[3],skipped_steps=skips,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20,**scores)
        if not np.isfinite(list(scores.values())).all() or (epoch and not np.isfinite(costs).all()):
            raise ArithmeticError("Non-finite losses or metrics")
        history.append(record)
        oof.write_csv(folder/"history.csv",history)
        oof.write_csv(folder/f"val_{epoch}.csv",rows)
        print(name,epoch,"IoU",round(scores["mean_foreground_iou"],6),"Dice",round(scores["mean_foreground_dice"],6),
              "s",round(duration,1),"MiB",round(record["peak_mib"]),"skips",skips,flush=True)
        if epoch and scores["mean_foreground_iou"]>best:
            best = scores["mean_foreground_iou"]
            chosen = record.copy()
            torch.save(net.state_dict(),folder/f"{name}.pth")
    path = folder/f"{name}.pth"
    net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    chosen.update(oof.benchmark(wrapped,[[i] for i in val],inputs))
    chosen.update(total_train_seconds=sum(r["train_seconds"] for r in history[1:]),
                  peak_mib=max(r["peak_mib"] for r in history),parameters=sum(t.numel() for t in net.parameters()),
                  sha256=native.digest(path),bytes=path.stat().st_size)
    (folder/"summary.json").write_text(json.dumps(chosen,indent=2))
    config = dict(resolution="native",epochs=epochs,model=name,lr=2e-5,weight_decay=1e-5,seed=42,
                  batch=4, max_pixels=limit, batchnorm="frozen running statistics",aux_weight=.4 if name=="deeplab" else 0)
    if name=="unet":
        config["base_channels"]=64
    path.with_suffix(".meta.json").write_text(json.dumps(dict(config=config,validation=chosen,
        source=str(SOURCES[name]),source_sha256=native.digest(SOURCES[name])),indent=2))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=Path("results/cortex_full_oof"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--net",choices=list(SOURCES)+["both"],default="both")
    args=cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    cases,inputs,geom = native.read_native(args.source)
    previous = Path("results/distill_native_01")
    prior=json.loads((previous/"protocol.json").read_text())
    for path in list(SOURCES.values())+[native.DEFAULT_STUDENT]:
        assert native.digest(path)==prior["sha256"][path.name]
    geometry = args.output/"geometry.csv"
    oof.write_csv(geometry,geom)
    assert native.digest(geometry)==prior["sha256"]["geometry.csv"]
    train = oof.group_cases(cases,"train")
    val = [i for g in oof.group_cases(cases,"val") for i in g]
    sdf = {i:torch.from_numpy(oof.distances(inputs[i][3].numpy()))[None] for i in val}
    for name in SOURCES if args.net=="both" else [args.net]:
        fit(name,args.output,cases,inputs,train,val,sdf,5)
        gc.collect()


if __name__=="__main__":
    main()

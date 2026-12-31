"""Intrarenal MAT-UNet experiment on the frozen G7 development set."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch

from . import g7_metrics as g7
from . import mat_unet
from .crossfit_capsule import FULL, ROOT
from .kidneyus_validation import CAP, INTERNAL, SEEDS, read_csv
from .review_cortex_oof import labels

G7 = Path("results/family_g_16")
OUT = Path("results/mat_unet_g7")
SIDE = 512
STEPS = 30000
KEYS = [f"{r}_{m}" for r in (*INTERNAL, "mean_foreground") for m in ("dice", "iou")]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    elif path.suffix == ".csv":
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(value[0]))
            writer.writeheader()
            writer.writerows(value)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def development():
    folds = read_csv(CAP / "folds.csv")
    manifest = ROOT / "manifest.csv"
    g7.validate_partition(read_csv(manifest), folds)
    hashes = {r["filename"]: r for r in folds}
    protocol = load_json(G7 / "control_s42/protocol.json")
    if (g7.digest(CAP / "folds.csv") != protocol["folds_sha256"] or
            g7.digest(manifest) != load_json(CAP / "protocol.json")["sha256"]["manifest.csv"]):
        raise ValueError("G7 partition changed")
    refs = protocol["reader_hashes"]
    if len(refs) != 284 or {r["filename"] for r in refs} != set(hashes):
        raise ValueError("G7 development files changed")
    data = {"train": [], "val": []}
    for r in refs:
        n = r["filename"]
        fold = hashes[n]
        if (r["split"], r["exam"]) != (fold["split"], fold["exam_id"]):
            raise ValueError("Invalid case assignment")
        im = cv2.imread(str(FULL / "images" / n), cv2.IMREAD_GRAYSCALE)
        a, b = labels(n, 1)[0], labels(n, 2)[0]
        for x, expected in [(im, fold["full_sha256"]), (a, r["sha256_a"]), (b, r["sha256_b"])]:
            if x is None or x.shape != im.shape or hashlib.sha256(x.tobytes()).hexdigest() != expected:
                raise ValueError("G7 image or label mismatch: " + n)
        data[r["split"]].append((r, im, a, b if r["paired"] else a))
    return data


def sample(case, rng, a2):
    _, image, a, b = case
    if a2:
        a = b
    h, w = image.shape
    # Random crop in native coordinates. Pad only when the frame is smaller.
    y = rng.integers(min(0, h-SIDE), max(0, h-SIDE)+1)
    x = rng.integers(min(0, w-SIDE), max(0, w-SIDE)+1)
    rot = cv2.getRotationMatrix2D((x+SIDE/2, y+SIDE/2), rng.uniform(-15, 15), 1.)
    rot[:, 2] -= (x, y)
    flip = rng.random() < .5

    def warp(v, mode):
        z = cv2.warpAffine(v, rot, (SIDE, SIDE), flags=mode)
        return z[:, ::-1] if flip else z

    u = warp(image, cv2.INTER_LINEAR).astype(np.float32) / 255
    u = (u - .5) * rng.uniform(.85, 1.15) + .5 + rng.uniform(-.1, .1)
    u += rng.standard_normal(u.shape, dtype=np.float32) * rng.uniform(0, .03)
    return u.clip(0, 1), warp(a, cv2.INTER_NEAREST), warp(b, cv2.INTER_NEAREST)


def offsets(size):
    return np.linspace(0, max(0, size-SIDE), max(1, (size+SIDE-1)//SIDE), dtype=int)


@torch.inference_mode()
def predict(net, image, device):
    h, w = image.shape
    full = np.pad(image, ((0, max(0, SIDE-h)), (0, max(0, SIDE-w))))
    prob = np.zeros((4, *full.shape), np.float32)
    positions = [(y, x) for y in offsets(h) for x in offsets(w)]
    for start in range(0, len(positions), 4):
        batch = positions[start:start+4]
        tiles = np.stack([full[y:y+SIDE, x:x+SIDE] for y, x in batch])
        inputs = torch.from_numpy(tiles[:, None]).to(device).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            output = net(inputs)
        # The number of overlapping tiles is identical for every class at a pixel.
        for (y, x), p in zip(batch, output.float().softmax(1).cpu().numpy()):
            prob[:, y:y+SIDE, x:x+SIDE] += p
    return prob[:, :h, :w].argmax(0).astype(np.uint8)


def evaluate(net, val, device):
    net.eval()
    rows = []
    for r, image, a, b in val:
        pred = predict(net, image, device)
        for ref, target in [("A1_50", a), ("A2_49", b)]:
            if ref == "A2_49" and not r["paired"]:
                continue
            scores = {}
            for c, region in enumerate(INTERNAL, 1):
                m = g7.overlap(pred == c, target == c)
                for key in ("dice", "iou"):
                    scores[f"{region}_{key}"] = m[key]
            for key in ("dice", "iou"):
                scores[f"mean_foreground_{key}"] = mean(scores[f"{region}_{key}"] for region in INTERNAL)
            rows.append(dict(filename=r["filename"], exam=r["exam"], reference=ref, **scores))
    return rows


def run(seed, data, mode, smoke, device):
    a2 = mode == "a2"
    train = [case for case in data["train"] if not a2 or case[0]["paired"]]
    nsteps = 2 if smoke else STEPS
    folder = OUT / (f"smoke_{mode}" if smoke else mode) / f"s{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = mat_unet.MATUNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.9, weight_decay=1e-4, foreach=False)
    protocol = dict(seed=seed, mode=mode, train=len(train), val=len(data["val"]),
                    test_pixels_read=False, batch=4, steps=nsteps, validation_interval=250,
                    selection="A2_49 mean Dice" if a2 else "A1_50 mean IoU",
                    folds=g7.digest(CAP/"folds.csv"), manifest=g7.digest(ROOT/"manifest.csv"),
                    model=g7.digest(Path(mat_unet.__file__)), trainer=g7.digest(Path(__file__)),
                    parameters=sum(p.numel() for p in net.parameters()), device=device,
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name() if device == "cuda" else None)
    if (folder/"protocol.json").exists() and load_json(folder/"protocol.json") != protocol:
        raise ValueError("Incompatible run, preserve its directory")
    save(folder/"protocol.json", protocol)
    resume = folder/"resume.pt"
    start, best, history = 0, -1., []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, best, history = state["step"], state["best"], state["history"]
        del state
    print("Run", seed, "start", start, "training cases", len(train), flush=True)
    tick = time.monotonic()
    losses = []
    for step in range(start+1, nsteps+1):
        net.train()
        rng = np.random.default_rng([seed, step])
        batch = [sample(train[i], rng, a2) for i in rng.choice(len(train), 4, replace=False)]
        x, a, b = [torch.from_numpy(np.stack(values)).to(device) for values in zip(*batch)]
        opt.param_groups[0]["lr"] = .01 * (1 - (step-1)/STEPS)**.9
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            z = net(x[:, None])
        loss = mat_unet.objective(z, a.long(), b.long())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 25 == 0 or step == start+1:
            print(seed, step, "loss", round(loss.item(), 5), flush=True)
        if step not in (nsteps, 50) and step % 250:
            continue
        scores = evaluate(net, data["val"], device)
        summary = dict(step=step, loss=mean(losses), seconds=time.monotonic()-tick)
        for ref in ("A1_50", "A2_49"):
            for k in KEYS:
                summary[ref+"_"+k] = mean(r[k] for r in scores if r["reference"] == ref)
        score = summary["A2_49_mean_foreground_dice" if a2 else "A1_50_mean_foreground_iou"]
        history.append(summary)
        if score > best:
            best = score
            save(folder/"best.pt", net.state_dict())
            save(folder/"best_val.csv", scores)
            save(folder/"best.json", summary)
        save(folder/"history.csv", history)
        save(resume, dict(net=net.state_dict(), opt=opt.state_dict(), step=step,
                          best=best, history=history))
        print(seed, step, "validation", score, "seconds", summary["seconds"], flush=True)
        tick = time.monotonic()
        losses = []
    save(folder/"complete.json", dict(steps=nsteps, best=best, sha256=g7.digest(folder/"best.pt")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mode", choices=["g7", "a2"], default="g7")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This protocol requires BF16 on CUDA")
    data = development()
    for seed in SEEDS[:1] if args.smoke else SEEDS:
        run(seed, data, args.mode, args.smoke, device)
        if not args.smoke:
            from .mat_unet_compare import compare
            compare(OUT / args.mode, G7)


if __name__ == "__main__":
    main()

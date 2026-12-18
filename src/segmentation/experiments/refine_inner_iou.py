"""Ajuste controlado da U-Net intrarrenal. Executar com python -m src.segmentation.experiments.refine_inner_iou."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import evaluate_distilled_pipeline as pipe
from .train_distilled_inner_unet import set_seed
from .train_inner_deeplab import CLASS_NAMES, roi_bounds, multiclass_dice_loss

ROOT = pipe.DEFAULT_DATASET
NAMES = ("dice", "focal", "boundary", "combined")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distances(mask):
    """Signed distance, negative inside. Ignore absent classes."""
    planes = []
    for i in range(1, 4):
        m = (mask == i).astype(np.uint8)
        if not m.any() or m.all():
            planes.append(np.zeros_like(m, dtype=np.float32))
            continue
        outer = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        inner = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        planes.append((outer - inner) / max(mask.shape))
    return np.stack(planes)


def losses(logits, target, sdf):
    ce = F.cross_entropy(logits, target, reduction="none")
    focal = ((1 - torch.exp(-ce)).square() * ce).mean()
    dice = multiclass_dice_loss(logits, target, 4)
    boundary = (logits.softmax(1)[:, 1:] * sdf).mean()
    return torch.stack([dice, focal, boundary, dice + focal + boundary])


def prepare(image, kidney, reference, size):
    bounds = roi_bounds(kidney)
    # Keep failed detections in evaluation, assigning background everywhere.
    x, y, r, b = bounds or (0, 0, image.shape[1], image.shape[0])
    crop = np.s_[y:b, x:r]
    img = cv2.resize(image[crop], (size, size))
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img).astype(np.float32) / 255
    k = cv2.resize(kidney[crop].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    target = cv2.resize(reference[crop], (size, size), interpolation=cv2.INTER_NEAREST)
    target[~k] = 0
    return np.stack([img, img * k, k]), target, distances(target), crop


def load_split(split, capsule, size=256, manual=False):
    folder = ROOT / split
    data = []
    for path in sorted((folder / "image").glob("*.png")):
        image = pipe.read_gray(path)
        truth = pipe.read_gray(folder / "mask" / path.name)
        truth = cv2.resize(truth, image.shape[::-1], interpolation=cv2.INTER_NEAREST)
        if manual:
            kidney = pipe.resize_mask(pipe.read_gray(folder / "kidney_mask" / path.name), image.shape)
        else:
            kidney, _ = pipe.capsule_prediction(image, capsule, DEVICE, pipe.prepare_tensor, pipe.predict_probability)
        x, y, sdf, crop = prepare(image, kidney, truth, size)
        data.append((x, y, sdf, (path.name, truth, kidney, crop)))
    assert data
    x, y, sdf, info = zip(*data)
    tensors = [torch.from_numpy(np.stack(v)) for v in (x, y, sdf)]
    return (*tensors, info)


def restore(probs, truth, kidney, crop):
    out = np.zeros_like(truth)
    shape = out[crop].shape[::-1]
    out[crop] = np.stack([cv2.resize(channel, shape) for channel in probs]).argmax(0)
    out[kidney == 0] = 0
    return out


@torch.no_grad()
def evaluate(model, data, flip=False):
    model.eval()
    x, y, sdf, info = data
    rows, values = [], []
    for start in range(0, len(x), 4):
        batch = x[start:start+4].to(DEVICE)
        logits = model(batch)
        prob = logits.softmax(1)
        if flip:
            prob = (prob + model(batch.flip(3)).softmax(1).flip(3)) / 2
            logits = prob.clamp_min(1e-12).log()
        for j, p in enumerate(prob.cpu().numpy()):
            i = start + j
            name, truth, kidney, crop = info[i]
            pred = restore(p, truth, kidney, crop)
            rows.append({"filename": name, **pipe.metrics(pred, truth)})
            values.append(losses(logits[j:j+1], y[i:i+1].long().to(DEVICE), sdf[i:i+1].to(DEVICE)))
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "filename"}
    summary.update(dict(zip(NAMES, torch.stack(values).mean(0).tolist())))
    return summary, rows


def student(checkpoint=pipe.DEFAULT_INNER):
    model = pipe.UNet(in_channels=3, out_channels=4, base_channels=32)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(DEVICE)


def train(name, data, val, output, epochs):
    set_seed(42)
    model = student()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-5)
    history = []
    x, y, sdf, _ = data
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        totals = []
        for idx in torch.randperm(len(x)).split(8):
            batch = [t[idx].to(DEVICE) for t in (x, y, sdf)]
            if torch.rand(1).item() < 0.5:
                batch = [t.flip(-1) for t in batch]
            images, target, dist = batch
            optimizer.zero_grad(set_to_none=True)
            scores = losses(model(images), target.long(), dist)
            scores[NAMES.index(name)].backward()
            optimizer.step()
            totals.append(scores.detach() * len(idx))
        metrics, rows = evaluate(model, val)
        train_means = (torch.stack(totals).sum(0) / len(x)).tolist()
        record = {"epoch": epoch, **{"train_"+k: v for k, v in zip(NAMES, train_means)},
                  **{"val_"+k: v for k, v in metrics.items()}}
        history.append(record)
        write_csv(output / f"{name}_history.csv", history)
        print(name, epoch, "val IoU", round(metrics["mean_foreground_iou"], 6), flush=True)
        if metrics["mean_foreground_iou"] > best:
            best = metrics["mean_foreground_iou"]
            summary = {"model": name, "epoch": epoch, **metrics}
            checkpoint = output / f"{name}.pth"
            torch.save(model.state_dict(), checkpoint)
            pipe_meta = {"model_kwargs": {"in_channels": 3, "out_channels": 4, "base_channels": 32},
                         "config": {"img_size": 256, "base_channels": 32}, "validation": summary,
                         "origin": str(pipe.DEFAULT_INNER), "method": "fine_tuning"}
            checkpoint.with_suffix(".meta.json").write_text(json.dumps(pipe_meta, indent=2))
            write_csv(output / f"{name}_val.csv", rows)
    return summary


def audit():
    with (ROOT / "manifest.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    for key in ("exam_id", "image_sha1"):
        seen = {}
        for row in records:
            if seen.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"Sobreposição entre conjuntos: {key}")
    for split in ("train", "val", "test"):
        expected = {r["filename"] for r in records if r["split"] == split}
        if expected != {p.name for p in (ROOT / split / "image").glob("*.png")}:
            raise ValueError(f"Arquivos divergentes em {split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs deve ser positivo")
    audit()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    set_seed(42)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    meta = {"torch": torch.__version__, "device": DEVICE, "epochs": args.epochs, "seed": 42,
            "batch": 8, "lr": 2e-5, "weight_decay": 1e-5, "optimizer": "AdamW",
            "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in [pipe.DEFAULT_CAPSULE, pipe.DEFAULT_INNER, ROOT / "manifest.csv", Path(__file__)]}}
    (output / "protocol.json").write_text(json.dumps(meta, indent=2))
    capsule = pipe.load_model_bundle("unet", device=DEVICE, checkpoint_path=pipe.DEFAULT_CAPSULE)
    val = load_split("val", capsule)
    results = []
    def log(record):
        results.append(record)
        write_csv(output / "validation.csv", results)
        (output / "validation.json").write_text(json.dumps(results, indent=2))
        print(record["model"], record["mean_foreground_iou"], flush=True)
    model = student()
    for name, dataset in [("baseline", val), ("flip", val), ("manual_roi", load_split("val", capsule, manual=True))]:
        metrics, rows = evaluate(model, dataset, flip=name == "flip")
        log({"model": name, "epoch": 0, **metrics})
        write_csv(output / f"{name}_val.csv", rows)
    data = load_split("train", capsule)
    for name in NAMES:
        log(train(name, data, val, output, args.epochs))
    metrics, rows = evaluate(model, load_split("val", capsule, size=512))
    log({"model": "inference512", "epoch": 0, **metrics})
    write_csv(output / "inference512_val.csv", rows)


if __name__ == "__main__":
    main()

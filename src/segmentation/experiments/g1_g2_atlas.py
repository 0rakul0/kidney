"""G1/G2: build training-only spatial atlas; evaluate frozen F5/F8 on validation.

Run from the repository root with the existing experiment environment.
No test cases are loaded. All generated images and manifests stay in results/.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from . import anatomical_atlas as atlas
from .anatomical_router import AtlasGuided, pack, predict_atlas

ROOT = Path("results/family_g_01")
SOURCE = Path("results/native_capsule_04")
SEEDS = (42, 123, 2026)
CLASSES = ("cortex", "medulla", "cec")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_cases():
    from . import distill_native_inner as d
    cases, inputs, geometry = d.read_native(SOURCE, check_student=False)
    train = [i for i, c in enumerate(cases) if c[0]["split"] == "train"]
    val = [i for i, c in enumerate(cases) if c[0]["split"] == "val"]
    assert (len(train), len(val), len(cases)) == (234, 50, 284)
    assert not ({cases[i][0]["exam_id"] for i in train} &
                {cases[i][0]["exam_id"] for i in val})
    return cases, inputs, geometry, train, val


def training_examples(cases, train):
    from . import train_oof_resolutions as o
    examples, manifest = [], []
    for i in train:
        row, _, kidney, a, crop = cases[i]
        if row["split"] != "train":
            raise ValueError("Non-training image in atlas construction")
        b = o.labels(row["filename"], 2)[0]
        if b.shape != a.shape or kidney.shape != a.shape:
            raise ValueError("Annotation geometry mismatch: " + row["filename"])
        # Use the same OOF predicted capsule geometry as the actual model.
        # labels() already applies each reader's manual capsule and overlap policy.
        k = kidney[crop]
        aa, bb = a[crop], b[crop]
        fold = int(row["held_out_fold"])
        examples.append(atlas.Example(row["exam_id"], fold, k, (aa, bb)))
        manifest.append(dict(filename=row["filename"], exam=row["exam_id"], fold=fold,
                             capsule_sha256=sha(k), reader1_sha256=sha(aa),
                             reader2_sha256=sha(bb)))
    return examples, manifest


def atlas_bank(root, cases, train):
    examples, manifest = training_examples(cases, train)
    folder = root / "atlas"
    # A changed dataset or algorithm requires a new result directory.
    from . import distill_native_inner as d
    meta = dict(side=atlas.SIDE, ratio=atlas.RATIO, min_exams=atlas.MIN_EXAMS,
                source_sha256=d.digest(SOURCE / "folds.csv"),
                algorithm_sha256=d.digest(Path(atlas.__file__)),
                registration="PCA + affine extent normalization + soft sign matching",
                cohorts="geometry only; not inferred clinical views", training=manifest)
    keys = ["all", *sorted({e.fold for e in examples})]
    if folder.exists():
        saved = json.loads((folder / "protocol.json").read_text())
        if saved["protocol"] != meta:
            raise ValueError("Atlas inputs changed; choose a new --root")
        result = {}
        for key in keys:
            p = folder / f"{key}.npz"
            if d.digest(p) != saved["sha256"][str(key)]:
                raise ValueError("Atlas checksum mismatch: " + str(p))
            result[key] = atlas.load(p)
        return result
    bank = atlas.crossfit(examples)
    folder.mkdir(parents=True, exist_ok=False)
    for key, value in bank.items():
        atlas.save(folder / f"{key}.npz", value)
    checksums = {str(key): d.digest(folder / f"{key}.npz") for key in keys}
    (folder / "protocol.json").write_text(json.dumps(dict(protocol=meta, sha256=checksums),
                                                        indent=2), encoding="utf-8")
    for key, group in bank["all"].items():
        for label, field in zip((*CLASSES, "edge", "coverage", "capsule"),
                                (*group["tissue"], group["edge"], group["coverage"], group["shape"])):
            image = cv2.applyColorMap(np.uint8(np.clip(field, 0, 1) * 255), cv2.COLORMAP_TURBO)
            if not cv2.imwrite(str(folder / f"{key}_{label}.png"), image):
                raise OSError("Atlas preview write failed")
    return bank


def guide_for(case, bank):
    row, _, kidney, _, crop = case
    if row["split"] not in ("train", "val"):
        raise ValueError("Only train and validation are allowed")
    key = int(row["held_out_fold"]) if row["split"] == "train" else "all"
    return atlas.project(kidney[crop], bank[key])


def restore(pred, case):
    _, _, kidney, a, crop = case
    full = np.zeros_like(a, dtype=np.uint8)
    full[crop] = pred
    full[~kidney] = 0
    return full


def measures(pred, ref, c):
    p = pred == c
    y = np.asarray(ref, dtype=np.float64)
    tp = y[p].sum()
    den = p.sum() + y.sum()
    return dict(dice=float(2 * tp / max(1e-8, den)),
                iou=float(tp / max(1e-8, den - tp)),
                precision=float(tp / max(1, p.sum())),
                recall=float(tp / max(1e-8, y.sum())))


def metric_rows(pred, a, b, row, model, seed):
    complete = all(np.any(b == c) for c in (1, 2, 3))
    rows = []
    for c, name in enumerate(CLASSES, 1):
        refs = {"A1": a == c}
        if np.any(b == c):
            refs["A2"] = b == c
            refs["votes_available"] = .5 * ((a == c).astype(np.float32) + (b == c))
        if complete:
            refs["votes_49"] = refs["votes_available"]
        for reference, ref in refs.items():
            if not np.any(ref):
                continue
            rows.append(dict(model=model, seed=seed, filename=row["filename"],
                             exam=row["exam_id"], reference=reference, region=name,
                             **measures(pred, ref, c)))
    return rows


def summary(rows):
    # First average repeated seeds for each image, then aggregate images.
    data = defaultdict(list)
    for r in rows:
        data[(r["model"], r["reference"], r["region"], r["filename"], r["exam"])].append(r)
    grouped = defaultdict(list)
    metrics = ("dice", "iou", "precision", "recall")
    for (m, ref, c, filename, exam), values in data.items():
        grouped[(m, ref, c)].append((filename, exam, {k: np.mean([v[k] for v in values])
                                                   for k in metrics}))
    out = []
    for (m, ref, c), values in sorted(grouped.items()):
        out.append(dict(model=m, reference=ref, region=c, n_images=len(values),
                        n_exams=len({v[1] for v in values}),
                        **{k: float(np.mean([v[2][k] for v in values])) for k in metrics}))
    return out


def preview(path, image, guide, pred, capsule):
    gray = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    palette = np.array([[0, 0, 0], [60, 180, 240], [180, 90, 150], [60, 210, 80]], np.uint8)
    overlay = gray.copy()
    where = pred > 0
    overlay[where] = (.45 * gray[where] + .55 * palette[pred[where]]).astype(np.uint8)
    contour, _ = cv2.findContours(capsule.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contour, -1, (255, 255, 255), 1)
    panels = [gray, overlay]
    for field in guide:
        panels.append(cv2.applyColorMap(np.uint8(field.clip(0, 1) * 255), cv2.COLORMAP_TURBO))
    # Display only, never used as network input.
    tiles = []
    for label, panel in zip(("Ultrasound", "Atlas overlay", *CLASSES, "edge", "support"), panels):
        h, w = panel.shape[:2]
        s = min(300 / w, 220 / h)
        tile = np.zeros((250, 300, 3), np.uint8)
        panel = cv2.resize(panel, (max(1, round(w*s)), max(1, round(h*s))))
        tile[25:25+panel.shape[0], :panel.shape[1]] = panel
        cv2.putText(tile, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        tiles.append(tile)
    tiles.append(np.zeros_like(tiles[0]))
    if not cv2.imwrite(str(path), np.vstack((np.hstack(tiles[:4]), np.hstack(tiles[4:])))):
        raise OSError("Preview write failed")


@torch.inference_mode()
def evaluate(root, alpha=.5, atlas_only=False):
    from . import distill_native_inner as d
    from . import train_oof_resolutions as o
    cv2.setNumThreads(1)
    cases, inputs, _, train, val = load_cases()
    bank = atlas_bank(root, cases, train)
    out = root / ("g1" if atlas_only else f"g1_g2_a{alpha:g}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "previews").mkdir()
    rows, registration, guides, refs = [], [], {}, {}
    for i in val:
        row, img, k, a, crop = cases[i]
        b = o.labels(row["filename"], 2)[0]
        g = guide_for(cases[i], bank)
        guides[i], refs[i] = g, b
        native = predict_atlas(g)
        p = restore(native, cases[i])
        rows.extend(metric_rows(p, a, b, row, "G1", 0))
        confidence = g[4][k[crop]]
        registration.append(dict(filename=row["filename"], exam=row["exam_id"],
                                 mean_support=float(confidence.mean()) if confidence.size else 0.,
                                 supported_fraction=float((confidence > 1e-6).mean()) if confidence.size else 0.))
        preview(out / "previews" / row["filename"], img[crop], g, native, k[crop])
    if not atlas_only:
        from .report_f11_f14 import RUNS
        from .report_family_f import load_f
        for arm in (5, 8):
            for seed in SEEDS:
                folder = RUNS[f"F{arm}_s{seed}"]
                path = folder / "best.pth"
                saved = json.loads((folder / "summary.json").read_text())
                if d.digest(path) != saved["sha256"]:
                    raise ValueError("Unexpected checkpoint: " + str(path))
                base = load_f(arm, path)
                net = AtlasGuided(base, bank["all"], alpha).eval()
                for i in val:
                    row, _, _, a, _ = cases[i]
                    x, _, _ = o.collate([inputs[i]])
                    h, w = inputs[i].shape[-2:]
                    guide = pack([guides[i]], x.shape[-2:], x.device)
                    for tag, z in ((f"F{arm}", base(x, [(h,w)])),
                                   (f"G2_F{arm}", net(x, [(h,w)], guide=guide))):
                        p = restore(z[0, :, :h, :w].argmax(0).cpu().numpy(), cases[i])
                        rows.extend(metric_rows(p, a, refs[i], row, tag, seed))
                del net, base
                torch.cuda.empty_cache()
                print("Evaluated", arm, seed, flush=True)
    o.write_csv(out / "registration.csv", registration)
    o.write_csv(out / "metrics.csv", rows)
    o.write_csv(out / "summary.csv", summary(rows))
    (out / "protocol.json").write_text(json.dumps(dict(alpha=alpha, atlas_only=atlas_only,
        validation_images=len(val), training_images=len(train), test_access=False,
        seeds=SEEDS, atlas_sha256=d.digest(root / "atlas/all.npz")), indent=2))
    print("Results:", out, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--alpha", type=float, default=.5)
    cli.add_argument("--atlas-only", action="store_true")
    args = cli.parse_args()
    if not np.isfinite(args.alpha) or args.alpha < 0:
        cli.error("alpha must be finite and nonnegative")
    evaluate(args.root, args.alpha, args.atlas_only)


if __name__ == "__main__":
    main()

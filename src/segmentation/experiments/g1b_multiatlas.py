"""G1b/G2b: local multi-atlas validation on the same fixed train/val split.

Run from project root. No test images are loaded. All outputs remain local.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from . import anatomical_multiatlas as ma
from .g1_g2_atlas import (SOURCE, SEEDS, sha, load_cases, restore,
                          metric_rows, summary, preview)
from .anatomical_router import AtlasGuided, pack

ROOT = Path("results/family_g_02")


def library_for(cases, train):
    from . import train_oof_resolutions as o
    library, manifest = [], []
    for i in train:
        row, img, kidney, a, crop = cases[i]
        if row["split"] != "train":
            raise ValueError("Only training cases may be atlas donors")
        b = o.labels(row["filename"], 2)[0]
        if not (img.shape == kidney.shape == a.shape == b.shape):
            raise ValueError("Invalid donor geometry")
        k = kidney[crop]
        donor = ma.make_donor(row["filename"], row["exam_id"],
                              int(row["held_out_fold"]), img[crop], k,
                              (a[crop], b[crop]))
        manifest.append(dict(filename=row["filename"], exam=row["exam_id"],
                             fold=int(row["held_out_fold"]), eligible=donor is not None,
                             image_sha256=sha(img[crop]), capsule_sha256=sha(k),
                             reader1_sha256=sha(a[crop]), reader2_sha256=sha(b[crop])))
        if donor is not None:
            library.append(donor)
    if not library:
        raise ValueError("No eligible donors")
    return library, manifest


@torch.inference_mode()
def evaluate(root, k=3, deformable=True, with_models=False, alpha=.5):
    from . import distill_native_inner as d
    from . import train_oof_resolutions as o
    cv2.setNumThreads(1)
    cases, inputs, _, train, val = load_cases()
    library, manifest = library_for(cases, train)
    suffix = "deform" if deformable else "affine"
    tag = f"G1b_k{k}_{suffix}"
    out = root / (f"{tag}_G2b_a{alpha:g}" if with_models else tag)
    out.mkdir(parents=True, exist_ok=False)
    (out / "previews").mkdir()
    o.write_csv(out / "library.csv", manifest)
    rows, registration, selections, guides, refs = [], [], [], {}, {}
    for i in val:
        row, img, kidney, a, crop = cases[i]
        b = o.labels(row["filename"], 2)[0]
        g, donors = ma.project(img[crop], kidney[crop], library, k=k,
                               exclude_exam=row["exam_id"], deformable=deformable)
        guides[i], refs[i] = g, b
        for r in donors:
            selections.append(dict(filename=row["filename"], exam=row["exam_id"], **r))
        for threshold, name in ((1e-6, tag), (.20, tag+"_support20")):
            pred = np.where(g[4] >= threshold, g[:3].argmax(0)+1, 0).astype(np.uint8)
            full = restore(pred, cases[i])
            rows.extend(metric_rows(full, a, b, row, name, 0))
            if threshold == 1e-6:
                preview(out / "previews" / row["filename"], img[crop], g, pred, kidney[crop])
        conf = g[4][kidney[crop]]
        registration.append(dict(filename=row["filename"], exam=row["exam_id"],
                                 n_donors=len(donors),
                                 mean_support=float(conf.mean()) if conf.size else 0.,
                                 supported_fraction=float((conf > 1e-6).mean()) if conf.size else 0.,
                                 support20_fraction=float((conf >= .20).mean()) if conf.size else 0.))
    checkpoints = {}
    if with_models:
        from .report_f11_f14 import RUNS
        from .report_family_f import load_f
        for arm in (5, 8):
            for seed in SEEDS:
                folder = RUNS[f"F{arm}_s{seed}"]
                path = folder / "best.pth"
                saved = json.loads((folder / "summary.json").read_text())
                digest = d.digest(path)
                if digest != saved["sha256"]:
                    raise ValueError("Unexpected checkpoint: " + str(path))
                checkpoints[f"F{arm}_s{seed}"] = digest
                base = load_f(arm, path)
                net = AtlasGuided(base, {}, alpha).eval()
                for i in val:
                    row, _, _, a, _ = cases[i]
                    x, _, _ = o.collate([inputs[i]])
                    h, w = inputs[i].shape[-2:]
                    guide = pack([guides[i]], x.shape[-2:], x.device)
                    for name, z in ((f"F{arm}", base(x, [(h,w)])),
                                    (f"G2b_F{arm}", net(x, [(h,w)], guide=guide))):
                        p = restore(z[0, :, :h, :w].argmax(0).cpu().numpy(), cases[i])
                        rows.extend(metric_rows(p, a, refs[i], row, name, seed))
                del net, base
                torch.cuda.empty_cache()
                print("Evaluated", arm, seed, flush=True)
    if selections:
        o.write_csv(out / "donors.csv", selections)
    o.write_csv(out / "registration.csv", registration)
    o.write_csv(out / "metrics.csv", rows)
    o.write_csv(out / "summary.csv", summary(rows))
    meta = dict(k=k, deformable=deformable, with_models=with_models, alpha=alpha,
                training_images=len(train), eligible_donors=len(library),
                eligible_exams=len({x.exam for x in library}), validation_images=len(val),
                test_access=False, seeds=SEEDS, checkpoints=checkpoints,
                selection_weights=dict(shape=.65, image=.20, aspect=.15),
                support_threshold=.20,
                source_sha256=d.digest(SOURCE / "folds.csv"),
                library_sha256=d.digest(out / "library.csv"),
                implementation_sha256=d.digest(Path(ma.__file__)))
    (out / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Results:", out, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--k", type=int, default=3)
    cli.add_argument("--affine-only", action="store_true")
    cli.add_argument("--with-models", action="store_true")
    cli.add_argument("--alpha", type=float, default=.5)
    args = cli.parse_args()
    if args.k < 1 or not np.isfinite(args.alpha) or args.alpha < 0:
        cli.error("Require k >= 1 and finite alpha >= 0")
    evaluate(args.root, args.k, not args.affine_only, args.with_models, args.alpha)


if __name__ == "__main__":
    main()

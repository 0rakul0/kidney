"""Paired MAT-UNet vs archived G7 control. Never reads test images."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import g7_metrics as g7
from .kidneyus_validation import SEEDS, read_csv
from .mat_unet_train import G7, KEYS, OUT, load_json, save


def paired(mat, control):
    def index(rows):
        result = {}
        for row in rows:
            if row["reference"] not in ("A1_50", "A2_49"):
                continue
            key = (row["reference"], row["filename"], row["exam"])
            if key in result:
                raise ValueError("Duplicate image in validation")
            result[key] = row
        return result

    left, right = index(mat), index(control)
    if not left or left.keys() != right.keys():
        raise ValueError("Different validation cohorts")
    for key in sorted(left):
        for metric in KEYS:
            a, b = float(left[key][metric]), float(right[key][metric])
            if not (0 <= a <= 1 and 0 <= b <= 1):
                raise ValueError("Invalid score")
            yield (*key, metric), (a, b)


def compare(root, baseline=G7, *, preview=False):
    values = defaultdict(list)
    seeds = []
    checkpoints = []
    for seed in SEEDS:
        run = root / f"s{seed}"
        if not (run / ("best.json" if preview else "complete.json")).exists():
            continue
        meta = load_json(run / "protocol.json")
        control = baseline / f"control_s{seed}"
        ref = load_json(control/"protocol.json")
        if meta["folds"] != ref["folds_sha256"] or meta["seed"] != seed or meta["test_pixels_read"]:
            raise ValueError("Incompatible run")
        epoch = load_json(control / "summary.json")["epoch"]
        score = load_json(run / "best.json")
        rows = read_csv(run / "best_val.csv")
        for reader, count in (("A1_50", 50), ("A2_49", 49)):
            subset = [r for r in rows if r["reference"] == reader]
            if len(subset) != count or any(not math.isclose(
                mean(float(r[k]) for r in subset), score[f"{reader}_{k}"], abs_tol=1e-8
            ) for k in KEYS):
                raise ValueError("Validation snapshot inconsistent")
        seeds.append(seed)
        checkpoints.append(f"{seed}={score['step']}")
        for key, item in paired(rows, read_csv(control/f"val_{epoch}.csv")):
            values[key].append(item)
    if not seeds:
        raise ValueError("No eligible checkpoint")
    grouped = defaultdict(list)
    for (reader, name, exam, metric), pairs in values.items():
        if len(pairs) != len(seeds):
            raise ValueError("Missing seed")
        a, b = map(mean, zip(*pairs))
        grouped[reader, metric].append((exam, a, b))
    summary = []
    for (reader, metric), records in grouped.items():
        exams, mat, ctrl = zip(*records)
        changes = [a-b for a, b in zip(mat, ctrl)]
        lo, hi = g7.bootstrap(changes, exams)
        summary.append(dict(reference=reader, metric=metric, images=len(mat), exams=len(set(exams)),
                            seeds=len(seeds), steps="|".join(checkpoints),
                            mat_unet=mean(mat), g7_control=mean(ctrl), delta=mean(changes),
                            delta_low95=lo, delta_high95=hi))
    path = root / ("preview.csv" if preview else f"comparison_{len(seeds)}_seeds.csv")
    save(path, summary)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--mode", choices=["g7", "a2"], default="g7")
    args = parser.parse_args()
    compare(OUT / args.mode, preview=args.preview)

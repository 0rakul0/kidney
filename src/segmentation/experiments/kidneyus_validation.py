"""Per-image KidneyUS Dice and Jaccard for archived validation predictions."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np

INTERNAL = ("cortex", "medulla", "central_echo_complex")
REGIONS = ("capsule", *INTERNAL)
METRICS = ("dice", "iou")
SEEDS = (42, 123, 2026)
CAP = Path("results/native_capsule_04")
LABELS = Path("dataset_aumentado/dataset_intrarrenal/intermediario/kidneyus_regions/full_masks")


def binary_scores(pred, truth):
    """Use only for fully annotated binary masks. Missing labels must be excluded."""
    p, t = np.asarray(pred), np.asarray(truth)
    if p.shape != t.shape or p.ndim != 2 or not p.size or p.dtype != bool or t.dtype != bool:
        raise ValueError("Expected two aligned boolean masks for one image")
    total = np.count_nonzero(p) + np.count_nonzero(t)
    tp = np.count_nonzero(p & t)
    if not total:
        return {"dice": 1., "iou": math.nan}
    return {"dice": 2 * tp / total, "iou": tp / (total - tp)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_mask(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image > 0


def aggregate(rows, names):
    """All four classes are required for this complete-case cohort."""
    if not names or len(rows) != len(names) or {r["filename"] for r in rows} != set(names):
        raise ValueError("Missing, duplicate or unexpected validation image")
    result = {}
    for region in REGIONS:
        keys = [f"{region}_{m}" for m in METRICS]
        for r in rows:
            d, j = (float(r[k]) for k in keys)
            if not (0 <= d <= 1 and 0 <= j <= 1 and math.isclose(d, 2*j/(1+j), abs_tol=1e-7)):
                raise ValueError(f"Inconsistent Dice/IoU for {region} in {r['filename']}")
        for k in keys:
            result[k] = mean(float(r[k]) for r in rows)
    for m in METRICS:
        for key, regions in (("internal3", INTERNAL), ("kidneyus4", REGIONS)):
            result[f"{key}_{m}"] = mean(result[f"{region}_{m}"] for region in regions)
    return result


def reference_cases(protocol):
    cases = {"A1_50": {}, "A2_49": {}}
    for r in protocol["reader_hashes"]:
        if r["split"] != "val":
            continue
        name = r["filename"]
        prediction = read_mask(CAP / "val" / name)
        for i, ref in enumerate(cases, 1):
            if i == 2 and not int(r["paired"]):
                continue
            truth = read_mask(LABELS / f"annotator_{i}" / "capsule" / name)
            if not truth.any() or hashlib.sha256(truth.tobytes()).hexdigest() != r["capsule_a" if i == 1 else "capsule_b"]:
                raise ValueError(f"Reference changed for {name}")
            cases[ref][name] = binary_scores(prediction, truth)
    if [len(v) for v in cases.values()] != [50, 49]:
        raise ValueError("Unexpected validation cohorts")
    cases["A1_paired49"] = {n: cases["A1_50"][n] for n in cases["A2_49"]}
    return cases


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    base = Path("results/family_g_16/control_s42/protocol.json")
    protocol = json.loads(base.read_text())
    cases = reference_cases(protocol)
    folds = hashlib.sha256((CAP / "folds.csv").read_bytes()).hexdigest()
    runs = defaultdict(dict)
    details = []
    for generation, root in [("G7", Path("results/family_g_16")), ("G8", Path("results/family_g_17"))]:
        for history in sorted(root.rglob("history.csv")):
            folder = history.parent
            meta = json.loads((folder / "protocol.json").read_text())
            if (meta["test_access"] is not False or meta["folds_sha256"] != folds
                    or meta["reader_hashes"] != protocol["reader_hashes"]):
                raise ValueError(f"Different split or reference in {folder}")
            seed = meta["seed"]
            arm = generation + "/" + (folder.parent.relative_to(root) / meta["arm"]).as_posix()
            epoch = json.loads((folder / "summary.json").read_text())["epoch"]
            source = folder / f"val_{epoch}.csv"
            data = read_csv(source)
            for ref, caps in cases.items():
                rows = []
                for row in data:
                    if ref == "A1_paired49":
                        if row["reference"] != "A1_50" or row["filename"] not in caps:
                            continue
                    elif row["reference"] != ref:
                        continue
                    if int(row["seed"]) != seed or row["model"] != meta["arm"]:
                        raise ValueError(f"Unexpected model or seed in {source}")
                    for m, value in caps[row["filename"]].items():
                        row[f"capsule_{m}"] = value
                    rows.append(row)
                key = (arm, ref)
                if seed in runs[key]:
                    raise ValueError(f"Duplicate seed for {arm}")
                scores = aggregate(rows, caps)
                runs[key][seed] = scores
                details.append(dict(model=arm, reference=ref, images=len(rows), seed=seed,
                                    epoch=epoch, source=source.as_posix(), **scores))
    summary = []
    for (arm, ref), by_seed in sorted(runs.items()):
        if set(by_seed) != set(SEEDS):
            raise ValueError(f"Missing seeds for {arm}")
        record = dict(model=arm, reference=ref, images=len(cases[ref]), seeds=len(SEEDS))
        for metric in by_seed[42]:
            values = [by_seed[s][metric] for s in SEEDS]
            record[metric] = mean(values)
            record[metric + "_seed_sd"] = stdev(values)
        summary.append(record)
    out = Path("results/kidneyus_validation")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_seed.csv", details)
    write_csv(out / "summary.csv", summary)
    print(f"{len(summary)} model/reference pairs in {out}")


if __name__ == "__main__":
    main()

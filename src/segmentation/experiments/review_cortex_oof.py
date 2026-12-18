"""Audit cortical labels and prepare a local review queue, without changing annotations."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .crossfit_capsule import FULL
from .cortex_gallery import write_gallery
from .refine_inner_iou import ROOT, pipe, write_csv, roi_bounds
from .report_inner_iou import read_csv


def labels(name, annotator=1):
    folder = FULL / "full_masks" / f"annotator_{annotator}"
    capsule, cortex, medulla, cec = [
        pipe.read_gray(folder / key / name) > 0
        for key in ("capsule", "cortex", "medulla", "central_echo_complex")]
    mask = np.zeros(capsule.shape, np.uint8)
    for i, region in enumerate((cortex, medulla, cec), start=1):
        mask[region & capsule] = i
    return mask, capsule, cortex


def fraction(part, total):
    return float(part.sum() / max(total.sum(), 1))


def audit_row(row, bounds):
    name = row["filename"]
    target, capsule, raw = labels(name)
    other, _, raw2 = labels(name, 2)
    x, y, r, b = bounds
    original = pipe.read_gray(ROOT / row["split"] / "mask" / name)
    if not np.array_equal(target[y:b, x:r], original):
        raise ValueError(f"Reconstructed labels differ: {name}")
    a, b = target == 1, other == 1
    count, _, stats, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8))
    valid = bool(a.any() and b.any())
    return dict(filename=name, split=row["split"], exam=row["exam_id"],
                pixels_1=int(a.sum()), pixels_2=int(b.sum()), both=int(valid),
                raw_dice=pipe.binary_dice(raw, raw2) if raw.any() and raw2.any() else "",
                dice=pipe.binary_dice(a, b) if valid else "",
                iou=fraction(a & b, a | b) if valid else "",
                outside=fraction(raw & ~capsule, raw), overwritten=fraction(raw & capsule & ~a, raw),
                components=count-1, tiny=int((stats[1:,cv2.CC_STAT_AREA] < 16).sum()),
                empty=int(not a.any()))


def panel(row, index):
    name = row["filename"]
    img = pipe.read_gray(FULL / "images" / name)
    target, cap, _ = labels(name)
    other, cap2, _ = labels(name, 2)
    x,y,r,b = roi_bounds(cap | cap2)
    scaled = cv2.cvtColor(img[y:b,x:r], cv2.COLOR_GRAY2BGR)
    canvas = np.zeros((240,360,3), np.uint8)
    ratio = min(360/(r-x),210/(b-y))
    w,h = max(1,int((r-x)*ratio)), max(1,int((b-y)*ratio))
    view = cv2.resize(scaled, (w,h))
    for mask, color in ((target==1,(0,210,255)), (other==1,(255,200,0))):
        contours,_ = cv2.findContours(mask[y:b,x:r].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, [np.rint(c*ratio).astype(np.int32) for c in contours], -1,color,1)
    canvas[26:26+h,:w] = view
    desc = f"D={row['dice']:.3f}" if row['both'] else "sem par"
    cv2.putText(canvas,f"{index:03} {row['split']} {desc}",(5,18),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1,cv2.LINE_AA)
    return canvas


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("src", type=Path)
    src = cli.parse_args().src
    bounds = {r["filename"]: list(map(int,r["roi_bounds"].split(",")))
              for r in read_csv(FULL/"manifest.csv") if r["annotator"]=="annotator_1" and r["roi_bounds"]}
    rows = [audit_row(row, bounds[row["filename"]]) for row in read_csv(src/"folds.csv")]
    rows.sort(key=lambda row:(row["both"],row["dice"]))
    for i,row in enumerate(rows,1):
        row["rank"] = i
    write_csv(src/"cortex_review.csv",rows)
    write_gallery(src, rows)
    for split in ["train","val"]:
        part = [r for r in rows if r["split"]==split]
        paired = [r["dice"] for r in part if r["both"]]
        print(split,len(part),len(paired),np.mean(paired),np.median(paired),min(paired),
              sum(x<.5 for x in paired),sum(r["empty"] for r in part),flush=True)
    gallery = src/"review"
    gallery.mkdir(exist_ok=True)
    for pos in range(0,len(rows),12):
        tiles = [panel(r,r["rank"]) for r in rows[pos:pos+12]]
        tiles.extend([np.zeros_like(tiles[0])]*(12-len(tiles)))
        assert cv2.imwrite(str(gallery/f"{pos//12:02}.png"),
                           np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,12,3)]))


if __name__=="__main__":
    main()


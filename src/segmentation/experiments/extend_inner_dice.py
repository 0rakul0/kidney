"""Extended Dice run. Restart the same schedule from the original student, with more epochs."""
from pathlib import Path
import hashlib
import json

import cv2
import torch

from . import refine_inner_iou as experiment


def main():
    experiment.audit()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    experiment.set_seed(42)
    output = Path("results/iou_refino_01/dice_15")
    output.mkdir(exist_ok=False)
    capsule = experiment.pipe.load_model_bundle("unet", device=experiment.DEVICE,
                                               checkpoint_path=experiment.pipe.DEFAULT_CAPSULE)
    val = experiment.load_split("val", capsule)
    train = experiment.load_split("train", capsule)
    result = experiment.train("dice", train, val, output, 15)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()

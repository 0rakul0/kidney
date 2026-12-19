"""Run twelve paired trials, reusing only immutable inputs and teacher targets."""
from pathlib import Path
import gc
import torch
from .train_family_f import train

ROOT=Path("results/f7_f10_01")
SEEDS=(42,123,2026)
ARMS=(7,8,9,10)


def main():
    shared={}
    ROOT.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        for arm in ARMS:
            tag=f"F{arm}_s{seed}"
            if (ROOT/tag/"summary.json").exists():
                print("Already completed",tag,flush=True)
                continue
            print("Starting",tag,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            train(arm,ROOT,seed=seed,shared=shared)
            print("Finished",tag,flush=True)


if __name__=="__main__":
    main()

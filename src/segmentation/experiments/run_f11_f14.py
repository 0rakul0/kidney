"""Three matched seeds per variant. Reuse the archived F8 runs as reference."""
from pathlib import Path
import gc
import torch
from .train_family_f import train
from .run_f7_f10 import SEEDS

ROOT=Path("results/f11_f14_01")
ARMS=(5,11,12,13,14)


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
            train(arm,ROOT,seed=seed,shared=shared,repeat_f5=arm==5)
            print("Finished",tag,flush=True)


if __name__=="__main__":
    main()

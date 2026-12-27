"""A3 is an automatic conservative agreement target, not a new human reader."""
import numpy as np
from .a3_consensus import converge

IGNORE=255
VERSION="A3_A1_A2_agreement_v1"

def training_target(a,ca,b,cb,kidney,crop):
    labels,candidate,disputed,paired=converge(a,ca,b,cb)
    kidney=np.asarray(kidney,dtype=bool)
    if kidney.shape!=labels.shape:
        raise ValueError("Predicted capsule geometry mismatch")
    # Zero within a manual capsule does not establish anatomical background.
    # Outside both human capsules is known background (outside A1 for fallback).
    target=np.full(labels.shape,IGNORE,np.uint8)
    target[~candidate]=0
    known=(labels>0)&kidney
    target[known]=labels[known]
    native=target[crop].copy()
    audit=dict(paired=int(paired),reference="A3_agreement" if paired else "A1_fallback",
        disputed_pixels=int(disputed.sum()),candidate_pixels=int(candidate.sum()),
        known_foreground_pixels=int(known.sum()),
        missed_known_foreground=int(((labels>0)&~kidney).sum()),
        ignored_roi_pixels=int((native==IGNORE).sum()),roi_pixels=int(native.size))
    for c in (1,2,3):
        audit[f"known_class_{c}"]=int((native==c).sum())
    return native,audit

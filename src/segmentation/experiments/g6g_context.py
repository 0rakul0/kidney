"""Reconstruct continuous context from sealed training-only retrieval records."""
import numpy as np
from . import continuous_guide as cg

FEATURES = ('cec_eccentricity', 'cec_mean_depth')
CONTEXT_FIELDS = FEATURES + tuple('sd_'+f for f in FEATURES)
INDICES = [cg.FIELDS.index(f) for f in FEATURES]


def recover(records, query, neighbors, exam, fold):
    """Never read the query's ref/a/b columns. Recompute from eligible donors.

    The sealed G6f.1 ranking is reused, not recomputed; its provenance is
    verified by the runner before calling this function.
    """
    eligible=cg.eligible(records,exam,fold)
    names={r['name']:r for r in eligible}
    if len(names)!=len(eligible) or int(query['n_eligible_exams'])!=len({r['exam'] for r in eligible}):
        raise ValueError('Eligible donor count mismatch')
    if query['exam']!=exam or query['excluded_fold']!=('' if fold is None else str(fold)):
        raise ValueError('Query exam/fold mismatch')
    if len(neighbors)!=int(query['n_neighbors']) or len(neighbors)>cg.NEIGHBORS:
        raise ValueError('Neighbor count mismatch')
    ranked=[]
    for r in neighbors:
        d=names.get(r['name'])
        if d is None or r['exam']!=d['exam'] or int(r['fold'])!=d['fold']:
            raise ValueError('Ineligible donor: '+r['name'])
        if r['filename']!=query['filename'] or r['query_exam']!=exam or r['split']!=query['split']:
            raise ValueError('Neighbor assigned to wrong query')
        ranked.append(dict(name=r['name'],exam=r['exam'],fold=int(r['fold']),score=float(r['score'])))
    if len({r['exam'] for r in ranked})!=len(ranked):
        raise ValueError('Repeated neighbor exam')
    pred,prior,scale,spread,selected,active=cg.estimate(eligible,ranked)
    if int(active)!=int(query['active']) or len(selected)!=len(neighbors):
        raise ValueError('Retrieval fallback mismatch')
    saved_weights={r['name']:float(r['weight']) for r in neighbors}
    if any(not np.isclose(r['weight'],saved_weights[r['name']],atol=1e-10,rtol=0) for r in selected):
        raise ValueError('Neighbor weight mismatch')
    for prefix,vector in (('pred_',pred),('prior_',prior),('scale_',scale),('spread_',spread)):
        saved=np.array([float(query[prefix+f]) for f in cg.FIELDS])
        if not np.allclose(saved,vector,atol=1e-10,rtol=0):
            raise ValueError('Archived descriptor mismatch: '+prefix+query['filename'])
    _,_,prior_sd=cg.exam_statistics(eligible)
    def pack(v,sd):
        a=np.concatenate((v[INDICES],sd[INDICES])).astype(np.float32)
        if not np.isfinite(a).all() or (a<0).any():
            raise ValueError('Invalid anatomical vector')
        return a
    mean=pack(prior,prior_sd)
    individual=pack(pred,spread) if active else mean.copy()
    return dict(G6g_none=np.zeros(4,np.float32),G6g_mean=mean,G6g_individual=individual)

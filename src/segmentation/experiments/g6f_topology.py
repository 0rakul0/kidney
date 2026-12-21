"""G6f: train-only topology-aware Multi-Atlas, with frozen G3b-F8 ablations."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from . import anatomical_multiatlas as ma, topology_guide as tg, multiatlas_guides as maps
from . import g5_g6_experiments as old, human_consensus as human
from .anatomical_fusion import GuidedFamily, pack_guides
from .family_f import FamilyF
from .g1b_multiatlas import library_for
from .g1_g2_atlas import SOURCE, SEEDS, load_cases
from .report_g3b_g4 import REGIONS, bootstrap, read

ROOT = Path('results/family_g_08')
BASE = Path('results/family_g_03')
MODELS = ('G3b', 'G6f_k9', 'G6f_uniform', 'G6f')
REFERENCES = ('A1_50', 'A2_49', 'soft_49')
d, o = old.d, old.o


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def seal(folder):
    old.atomic_json(folder/'complete.json', dict(sha256={p.relative_to(folder).as_posix(): d.digest(p)
        for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'complete.json'}))


def verify(folder, protocol):
    if load(folder/'protocol.json') != protocol:
        raise ValueError('Protocol changed: '+str(folder))
    manifest = load(folder/'complete.json')['sha256']
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()
              and p != folder/'complete.json'}
    if actual != set(manifest):
        raise ValueError('Incomplete sealed output: '+str(folder))
    for name, sha in manifest.items():
        if d.digest(folder/name) != sha:
            raise ValueError('Changed output: '+name)


def reference_groups(ref):
    a, ca, b, cb, paired = ref
    aa = tg.describe(a, ca)
    bb = tg.describe(b, cb) if paired else None
    return dict(group=tg.consensus(aa['group'], bb['group'] if bb else None), paired=int(paired),
                **{'a_'+key: value for key,value in aa.items()},
                **{'b_'+key: (bb[key] if bb else None) for key in aa})


def estimate(img, mask, library, groups, exam, fold):
    lib = tg.eligible(library, exam, fold)
    records = [dict(exam=r.exam, name=r.name, group=groups[r.name]) for r in lib]
    prior = tg.prevalence(records)
    ranked = []
    if lib:
        side = lib[0].capsule.shape[0]
        pose = ma.pose(mask, side)
        if pose is not None:
            ratio, transforms = pose
            cap, tex = ma.view(img, mask, transforms[0], side)
            for r, donor in zip(records, lib):
                score = max(ma.similarity(cap, tex, ratio, donor, sign)[0] for sign in range(4))
                ranked.append(dict(**r, score=float(score), donor_fold=int(donor.fold)))
    p, neighbors = tg.neighbor_weights(ranked)
    return p, prior, neighbors, lib


def compose(img, mask, base, lib, groups, p, generic_exams, exam):
    """All fields depend on image/capsule and training donors only."""
    wide, wide_rows = ma.project(img, mask, lib, k=9, exclude_exam=exam, deformable=True)
    pools = {key:[r for r in lib if groups[r.name] == key] for key in tg.GROUPS[:2]}
    counts = {key:len({r.exam for r in pool}) for key,pool in pools.items()}
    used = set(generic_exams)
    hypotheses, selected = {}, [('k9',r) for r in wide_rows]
    # Prefer the scarcer cohort; each exam contributes at most once to the mixture.
    for key in sorted(pools, key=lambda x:(counts[x],x)):
        bank = [r for r in pools[key] if r.exam not in used]
        if counts[key] < tg.MIN_EXAMS or len({r.exam for r in bank}) < 3:
            continue
        field, donors = ma.project(img, mask, bank, k=3, exclude_exam=exam, deformable=True)
        exams = {r['donor_exam'] for r in donors}
        if len(donors) != 3 or len(exams) != 3 or exams & used or not field[4].any():
            continue
        used.update(exams)
        hypotheses[key] = field
        selected.extend((key,r) for r in donors)
    result = dict(G3b=base, G6f_k9=np.concatenate((wide,base[5:]),axis=0),
                  G6f_uniform=tg.mix(base,hypotheses,tg.uniform_weights(hypotheses)),
                  G6f=tg.mix(base,hypotheses,p))
    return result, selected, counts, hypotheses


def metric_rows(pred, case, ref, model, seed):
    row = case[0]
    a,_,b,_,paired = ref
    entries = [('A1_50',o.pipe.metrics(pred,a))]
    if paired:
        entries += [('A2_49',o.pipe.metrics(pred,b)),('soft_49',human.score_pair(pred,a,b))]
    return [dict(model=model,seed=seed,reference=name,filename=row['filename'],exam=row['exam_id'],
                 **{f'{g}_{m}':float(scores[f'{g}_{m}']) for g in REGIONS for m in ('dice','iou')})
            for name,scores in entries]


def topology_rows(pred, case, ref, model, seed):
    row,_,k,_,_ = case
    a,ca,b,cb,paired = ref
    prediction = tg.describe(pred,k)
    references = [('A1_50',tg.describe(a,ca))]
    if paired:
        references.append(('A2_49',tg.describe(b,cb)))
    return [dict(model=model,seed=seed,reference=name,filename=row['filename'],exam=row['exam_id'],
                 **{'pred_'+key:value for key,value in prediction.items()},
                 **{'ref_'+key:value for key,value in target.items()}) for name,target in references]


def summarize(rows, seeds, groups):
    idx = {(r['model'],int(r['seed']),r['reference'],r['filename']):r for r in rows}
    if len(idx) != len(rows):
        raise ValueError('Duplicate metric rows')
    summary, contrasts, strata = [], [], []
    for ref, count in zip(REFERENCES,(50,49,49)):
        names = sorted(r['filename'] for r in rows if r['model']=='G3b' and int(r['seed'])==seeds[0] and r['reference']==ref)
        if len(names)!=count:
            raise ValueError('Unexpected reference size')
        for model in MODELS:
            for seed in seeds:
                if {r['filename'] for r in rows if r['model']==model and int(r['seed'])==seed and r['reference']==ref}!=set(names):
                    raise ValueError('Unmatched reference names')
        exams = np.array([idx['G3b',seeds[0],ref,f]['exam'] for f in names])
        for region in REGIONS:
            for metric in ('dice','iou'):
                key = f'{region}_{metric}'
                values = {m:np.array([[float(idx[m,s,ref,f][key]) for f in names] for s in seeds]) for m in MODELS}
                common = dict(reference=ref,region=region,metric=metric,n_images=len(names),n_exams=len(set(exams)))
                for model,v in values.items():
                    summary.append(dict(model=model,**common,mean=float(v.mean()),
                                        seed_sd=float(v.mean(1).std(ddof=1)) if len(seeds)>1 else None))
                pairs = [('G6f_k9','G3b'),('G6f_uniform','G3b'),('G6f','G3b'),('G6f','G6f_k9'),('G6f','G6f_uniform')]
                for a,b in pairs:
                    delta = (values[a]-values[b]).mean(0)
                    lo,hi = bootstrap(delta,exams)
                    contrasts.append(dict(model=a,control=b,**common,delta=float(delta.mean()),p025=float(lo),p975=float(hi)))
                    if ref=='soft_49' and metric=='iou':
                        for group in tg.GROUPS:
                            use = np.array([groups[f]==group for f in names])
                            if use.any():
                                lo,hi = bootstrap(delta[use],exams[use])
                                strata.append(dict(model=a,control=b,reference=ref,region=region,metric=metric,
                                     group=group,n_images=int(use.sum()),n_exams=len(set(exams[use])),
                                     delta=float(delta[use].mean()),p025=float(lo),p975=float(hi)))
    return summary,contrasts,strata


def topology_audit(rows):
    scores,confusion,cohorts = [],[],[]
    for split in ('train','val'):
        group = [r for r in rows if r['split']==split]
        target = np.array([tg.GROUPS.index(r['group']) for r in group])
        p = np.array([[r['p_'+key] for key in tg.GROUPS] for r in group])
        prior = np.array([[r['prior_'+key] for key in tg.GROUPS] for r in group])
        onehot = np.eye(3)[target]
        err = ((p-onehot)**2).sum(1)
        base = ((prior-onehot)**2).sum(1)
        lo,hi = bootstrap(err-base,[r['exam'] for r in group])
        paired = [r for r in group if r['paired']]
        scores.append(dict(split=split,n_images=len(group),n_exams=len({r['exam'] for r in group}),
                           n_paired=len(paired),reader_agreement=float(np.mean([r['a_group']==r['b_group'] for r in paired])) if paired else None,
                           accuracy=float((p.argmax(1)==target).mean()),prior_accuracy=float((prior.argmax(1)==target).mean()),
                           brier=float(err.mean()),prior_brier=float(base.mean()),brier_delta=float((err-base).mean()),
                           p025=float(lo),p975=float(hi)))
        for i,key in enumerate(tg.GROUPS):
            members = [r for r in group if r['group']==key]
            cohorts.append(dict(split=split,group=key,n_images=len(members),n_exams=len({r['exam'] for r in members})))
            for j,pred in enumerate(tg.GROUPS):
                confusion.append(dict(split=split,reference=key,predicted=pred,n_images=int(((target==i)&(p.argmax(1)==j)).sum())))
    return scores,confusion,cohorts


def prepare(cases,inputs,train,val,refs,hashes,guides,guide_folder):
    library,manifest = library_for(cases,train)
    if manifest != load(guide_folder/'protocol.json')['protocol']['library']:
        raise ValueError('Atlas library changed')
    if any(cases[i][0]['split']!='train' for i in train) or set(train)&set(val):
        raise ValueError('Invalid donor partition')
    descriptors = {cases[i][0]['filename']:reference_groups(refs[i]) for i in train}
    groups = {name:r['group'] for name,r in descriptors.items()}
    generic = {}
    for r in read(guide_folder/'donors.csv'):
        if r['split']=='val':
            generic.setdefault(r['filename'],[]).append(r['donor_exam'])
    atlas_rows,atlas_topology,rows,neighbors,donors,fields = [],[],[],[],[],{}
    for i in train+val:
        row,img,k,_,crop = cases[i]
        name,exam,split = row['filename'],row['exam_id'],row['split']
        fold = int(row['held_out_fold']) if split=='train' else None
        start = time.perf_counter()
        p,prior,selected,eligible = estimate(img[crop],k[crop],library,groups,exam,fold)
        for r in selected:
            if r['exam']==exam or (fold is not None and r['donor_fold']==fold):
                raise ValueError('Query leakage')
            neighbors.append(dict(filename=name,query_exam=exam,split=split,**r))
        info = dict(filename=name,exam=exam,split=split,excluded_fold=fold,n_neighbors=len(selected),
                    n_eligible_exams=len({r.exam for r in eligible}),
                    **{'p_'+g:float(v) for g,v in zip(tg.GROUPS,p)},
                    **{'prior_'+g:float(v) for g,v in zip(tg.GROUPS,prior)})
        if split=='val':
            variant,selected,counts,active = compose(img[crop],k[crop],guides[i],eligible,groups,p,generic.get(name,[]),exam)
            fields[i] = variant
            for bank,r in selected:
                if r['donor_exam']==exam or r['donor'] not in groups:
                    raise ValueError('Non-training atlas donor')
                donors.append(dict(filename=name,query_exam=exam,bank=bank,**r))
            for key in tg.GROUPS[:2]:
                info['available_'+key] = counts[key]
                info['active_'+key] = int(key in active)
            for model,g in variant.items():
                pred = np.zeros(img.shape,np.uint8)
                pred[crop] = np.where(g[4]>1e-6,g[:3].argmax(0)+1,0)
                pred[~k] = 0
                atlas_rows.extend(metric_rows(pred,cases[i],refs[i],model,0))
                atlas_topology.extend(topology_rows(pred,cases[i],refs[i],model,0))
        # Query labels are used only after retrieval and projection, to audit the result.
        info.update(descriptors[name] if split=='train' else reference_groups(refs[i]))
        info['preparation_ms'] = 1000*(time.perf_counter()-start)
        rows.append(info)
        if len(rows)%25==0:
            print('Topology',len(rows),'/',len(cases),flush=True)
    group_by_name = {r['filename']:r['group'] for r in rows}
    protocol = dict(test_access=False,exploratory=True,prior_test_example_exposure=True,
                    groups=list(tg.GROUPS),rim=tg.RIM,near=tg.NEAR,far=tg.FAR,min_known=tg.MIN_KNOWN,
                    min_cec=tg.MIN_CEC,min_exams=tg.MIN_EXAMS,neighbors=tg.NEIGHBORS,temperature=tg.TEMPERATURE,
                    training_queries='exclude entire exam and fold',validation_queries='train only',
                    donor_budget='generic k3; global k9; two disjoint topology banks k3 plus generic fallback k3',
                    labels='2D CEC proximity surrogate; not scan-plane labels',source_sha256=d.digest(SOURCE/'folds.csv'),
                    atlas_sha256=d.digest(guide_folder/'guides.npz'),atlas_protocol_sha256=d.digest(guide_folder/'protocol.json'),
                    annotation_hashes=hashes,guide_hashes={cases[i][0]['filename']:{m:old.bytes_hash(g) for m,g in f.items()} for i,f in fields.items()},
                    code_sha256={**old.code_hashes(),**{n:d.digest(Path(__file__).with_name(n)) for n in
                        ('topology_guide.py','g6f_topology.py','anatomical_multiatlas.py','anatomical_atlas.py','g1b_multiatlas.py','multiatlas_guides.py','report_g3b_g4.py')}})
    out = ROOT/'topology'
    if out.exists():
        verify(out,protocol)
        print('Verified existing topology audit',flush=True)
    else:
        tmp = out.with_name('topology.building')
        tmp.mkdir(exist_ok=False)
        write(tmp/'queries.csv',rows)
        write(tmp/'neighbors.csv',neighbors,fields=['filename','query_exam','split','exam','name','group','score','donor_fold','weight'])
        write(tmp/'donors.csv',donors,fields=['filename','query_exam','bank','donor','donor_exam','donor_fold','sign','similarity','visual','orientation_margin','dice_before','dice_after','deformed','weight'])
        a,b,c = topology_audit(rows)
        write(tmp/'classification.csv',a); write(tmp/'confusion.csv',b); write(tmp/'cohorts.csv',c)
        a,b,c = summarize(atlas_rows,[0],group_by_name)
        write(tmp/'atlas_metrics.csv',atlas_rows); write(tmp/'atlas_summary.csv',a)
        write(tmp/'atlas_topology.csv',atlas_topology)
        write(tmp/'atlas_contrasts.csv',b); write(tmp/'atlas_by_group.csv',c)
        old.atomic_json(tmp/'protocol.json',protocol)
        seal(tmp); tmp.rename(out)
    return fields,group_by_name


@torch.inference_mode()
def run_seed(seed,cases,inputs,val,refs,hashes,guides,guide_folder,fields):
    folder = BASE/f'G3b_F8_k3_deform_a0.5_s{seed}'
    base,_,sha = old.base_predictions(folder,cases,inputs,val,guides,None,hashes,guide_folder)
    protocol = dict(seed=seed,models=list(MODELS),no_training=True,test_access=False,baseline_sha256=sha,
                    topology_sha256=d.digest(ROOT/'topology'/'complete.json'))
    out = ROOT/f's{seed}'
    if out.exists():
        verify(out,protocol)
        print('Already completed',out,flush=True)
        return
    tmp = out.with_name(out.name+'.building')
    tmp.mkdir(exist_ok=False)
    net = GuidedFamily(FamilyF(8),'G3b',.5).to(d.DEVICE).eval()
    net.load_state_dict(torch.load(folder/'best.pth',map_location='cpu',weights_only=True))
    rows,topology = [],[]
    for model in MODELS:
        if model!='G3b':
            (tmp/'masks'/model).mkdir(parents=True)
        for i in val:
            if model=='G3b':
                pred = base[i]
            else:
                x,_,_ = o.collate([inputs[i]])
                h,w = inputs[i].shape[-2:]
                g = pack_guides([fields[i][model]],x.shape[-2:],x.device)
                z = net(x,[(h,w)],guide=g)[0,:,:h,:w]
                pred = d.full_labels(z.softmax(0),cases[i])
                if not cv2.imwrite(str(tmp/'masks'/model/cases[i][0]['filename']),pred):
                    raise OSError('Cannot export prediction')
            rows.extend(metric_rows(pred,cases[i],refs[i],model,seed))
            topology.extend(topology_rows(pred,cases[i],refs[i],model,seed))
        print('Evaluated',model,seed,flush=True)
    write(tmp/'metrics.csv',rows)
    write(tmp/'topology_metrics.csv',topology)
    old.atomic_json(tmp/'protocol.json',protocol)
    seal(tmp); tmp.rename(out)
    del net
    torch.cuda.empty_cache()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit-only',action='store_true')
    cli.add_argument('--seed',type=int,choices=SEEDS,default=42)
    cli.add_argument('--all-seeds',action='store_true')
    args = cli.parse_args()
    if not args.audit_only and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for matched G3b inference; use --audit-only for atlas audit')
    torch.set_num_threads(2); cv2.setNumThreads(1)
    if not (BASE/'guides_k3_deform'/'protocol.json').exists():
        raise FileNotFoundError('Restore the original verified G3b atlas cache')
    cases,inputs,_,train,val = load_cases()
    guides,guide_folder = maps.prepare_guides(BASE,cases,inputs,3,True)
    refs,hashes = old.readers_for(cases)
    ROOT.mkdir(parents=True,exist_ok=True)
    fields,groups = prepare(cases,inputs,train,val,refs,hashes,guides,guide_folder)
    for row in read(ROOT/'topology'/'classification.csv'):
        print(row['split'],'Brier',row['brier'],'vs prevalence',row['prior_brier'],flush=True)
    if args.audit_only:
        print('Audit:',ROOT/'topology',flush=True)
        return
    seeds = list(SEEDS) if args.all_seeds else [args.seed]
    for seed in seeds:
        run_seed(seed,cases,inputs,val,refs,hashes,guides,guide_folder,fields)
    rows = [r for seed in seeds for r in read(ROOT/f's{seed}'/'metrics.csv')]
    a,b,c = summarize(rows,seeds,groups)
    out = ROOT/('report_'+'_'.join(map(str,seeds)))
    out.mkdir(exist_ok=True)
    write(out/'summary.csv',a); write(out/'contrasts.csv',b); write(out/'by_group.csv',c)
    write(out/'topology_metrics.csv',[r for seed in seeds for r in read(ROOT/f's{seed}'/'topology_metrics.csv')])
    old.atomic_json(out/'protocol.json',dict(models=list(MODELS),seeds=seeds,bootstrap=10000,unit='exam',
                    exploratory=True,test_access=False,no_training=True,source_sha256=d.digest(SOURCE/'folds.csv'),
                    topology_sha256=d.digest(ROOT/'topology'/'complete.json')))
    for r in a:
        if r['reference']=='soft_49' and r['metric']=='iou':
            print(r['model'],r['region'],round(100*r['mean'],3))
    print('Report:',out,flush=True)


if __name__=='__main__':
    main()

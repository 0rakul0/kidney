"""G6f.1 continuous retrieval audit; G6f.2 matched k3 atlas evaluation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from . import continuous_guide as cg, anatomical_multiatlas as ma
from . import multiatlas_guides as maps, g5_g6_experiments as old
from .g6f_topology import metric_rows, write, load, seal, verify
from .g1_g2_atlas import SOURCE, SEEDS, load_cases
from .g1b_multiatlas import library_for
from .anatomical_fusion import GuidedFamily, pack_guides
from .family_f import FamilyF
from .report_g3b_g4 import REGIONS, bootstrap, read

ROOT = Path('results/family_g_09')
BASE = Path('results/family_g_03')
MODELS = ('G3b', 'G6f2_mean', 'G6f2_continuous')
REFERENCES = ('A1_50', 'A2_49', 'soft_49')
d,o = old.d,old.o


def rank_query(img, mask, library, records, exam, fold):
    eligible = cg.eligible(records,exam,fold)
    donors = {a.name:a for a in library}
    ranked = []
    if eligible:
        side = donors[eligible[0]['name']].capsule.shape[0]
        pose = ma.pose(mask,side)
        if pose is not None:
            ratio,matrices = pose
            cap,tex = ma.view(img,mask,matrices[0],side)
            for r in eligible:
                donor = donors[r['name']]
                score = max(ma.similarity(cap,tex,ratio,donor,sign)[0] for sign in range(4))
                ranked.append(dict(name=donor.name,exam=donor.exam,fold=int(donor.fold),score=float(score)))
    return eligible,ranked


def project_selected(img,mask,base,library,selected,exam):
    if len(selected)!=3:
        return base.copy(),[]
    names = {r['name'] for r in selected}
    subset = [r for r in library if r.name in names]
    if len(subset)!=3 or len({r.exam for r in subset})!=3 or exam in {r.exam for r in subset}:
        raise ValueError('Invalid selected donor library')
    field,rows = ma.project(img,mask,subset,k=3,exclude_exam=exam,deformable=True)
    if {r['donor'] for r in rows}!=names:
        raise ValueError('Projection did not use the selected donors')
    result = np.concatenate((field,base[5:]),axis=0)
    if result.shape!=base.shape or not np.isfinite(result).all() or np.any(result[:,~mask]):
        raise ValueError('Invalid projected guide')
    return result,rows


def describe_ref(ref):
    return cg.reference(*ref)


def flatten(prefix, vector):
    return {prefix+name:float(v) if vector is not None else None
            for name,v in zip(cg.FIELDS,vector if vector is not None else [None]*len(cg.FIELDS))}


def ranks(values):
    values=np.asarray(values,float)
    _,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inverse]


def spearman(a,b):
    a,b=ranks(a),ranks(b)
    if a.std()==0 or b.std()==0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def descriptor_report(queries):
    summary,agreement=[],[]
    for split in ('train','val'):
        subset=[r for r in queries if r['split']==split]
        exams=[r['exam'] for r in subset]
        for field in cg.FIELDS:
            true=np.array([r['ref_'+field] for r in subset])
            pred=np.array([r['pred_'+field] for r in subset])
            prior=np.array([r['prior_'+field] for r in subset])
            err=np.abs(pred-true); base=np.abs(prior-true)
            lo,hi=bootstrap(err-base,exams)
            summary.append(dict(split=split,descriptor=field,used_for_selection=int(field in cg.CORE),
                n_images=len(subset),n_exams=len(set(exams)),n_active=sum(r['active'] for r in subset),
                ref_mean=float(true.mean()),ref_sd=float(true.std()),pred_mean=float(pred.mean()),
                pred_sd=float(pred.std()),mae=float(err.mean()),prior_mae=float(base.mean()),
                mae_delta=float((err-base).mean()),p025=float(lo),p975=float(hi),
                rmse=float(np.sqrt(np.mean((pred-true)**2))),prior_rmse=float(np.sqrt(np.mean((prior-true)**2))),
                spearman=spearman(true,pred)))
            pairs=[r for r in subset if r['paired']]
            a=[r['a_'+field] for r in pairs]; b=[r['b_'+field] for r in pairs]
            agreement.append(dict(split=split,descriptor=field,n_images=len(pairs),
                n_exams=len({r['exam'] for r in pairs}),reader_mae=float(np.abs(np.array(a)-b).mean()) if pairs else None,
                spearman=spearman(a,b) if pairs else None))
    return summary,agreement


def summarize(rows,seeds):
    idx={(r['model'],int(r['seed']),r['reference'],r['filename']):r for r in rows}
    if len(idx)!=len(rows):
        raise ValueError('Duplicate metric rows')
    summary,contrasts=[],[]
    for ref,n in zip(REFERENCES,(50,49,49)):
        names=sorted(r['filename'] for r in rows if r['model']=='G3b' and int(r['seed'])==seeds[0] and r['reference']==ref)
        if len(names)!=n:
            raise ValueError('Unexpected reference count')
        exams=[idx['G3b',seeds[0],ref,f]['exam'] for f in names]
        for model in MODELS:
            for seed in seeds:
                actual={r['filename'] for r in rows if r['model']==model and int(r['seed'])==seed and r['reference']==ref}
                if actual!=set(names) or any(idx[model,seed,ref,f]['exam']!=e for f,e in zip(names,exams)):
                    raise ValueError('Unmatched images or exams')
        for region in REGIONS:
            for metric in ('dice','iou'):
                key=region+'_'+metric
                v={m:np.array([[float(idx[m,s,ref,f][key]) for f in names] for s in seeds]) for m in MODELS}
                common=dict(reference=ref,region=region,metric=metric,n_images=n,n_exams=len(set(exams)))
                for model,a in v.items():
                    summary.append(dict(model=model,**common,mean=float(a.mean()),
                        seed_sd=float(a.mean(1).std(ddof=1)) if len(seeds)>1 else None))
                for a,b in (('G6f2_mean','G3b'),('G6f2_continuous','G3b'),('G6f2_continuous','G6f2_mean')):
                    delta=(v[a]-v[b]).mean(0); lo,hi=bootstrap(delta,exams)
                    contrasts.append(dict(model=a,control=b,**common,delta=float(delta.mean()),p025=float(lo),p975=float(hi)))
    return summary,contrasts


def mask_descriptor_rows(pred,case,ref,model,seed):
    row,_,k,_,_=case
    target,_,_=describe_ref(ref)
    vector=cg.describe(pred,k)
    return dict(model=model,seed=seed,filename=row['filename'],exam=row['exam_id'],complete=int(vector is not None),
                **flatten('pred_',vector),**flatten('ref_',target))


def prepare(cases,train,val,refs,hashes,guides,guide_folder):
    library,manifest=library_for(cases,train)
    if manifest!=load(guide_folder/'protocol.json')['protocol']['library']:
        raise ValueError('Atlas donor library changed')
    if len(train)!=234 or len(val)!=50 or any(cases[i][0]['split']!='train' for i in train):
        raise ValueError('Unexpected development partition')
    train_by_name={cases[i][0]['filename']:i for i in train}
    records=[]
    for donor in library:
        i=train_by_name[donor.name]
        row=cases[i][0]
        if donor.exam!=row['exam_id'] or donor.fold!=int(row['held_out_fold']):
            raise ValueError('Donor metadata mismatch')
        vector,_,_=describe_ref(refs[i])
        records.append(dict(name=donor.name,exam=donor.exam,fold=int(donor.fold),vector=vector))
    generic={}
    for r in read(guide_folder/'donors.csv'):
        if r['split']=='val':
            generic.setdefault(r['filename'],set()).add(r['donor'])
    queries,neighbors,selections,atlas_rows,atlas_desc,fields=[],[],[],[],[],{}
    for i in train+val:
        row,img,k,_,crop=cases[i]
        name,exam,split=row['filename'],row['exam_id'],row['split']
        fold=int(row['held_out_fold']) if split=='train' else None
        eligible,ranked=rank_query(img[crop],k[crop],library,records,exam,fold)
        pred,prior,scale,spread,selected,active=cg.estimate(eligible,ranked)
        if any(r['exam']==exam or (fold is not None and r['fold']==fold) for r in selected):
            raise ValueError('Query leakage')
        neighbors.extend(dict(filename=name,query_exam=exam,split=split,**r) for r in selected)
        info=dict(filename=name,exam=exam,split=split,excluded_fold=fold,active=int(active),
                  n_eligible_exams=len({r['exam'] for r in eligible}),n_neighbors=len(selected))
        if split=='val':
            base=guides[i]
            original=cg.unique_best(ranked)[:3]
            if {r['name'] for r in original}!=generic.get(name,set()):
                raise ValueError('Generic donor replay mismatch: '+name)
            variants={'G3b':base}
            for model,target in (('G6f2_mean',prior),('G6f2_continuous',pred)):
                chosen=cg.rerank(ranked,eligible,target,scale,active=active)
                g,donors=project_selected(img[crop],k[crop],base,library,chosen,exam) if active else (base.copy(),[])
                variants[model]=g
                by_name={r['name']:r for r in chosen}
                for r in donors:
                    detail=by_name[r['donor']]
                    selections.append(dict(filename=name,query_exam=exam,model=model,**r,
                        anatomy_similarity=detail['anatomy_similarity'],selection_score=detail['selection_score']))
                info[model+'_changed_donors']=len({r['donor'] for r in donors}-generic.get(name,set()))
            fields[i]=variants
            for model,g in variants.items():
                mask=np.zeros(img.shape,np.uint8)
                mask[crop]=np.where(g[4]>1e-6,g[:3].argmax(0)+1,0)
                mask[~k]=0
                atlas_rows.extend(metric_rows(mask,cases[i],refs[i],model,0))
                atlas_desc.append(mask_descriptor_rows(mask,cases[i],refs[i],model,0))
        # No target descriptor is used in the query estimate or ranking.
        target,a,b=describe_ref(refs[i])
        info.update(paired=int(refs[i][-1]),**flatten('a_',a),**flatten('b_',b),**flatten('ref_',target),
                    **flatten('pred_',pred),**flatten('prior_',prior),**flatten('scale_',scale),**flatten('spread_',spread))
        queries.append(info)
        if len(queries)%25==0:
            print('Continuous anatomy',len(queries),'/',len(cases),flush=True)
    here=Path(__file__).parent
    protocol=dict(test_access=False,prior_test_example_exposure=True,exploratory=True,no_training=True,
        descriptors=list(cg.FIELDS),selection_descriptors=list(cg.CORE),neighbors=cg.NEIGHBORS,
        temperature=cg.TEMPERATURE,min_exams=cg.MIN_EXAMS,anatomy_weight=cg.ANATOMY_WEIGHT,
        scale_floor=cg.SCALE_FLOOR,rim=cg.RIM,donors_per_atlas=3,source_sha256=d.digest(SOURCE/'folds.csv'),
        atlas_sha256=d.digest(guide_folder/'guides.npz'),atlas_protocol_sha256=d.digest(guide_folder/'protocol.json'),
        annotation_hashes=hashes,guide_hashes={cases[i][0]['filename']:{m:old.bytes_hash(g) for m,g in f.items()} for i,f in fields.items()},
        code_sha256={**old.code_hashes(),**{n:d.digest(here/n) for n in ('continuous_guide.py','g6f_continuous.py',
          'g6f_topology.py','anatomical_multiatlas.py','anatomical_atlas.py','g1b_multiatlas.py','multiatlas_guides.py','report_g3b_g4.py')}})
    out=ROOT/'anatomy'
    if out.exists():
        verify(out,protocol)
        print('Verified existing continuous anatomy audit',flush=True)
    else:
        tmp=out.with_name('anatomy.building'); tmp.mkdir(exist_ok=False)
        write(tmp/'queries.csv',queries)
        write(tmp/'neighbors.csv',neighbors,fields=['filename','query_exam','split','name','exam','fold','score','weight'])
        write(tmp/'donors.csv',selections,fields=['filename','query_exam','model','donor','donor_exam','donor_fold','sign','similarity','visual','orientation_margin','dice_before','dice_after','deformed','weight','anatomy_similarity','selection_score'])
        a,b=descriptor_report(queries)
        write(tmp/'descriptor_summary.csv',a); write(tmp/'reader_agreement.csv',b)
        a,b=summarize(atlas_rows,[0])
        write(tmp/'atlas_metrics.csv',atlas_rows); write(tmp/'atlas_descriptors.csv',atlas_desc)
        write(tmp/'atlas_summary.csv',a); write(tmp/'atlas_contrasts.csv',b)
        old.atomic_json(tmp/'protocol.json',protocol); seal(tmp); tmp.rename(out)
    return fields


@torch.inference_mode()
def run_seed(seed,cases,inputs,val,refs,hashes,guides,guide_folder,fields):
    folder=BASE/f'G3b_F8_k3_deform_a0.5_s{seed}'
    base,_,sha=old.base_predictions(folder,cases,inputs,val,guides,None,hashes,guide_folder)
    protocol=dict(seed=seed,models=list(MODELS),test_access=False,no_training=True,baseline_sha256=sha,
                  anatomy_sha256=d.digest(ROOT/'anatomy'/'complete.json'))
    out=ROOT/f's{seed}'
    if out.exists():
        verify(out,protocol); print('Already completed',out,flush=True); return
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(exist_ok=False)
    net=GuidedFamily(FamilyF(8),'G3b',.5).to(d.DEVICE).eval()
    net.load_state_dict(torch.load(folder/'best.pth',map_location='cpu',weights_only=True))
    rows,descriptors,changes=[],[],[]
    for model in MODELS:
        if model!='G3b':
            (tmp/'masks'/model).mkdir(parents=True)
        for i in val:
            if model=='G3b':
                p=base[i]
            else:
                x,_,_=o.collate([inputs[i]])
                h,w=inputs[i].shape[1:]
                g=pack_guides([fields[i][model]],x.shape[-2:],x.device)
                z=net(x,[(h,w)],guide=g)[0,:,:h,:w]
                p=d.full_labels(z.softmax(0),cases[i])
                if not cv2.imwrite(str(tmp/'masks'/model/cases[i][0]['filename']),p):
                    raise OSError('Cannot export prediction')
            rows.extend(metric_rows(p,cases[i],refs[i],model,seed))
            descriptors.append(mask_descriptor_rows(p,cases[i],refs[i],model,seed))
            changes.append(dict(model=model,seed=seed,filename=cases[i][0]['filename'],exam=cases[i][0]['exam_id'],
                                changed_pixels=int((p!=base[i]).sum())))
        print('Evaluated',model,seed,flush=True)
    write(tmp/'metrics.csv',rows); write(tmp/'descriptors.csv',descriptors); write(tmp/'changes.csv',changes)
    old.atomic_json(tmp/'protocol.json',protocol); seal(tmp); tmp.rename(out)
    del net; torch.cuda.empty_cache()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit-only',action='store_true')
    cli.add_argument('--seed',type=int,choices=SEEDS,default=42)
    cli.add_argument('--all-seeds',action='store_true')
    args=cli.parse_args()
    if not args.audit_only and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for matched G3b inference; use --audit-only')
    if not (BASE/'guides_k3_deform'/'protocol.json').exists():
        raise FileNotFoundError('Restore the original verified guide cache')
    torch.set_num_threads(2); cv2.setNumThreads(1)
    cases,inputs,_,train,val=load_cases()
    guides,guide_folder=maps.prepare_guides(BASE,cases,inputs,3,True)
    refs,hashes=old.readers_for(cases)
    ROOT.mkdir(parents=True,exist_ok=True)
    fields=prepare(cases,train,val,refs,hashes,guides,guide_folder)
    for r in read(ROOT/'anatomy'/'descriptor_summary.csv'):
        if r['descriptor'] in cg.CORE:
            print(r['split'],r['descriptor'],'MAE',r['mae'],'vs prior',r['prior_mae'],flush=True)
    if args.audit_only:
        print('Audit:',ROOT/'anatomy',flush=True); return
    seeds=list(SEEDS) if args.all_seeds else [args.seed]
    for seed in seeds:
        run_seed(seed,cases,inputs,val,refs,hashes,guides,guide_folder,fields)
    rows=[r for seed in seeds for r in read(ROOT/f's{seed}'/'metrics.csv')]
    a,b=summarize(rows,seeds)
    out=ROOT/('report_'+'_'.join(map(str,seeds))); out.mkdir(exist_ok=True)
    write(out/'summary.csv',a); write(out/'contrasts.csv',b)
    for name in ('descriptors','changes'):
        write(out/(name+'.csv'),[r for seed in seeds for r in read(ROOT/f's{seed}'/(name+'.csv'))])
    old.atomic_json(out/'protocol.json',dict(models=list(MODELS),seeds=seeds,bootstrap=10000,unit='exam',
        exploratory=True,test_access=False,no_training=True,source_sha256=d.digest(SOURCE/'folds.csv'),
        anatomy_sha256=d.digest(ROOT/'anatomy'/'complete.json')))
    for r in a:
        if r['reference']=='soft_49' and r['metric']=='iou':
            print(r['model'],r['region'],round(100*r['mean'],3))
    print('Report:',out,flush=True)


if __name__=='__main__':
    main()

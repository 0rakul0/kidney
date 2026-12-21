"""G6g controlled continuous-memory adapters. Train/validation only."""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from . import continuous_guide as cg, g6g_context as ctx
from . import g5_g6_experiments as old, multiatlas_guides as maps, human_consensus as human
from .g6f_topology import load, write, seal, verify, metric_rows
from .g6c_g6e_train import baseline_folder, targets, state_cpu
from .g6g_memory import ContinuousFamily, VARIANTS
from .g1_g2_atlas import SOURCE, SEEDS, load_cases
from .anatomical_fusion import GuidedFamily, pack_guides
from .family_f import FamilyF
from .family_hybrid import specialist_losses
from .report_g3b_g4 import REGIONS, REFERENCES, bootstrap, read

ROOT=Path('results/family_g_10')
BASE=Path('results/family_g_03')
AUDIT=Path('results/family_g_09/anatomy')
EPOCHS,PATIENCE,DELTA=12,4,.001
LR,WD=.0005,.01
d,o=old.d,old.o


def code_hashes():
    here=Path(__file__).parent
    return {**old.code_hashes(),**{n:d.digest(here/n) for n in ('g6g_train.py','g6g_context.py','g6g_memory.py',
            'continuous_guide.py','cooperative_moe.py','g6c_g6e_train.py','g6f_topology.py','multiatlas_guides.py','report_g3b_g4.py')}}


def prepare_context(cases,train,val,refs,hashes,guides,folder):
    p=load(AUDIT/'protocol.json')
    verify(AUDIT,p)
    expected=dict(test_access=False,no_training=True,source_sha256=d.digest(SOURCE/'folds.csv'),
        atlas_sha256=d.digest(folder/'guides.npz'),atlas_protocol_sha256=d.digest(folder/'protocol.json'),
        annotation_hashes=hashes,descriptors=list(cg.FIELDS),neighbors=cg.NEIGHBORS,temperature=cg.TEMPERATURE,
        min_exams=cg.MIN_EXAMS,scale_floor=cg.SCALE_FLOOR)
    if any(p.get(k)!=v for k,v in expected.items()):
        raise ValueError('G6f.1 protocol does not match current development inputs')
    for n,h in p['code_sha256'].items():
        if Path(n).name!=n or d.digest(Path(__file__).with_name(n))!=h:
            raise ValueError('Changed G6f.1 source: '+n)
    train_names={cases[i][0]['filename']:i for i in train}
    manifest=load(folder/'protocol.json')['protocol']['library']
    if len(manifest)!=234 or {r['filename'] for r in manifest}!=set(train_names):
        raise ValueError('Unexpected training donor manifest')
    records=[]
    for m in manifest:
        i=train_names[m['filename']]; row=cases[i][0]
        if row['split']!='train' or m['exam']!=row['exam_id'] or m['fold']!=int(row['held_out_fold']):
            raise ValueError('Donor manifest mismatch')
        if m['eligible']:
            records.append(dict(name=m['filename'],exam=m['exam'],fold=m['fold'],vector=cg.reference(*refs[i])[0]))
    queries=read(AUDIT/'queries.csv')
    by_name={r['filename']:r for r in queries}
    if len(queries)!=284 or set(by_name)!={c[0]['filename'] for c in cases}:
        raise ValueError('Unexpected query manifest')
    neighbors=defaultdict(list)
    for r in read(AUDIT/'neighbors.csv'):
        if r['filename'] not in by_name:
            raise ValueError('Unexpected neighbor query')
        neighbors[r['filename']].append(r)
    contexts,rows={},[]
    for i in train+val:
        row=cases[i][0]; name,split,exam=row['filename'],row['split'],row['exam_id']
        q=by_name[name]; fold=int(row['held_out_fold']) if split=='train' else None
        if q['split']!=split or (split=='val' and p['guide_hashes'][name]['G3b']!=old.bytes_hash(guides[i])):
            raise ValueError('Query or guide mismatch')
        contexts[i]=ctx.recover(records,q,neighbors[name],exam,fold)
        for variant,v in contexts[i].items():
            rows.append(dict(filename=name,exam=exam,split=split,fold=fold,variant=variant,active=int(q['active']),
                             **dict(zip(ctx.CONTEXT_FIELDS,map(float,v)))))
    protocol=dict(test_access=False,exploratory=True,prior_test_example_exposure=True,features=list(ctx.CONTEXT_FIELDS),
        retrieval='sealed G6f.1 neighbors, reconstructed from eligible train donors',
        source_sha256=expected['source_sha256'],atlas_sha256=expected['atlas_sha256'],
        audit_sha256=d.digest(AUDIT/'complete.json'),code_sha256=code_hashes(),
        context_sha256=old.bytes_hash(np.stack([contexts[i][m] for i in train+val for m in VARIANTS])))
    out=ROOT/'context'
    if out.exists():
        verify(out,protocol)
    else:
        tmp=out.with_name('context.building'); tmp.mkdir(exist_ok=False)
        write(tmp/'contexts.csv',rows); old.atomic_json(tmp/'protocol.json',protocol); seal(tmp); tmp.rename(out)
    print('Verified continuous context:',out,flush=True)
    return contexts


def batch(i,inputs,guides,contexts,variant,flip=False):
    x,y,valid=o.collate([inputs[i]],flip)
    g=pack_guides([guides[i]],x.shape[-2:],x.device,flip)
    vector=torch.as_tensor(contexts[i][variant],device=x.device,dtype=torch.float32)[None]
    return x,y,valid,g,vector


@torch.inference_mode()
def evaluate(net,seed,cases,inputs,val,refs,guides,contexts,mode,base_masks,export=None):
    net.eval(); rows,changes,attention=[],[],[]
    label=net.variant if mode==net.variant else net.variant+'_as_mean'
    for i in val:
        row,_,k,_,_=cases[i]; name=row['filename']
        x,_,_,g,v=batch(i,inputs,guides,contexts,mode)
        h,w=inputs[i].shape[1:]
        z,aux=net(x,[(h,w)],guide=g,descriptor=v,return_aux=True)
        pred=d.full_labels(z[0,:,:h,:w].softmax(0),cases[i])
        rows.extend(metric_rows(pred,cases[i],refs[i],label,seed))
        if np.any((pred!=base_masks[i])&~k):
            raise ValueError('Correction outside predicted capsule')
        changes.append(dict(model=label,seed=seed,filename=name,exam=row['exam_id'],changed_pixels=int((pred!=base_masks[i]).sum())))
        if export is not None:
            if not cv2.imwrite(str(export/name),pred):
                raise OSError('Mask export failed')
            weight=torch.nn.functional.avg_pool2d((x[:,2:3]>.5).float(),8,8)[0,0]
            for scope in ('local','global'):
                a=(aux['peer_'+scope][0]*weight).sum((-2,-1))/weight.sum().clamp_min(1e-6)
                for receiver in range(4):
                    for sender in range(4):
                        if receiver!=sender:
                            attention.append(dict(model=label,seed=seed,filename=name,exam=row['exam_id'],scope=scope,
                                receiver=receiver,sender=sender,weight=float(a[receiver,sender])))
    score=float(np.mean([r['mean_foreground_iou'] for r in rows if r['reference']=='A1_50']))
    return score,rows,changes,attention


def train_one(variant,seed,base,base_masks,sha,cases,inputs,train,val,refs,guides,contexts,extra):
    out=ROOT/f'{variant}_s{seed}'; out.mkdir(exist_ok=True)
    protocol=dict(variant=variant,seed=seed,baseline_sha256=sha,context_sha256=d.digest(ROOT/'context'/'complete.json'),
        code_sha256=code_hashes(),test_access=False,exploratory=True,prior_test_example_exposure=True,
        epochs=EPOCHS,patience=PATIENCE,min_delta=DELTA,lr=LR,weight_decay=WD,batch=1,precision='fp32',
        loss='same G6d soft Dice + .1 specialist losses + .01 delta L1',selection='A1 mean IoU incl epoch zero',
        backbone='frozen G3b-F8, original guide and router')
    path=out/'protocol.json'
    if path.exists() and load(path)!=protocol:
        raise ValueError('Protocol changed: '+str(out))
    if (out/'complete.json').exists():
        verify(out,protocol); print('Already completed',out,flush=True); return
    if not path.exists():
        old.atomic_json(path,protocol)
    o.set_seed(seed)
    net=ContinuousFamily(base,variant).to(d.DEVICE)
    opt=torch.optim.AdamW(net.adapter.parameters(),lr=LR,weight_decay=WD)
    resume=out/'resume.pth'; best=anchor=-1.; chosen=0; stale=0; history=[]; best_state=None; start=0
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True)
        if s['protocol_sha256']!=d.digest(path):
            raise ValueError('Resume protocol mismatch')
        net.adapter.load_state_dict(s['adapter']); opt.load_state_dict(s['optimizer'])
        history,best,anchor,chosen,stale,best_state=(s[k] for k in ('history','best','anchor','chosen','stale','best_state'))
        start=s['epoch']+1
    baseline=float(np.mean([o.pipe.metrics(base_masks[i],cases[i][3])['mean_foreground_iou'] for i in val]))
    for epoch in range(start,EPOCHS+1):
        if stale>=PATIENCE:
            break
        t=time.perf_counter(); losses=[]; torch.cuda.reset_peak_memory_stats()
        if epoch:
            net.train(); rng=np.random.default_rng(seed+1000*epoch)
            for i in rng.permutation(train).tolist():
                flip=bool(rng.integers(0,2))
                x,y,valid,g,v=batch(i,inputs,guides,contexts,variant,flip)
                b=human.pack([extra[i]],y.shape,flip,x.device)
                opt.zero_grad(set_to_none=True)
                z,aux=net(x,[tuple(inputs[i].shape[1:])],guide=g,descriptor=v,return_aux=True)
                loss=human.human_dice(z,y,b,valid,'soft')+.1*specialist_losses(aux,z,y,b,valid,x[:,2]>0,5)['train_experts']
                loss=loss+.01*aux['delta'].abs().sum()/(4*(x[:,2]>.5).sum().clamp_min(1))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.adapter.parameters(),1.); opt.step()
                losses.append(float(loss.detach()))
        score,rows,changes,_=evaluate(net,seed,cases,inputs,val,refs,guides,contexts,variant,base_masks)
        if not np.isfinite(score) or (epoch==0 and (not np.isclose(score,baseline,atol=1e-8,rtol=0) or any(r['changed_pixels'] for r in changes))):
            raise ValueError('Invalid epoch zero or validation score')
        if score>best:
            best,chosen,best_state=score,epoch,state_cpu(net.adapter)
        if score>=anchor+DELTA:
            anchor,stale=score,0
        elif epoch:
            stale+=1
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,A1_mean_iou=score,
            soft_mean_iou=float(np.mean([r['mean_foreground_iou'] for r in rows if r['reference']=='soft_49'])),
            seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20,stale=stale))
        old.atomic_torch(resume,dict(epoch=epoch,adapter=net.adapter.state_dict(),optimizer=opt.state_dict(),history=history,
            best=best,anchor=anchor,chosen=chosen,stale=stale,best_state=best_state,protocol_sha256=d.digest(path)))
        write(out/'history.csv',history)
        print(variant,seed,'epoch',epoch,'A1 IoU',round(100*score,3),'best',chosen,flush=True)
    if best_state is None:
        raise ValueError('Missing selected adapter')
    net.adapter.load_state_dict(best_state); net.eval(); write(out/'history.csv',history)
    weight=out/'best_adapter.pth'
    if weight.exists():
        saved=torch.load(weight,map_location='cpu',weights_only=True)
        if saved.keys()!=best_state.keys() or any(not torch.equal(saved[k],best_state[k]) for k in saved):
            raise ValueError('Existing selected weights differ')
    else:
        old.atomic_torch(weight,best_state)
    final=out/'exports'; meta=dict(epoch=chosen,adapter_sha256=d.digest(weight),protocol_sha256=d.digest(path))
    if final.exists():
        verify(final,meta)
    else:
        tmp=out/'exports.building'; tmp.mkdir(exist_ok=False); (tmp/'masks').mkdir()
        score,rows,changes,att=evaluate(net,seed,cases,inputs,val,refs,guides,contexts,variant,base_masks,tmp/'masks')
        if not np.isclose(score,best,rtol=0,atol=1e-8):
            raise ValueError('Selected epoch replay mismatch')
        write(tmp/'metrics.csv',rows); write(tmp/'changes.csv',changes); write(tmp/'communication.csv',att)
        if variant=='G6g_individual':
            _,alt,edits,_=evaluate(net,seed,cases,inputs,val,refs,guides,contexts,'G6g_mean',base_masks)
            write(tmp/'counterfactual.csv',alt); write(tmp/'counterfactual_changes.csv',edits)
        old.atomic_json(tmp/'protocol.json',meta); seal(tmp); tmp.rename(final)
    old.atomic_json(out/'summary.json',dict(epoch=chosen,epochs_run=history[-1]['epoch'],A1_mean_iou=best,
        baseline_A1_mean_iou=baseline,adapter_parameters=sum(p.numel() for p in net.adapter.parameters()),sha256=d.digest(weight)))
    # The nested export seal is also covered by the outer protocol.
    old.atomic_json(out/'complete.json',dict(sha256={p.relative_to(out).as_posix():d.digest(p)
        for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'complete.json'}))
    del net,opt; torch.cuda.empty_cache()


def report(rows,seeds,variants):
    models=('G3b',*variants)+(('G6g_individual_as_mean',) if 'G6g_individual' in variants else ())
    idx={(r['model'],int(r['seed']),r['reference'],r['filename']):r for r in rows}
    if len(idx)!=len(rows):
        raise ValueError('Duplicate metric rows')
    summary,contrasts=[],[]
    for ref,n in zip(REFERENCES,(50,49,49)):
        names=sorted(r['filename'] for r in rows if r['model']=='G3b' and int(r['seed'])==seeds[0] and r['reference']==ref)
        if len(names)!=n:
            raise ValueError('Unexpected reference count')
        exams=[idx['G3b',seeds[0],ref,f]['exam'] for f in names]
        for model in models:
            for seed in seeds:
                if {r['filename'] for r in rows if r['model']==model and int(r['seed'])==seed and r['reference']==ref}!=set(names):
                    raise ValueError('Unmatched reference images')
        for region in REGIONS:
            for metric in ('dice','iou'):
                key=region+'_'+metric
                v={m:np.array([[float(idx[m,s,ref,f][key]) for f in names] for s in seeds]) for m in models}
                common=dict(reference=ref,region=region,metric=metric,n_images=n,n_exams=len(set(exams)))
                for m,a in v.items():
                    summary.append(dict(model=m,**common,mean=float(a.mean()),seed_sd=float(a.mean(1).std(ddof=1)) if len(seeds)>1 else None))
                pairs=[(m,'G3b') for m in variants]+[(a,b) for a,b in (('G6g_mean','G6g_none'),('G6g_individual','G6g_none'),
                    ('G6g_individual','G6g_mean'),('G6g_individual','G6g_individual_as_mean')) if a in models and b in models]
                for a,b in pairs:
                    delta=(v[a]-v[b]).mean(0); lo,hi=bootstrap(delta,exams)
                    contrasts.append(dict(model=a,control=b,**common,delta=float(delta.mean()),p025=float(lo),p975=float(hi)))
    out=ROOT/('report_'+'_'.join(variants)+'_'+'_'.join(map(str,seeds))); out.mkdir(exist_ok=True)
    write(out/'summary.csv',summary); write(out/'contrasts.csv',contrasts); write(out/'metrics.csv',rows)
    old.atomic_json(out/'protocol.json',dict(models=list(models),seeds=list(seeds),bootstrap=10000,unit='exam',exploratory=True,
        test_access=False,context_sha256=d.digest(ROOT/'context'/'complete.json'),
        primary='soft_49 mean_foreground IoU individual vs mean and none; counterfactual descriptive'))
    for r in summary:
        if r['reference']=='soft_49' and r['metric']=='iou':
            print(r['model'],r['region'],round(100*r['mean'],3))
    print('Report:',out,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit-only',action='store_true'); cli.add_argument('--variant',choices=(*VARIANTS,'all'),default='all')
    cli.add_argument('--seed',type=int,choices=SEEDS,default=42); cli.add_argument('--all-seeds',action='store_true')
    args=cli.parse_args()
    if not args.audit_only and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for matched training')
    torch.set_num_threads(2); cv2.setNumThreads(1)
    if not (AUDIT/'complete.json').exists() or not (BASE/'guides_k3_deform'/'protocol.json').exists():
        raise FileNotFoundError('Restore verified G6f.1 audit and original G3b atlas cache')
    cases,inputs,_,train,val=load_cases(); guides,folder=maps.prepare_guides(BASE,cases,inputs,3,True)
    refs,hashes=old.readers_for(cases); ROOT.mkdir(parents=True,exist_ok=True)
    contexts=prepare_context(cases,train,val,refs,hashes,guides,folder)
    if args.audit_only:
        return
    extra,_=targets(cases,refs); variants=VARIANTS if args.variant=='all' else (args.variant,)
    seeds=list(SEEDS) if args.all_seeds else [args.seed]; rows=[]
    for seed in seeds:
        source=baseline_folder(seed)
        base_masks,_,sha=old.base_predictions(source,cases,inputs,val,guides,None,hashes,folder)
        for i in val:
            rows.extend(metric_rows(base_masks[i],cases[i],refs[i],'G3b',seed))
        base=GuidedFamily(FamilyF(8),'G3b',.5).to(d.DEVICE).eval().requires_grad_(False)
        base.load_state_dict(torch.load(source/'best.pth',map_location='cpu',weights_only=True))
        for variant in variants:
            train_one(variant,seed,base,base_masks,sha,cases,inputs,train,val,refs,guides,contexts,extra)
            out=ROOT/f'{variant}_s{seed}'/'exports'
            rows.extend(read(out/'metrics.csv'))
            if variant=='G6g_individual':
                rows.extend(read(out/'counterfactual.csv'))
        del base; torch.cuda.empty_cache()
    report(rows,seeds,variants)


if __name__=='__main__':
    main()

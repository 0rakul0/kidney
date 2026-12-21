"""Controlled G6c/d/e adapter training on the original train/validation split."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from . import g5_g6_experiments as old, multiatlas_guides as maps
from . import human_consensus as human
from .anatomical_fusion import GuidedFamily, pack_guides
from .cooperative_moe import CooperativeFamily, VARIANTS, pool
from .family_f import FamilyF
from .family_hybrid import specialist_losses
from .g1_g2_atlas import SOURCE, SEEDS, load_cases
from .report_g3b_g4 import REGIONS, bootstrap, read, write

ROOT = Path('results/family_g_07')
BASE = Path('results/family_g_03')
EPOCHS, PATIENCE, DELTA = 12, 4, .001
LR, WD = .0005, .01
d, o = old.d, old.o
REFERENCES = (('A1_50','val',50),('A2_49','reader2',49),('soft_49','soft',49))


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def state_cpu(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def baseline_folder(seed):
    return BASE/f'G3b_F8_k3_deform_a0.5_s{seed}'


def targets(cases, refs):
    extra, paired = {}, {}
    for i,(row,_,k,_,crop) in enumerate(cases):
        a,_,b,_,ok = refs[i]
        y=(b if ok else a)[crop].copy()
        y[~k[crop]]=0
        extra[i]=(b,torch.from_numpy(y)) if row['split']=='val' else torch.from_numpy(y)
        paired[i]=ok
    return extra,paired


def metric_table(folder, epoch, model, seed, exams):
    rows=[]
    for ref,prefix,count in REFERENCES:
        values=read(folder/f'{prefix}_{epoch}.csv')
        if prefix=='reader2':
            values=[r for r in values if int(r['paired'])]
        if len(values)!=count or len({r['filename'] for r in values})!=count:
            raise ValueError('Unexpected reference size')
        for r in values:
            name=r['filename']
            rows.append(dict(model=model,seed=seed,reference=ref,filename=name,exam=exams[name],
                **{f'{g}_{m}':float(r[f'{g}_{m}']) for g in REGIONS for m in ('dice','iou')}))
    return rows


def protocol_for(variant,seed,sha,guide_folder,hashes):
    here=Path(__file__).parent
    code=old.code_hashes()
    code.update({n:d.digest(here/n) for n in ('cooperative_moe.py','g6c_g6e_train.py',
                  'multiatlas_guides.py','report_g3b_g4.py')})
    return dict(variant=variant,seed=seed,baseline_sha256=sha,source_sha256=d.digest(SOURCE/'folds.csv'),
                atlas_sha256=d.digest(guide_folder/'guides.npz'),atlas_protocol_sha256=d.digest(guide_folder/'protocol.json'),
                code_sha256=code,annotation_hashes=hashes,epochs=EPOCHS,patience=PATIENCE,min_delta=DELTA,
                lr=LR,weight_decay=WD,batch=1,precision='fp32',backbone='frozen G3b-F8 eval',
                selection='A1 mean foreground IoU, includes epoch zero',train_images=234,val_images=50,
                atlas='existing OOF k3 deform',test_access=False,exploratory=True)


def verify_complete(out):
    manifest=load(out/'complete.json')
    for name,sha in manifest['sha256'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or d.digest(out/path)!=sha:
            raise ValueError('Completed output changed: '+name)


@torch.inference_mode()
def export_diagnostics(net,cases,inputs,val,guides,base_masks,out):
    changes,communications=[],[]
    for i in val:
        row,_,k,_,_=cases[i]
        name=row['filename']
        x,_,_=o.collate([inputs[i]])
        h,w=inputs[i].shape[1:]
        g=pack_guides([guides[i]],x.shape[-2:],x.device)
        z,aux=net(x,[(h,w)],guide=g,return_aux=True)
        pred=d.full_labels(z[0,:,:h,:w].softmax(0),cases[i])
        saved=o.pipe.read_gray(out/'masks'/name)
        if not np.array_equal(pred,saved):
            raise ValueError('Export replay mismatch')
        old_mask=base_masks[i]
        changed=pred!=old_mask
        if np.any(changed&~k):
            raise ValueError('Unexpected correction outside capsule')
        changes.append(dict(filename=name,exam=row['exam_id'],changed_pixels=int(changed.sum()),
            **{f'{region}_{direction}':int(((pred==c)&(old_mask!=c)).sum() if direction=='added' else ((old_mask==c)&(pred!=c)).sum())
               for c,region in enumerate(REGIONS[:3],1) for direction in ('added','removed')}))
        if 'peer_local' in aux:
            weight=pool((x[:,2:3]>.5).float())[0,0]
            for scope in ('local','global'):
                att=aux['peer_'+scope][0]
                means=(att*weight).sum((-2,-1))/weight.sum().clamp_min(1e-6)
                for a in range(4):
                    for b in range(4):
                        if a!=b:
                            names=('cortex','medulla','central_echo_complex','edge')
                            communications.append(dict(filename=name,exam=row['exam_id'],scope=scope,
                                receiver=names[a],sender=names[b],weight=float(means[a,b])))
    write(out/'changes.csv',changes)
    if communications:
        write(out/'communication.csv',communications)


def train_variant(root,variant,seed,base,base_masks,sha,cases,inputs,train,val,guides,guide_folder,refs,hashes,extra,paired,sdf):
    out=root/f'{variant}_s{seed}'
    out.mkdir(parents=True,exist_ok=True)
    meta=protocol_for(variant,seed,sha,guide_folder,hashes)
    path=out/'protocol.json'
    if path.exists() and load(path)!=meta:
        raise ValueError('Protocol changed; preserve old run: '+str(out))
    if not path.exists():
        old.atomic_json(path,meta)
    if (out/'complete.json').exists():
        verify_complete(out)
        print('Already completed',out,flush=True)
        return
    o.set_seed(seed)
    net=CooperativeFamily(base,variant).to(d.DEVICE)
    opt=torch.optim.AdamW(net.adapter.parameters(),lr=LR,weight_decay=WD)
    resume=out/'resume.pth'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['protocol_sha256']!=d.digest(path):
            raise ValueError('Resume protocol mismatch')
        net.adapter.load_state_dict(state['adapter'])
        opt.load_state_dict(state['optimizer'])
        history,best,best_state,chosen,anchor,stale=(state[k] for k in ('history','best','best_state','chosen','anchor','stale'))
        start=state['epoch']+1
        print('Resume',variant,seed,'epoch',start,flush=True)
    else:
        history=[]
        best=anchor=-1.
        best_state=None
        chosen=0
        stale=0
        start=0
    for epoch in range(start,EPOCHS+1):
        if stale>=PATIENCE:
            break
        t=time.perf_counter()
        losses=[]
        torch.cuda.reset_peak_memory_stats()
        if epoch:
            net.train()
            rng=np.random.default_rng(seed+1000*epoch)
            for i in rng.permutation(train).tolist():
                flip=bool(rng.integers(0,2))
                x,y,valid=o.collate([inputs[i]],flip)
                b=human.pack([extra[i]],y.shape,flip,x.device)
                g=pack_guides([guides[i]],x.shape[-2:],x.device,flip)
                opt.zero_grad(set_to_none=True)
                z,aux=net(x,[tuple(inputs[i].shape[1:])],guide=g,return_aux=True)
                dice=human.human_dice(z,y,b,valid,'soft')
                experts=specialist_losses(aux,z,y,b,valid,x[:,2]>0,5)['train_experts']
                reg=aux['delta'].abs().sum()/(4*(x[:,2]>.5).sum().clamp_min(1))
                loss=dice+.1*experts+.01*reg
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.adapter.parameters(),1.)
                opt.step()
                losses.append(float(loss.detach()))
        scores,rows=maps.evaluate(net,cases,inputs,val,sdf,extra,paired,out,epoch,guides)
        o.write_csv(out/f'val_{epoch}.csv',rows)
        score=float(scores['mean_foreground_iou'])
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation metric')
        if epoch==0:
            expected={r['filename']:float(r['mean_foreground_iou']) for r in read(baseline_folder(seed)/f'val_{load(baseline_folder(seed)/"summary.json")["epoch"]}.csv')}
            if any(not np.isclose(r['mean_foreground_iou'],expected[r['filename']],rtol=0,atol=1e-8) for r in rows):
                raise ValueError('Zero-initialized adapter does not reproduce G3b')
        if score>best:
            best,best_state,chosen=score,state_cpu(net.adapter),epoch
        if score>=anchor+DELTA:
            anchor,stale=score,0
        elif epoch:
            stale+=1
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,
            seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20,
            stale=stale,**{k:float(v) for k,v in scores.items()}))
        old.atomic_torch(resume,dict(epoch=epoch,adapter=net.adapter.state_dict(),optimizer=opt.state_dict(),
            history=history,best=best,best_state=best_state,chosen=chosen,anchor=anchor,stale=stale,
            protocol_sha256=d.digest(path)))
        write(out/'history.csv',history)
        print(variant,seed,'epoch',epoch,'A1 IoU',round(100*score,3),'best epoch',chosen,flush=True)
    if best_state is None:
        raise ValueError('Missing chosen adapter')
    write(out/'history.csv',history)
    net.adapter.load_state_dict(best_state)
    net.eval()
    old.atomic_torch(out/'best_adapter.pth',best_state)
    export=out/'exports'
    if not export.exists():
        temp=out/'exports.building'
        temp.mkdir(exist_ok=False)
        maps.export_best(net,cases,inputs,val,guides,extra,temp,read(out/f'val_{chosen}.csv'))
        export_diagnostics(net,cases,inputs,val,guides,base_masks,temp)
        temp.rename(export)
    else:
        export_diagnostics(net,cases,inputs,val,guides,base_masks,export)
    exams={cases[i][0]['filename']:cases[i][0]['exam_id'] for i in val}
    records=metric_table(out,chosen,variant,seed,exams)
    write(out/'metrics.csv',records)
    timing=maps.benchmark(net,inputs,val,guides)
    old.atomic_json(out/'summary.json',dict(epoch=chosen,epochs_run=history[-1]['epoch'],A1_mean_iou=best,
        baseline_epoch_zero=(chosen==0),sha256=d.digest(out/'best_adapter.pth'),baseline_sha256=sha,
        adapter_parameters=sum(p.numel() for p in net.adapter.parameters()),**timing))
    artifacts=['protocol.json','best_adapter.pth','summary.json','metrics.csv','history.csv']
    artifacts += [f'{prefix}_{chosen}.csv' for _,prefix,_ in REFERENCES]
    artifacts += [p.relative_to(out).as_posix() for p in export.rglob('*') if p.is_file()]
    old.atomic_json(out/'complete.json',dict(sha256={name:d.digest(out/name) for name in artifacts}))
    del net,opt
    torch.cuda.empty_cache()


def report(root,seeds,variants,cases,val):
    exams={cases[i][0]['filename']:cases[i][0]['exam_id'] for i in val}
    rows=[]
    for seed in seeds:
        folder=baseline_folder(seed)
        rows.extend(metric_table(folder,load(folder/'summary.json')['epoch'],'G3b',seed,exams))
        for variant in variants:
            out=root/f'{variant}_s{seed}'
            verify_complete(out)
            rows.extend(read(out/'metrics.csv'))
    idx={(r['model'],int(r['seed']),r['reference'],r['filename']):r for r in rows}
    if len(idx)!=len(rows):
        raise ValueError('Duplicate metric keys')
    models=('G3b',*variants)
    summary,contrasts=[],[]
    for ref,_,n in REFERENCES:
        names=sorted(r['filename'] for r in rows if r['model']=='G3b' and int(r['seed'])==seeds[0] and r['reference']==ref)
        if len(names)!=n:
            raise ValueError('Unmatched references')
        groups=[exams[name] for name in names]
        for region in REGIONS:
            for metric in ('dice','iou'):
                key=f'{region}_{metric}'
                v={m:np.array([[float(idx[m,s,ref,name][key]) for name in names] for s in seeds]) for m in models}
                for m,a in v.items():
                    summary.append(dict(model=m,reference=ref,region=region,metric=metric,n_images=n,n_exams=len(set(groups)),
                        mean=float(a.mean()),seed_sd=float(a.mean(1).std(ddof=1)) if len(seeds)>1 else ''))
                pairs=[(m,'G3b') for m in variants]+[(b,a) for a,b in zip(VARIANTS,VARIANTS[1:]) if a in variants and b in variants]
                for a,b in pairs:
                    delta=(v[a]-v[b]).mean(0)
                    lo,hi=bootstrap(delta,groups)
                    contrasts.append(dict(model=a,control=b,reference=ref,region=region,metric=metric,n_images=n,n_exams=len(set(groups)),
                        delta=float(delta.mean()),p025=float(lo),p975=float(hi)))
    out=root/('report_'+'_'.join(variants)+'_'+'_'.join(map(str,seeds)))
    out.mkdir(exist_ok=True)
    write(out/'summary.csv',summary)
    write(out/'contrasts.csv',contrasts)
    old.atomic_json(out/'protocol.json',dict(models=list(models),seeds=list(seeds),bootstrap=10000,unit='exam',
        exploratory=True,test_access=False,selection='validation includes baseline epoch zero',source_sha256=d.digest(SOURCE/'folds.csv')))
    for r in summary:
        if r['reference']=='soft_49' and r['metric']=='iou':
            print(r['model'],r['region'],round(100*r['mean'],3))
    print('Report:',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=(*VARIANTS,'all'),default='all')
    p.add_argument('--seed',type=int,choices=SEEDS,default=42)
    p.add_argument('--all-seeds',action='store_true')
    args=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for matched G3b inference')
    if (Path('results/family_g_06/G7/predictions').exists() or Path('results/family_g_06/G7/predictions.building').exists()):
        print('WARNING: G7 inference already opened. New variants require a new independent test cohort.',flush=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cases,inputs,_,train,val=load_cases()
    guides,guide_folder=maps.prepare_guides(BASE,cases,inputs,3,True)
    refs,hashes=old.readers_for(cases)
    extra,paired=targets(cases,refs)
    sdf={i:torch.from_numpy(o.distances(inputs[i][3].numpy()))[None] for i in val}
    variants=VARIANTS if args.variant=='all' else (args.variant,)
    seeds=list(SEEDS) if args.all_seeds else [args.seed]
    ROOT.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        folder=baseline_folder(seed)
        base_masks,_,sha=old.base_predictions(folder,cases,inputs,val,guides,None,hashes,guide_folder)
        base=GuidedFamily(FamilyF(8),'G3b',.5).to(d.DEVICE).eval().requires_grad_(False)
        base.load_state_dict(torch.load(folder/'best.pth',map_location='cpu',weights_only=True))
        for variant in variants:
            train_variant(ROOT,variant,seed,base,base_masks,sha,cases,inputs,train,val,guides,guide_folder,refs,hashes,extra,paired,sdf)
        del base
        torch.cuda.empty_cache()
    report(ROOT,seeds,variants,cases,val)


if __name__=='__main__':
    main()

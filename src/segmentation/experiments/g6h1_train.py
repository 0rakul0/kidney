"""G6h.1: freeze G6g and compare legacy vs partial-label cortical supervision."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from . import g6h_supervision as core
from . import h1_cortical_audit as a
from . import h1b_cortical_audit as b

ROOT = Path('results/family_g_11')
H1B = Path('results/family_h_02')
G6G = Path('results/family_g_10')
SEEDS = (42,123,2026)
EPOCHS,PATIENCE,DELTA = 12,4,.001
LR,WD = .0005,.01


def protocol_file(folder, expected):
    if a.load(folder/'protocol.json') != expected:
        raise ValueError('Changed protocol: '+str(folder))
    return b.verify_seal(folder)


def audit():
    p = a.load(H1B/'protocol.json')
    if p['test_access'] is not False or p['h1a_replayed'] is not True or p['seeds'] != list(SEEDS) or core.BASE not in p['models']:
        raise ValueError('Unexpected H1b protocol')
    for name, sha in p['outputs'].items():
        if Path(name).name != name or a.digest(H1B/name) != sha:
            raise ValueError('Changed H1b output: '+name)
    if p['code_sha256'] != {Path(b.__file__).name:a.digest(Path(b.__file__))}:
        raise ValueError('Changed H1b implementation')
    result = core.omission_audit(a.read(H1B/'spatial.csv'))
    ROOT.mkdir(parents=True,exist_ok=True)
    temp=ROOT/'omission_audit.tmp'; a.write(temp,result); temp.replace(ROOT/'omission_audit.csv')
    meta=dict(h1b_sha256=a.digest(H1B/'protocol.json'),spatial_sha256=p['outputs']['spatial.csv'],
        output_sha256=a.digest(ROOT/'omission_audit.csv'),unit='fraction of reference cortex, equal exam weight',test_access=False)
    temp=ROOT/'audit_protocol.tmp'; temp.write_text(json.dumps(meta,indent=2),encoding='utf-8'); temp.replace(ROOT/'audit_protocol.json')
    for r in result:
        print(r['reader'],r['category'],f"{100*r['fraction_of_reference']:.3f}%",flush=True)
    return p


def code_hashes():
    return {p.name:a.digest(p) for p in map(Path,(__file__,core.__file__,a.__file__,b.__file__,a.h.__file__))}


@torch.no_grad()
def cache_logits(g,seed,cases,inputs,train,val,guides,contexts,h1b):
    folder = G6G/f'{core.BASE}_s{seed}'
    run_seal = b.verify_seal(folder)
    p,s = a.load(folder/'protocol.json'),a.load(folder/'summary.json')
    archived = g.baseline_folder(seed)
    context_sha = b.verify_seal(G6G/'context')
    found=[r for r in h1b['runs'] if r['model']==core.BASE and r['seed']==seed]
    weight = folder/'best_adapter.pth'
    expected=dict(variant=core.BASE,seed=seed,baseline_sha256=a.digest(archived/'best.pth'),
                  context_sha256=context_sha,test_access=False,code_sha256=g.code_hashes())
    if any(p.get(k)!=v for k,v in expected.items()) or context_sha!=h1b['context_sha256'] or len(found)!=1:
        raise ValueError('Frozen G6g protocol mismatch')
    if found[0]!=dict(model=core.BASE,seed=seed,run_seal_sha256=run_seal,selected_epoch=s['epoch'],adapter_sha256=a.digest(weight)):
        raise ValueError('Frozen adapter differs from H1b')
    if s['sha256']!=found[0]['adapter_sha256'] or a.load(folder/'exports'/'protocol.json')!=dict(epoch=s['epoch'],adapter_sha256=s['sha256'],protocol_sha256=a.digest(folder/'protocol.json')):
        raise ValueError('Frozen selected epoch mismatch')
    protocol=dict(seed=seed,h1b_sha256=a.digest(H1B/'protocol.json'),source_sha256=a.digest(g.SOURCE/'folds.csv'),
        context_sha256=context_sha,run_seal_sha256=run_seal,baseline_sha256=expected['baseline_sha256'],
        adapter_sha256=s['sha256'],code_sha256=code_hashes(),test_access=False,
        cache='one native float32 four-logit array per development image, no test')
    out=ROOT/f'logits_s{seed}'
    if out.exists():
        protocol_file(out,protocol); return out
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(exist_ok=False)
    need=sum(16*int(np.prod(inputs[i].shape[1:]))+256 for i in train+val)
    if shutil.disk_usage(tmp).free < need+64*1024**2:
        raise OSError(f'Insufficient free disk for frozen cache: {need/2**30:.2f} GiB')
    base=g.GuidedFamily(g.FamilyF(8),'G3b',.5).to(g.d.DEVICE).eval()
    base.load_state_dict(torch.load(archived/'best.pth',map_location='cpu',weights_only=True))
    net=g.ContinuousFamily(base,core.BASE).to(g.d.DEVICE).eval().requires_grad_(False)
    net.adapter.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    src={(r['model'],int(r['seed']),r['filename']):r['mask_sha256'] for r in a.read(H1B/'sources.csv')}
    for j,i in enumerate(train+val,1):
        x,_,_,guide,vector=g.batch(i,inputs,guides,contexts,core.BASE)
        h,w=inputs[i].shape[1:]
        z=net(x,[(h,w)],guide=guide,descriptor=vector)[0,:,:h,:w].float()
        if z.shape!=(4,h,w) or not torch.isfinite(z).all(): raise ValueError('Invalid frozen logits')
        if i in val:
            name=cases[i][0]['filename']; pred=g.d.full_labels(z.softmax(0),cases[i])
            saved=g.o.pipe.read_gray(folder/'exports'/'masks'/name)
            if not np.array_equal(pred,saved) or a.bytes_hash(pred)!=src[core.BASE,seed,name]:
                raise ValueError('Frozen G6g validation replay mismatch '+name)
        np.save(tmp/f'{i}.npy',z.cpu().numpy(),allow_pickle=False)
        if j%25==0 or j==len(train)+len(val): print('Frozen cache',seed,j,'/',len(train)+len(val),flush=True)
    g.old.atomic_json(tmp/'protocol.json',protocol); g.seal(tmp); tmp.rename(out)
    del net,base; torch.cuda.empty_cache()
    return out


def sample(g,cache,i,cases,guides,refs,flip=False):
    crop=cases[i][4]; device=g.d.DEVICE
    z=torch.from_numpy(np.load(cache/f'{i}.npy',allow_pickle=False))[None].to(device)
    guide=torch.as_tensor(guides[i],dtype=torch.float32,device=device)[None]
    cap=torch.as_tensor(cases[i][2][crop],dtype=torch.bool,device=device)[None,None]
    first,ca,second,cb,paired=refs[i]
    readers=[(first,ca)]+([(second,cb)] if paired else [])
    readers=[(torch.as_tensor(y[crop],device=device)[None].long(),torch.as_tensor(c[crop],device=device)[None].bool()) for y,c in readers]
    if flip:
        z,guide,cap=[x.flip(-1) for x in (z,guide,cap)]
        readers=[(y.flip(-1),c.flip(-1)) for y,c in readers]
    return z,guide,cap,readers


@torch.no_grad()
def evaluate(g,head,model,seed,cache,cases,guides,refs,val,export=None,replay=False):
    if head is not None: head.eval()
    rows=[]
    for i in val:
        z,guide,cap,_=sample(g,cache,i,cases,guides,refs)
        p=z if head is None else head(z,guide,cap)[0]
        pred=g.d.full_labels(p[0].softmax(0),cases[i]); name=cases[i][0]['filename']
        if replay:
            saved=g.o.pipe.read_gray(G6G/f'{core.BASE}_s{seed}'/'exports'/'masks'/name)
            if not np.array_equal(pred,saved): raise ValueError('Epoch zero replay mismatch '+name)
        rows.extend(g.metric_rows(pred,cases[i],refs[i],model,seed))
        if export is not None and not g.cv2.imwrite(str(export/name),pred): raise OSError('Mask export failed')
    scores={k:float(np.mean([r[k] for r in rows if r['reference']=='A1_50'])) for k in ('cortex_iou','medulla_iou','central_echo_complex_iou','mean_foreground_iou')}
    if not np.isfinite(list(scores.values())).all(): raise ValueError('Nonfinite selection score')
    return scores,rows


def train_arm(g,mode,seed,cache,cases,guides,refs,train,val,baseline):
    out=ROOT/f'{mode}_s{seed}'; tmp=out.with_name(out.name+'.building')
    protocol=dict(model=mode,seed=seed,cache_sha256=b.verify_seal(cache),test_access=False,exploratory=True,
        code_sha256=code_hashes(),epochs=EPOCHS,patience=PATIENCE,min_delta=DELTA,lr=LR,wd=WD,batch=1,
        loss='reader-average binary BCE + Dice + .01 residual L1; same predicted capsule support',
        selection='A1 cortical IoU, epoch zero included, each A1 medulla/CEC IoU >= baseline - .005',baseline=baseline)
    if out.exists(): protocol_file(out,protocol); return out
    tmp.mkdir(exist_ok=True); path=tmp/'protocol.json'
    if path.exists() and a.load(path)!=protocol: raise ValueError('Changed unfinished protocol: '+str(tmp))
    if not path.exists(): g.old.atomic_json(path,protocol)
    g.o.set_seed(seed)
    head=core.CorticalResidual().to(g.d.DEVICE); opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WD)
    resume=tmp/'resume.pth'; best=anchor=-1.; chosen=0; stale=0; history=[]; best_state=None; start=0
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True)
        if s['protocol_sha256']!=a.digest(path): raise ValueError('Resume protocol mismatch')
        head.load_state_dict(s['head']); opt.load_state_dict(s['optimizer'])
        history,best,anchor,chosen,stale,best_state=(s[k] for k in ('history','best','anchor','chosen','stale','best_state'))
        start=s['epoch']+1
    for epoch in range(start,EPOCHS+1):
        if stale>=PATIENCE: break
        t=time.perf_counter(); losses=[]; skipped=0
        if epoch:
            head.train(); rng=np.random.default_rng(seed+1000*epoch)
            for i in rng.permutation(train).tolist():
                z,guide,cap,readers=sample(g,cache,i,cases,guides,refs,bool(rng.integers(0,2)))
                opt.zero_grad(set_to_none=True); p,delta=head(z,guide,cap)
                loss=core.cortical_loss(p,delta,cap,readers,mode)
                if loss is None: skipped+=1; continue
                if not torch.isfinite(loss): raise ValueError('Nonfinite cortical loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.); opt.step()
                losses.append(float(loss.detach()))
            if not losses: raise ValueError('No supervised training pixels')
        score,_=evaluate(g,head,mode,seed,cache,cases,guides,refs,val,replay=epoch==0)
        allowed=core.admissible(score,baseline)
        if allowed and score['cortex_iou']>best:
            best,chosen,best_state=score['cortex_iou'],epoch,g.state_cpu(head)
        if best>=anchor+DELTA: anchor,stale=best,0
        elif epoch: stale+=1
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,skipped=skipped,**score,
                            admissible=int(allowed),best_epoch=chosen,stale=stale,seconds=time.perf_counter()-t))
        g.old.atomic_torch(resume,dict(epoch=epoch,head=head.state_dict(),optimizer=opt.state_dict(),history=history,
            best=best,anchor=anchor,chosen=chosen,stale=stale,best_state=best_state,protocol_sha256=a.digest(path)))
        a.write(tmp/'history.csv',history)
        print(mode,seed,'epoch',epoch,'cortex IoU',round(score['cortex_iou']*100,3),'guard',allowed,'selected',chosen,flush=True)
    if best_state is None: raise ValueError('No admissible checkpoint')
    head.load_state_dict(best_state); head.eval(); masks=tmp/'masks'; masks.mkdir(exist_ok=True)
    score,rows=evaluate(g,head,mode,seed,cache,cases,guides,refs,val,export=masks)
    if not np.isclose(score['cortex_iou'],best,rtol=0,atol=1e-8) or not core.admissible(score,baseline):
        raise ValueError('Selected epoch replay mismatch')
    g.old.atomic_torch(tmp/'best.pth',best_state); a.write(tmp/'metrics.csv',rows); a.write(tmp/'history.csv',history)
    g.old.atomic_json(tmp/'summary.json',dict(epoch=chosen,parameters=sum(p.numel() for p in head.parameters()),
        **score,sha256=a.digest(tmp/'best.pth')))
    g.seal(tmp); tmp.rename(out)
    return out


def report(g,seeds,cases,val,refs,runs):
    out=ROOT/('report_'+'_'.join(map(str,seeds)))
    protocol=dict(seeds=list(seeds),models=list(core.MODELS),test_access=False,exploratory=True,
        h1b_sha256=a.digest(H1B/'protocol.json'),code_sha256=code_hashes(),
        runs=[dict(model=m,seed=s,seal_sha256=b.verify_seal(runs[m,s])) for m in core.ARMS for s in seeds],
        primary='soft cortical IoU; mean_gray and p90_gray absolute error, erosion 0, common paired readers',
        bootstrap=10000,aggregation='seed mean then equal exam weight; image_mean also reported',
        selection='separate A1 cortex IoU with A1 other-tissue guard; not selected by intensity',
        human_comparison='descriptive not equivalence')
    if out.exists(): protocol_file(out,protocol); print('Verified report:',out); return
    geometric,spatial,errors,raw_spatial,raw_metrics=[],[],[],[],[]
    previous={(r['filename'],r['exam'],int(r['seed']),r['reference'],int(r['erosion']),r['feature']):None if r['error']=='' else float(r['error'])
              for r in a.read(H1B/'errors.csv') if r['model']==core.BASE and int(r['seed']) in seeds}
    replay={}; mae=[]; bias=[]
    for i in val:
        row,image,cap,_,_=cases[i]; name,exam=row['filename'],row['exam_id']
        first,ca,second,cb,paired=refs[i]
        readers=[('A1_50','A1',first,ca)]+([('A2_49','A2',second,cb)] if paired else [])
        ref_features={(reader,e):a.h.describe(image,y==1,e) for _,reader,y,_ in readers for e in (0,1)}
        def panel_row(model,seed,reference,metric,value):
            return dict(model=model,seed=seed,filename=name,exam=exam,reference=reference,metric=metric,value=value)
        for seed in seeds:
            for model in core.MODELS:
                folder=G6G/f'{core.BASE}_s{seed}'/'exports' if model==core.BASE else runs[model,seed]
                pred=g.o.pipe.read_gray(folder/'masks'/name)
                if pred.shape!=image.shape or not np.isin(pred,[0,1,2,3]).all() or np.any((pred>0)&~cap): raise ValueError('Invalid selected mask '+name)
                for r in g.metric_rows(pred,cases[i],refs[i],model,seed):
                    raw_metrics.append(r)
                    for region in g.REGIONS:
                        for metric in ('dice','iou'):
                            key=region+'_'+metric; geometric.append(panel_row(model,seed,r['reference'],key,r[key]))
                for _,reader,y,manual in readers:
                    r=b.spatial(image,pred,y,cap,manual)
                    raw_spatial.append(dict(model=model,seed=seed,filename=name,exam=exam,reader=reader,**r))
                    fields=('recall_all','recall_bright','recall_other','omitted_inside_fraction','omitted_outside_fraction','omitted_minus_retained_gray','omitted_minus_retained_std')
                    for key in fields: spatial.append(panel_row(model,seed,reader,key,r[key]))
                    gap=r['recall_other']-r['recall_bright'] if r['recall_other'] is not None and r['recall_bright'] is not None else None
                    spatial.append(panel_row(model,seed,reader,'recall_other_minus_bright',gap))
                for e in (0,1):
                    v=a.h.describe(image,pred==1,e); err={}
                    for ref,reader,_,_ in readers:
                        err[reader]=a.h.pair_error(v,ref_features[reader,e])
                        for f,x in err[reader].items():
                            errors.append(dict(model=model,seed=seed,filename=name,exam=exam,reference=ref,erosion=e,feature=f,error=x))
                            if model==core.BASE: replay[name,exam,seed,ref,e,f]=x
                    if paired:
                        for f in a.h.FIELDS:
                            x=[err[reader][f] for reader in ('A1','A2')]; valid=all(t is not None for t in x)
                            ref=f'paired_49_erosion_{e}'
                            mae.append(panel_row(model,seed,ref,f,float(np.mean(np.abs(x))) if valid else None))
                            bias.append(panel_row(model,seed,ref,f,float(np.mean(x)) if valid else None))
                            if model==core.BASE:
                                h=a.h.pair_error(ref_features['A2',e],ref_features['A1',e])[f]
                                mae.append(panel_row('A2_vs_A1',seed,ref,f,abs(h) if h is not None else None))
    if set(previous)!=set(replay) or any((x is None)!=(replay[k] is None) or (x is not None and not np.isclose(x,replay[k],rtol=0,atol=1e-9)) for k,x in previous.items()):
        raise ValueError('H1b baseline feature replay mismatch')
    geometry,geometry_c=core.panel(geometric,core.MODELS,seeds,core.PAIRS)
    spatial_s,spatial_c=core.panel(spatial,core.MODELS,seeds,core.PAIRS)
    mae_s,mae_c=core.panel(mae,(*core.MODELS,'A2_vs_A1'),seeds,(*core.PAIRS,*[(m,'A2_vs_A1') for m in core.MODELS]))
    bias_s,bias_c=core.panel(bias,core.MODELS,seeds,core.PAIRS)
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(exist_ok=False)
    tables=dict(geometry_summary=geometry,geometry_contrasts=geometry_c,matched_summary=mae_s,contrasts=mae_c,
        bias_summary=bias_s,bias_contrasts=bias_c,spatial_summary=spatial_s,spatial_contrasts=spatial_c,
        errors=errors,spatial=raw_spatial,metrics=raw_metrics)
    for name,rows in tables.items(): a.write(tmp/(name+'.csv'),rows)
    g.old.atomic_json(tmp/'protocol.json',protocol); g.seal(tmp); tmp.rename(out)
    print('G6h.1 + H1c:',out,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit-only',action='store_true'); cli.add_argument('--seed',type=int,choices=SEEDS,default=42)
    cli.add_argument('--all-seeds',action='store_true'); args=cli.parse_args()
    p=audit()
    if args.audit_only: return
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required to replay the frozen G6g')
    from . import g6g_train as g
    torch.set_num_threads(2); g.cv2.setNumThreads(1)
    cases,inputs,_,train,val=g.load_cases(); guides,folder=g.maps.prepare_guides(g.BASE,cases,inputs,3,True)
    refs,hashes=g.old.readers_for(cases); contexts=g.prepare_context(cases,train,val,refs,hashes,guides,folder)
    seeds=list(SEEDS) if args.all_seeds else [args.seed]; runs={}
    for seed in seeds:
        cache=cache_logits(g,seed,cases,inputs,train,val,guides,contexts,p)
        baseline,_=evaluate(g,None,core.BASE,seed,cache,cases,guides,refs,val,replay=True)
        for mode in core.ARMS:
            runs[mode,seed]=train_arm(g,mode,seed,cache,cases,guides,refs,train,val,baseline)
    report(g,seeds,cases,val,refs,runs)


if __name__=='__main__':
    main()

"""G6h.3a capsule support audit, H3b quality gallery, H4 integrated profile."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from . import cortical_quality as q
from . import cortical_next_audit as prev
from . import cortical_next as core

OUT = dict(capsule=Path('results/family_g_13'), quality=Path('results/family_h_06'), profile=Path('results/family_h_07'))


def protocol(ar, stage, **kwargs):
    p=dict(ar.provenance,stage=stage,**kwargs)
    p['code_sha256']={**p['code_sha256'],**{Path(f).name:ar.a.digest(Path(f)) for f in (__file__,q.__file__)}}
    return p


def verified_previous(ar, folder, stage):
    seal=ar.b.verify_seal(folder); p=ar.a.load(folder/'protocol.json')
    common={k:v for k,v in ar.provenance.items() if k!='code_sha256'}
    if (p['stage']!=stage or any(p.get(k)!=v for k,v in common.items())
            or any(p['code_sha256'].get(k)!=v for k,v in ar.provenance['code_sha256'].items())
            or p['models']!=list(ar.models)):
        raise ValueError('Changed previous stage provenance '+str(folder))
    for name,sha in p['code_sha256'].items():
        if Path(name).name!=name or ar.a.digest(Path(__file__).with_name(name))!=sha:
            raise ValueError('Changed previous stage code '+name)
    return seal,p


def begin(ar,out,p):
    if out.exists():
        if ar.a.load(out/'protocol.json')!=p: raise ValueError('Existing stage protocol differs: '+str(out))
        ar.b.verify_seal(out); print('Verified',out,flush=True); return None
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(parents=True,exist_ok=False)
    return tmp


def finish(ar,tmp,out,p,tables):
    for name,rows in tables.items(): ar.a.write(tmp/(name+'.csv'),rows)
    (tmp/'protocol.json').write_text(json.dumps(p,indent=2,allow_nan=False),encoding='utf-8')
    hashes={f.relative_to(tmp).as_posix():ar.a.digest(f) for f in sorted(tmp.rglob('*')) if f.is_file()}
    (tmp/'complete.json').write_text(json.dumps(dict(sha256=hashes),indent=2),encoding='utf-8')
    tmp.rename(out); print('Saved',out,flush=True)


def item(model,seed,exam,name,reference,metric,value):
    return dict(model=model,seed=seed,exam=exam,filename=name,reference=reference,metric=metric,value=value)


def capsule(ar,out):
    import cv2
    import torch
    from . import native_capsule as nc, recover_native_capsule as rec, guard_native_capsule as gd
    a,o=ar.a,ar.o; src=a.SOURCE; raw=nc.OUT
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for exact native capsule replay')
    torch.set_num_threads(2); cv2.setNumThreads(1); o.set_seed(42)
    srcp=a.load(src/'protocol.json')
    if srcp.get('sha256',{}).get('native_capsule.py')!=a.digest(Path(nc.__file__)) or srcp.get('recovery_sha256')!=a.digest(Path(rec.__file__)):
        raise ValueError('Changed capsule source code')
    if srcp.get('threshold')!=.4 or srcp.get('tta')!='horizontal' or srcp.get('guard')!='retain original if >=1% of image and candidate >2x original area':
        raise ValueError('Unexpected capsule policy')
    weights={}
    for k in range(3):
        name=f'fold_{k}.pth'; weights[str(k)]=a.digest(src/name)
        if weights[str(k)]!=a.digest(raw/name): raise ValueError('Changed capsule weights')
    p=protocol(ar,'G6h.3a',models=list(q.CAP_MODELS),capsule_weights_sha256=weights,
        capsule_protocol_sha256=a.digest(src/'protocol.json'),raw_protocol_sha256=a.digest(raw/'protocol.json'),
        capsule_code_sha256={Path(m.__file__).name:a.digest(Path(m.__file__)) for m in (nc,rec,gd)},
        radius='clip(round(.08*sqrt(area/pi)),1,16) native pixels',thresholds={'prob_035':.35,'prob_030':.30},
        policy='only additions connected to baseline within band; band_only geometric control',
        primary='capsule IoU and annotated cortical coverage; not inner segmentation or disease',
        replay='raw and guarded masks exact; BN fallback reset per image; one frozen fold per exam',
        bootstrap=10000,selection='none; do not promote a candidate')
    tmp=begin(ar,out,p)
    if tmp is None: return
    for m in q.CAP_MODELS: (tmp/'masks'/m).mkdir(parents=True)
    folds={r['filename']:int(r['held_out_fold']) for r in ar.rows}
    models={}; details=[]; panel=[]; replay=[]
    for i,(n,e,img,cap,maps,readers) in enumerate(ar.cases(),1):
        fold=folds[n]
        if fold not in models:
            state=torch.load(src/f'fold_{fold}.pth',map_location='cpu',weights_only=True)
            net=nc.Capsule(); net.load_state_dict(state); net.to('cuda',memory_format=torch.channels_last).eval()
            alt=nc.Capsule().cuda(); models[fold]=(net,alt,state)
        net,alt,state=models[fold]
        x=torch.from_numpy(cv2.createCLAHE(2.,(8,8)).apply(img))[None,None].cuda().float()/255
        with torch.inference_mode():
            u,v=rec.predict(net,x); raw_prob=(u+v)/2; original=rec.component(raw_prob)
            m,conf=rec.quality(u,v); prob=raw_prob; action='keep'; other=None
            if conf<.87 or m.mean()<.01:
                alt.load_state_dict(state); b,c=rec.predict(alt.train(),x); candidate,other=rec.quality(b,c)
                action=rec.decide(m,conf,candidate,other)
                if action=='replace': prob=(b+c)/2
                elif action=='blend': prob=(u+v+b+c)/4
            result=original if action=='keep' else rec.component(prob)
            if gd.guard(original,result): result=original; prob=raw_prob; action='guard'
        archived=o.pipe.read_gray(raw/'val'/n)>0
        if not np.array_equal(archived,original) or not np.array_equal(result,cap):
            raise ValueError('Exact native capsule replay failed '+n)
        candidates,radius=q.expand_capsule(cap,prob)
        replay.append(dict(filename=n,exam=e,fold=fold,action=action,confidence=conf,alternative=other,radius_px=radius,
            probability_sha256=a.bytes_hash(prob),raw_mask_sha256=a.bytes_hash(original),base_mask_sha256=a.bytes_hash(cap)))
        for model,pred in candidates.items():
            if not cv2.imwrite(str(tmp/'masks'/model/n),pred.astype(np.uint8)*255): raise OSError('Cannot save candidate')
            for reader,labels,manual in readers:
                values=q.capsule_values(cap,pred,manual,labels==1)
                details.append(dict(filename=n,exam=e,fold=fold,model=model,reader=reader,radius_px=radius,**values))
                for field in ('capsule_dice','capsule_iou','capsule_recall','capsule_precision','cortex_coverage','cortex_new_fraction','added_fraction','added_exterior_fraction'):
                    panel.append(item(model,0,e,n,reader,field,values[field]))
        print(f'[{i}/50] G6h.3a',flush=True)
    summary,contrasts=ar.stats.panel(panel,q.CAP_MODELS,(0,),q.CAP_PAIRS)
    additions=[]
    for reader in ('A1','A2'):
        for model in q.CAP_MODELS[1:]:
            rows=[r for r in details if r['reader']==reader and r['model']==model]; valid=[r for r in rows if r['added_precision'] is not None]
            mean,lo,hi=ar.stats.exam_stats([r['added_precision'] for r in valid],[r['exam'] for r in valid])
            additions.append(dict(model=model,reader=reader,n_images=len(rows),n_valid_images=len(valid),n_valid_exams=len({r['exam'] for r in valid}),mean=mean,p025=lo,p975=hi))
    finish(ar,tmp,out,p,dict(metrics=details,summary=summary,contrasts=contrasts,addition_summary=additions,replay=replay))


COLORS=np.array([[0,0,0],[84,174,241],[151,210,95],[209,138,136]],np.uint8)
ERROR_COLORS=((95,190,130),(70,170,255),(80,80,235),(220,155,170),(210,110,60),(160,90,215))


def gallery_image(image,cap,maps,readers,sectors,seed):
    """Display only: zoom renal crop; native quantitative measures are untouched."""
    import cv2
    original=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR); pred=maps[core.BASE,seed]; roi=cap.copy()
    for _,_,manual in readers: roi|=manual
    yy,xx=np.where(roi)
    if len(yy):
        pad=max(4,round(.12*max(np.ptp(yy)+1,np.ptp(xx)+1)))
        sl=np.s_[max(0,yy.min()-pad):min(image.shape[0],yy.max()+pad+1),max(0,xx.min()-pad):min(image.shape[1],xx.max()+pad+1)]
    else: sl=np.s_[:,:]
    def overlay(labels,k):
        view=original.copy(); use=labels>0; view[use]=(.35*original[use]+.65*COLORS[labels[use]]).astype(np.uint8)
        contours,_=cv2.findContours(k.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(view,contours,-1,(235,235,235),1)
        return view
    def error(ref,manual):
        view=original.copy()
        for mask,color in zip(q.overlap_parts(pred,ref,cap,manual,np.ones_like(cap)),ERROR_COLORS): view[mask]=(.25*original[mask]+.75*np.array(color)).astype(np.uint8)
        return view
    by={r:(y,k) for r,y,k in readers}
    blank=np.zeros_like(original); region=original.copy(); valid=(pred==1)&(sectors>0)
    region[valid]=(.3*original[valid]+.7*COLORS[sectors[valid]]).astype(np.uint8)
    intensity=np.full_like(original,30); use=pred==1; intensity[use]=cv2.applyColorMap(image,cv2.COLORMAP_VIRIDIS)[use]
    panels=[('Original',original),('G6g individual',overlay(pred,cap)),('Reader A1',overlay(*by['A1'])),('Reader A2' if 'A2' in by else 'Reader A2 unavailable',overlay(*by['A2']) if 'A2' in by else blank),
        ('Overlap A1',error(*by['A1'])),('Overlap A2' if 'A2' in by else 'Overlap A2 unavailable',error(*by['A2']) if 'A2' in by else blank),('Geometric thirds',region),('Cortical intensity 0-255',intensity)]
    w,h=440,330; tiles=[]
    for title,view in panels:
        v=view[sl]; scale=min(w/v.shape[1],(h-30)/v.shape[0]); nw,nh=max(1,round(v.shape[1]*scale)),max(1,round(v.shape[0]*scale))
        tile=np.zeros((h,w,3),np.uint8); a=(w-nw)//2; b=30+(h-30-nh)//2
        tile[b:b+nh,a:a+nw]=cv2.resize(v,(nw,nh),interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile,title,(10,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA); tiles.append(tile)
    footer=np.zeros((140,4*w,3),np.uint8)
    for j,(name,color) in enumerate(zip(('Overlap','Miss inside','Miss outside','Added unknown','Added other tissue','Added exterior'),ERROR_COLORS)):
        x=20+(j%3)*570; y=16+(j//3)*30; cv2.rectangle(footer,(x,y),(x+22,y+16),color,-1)
        cv2.putText(footer,name,(x+32,y+14),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(footer,'Anatomy: orange cortex / green medulla / violet CEC. White contour: capsule. Intensity is not disease.',(20,91),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
    bar=np.tile(np.arange(256,dtype=np.uint8),(12,1)); footer[112:124,1390:1646]=cv2.applyColorMap(bar,cv2.COLORMAP_VIRIDIS)
    cv2.putText(footer,'0',(1370,123),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(footer,'255',(1654,123),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(footer,'Fixed original grayscale scale; zoom only for display.',(20,122),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    return np.vstack((np.hstack(tiles[:4]),np.hstack(tiles[4:]),footer))


def quality(ar,out):
    import cv2
    a=ar.a; h3_seal,_=verified_previous(ar,prev.OUT['h3'],'H3a')
    p=protocol(ar,'H3b',models=list(ar.models),h3a_seal_sha256=h3_seal,
        geometry='same predicted capsule thirds as H3a; no confirmed poles',gallery_seed=ar.seeds[0],gallery='all validation cases in sorted order, local only',
        intrinsic='operational availability, not clinical confidence; >=32 cortical pixels per sector',
        overlap='reader-relative partition; unknown distinct from known wrong; all three seeds',bootstrap=10000)
    tmp=begin(ar,out,p)
    if tmp is None: return
    (tmp/'gallery').mkdir(); details=[]; flags=[]; panel=[]; gallery=[]
    for i,(n,e,img,cap,maps,readers) in enumerate(ar.cases(),1):
        sector,meta=core.sectors(cap); manual={r:k for r,_,k in readers}
        for (model,seed),pred in maps.items():
            flags.append(dict(filename=n,exam=e,model=model,seed=seed,**q.intrinsic_quality(pred,manual.get(model,cap),sector)))
            if model not in ar.models: continue
            for reader,ref,k in readers:
                for s in (0,1,2,3):
                    roi=np.ones_like(cap) if s==0 else sector==s
                    v=q.overlap_values(pred,ref,cap,k,roi)
                    if s and meta['status']!='ok': v={key:None for key in v}
                    details.append(dict(filename=n,exam=e,model=model,seed=seed,reader=reader,sector=s,**v))
                    for field in ('recall','dice','precision_known','omitted_inside_fraction','omitted_outside_fraction','added_unknown_fraction'):
                        panel.append(item(model,seed,e,n,f'{reader}__sector_{s}',field,v[field]))
        view=gallery_image(img,cap,maps,readers,sector,ar.seeds[0]); filename=f'case_{i:03d}.png'
        if not cv2.imwrite(str(tmp/'gallery'/filename),view): raise OSError('Cannot save gallery')
        if i==1 and not cv2.imwrite(str(tmp/'preview.png'),view): raise OSError('Cannot save preview')
        gallery.append(dict(case=i,filename=n,exam=e,image='gallery/'+filename,paired=int(len(readers)==2),geometry_status=meta['status']))
        print(f'[{i}/50] H3b',flush=True)
    pairs=tuple((m,'G3b') for m in ar.models if m!='G3b')
    summary,contrasts=ar.stats.panel(panel,ar.models,ar.seeds,pairs)
    finish(ar,tmp,out,p,dict(quality=flags,regional_overlap=details,overlap_summary=summary,overlap_contrasts=contrasts,gallery=gallery))


def profile(ar,out):
    a,b=ar.a,ar.b
    h2seal,_=verified_previous(ar,prev.OUT['h2b'],'H2b'); h3seal,_=verified_previous(ar,prev.OUT['h3'],'H3a')
    qcseal,_=verified_previous(ar,OUT['quality'],'H3b')
    h1path=b.OUT/'features.csv'; p=protocol(ar,'H4a',models=list(ar.models),h1b_features_sha256=a.digest(h1path),
        h2b_seal_sha256=h2seal,h3a_seal_sha256=h3seal,h3b_seal_sha256=qcseal,
        profile='per native image/model/seed; reader profiles separate; no imputation or disease score',
        relative='CEC global; medulla global and near_05 complementary; selected after H2b exploratory results; independent validation pending',
        erosions='H1b and H3a 0; H2b 1',bootstrap=10000)
    tmp=begin(ar,out,p)
    if tmp is None: return
    rows,fields=q.build_profiles(a.read(h1path),a.read(prev.OUT['h2b']/'features.csv'),a.read(prev.OUT['h3']/'regions.csv'),a.read(OUT['quality']/'quality.csv'),a.h.FIELDS)
    idx=q.index_unique(rows,q.profile_key); expected=set()
    errors=[]
    for row in ar.rows:
        n,e=row['filename'],row['exam_id']; paired=int(ar.src[n]['paired'])==1
        keys=[('A1',0)]+([('A2',0)] if paired else [])+[(m,s) for m in ar.models for s in ar.seeds]
        expected.update((n,e,m,s) for m,s in keys)
        measured={(m,s):idx[n,e,m,s] for m,s in keys}
        errors.extend(prev.errors_for(measured,ar.models,ar.seeds,fields,n,e,0,paired))
    if set(idx)!=expected: raise ValueError('Unexpected profile cohort')
    summary,contrasts=b.matched_errors(errors)
    cov=Counter((r['model'],r['seed'],r['qc_availability']) for r in rows)
    coverage=[dict(model=m,seed=s,availability=status,n_images=count) for (m,s,status),count in sorted(cov.items())]
    dictionary=[]
    for f in fields:
        metric=f.split('__')[-1]; unit='pixels' if metric=='area_px' else 'fraction' if metric=='area_fraction' else 'percent' if metric.endswith('_pct') else 'gray_levels' if metric.endswith('_gray') else 'bits' if metric=='entropy_bits' else 'dimensionless'
        dictionary.append(dict(feature=f,unit=unit,source='H1b' if f.startswith('cortex__') else 'H3a' if f.startswith('sector_') else 'H2b',interpretation='exploratory image descriptor, not disease'))
    feature_cov=[]
    for m,seed in sorted({(r['model'],r['seed']) for r in rows}):
        group=[r for r in rows if (r['model'],r['seed'])==(m,seed)]
        for f in fields:
            valid=[r for r in group if r[f] is not None]
            feature_cov.append(dict(model=m,seed=seed,feature=f,n_images=len(group),n_valid_images=len(valid),n_exams=len({r['exam'] for r in group}),n_valid_exams=len({r['exam'] for r in valid})))
    finish(ar,tmp,out,p,dict(profile=rows,feature_dictionary=dictionary,matched_summary=summary,contrasts=contrasts,errors=errors,coverage=coverage,feature_coverage=feature_cov))


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--stage',choices=('all','capsule','quality','profile'),default='all')
    args=parser.parse_args(); ar=prev.Archive()
    stages=('quality','profile','capsule') if args.stage=='all' else (args.stage,)
    for stage in stages: {'capsule':capsule,'quality':quality,'profile':profile}[stage](ar,OUT[stage])


if __name__=='__main__': main()

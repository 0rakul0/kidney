"""H2a: paired-reader audit of relative cortical echogenicity, no training."""
import argparse
import json
from pathlib import Path
from collections import Counter
from . import h2_relative as core

OUT=Path('results/family_h_03')


def unpack(row):
    r=dict(row); comparison,method,metric=r.pop('feature').split('__')
    return dict(comparison=comparison,method=method,metric=metric,**r)


def run(out):
    from . import h1_cortical_audit as a, h1b_cortical_audit as b
    from . import train_oof_resolutions as o
    p=a.load(b.OUT/'protocol.json'); h1=a.load(b.H1A/'protocol.json')
    if (p['models']!=list(b.MODELS) or p['seeds']!=list(b.SEEDS) or p['test_access'] is not False
            or p['h1a_replayed'] is not True or p['h1a_protocol_sha256']!=a.digest(b.H1A/'protocol.json')
            or h1['test_access'] is not False): raise ValueError('Unexpected H1 protocol')
    for root,protocol in ((b.OUT,p),(b.H1A,h1)):
        for name,sha in protocol['outputs'].items():
            if Path(name).name!=name or a.digest(root/name)!=sha: raise ValueError('Changed H1 output '+name)
    o.audit(); rows=a.validation_manifest(o.ROOT); names={r['filename'] for r in rows}
    src=a.index(a.read(b.H1A/'sources.csv'))
    if set(src)!=names: raise ValueError('Changed H1a cohort')
    sources=a.read(b.OUT/'sources.csv'); hashes={(r['model'],int(r['seed']),r['filename']):r for r in sources}
    expected={(m,s,n) for m in b.MODELS for s in b.SEEDS for n in names}
    if len(hashes)!=len(sources) or set(hashes)!=expected: raise ValueError('Changed H1b mask cohort')
    archives={s:a.baseline(s,names) for s in b.SEEDS}
    if h1['archives']!=[archives[s][3] for s in b.SEEDS]: raise ValueError('Changed baseline archive')
    folders={('G3b',s):archives[s][0]/'masks' for s in b.SEEDS}
    if b.verify_seal(b.G6G/'context')!=p['context_sha256']: raise ValueError('Changed context')
    for m in b.MODELS[1:]:
        for s in b.SEEDS:
            folder=b.G6G/f'{m}_s{s}'; rec=next(r for r in p['runs'] if r['model']==m and r['seed']==s)
            if b.verify_seal(folder)!=rec['run_seal_sha256']: raise ValueError('Changed G6g archive')
            folders[m,s]=folder/'exports'/'masks'
    features=[]; errors=[]; paired_count=0
    for i,row in enumerate(rows,1):
        n,e=row['filename'],row['exam_id']; record=src[n]
        image=o.pipe.read_gray(o.FULL/'images'/n); cap=o.pipe.read_gray(a.SOURCE/'val'/n)>0
        y,ca,_=o.labels(n,1); z,cb,_=o.labels(n,2)
        paired=all((z==k).any() for k in (1,2,3)); paired_count+=int(paired)
        expected_src=dict(exam=e,image_sha256=a.bytes_hash(image),a1_sha256=a.bytes_hash(y),a2_sha256=a.bytes_hash(z),predicted_capsule_sha256=a.bytes_hash(cap),paired=str(int(paired)))
        if any(record[k]!=v for k,v in expected_src.items()) or row['full_sha256']!=expected_src['image_sha256']:
            raise ValueError('Changed original source '+n)
        if any(x.shape!=image.shape for x in (cap,y,z,ca,cb)): raise ValueError('Source shape mismatch')
        maps={('A1',0):y}
        if paired: maps['A2',0]=z
        for (m,s),folder in folders.items():
            pred=o.pipe.read_gray(folder/n); rec=hashes[m,s,n]
            if (pred.shape!=image.shape or not (pred[~cap]==0).all() or rec['exam']!=e or a.bytes_hash(pred)!=rec['mask_sha256']):
                raise ValueError('Changed prediction '+n)
            maps[m,s]=pred
        for erosion in (0,1):
            for comparison,label in core.COMPARISONS:
                measured={}
                for (m,s),mask in maps.items():
                    for d in core.measure(image,mask,label,erosion):
                        measured[m,s,d['method']]=d
                        features.append(dict(filename=n,exam=e,model=m,seed=s,comparison=comparison,erosion=erosion,**d))
                for method in core.METHODS:
                    pairs=[(m,s,'A1_50','A1',m,s) for m in b.MODELS for s in b.SEEDS]
                    if paired:
                        pairs += [(m,s,'A2_49','A2',m,s) for m in b.MODELS for s in b.SEEDS]
                        pairs += [('A2_vs_A1',0,'paired_49','A1','A2',0)]
                    for m,s,ref,reader,pm,ps in pairs:
                        for metric,v in core.error(measured[pm,ps,method],measured[reader,0,method]).items():
                            errors.append(dict(filename=n,exam=e,model=m,seed=s,reference=ref,erosion=erosion,
                                               feature='__'.join((comparison,method,metric)),error=v))
        print(f'[{i}/{len(rows)}] H2a',flush=True)
    if paired_count!=49: raise ValueError('Unexpected complete reader count')
    summary=a.h.summarize_errors(errors,b.SEEDS,bootstrap=10000)
    matched,contrasts=b.matched_errors(errors)
    counts=Counter((r['model'],r['seed'],r['comparison'],r['erosion'],r['method'],r['status']) for r in features)
    coverage=[dict(zip(('model','seed','comparison','erosion','method','status'),k),n_images=v) for k,v in sorted(counts.items())]
    tables=dict(features=features,errors=[unpack(r) for r in errors],summary=[unpack(r) for r in summary],
                matched_summary=[unpack(r) for r in matched],contrasts=[unpack(r) for r in contrasts],coverage=coverage)
    protocol=dict(test_access=False,exploratory=True,prior_test_exposure=True,models=list(b.MODELS),seeds=list(b.SEEDS),
        validation_images=50,paired_images=49,h1b_sha256=a.digest(b.OUT/'protocol.json'),h1a_sha256=a.digest(b.H1A/'protocol.json'),
        image='original native uint8 grayscale; no CLAHE, resize or per-ROI normalization',
        methods=list(core.METHODS),comparisons=[c for c,_ in core.COMPARISONS],erosions=[0,1],
        min_pixels=core.MIN_PIXELS,min_row_pixels=core.MIN_ROW_PIXELS,min_rows=core.MIN_ROWS,
        row_weight='min(cortex row count, reference row count); all pixels in each tissue row mean',
        primary='ratio_pct, matched_rows, erosion 1, separately cortex/CEC and cortex/medulla',
        ratios='100*C/R if R>=1; difference R-C; contrast 100*(R-C)/(R+C) if sum>0',
        missing='no fallback or imputation; matched summaries require common complete readers, seeds and models per measure',
        bootstrap=10000,aggregation='absolute error before averaging readers/seeds, then equal exam weights',
        depth='image row is proxy only; no physical depth, gain/TGC or clinical calibration',
        external_organs='not measured: qualified liver/spleen masks unavailable',
        code_sha256={Path(x).name:a.digest(Path(x)) for x in (__file__,core.__file__,a.__file__,b.__file__,a.h.__file__)})
    if out.exists():
        if a.load(out/'protocol.json')!=protocol: raise ValueError('Existing H2 protocol differs; use --output')
        b.verify_seal(out); print('Verified',out); return
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(parents=True,exist_ok=False)
    for name,table in tables.items(): a.write(tmp/(name+'.csv'),table)
    (tmp/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (tmp/'complete.json').write_text(json.dumps({'sha256':{p.name:a.digest(p) for p in sorted(tmp.iterdir())}},indent=2),encoding='utf-8')
    tmp.rename(out)
    for r in tables['matched_summary']:
        if r['method']=='matched_rows' and r['erosion']==1 and r['metric']=='ratio_pct': print(r,flush=True)
    print('H2a:',out)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)


if __name__=='__main__': main()

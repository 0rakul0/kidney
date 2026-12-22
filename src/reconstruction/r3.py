"""R3 synthetic pose validation and import of already calibrated real sequences."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from .volume import phantom, metrics
from .posed import compound, world_points
from .viewer_r3 import write_viewer

SCHEMA=dict(schema_version=1, same_kidney=True, calibrated=True,
            pose_convention='pixel_mm_to_world_xyz', intensity_units='fixed_original_0_1')


def rotation_y(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def synthetic():
    spacing=np.array([1.5,1.,1.]); origin=np.array([-36.,-36.,-48.])
    y,v=phantom(spacing=spacing); frames=[]; labs=[]; masks=[]; poses=[]; passes=[]
    rr,cc=np.indices((80,80)); ps=np.array([1.,1.]); center=origin+(np.array(y.shape[::-1])-1)*spacing[::-1]/2
    # Two passes, one deliberately sparse in the middle; second pass is oblique.
    for p,angle,offsets in ((0,0,range(-42,43,6)),(1,27,range(-39,40,6))):
        R=rotation_y(angle)
        for z in offsets:
            if p==0 and -6<=z<=6:
                continue
            T=np.eye(4); T[:3,:3]=R; T[:3,3]=center+R@np.array([-39.5,-39.5,z])
            g=((world_points(rr,cc,T,ps)-origin)/spacing[::-1])[...,::-1]
            coords=np.moveaxis(g,-1,0)
            ok=((g>=0)&(g<=np.array(y.shape)-1)).all(-1)
            # Nearest sampling of a voxel phantom, not a physical ultrasound simulation.
            lab=map_coordinates(y,coords,order=0,mode='constant',cval=255,prefilter=False)
            im=map_coordinates(v,coords,order=0,mode='constant',cval=np.nan,prefilter=False)
            frames.append(im); labs.append(lab); masks.append(ok); poses.append(T); passes.append(p)
    data=dict(images=np.stack(frames),labels=np.stack(labs),valid=np.stack(masks),poses=np.stack(poses),
              pixel_spacing_mm=ps,grid_shape_zyx=np.array(y.shape),grid_spacing_mm_zyx=spacing,origin_xyz_mm=origin)
    return data,np.array(passes),y,v


def load_sequence(path):
    path=Path(path)
    m=json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    if any(m.get(k)!=v for k,v in SCHEMA.items()) or m.get('laterality') not in ('left','right'):
        raise ValueError('Missing calibrated same-kidney acquisition declaration')
    names=('images','labels','valid','poses','pixel_spacing_mm','grid_shape_zyx','grid_spacing_mm_zyx','origin_xyz_mm')
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in names}


def reconstruct(data,method):
    return compound(data['images'],data['labels'],data['valid'],data['poses'],data['pixel_spacing_mm'],
                    data['grid_shape_zyx'],data['grid_spacing_mm_zyx'],data['origin_xyz_mm'],method=method)


def restrict(data,keep):
    result=dict(data)
    for k in ('images','labels','valid','poses'):
        result[k]=data[k][keep]
    if np.asarray(data['pixel_spacing_mm']).ndim==2:
        result['pixel_spacing_mm']=data['pixel_spacing_mm'][keep]
    return result


def perturb(data):
    result=dict(data); poses=data['poses'].copy(); rng=np.random.default_rng(2026)
    # Fixed synthetic sensitivity test: independent translation and angle jitter.
    ps=np.broadcast_to(data['pixel_spacing_mm'],(len(poses),2))
    for i,T in enumerate(poses):
        center=world_points(np.array([(data['images'].shape[1]-1)/2]),np.array([(data['images'].shape[2]-1)/2]),T,ps[i])[0]
        R=rotation_y(rng.normal(0,3)); T[:3,:3]=R@T[:3,:3]
        T[:3,3]=center+R@(T[:3,3]-center)+rng.normal(0,2,3)
    result['poses']=poses
    return result


def evaluate(vol,y,v):
    out=metrics(vol,y,v)
    # Synthetic threshold only. Coverage and conditional detection are separate.
    gt=(y==1)&(v>=.60); known=vol.intensity_status>0
    pred=(vol.labels==1)&known&(vol.intensity>=.60)
    hits=int((gt&pred).sum()); a=int((gt&known).sum()); b=int(pred.sum())
    out['synthetic_bright_focus']=dict(threshold=.60,coverage=float(a/gt.sum()) if gt.any() else None,
        conditional_recall=hits/a if a else None,precision=hits/b if b else None,
        full_recall=hits/int(gt.sum()) if gt.any() else None)
    return out


def stats(vol):
    return dict(grid_voxels=int(vol.labels.size),label_known=int((vol.label_status>0).sum()),
        intensity_known=int((vol.intensity_status>0).sum()),cortex_voxels=int((vol.labels==1).sum()),
        cortex_intensity_known=int(((vol.labels==1)&(vol.intensity_status>0)).sum()),
        unresolved_with_support=int(((vol.support>0)&(vol.label_status==0)).sum()),
        multi_frame_voxels=int((vol.frame_count>=2).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path); args=p.parse_args()
    real=args.input is not None
    out=Path('results/family_r_02_real' if real else 'results/family_r_02')
    if real and out.exists():
        raise FileExistsError('Preserve/rename the previous real output before rerunning')
    destination=out
    if real:
        data=load_sequence(args.input); scenarios=[('real_linear',data,'linear')]
        out=destination.with_name(destination.name+'.building')
        out.mkdir(parents=True,exist_ok=False)
    else:
        data,passes,y,v=synthetic()
        scenarios=[('single_nearest',restrict(data,passes==0),'nearest'),('single_linear',restrict(data,passes==0),'linear'),
                   ('multi_nearest',data,'nearest'),('multi_linear',data,'linear'),('multi_perturbed',perturb(data),'linear')]
        out.mkdir(parents=True,exist_ok=True)
    report=dict(synthetic=not real,clinical_validation=False,test_access=False,ac_moe_inference=False,
                pose_convention=SCHEMA['pose_convention'],shape=data['grid_shape_zyx'].tolist(),
                spacing_mm=data['grid_spacing_mm_zyx'].tolist(),origin_xyz_mm=data['origin_xyz_mm'].tolist(),
                min_support=.05,strict_majority=True,scenarios={})
    if real:
        report['input_sha256']=hashlib.sha256(args.input.read_bytes()).hexdigest()
        report['manifest_sha256']=hashlib.sha256(args.input.with_suffix('.json').read_bytes()).hexdigest()
    else:
        report['pose_jitter']=dict(seed=2026,translation_sd_mm=2,rotation_y_sd_deg=3)
    rows=[]
    for name,d,method in scenarios:
        vol,frames=reconstruct(d,method)
        info=dict(method=method,n_frames=len(frames),**stats(vol))
        if not real:
            info['metrics']=evaluate(vol,y,v)
        report['scenarios'][name]=info
        rows.extend(dict(scenario=name,**r) for r in frames)
        if name in ('multi_linear','real_linear'):
            np.savez_compressed(out/'volume.npz',labels=vol.labels,intensity=vol.intensity,
                label_status=vol.label_status,intensity_status=vol.intensity_status,spacing_mm=vol.spacing,
                origin_xyz_mm=vol.origin_xyz,support=vol.support,agreement=vol.agreement,
                frame_count=vol.frame_count,source_frame=vol.source_frame,intensity_weight=vol.intensity_weight,
                poses=d['poses'],pixel_spacing_mm=d['pixel_spacing_mm'])
            write_viewer(vol,out/'viewer.html',synthetic=not real)
        if not real:
            m=info['metrics']['cortex']['known']
            print(name,'cortex Dice',m['dice'],'coverage',m['coverage'],'MAE',m['mae'],flush=True)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'frame_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if real:
        out.rename(destination); out=destination
    print('Viewer:',out/'viewer.html',flush=True)


if __name__=='__main__':
    main()

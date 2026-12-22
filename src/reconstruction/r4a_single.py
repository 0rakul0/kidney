"""R4a: single observed plane + parametric envelope. Not clinical 3-D reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

BASE = Path('results/family_r_03')
DEFAULT_RATIO = .45  # illustrative prior, replaced by training-only TRUSTED estimate


def major_extent(mask, spacing):
    points = np.argwhere(mask) * np.asarray(spacing)
    if len(points) < 16:
        raise ValueError('At least 16 foreground pixels required')
    _, axes = np.linalg.eigh(np.cov(points.T))
    projected = points @ axes[:, -1]
    return float(np.ptp(projected) + min(spacing))


def loft(mask, ratio, spacing=(1., 1.), dz=1., nz=None):
    """Homothetic ellipsoidal taper; central slice copied exactly. Axes z,y,x."""
    raw = np.asarray(mask)
    sp = np.asarray(spacing, float)
    if (raw.ndim != 2 or not np.isin(raw, [0, 1, 255]).all() or sp.shape != (2,)
            or not np.isfinite(sp).all() or (sp <= 0).any() or not np.isfinite(dz) or dz <= 0
            or not np.isfinite(ratio) or not .05 <= ratio <= 1.5):
        raise ValueError('Invalid binary capsule or geometric parameters')
    mask = raw > 0
    extent = major_extent(mask, sp)
    depth = extent * ratio
    if nz is None:
        nz = 2 * int(np.ceil(depth / (2 * dz))) + 1
    if int(nz) != nz or nz < 1 or nz % 2 != 1 or nz * mask.size > 20_000_000:
        raise ValueError('Grid must be odd, centered and <= 20 million voxels; downsample explicitly')
    nz = int(nz)
    center = np.argwhere(mask).mean(0)
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    out = np.zeros((nz, *mask.shape), bool)
    mid = nz // 2
    out[mid] = mask
    for i in range(nz):
        z = (i - mid) * dz
        if i == mid or abs(z) >= depth / 2:
            continue
        scale = np.sqrt(1 - (2 * z / depth)**2)
        coords = [center[0] + (yy - center[0]) / scale, center[1] + (xx - center[1]) / scale]
        out[i] = map_coordinates(mask.astype(np.uint8), coords, order=0, mode='constant', cval=0, prefilter=False) > 0
    return out, dict(major_extent=extent, assumed_depth=depth, ratio=float(ratio), central_plane=mid)


def observed_intensity(envelope, mask, image=None, labels=None):
    """Keep raw brightness and intrarenal labels only on the observed plane."""
    mask = np.asarray(mask) > 0
    mid = envelope.shape[0] // 2
    if envelope.shape[1:] != mask.shape or not np.array_equal(envelope[mid], mask):
        raise ValueError('Observed slice mismatch')
    anatomy = np.full(envelope.shape, 255, np.uint8)
    intensity = np.full(envelope.shape, np.nan, np.float32)
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != mask.shape or not np.isin(labels, [0,1,2,3,255]).all():
            raise ValueError('Expected intrarenal label map 0..3/255')
        # Zero inside the capsule is unknown, not confirmed background.
        anatomy[mid] = np.where(mask & np.isin(labels,[1,2,3]), labels, 255)
    if image is not None:
        image = np.asarray(image, np.float32)
        if image.shape != mask.shape or np.isinf(image).any():
            raise ValueError('Invalid observed intensity image')
        intensity[mid, mask] = image[mask]
    return anatomy, intensity


def write_viewer(envelope, anatomy, intensity, spacing, dz, path, units):
    import plotly.graph_objects as go
    from skimage.measure import marching_cubes
    # Zero padding prevents an open or clipped surface at the grid edge.
    verts, faces, _, _ = marching_cubes(np.pad(envelope.astype(np.uint8), 1), .5,
                                         spacing=(dz,*spacing))
    verts -= np.array([dz, *spacing]); verts[:,0] -= envelope.shape[0]//2*dz
    fig = go.Figure(go.Mesh3d(x=verts[:,2],y=verts[:,1],z=verts[:,0],i=faces[:,0],j=faces[:,1],k=faces[:,2],
                              color='#c8a577',opacity=.22,name='Envelope estimado',showlegend=True,hoverinfo='skip'))
    z = envelope.shape[0]//2
    for c,name,color in [(1,'Córtex observado','#e8ae70'),(2,'Medula observada','#719bc6'),(3,'CEC observado','#b28bc3')]:
        y,x=np.where(anatomy[z]==c)
        fig.add_trace(go.Scatter3d(x=x*spacing[1],y=y*spacing[0],z=np.zeros_like(x),mode='markers',name=name,
                                    marker=dict(size=2,color=color)))
    known = np.isfinite(intensity[z]) & (anatomy[z]==1)
    if not known.any():
        known=np.isfinite(intensity[z])
        name='Brilho observado no corte'
    else:
        name='Brilho cortical observado'
    y,x=np.where(known)
    if len(x):
        fig.add_trace(go.Scatter3d(x=x*spacing[1],y=y*spacing[0],z=np.zeros_like(x),mode='markers',name=name,
                          marker=dict(size=3,color=intensity[z,y,x],colorscale='Viridis',showscale=True,
                                      colorbar=dict(title='Intensidade original'))))
    fig.update_layout(title='R4a | Envelope estimado + corte observado (não clínico)',height=720,
                      scene=dict(aspectmode='data',xaxis_title=f'X ({units})',yaxis_title=f'Y ({units})',zaxis_title=f'Z ({units})'))
    fig.write_html(str(path),include_plotlyjs=True,full_html=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,help='NPZ: capsule, optional image/labels/spacing_mm_yx')
    args=p.parse_args()
    prior_path=BASE/'shape_prior.json'
    if prior_path.exists():
        prior=json.loads(prior_path.read_text(encoding='utf-8'))
        if prior.get('fit_split')!='train' or prior.get('test_pixels_read') is not False:
            raise ValueError('Unexpected prior provenance')
        ratios=prior['depth_to_major_quantiles']; source='TRUSTED_train'
    else:
        ratios={'p10':.30,'p50':DEFAULT_RATIO,'p90':.60}; source='illustrative_not_fitted'
    if args.input is None:
        yy,xx=np.indices((96,128)); capsule=((yy-48)/32)**2+((xx-64)/51)**2<=1
        image=None; labels=None; spacing=(1.,1.); units='unidades de pixel'
        out=BASE/'demo'
    else:
        with np.load(args.input,allow_pickle=False) as f:
            capsule=f['capsule']; image=f['image'] if 'image' in f else None
            labels=f['labels'] if 'labels' in f else None
            spacing=tuple(f['spacing_mm_yx']) if 'spacing_mm_yx' in f else (1.,1.)
            units='mm' if 'spacing_mm_yx' in f else 'unidades de pixel'
        out=BASE/'single_view'
    out.mkdir(parents=True,exist_ok=True)
    dz=float(min(spacing))
    envelope,info=loft(capsule,ratios['p50'],spacing,dz)
    anatomy,intensity=observed_intensity(envelope,capsule,image,labels)
    np.savez_compressed(out/'estimate.npz',estimated_envelope=envelope,observed_labels=anatomy,
                        observed_intensity=intensity,spacing_yx=spacing,dz=dz,units=units)
    write_viewer(envelope,anatomy,intensity,spacing,dz,out/'viewer.html',units)
    report=dict(synthetic=args.input is None,geometry_estimated=True,source=source,units=units,
                depth_ratio_scenarios=ratios,**info,off_plane_intensity_available=False)
    (out/'estimate.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Viewer:',out/'viewer.html')


if __name__=='__main__':
    main()

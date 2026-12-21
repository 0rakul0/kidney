"""Run the synthetic R1/R2 experiment without arguments or GPU."""
import json
from pathlib import Path
import numpy as np
from .volume import phantom, reconstruct, metrics
from .viewer import write_viewer


def main():
    out=Path('results/family_r_01')
    out.mkdir(parents=True,exist_ok=True)
    spacing=(1.5,1.,1.)
    y,v=phantom(spacing=spacing)
    # Simulated acquisition has a deliberate gap and unobserved extremities.
    indices=np.array([z for z in range(5,59,3) if not 26<=z<=37])
    z_mm=indices*spacing[0]
    report=dict(synthetic=True,clinical=False,test_access=False,ac_moe_inference=False,
                axes='zyx',shape=list(y.shape),spacing_mm=list(spacing),slice_z_mm=z_mm.tolist(),
                max_gap_mm=6.,seed=42,methods={})
    for method in ('nearest','sdf'):
        volume=reconstruct(y[indices],v[indices],z_mm,y.shape,spacing,method=method)
        report['methods'][method]=metrics(volume,y,v)
        if method=='sdf':
            np.savez_compressed(out/'volume.npz',labels=volume.labels,intensity=volume.intensity,
                label_status=volume.label_status,intensity_status=volume.intensity_status,spacing_mm=spacing,
                acquired_z_mm=z_mm)
            write_viewer(volume,out/'viewer.html')
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    for method,values in report['methods'].items():
        print(method,'cortex interpolated',values['cortex']['interpolated'])
    print('Viewer:',out/'viewer.html')


if __name__=='__main__':
    main()

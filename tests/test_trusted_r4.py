import hashlib
import json
import zipfile

import numpy as np
import pytest

from scripts import baixar_trusted as dl
from src.reconstruction import prepare_trusted as prep
from src.reconstruction.r4a_single import loft, observed_intensity


class Response:
    def __init__(self, payload, code, headers):
        self.payload, self.status_code, self.headers = payload, code, headers
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def raise_for_status(self): pass
    def iter_content(self, _): yield self.payload


class Session:
    def __init__(self, payload, honors_range=True):
        self.payload, self.honors_range, self.headers = payload, honors_range, []
    def get(self, _, headers, **kwargs):
        self.headers.append(headers)
        if 'Range' in headers and self.honors_range:
            start = int(headers['Range'].split('=')[1][:-1])
            return Response(self.payload[start:], 206, {'Content-Range': f'bytes {start}-{len(self.payload)-1}/{len(self.payload)}'})
        return Response(self.payload, 200, {})


@pytest.mark.parametrize('honors_range',[True,False])
def test_resume_or_safe_restart(tmp_path,honors_range):
    data=b'0123456789'*300
    spec=dict(name='data.zip',size=len(data),md5=hashlib.md5(data).hexdigest(),url='https://example.test/file')
    part=tmp_path/'data.zip.part'; part.write_bytes(data[:400])
    (tmp_path/'data.zip.part.json').write_text(json.dumps(spec))
    session=Session(data,honors_range)
    path=dl.checked_download(session,spec,tmp_path,attempts=1)
    assert path.read_bytes()==data and not part.exists()
    assert session.headers[0]['Range']=='bytes=400-'
    assert dl.checked_download(session,spec,tmp_path)==path


def test_bad_checksum_preserves_partial(tmp_path):
    data=b'abc'
    spec=dict(name='data.zip',size=len(data),md5='0'*32,url='https://example.test/file')
    with pytest.raises(ValueError,match='MD5'):
        dl.checked_download(Session(data),spec,tmp_path,attempts=1)
    assert (tmp_path/'data.zip.part').exists() and not (tmp_path/'data.zip').exists()


def test_selective_extraction_and_path_traversal(tmp_path):
    z=tmp_path/'data.zip'
    with zipfile.ZipFile(z,'w') as f:
        f.writestr('TRUSTED/US_DATA/US_images/263R_imgUS.nii.gz',b'image')
        f.writestr('TRUSTED/US_DATA/US_masks/GT_estimated_masksUS/263R_maskUS.nii.gz',b'mask')
        f.writestr('TRUSTED/CT_DATA/CT_images/263_imgCT.nii.gz',b'ct')
    out=tmp_path/'out'
    entries=dl.extract(z,out)
    assert len(entries)==2 and not (out/'CT_DATA').exists()
    assert entries==dl.extract(z,out)
    with zipfile.ZipFile(z,'a') as f: f.writestr('../evil.txt',b'x')
    with pytest.raises(ValueError,match='Unsafe'):
        dl.extract(z,out)


def test_loft_preserves_observed_and_no_offplane_intensity():
    yy,xx=np.indices((36,48)); m=((yy-18)/10)**2+((xx-24)/19)**2<=1
    a,info=loft(m,.5,(1.,1.),1.)
    mid=a.shape[0]//2
    assert np.array_equal(a[mid],m)
    assert np.array_equal(a,a[::-1]) and not a[0].any()
    b,v=observed_intensity(a,m,np.arange(m.size).reshape(m.shape),m.astype(np.uint8))
    assert np.all(b[:mid]==255) and np.all(b[mid+1:]==255)
    assert np.isnan(v[:mid]).all() and np.isnan(v[mid+1:]).all()
    assert (b[mid,m]==1).all() and np.array_equal(v[mid,m],np.arange(m.size).reshape(m.shape)[m])


def test_grouped_prior_and_physical_geometry():
    assert len(set(sum((list(f) for f in prep.FOLDS),[])))==39
    assert prep.patient_fold('263')==1 and prep.patient_fold('755')==4 and prep.patient_fold('861')==5
    rows=[dict(patient=str(i),split='train',touches_border=False,depth_to_major=.4) for i in range(5)]
    rows += [dict(patient='0',split='train',touches_border=False,depth_to_major=.6),
             dict(patient='v',split='val',touches_border=False,depth_to_major=1.4),dict(patient='t',split='test')]
    p=prep.fit_prior(rows)
    assert p['n_train_patients']==5 and p['depth_to_major_quantiles']['p50']==.4
    i,j,k=np.indices((32,32,48)); mask=((i-16)/6)**2+((j-16)/8)**2+((k-24)/16)**2<=1
    affine=np.diag([2.,1.,1.,1.]); info,c,axes=prep.mask_geometry(mask,affine)
    assert info['volume_mm3']==2*mask.sum() and not info['touches_border']
    assert info['minor_mm']<info['major_mm']
    truth=prep.canonical(mask,affine,c,axes)
    assert truth.shape==prep.GRID and truth[prep.GRID[0]//2].any()


class MetadataSession:
    def __init__(self, file):
        self.file = file
    def get(self, url, **kwargs):
        assert url == dl.API
        response = Response(b'', 200, {})
        response.json = lambda: {'id': 27981050, 'version': 1, 'files': [self.file]}
        return response


@pytest.mark.parametrize('field', ['download_url', 'downloadUrl'])
def test_figshare_metadata_download_url(field):
    url = 'https://ndownloader.figshare.com/files/123'
    file = dict(id=123, name='trusted.zip', size=1024, computed_md5='a'*32, is_link_only=False)
    file[field] = url
    spec = dl.metadata(MetadataSession(file))
    assert spec == dict(id=123, name='trusted.zip', size=1024, md5='a'*32, url=url, record=dl.PAGE)


@pytest.mark.parametrize('url', [None, '', 123, 'http://example.test/file', 'https:///file', 'https://user:pass@example.test/file'])
def test_figshare_metadata_invalid_download_url(url):
    file = dict(id=123, name='trusted.zip', size=1024, computed_md5='a'*32, download_url=url)
    with pytest.raises(ValueError, match='metadata|download_url'):
        dl.metadata(MetadataSession(file))


def test_figshare_metadata_link_only_rejected():
    file = dict(id=123, name='trusted.zip', size=1024, computed_md5='a'*32,
                download_url='https://example.test/file', is_link_only=True)
    with pytest.raises(ValueError, match='metadata'):
        dl.metadata(MetadataSession(file))

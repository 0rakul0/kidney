"""Download autorizado do TRUSTED (Figshare), com retomada e extracao seletiva."""
import argparse
import hashlib
import json
import re
import shutil
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1] / 'dataset_aumentado' / 'trusted'
API = 'https://api.figshare.com/v2/articles/27981050/versions/1'
PAGE = 'https://doi.org/10.6084/m9.figshare.27981050.v1'
IRCAD = 'https://www.ircad.fr/research-and-development/dataset-trusted/'
CHUNK = 4 * 1024 * 1024


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def metadata(session):
    r = session.get(API, timeout=(15, 60))
    r.raise_for_status()
    data = r.json()
    if int(data.get('id', -1)) != 27981050 or int(data.get('version', -1)) != 1:
        raise ValueError('Unexpected Figshare record/version')
    files = [f for f in data['files'] if f['name'].lower().endswith('.zip')]
    if len(files) != 1:
        raise ValueError('Expected one ZIP; inspect the official page before continuing')
    f = files[0]
    # Figshare API v2 uses snake_case; retain compatibility with camelCase metadata.
    url = f.get('download_url') or f.get('downloadUrl')
    if not isinstance(url, str) or not url.strip():
        raise ValueError('Figshare metadata has no download_url; inspect the official record')
    parsed = urlparse(url)
    md5 = (f.get('computed_md5') or f.get('supplied_md5') or '').lower()
    if (not re.fullmatch(r'[0-9a-f]{32}', md5) or int(f['size']) <= 0
            or Path(f['name']).name != f['name'] or '/' in f['name'] or '\\' in f['name']
            or parsed.scheme != 'https' or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or f.get('is_link_only', False)):
        raise ValueError('Invalid publisher file metadata')
    return dict(id=f['id'], name=f['name'], size=int(f['size']), md5=md5, url=url, record=PAGE)


def checked_download(session, spec, folder, attempts=5):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / spec['name']
    part = dest.with_name(dest.name + '.part')
    state = part.with_name(part.name + '.json')
    if dest.exists():
        if dest.stat().st_size != spec['size'] or digest(dest, 'md5') != spec['md5']:
            raise ValueError('Existing archive differs from publisher metadata; preserve/rename it')
        return dest
    if part.exists() and (not state.exists() or json.loads(state.read_text()) != spec):
        raise ValueError('Partial file provenance differs; preserve/rename it')
    save_json(state, spec)
    for attempt in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        if offset > spec['size']:
            raise ValueError('Partial file exceeds published size')
        if offset == spec['size']:
            break
        if shutil.disk_usage(folder).free < spec['size'] - offset + CHUNK:
            raise OSError('Insufficient free disk space for remaining download')
        try:
            headers = {'Accept-Encoding': 'identity'}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            with session.get(spec['url'], headers=headers, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
                    if not m or int(m[1]) != offset or int(m[3]) != spec['size'] or not offset <= int(m[2]) < spec['size']:
                        raise ValueError('Invalid range response')
                    mode = 'ab'
                elif r.status_code == 200:
                    # Server ignored Range: restart, never append an entire archive.
                    offset, mode = 0, 'wb'
                    if shutil.disk_usage(folder).free + (part.stat().st_size if part.exists() else 0) < spec['size'] + CHUNK:
                        raise OSError('Insufficient disk to restart download')
                else:
                    raise ValueError(f'Unexpected HTTP status {r.status_code}')
                if r.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                    raise ValueError('Unexpected content encoding')
                with part.open(mode) as f:
                    done, last = offset, 0
                    for chunk in r.iter_content(CHUNK):
                        if not chunk:
                            continue
                        if done + len(chunk) > spec['size']:
                            raise ValueError('Response larger than published archive')
                        f.write(chunk)
                        done += len(chunk)
                        if done - last >= 128 * 1024 * 1024 or done == spec['size']:
                            print(f'Download: {done/spec["size"]:.1%} ({done/2**30:.2f} GiB)', flush=True)
                            last = done
                if done == spec['size']:
                    break
        except requests.RequestException as e:
            print(f'Tentativa {attempt+1}/{attempts}: {type(e).__name__}', flush=True)
        if attempt + 1 < attempts:
            time.sleep(min(2**attempt, 30))
    if not part.exists() or part.stat().st_size != spec['size']:
        raise IOError('Download incompleto; execute novamente para retomar')
    if digest(part, 'md5') != spec['md5']:
        raise ValueError('MD5 mismatch; preserve/rename .part before retrying')
    part.replace(dest)
    state.unlink(missing_ok=True)
    return dest


def selected_members(z):
    """Keep US images and consensus masks; flatten to a known local layout."""
    selected = {}
    for info in z.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename.replace('\\', '/'))
        if p.is_absolute() or '..' in p.parts or any(':' in s for s in p.parts):
            raise ValueError('Unsafe ZIP member path')
        parts = [s.lower() for s in p.parts]
        if not p.name.lower().endswith(('.nii', '.nii.gz')) or 'us_data' not in parts:
            continue
        if 'us_images' in parts:
            rel = Path('US_images') / p.name
        elif 'us_masks' in parts and 'gt_estimated_masksus' in parts:
            rel = Path('US_masks') / 'GT_estimated_masksUS' / p.name
        else:
            continue
        # Prevent duplicate names including case-insensitive collisions on Windows.
        key = str(rel).replace('\\', '/').lower()
        if key in selected or ((info.external_attr >> 16) & 0o170000) == 0o120000:
            raise ValueError('Duplicate or symbolic-link member')
        selected[key] = (info, rel)
    if not any(k.startswith('us_images/') for k in selected) or not any(k.startswith('us_masks/') for k in selected):
        raise ValueError('Expected US image/consensus directories not found; inspect archive layout')
    return list(selected.values())


def crc32(path):
    crc = 0
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xffffffff


def extract(archive, root):
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    with zipfile.ZipFile(archive) as z:
        selected = selected_members(z)
        for info, rel in selected:
            dest = root / rel
            if dest.exists() and (not dest.is_file() or dest.stat().st_size != info.file_size or crc32(dest) != info.CRC):
                raise ValueError(f'Existing extracted file differs: {rel}')
        remaining = sum(info.file_size for info, rel in selected if not (root / rel).exists())
        if shutil.disk_usage(root).free < remaining + CHUNK:
            raise OSError('Insufficient disk space to extract US subset')
        for i, (info, rel) in enumerate(selected, 1):
            dest = root / rel
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + '.part')
                with z.open(info) as src, tmp.open('wb') as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
                if tmp.stat().st_size != info.file_size or crc32(tmp) != info.CRC:
                    raise ValueError(f'ZIP CRC mismatch: {rel}')
                tmp.replace(dest)
            entries.append(dict(path=rel.as_posix(), bytes=info.file_size, crc32=f'{info.CRC:08x}'))
            if i % 10 == 0 or i == len(selected):
                print(f'Extracao US: {i}/{len(selected)}', flush=True)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, help='ZIP oficial ja obtido apos cumprir o termo de uso')
    args = p.parse_args()
    print('TRUSTED: termo de uso assinado e enviado antes de obter/utilizar os dados.')
    print(IRCAD, PAGE, sep='\n')
    if input('Ja cumpriu o termo de uso dos autores? Digite AUTORIZADO: ').strip() != 'AUTORIZADO':
        print('Nenhum download iniciado. Consulte os autores para obter o termo.')
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        if args.archive is not None:
            archive = args.archive.resolve(strict=True)
            try:
                spec = metadata(session)
            except (requests.RequestException, ValueError, KeyError) as e:
                print('Metadados oficiais indisponiveis; ZIP local sera conferido por CRC, sem autenticacao do publicador.')
                spec = None
            if spec and (archive.stat().st_size != spec['size'] or digest(archive, 'md5') != spec['md5']):
                raise ValueError('ZIP local nao corresponde ao arquivo oficial v1')
        else:
            spec = metadata(session)
            print(f'Pacote oficial: {spec["size"]/2**30:.2f} GiB')
            archive = checked_download(session, spec, ROOT / 'archives')
    entries = extract(archive, ROOT / 'data')
    save_json(ROOT / 'download_manifest.json', dict(record=PAGE, publisher_verified=spec is not None,
        publisher=spec, archive_sha256=digest(archive), extracted=entries, scope='US images + STAPLE consensus masks'))
    print('Manifesto:', ROOT / 'download_manifest.json')


if __name__ == '__main__':
    main()

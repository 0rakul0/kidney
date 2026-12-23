"""Local validation and aggregate-only handoff for G6h.3a, H3b and H4a.1.

This module orchestrates existing experiments; it does not train or promote a model.
The default command runs the two CPU analyses first, then the exact CUDA replay.
"""
import argparse
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[3]
STAGES = ('quality', 'profile', 'capsule')
SPEC = {
    'quality': dict(stage='H3b', output='results/family_h_06',
                    files=('overlap_summary.csv', 'overlap_contrasts.csv')),
    'profile': dict(stage='H4a.1', output='results/family_h_08',
                    files=('matched_summary.csv', 'contrasts.csv', 'coverage.csv',
                           'feature_coverage.csv', 'feature_dictionary.csv')),
    'capsule': dict(stage='G6h.3a', output='results/family_g_13',
                    files=('summary.csv', 'contrasts.csv', 'addition_summary.csv')),
}
MODELS = ['G3b', 'G6g_none', 'G6g_mean', 'G6g_individual']
CAP_MODELS = ['native04', 'band_only', 'prob_035', 'prob_030']
SUCCESS = {'completed', 'verified'}
DEPENDENCIES = ('numpy', 'scipy', 'cv2', 'torch', 'torchvision', 'tqdm')
SOURCE_SEAL_FIELDS = {'H2b': 'h2b_seal_sha256', 'H3a': 'h3a_seal_sha256', 'H3b': 'h3b_seal_sha256'}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def safe_member(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name:
        raise ValueError('Invalid archive member: ' + repr(name))
    p = PurePosixPath(name)
    if p.is_absolute() or any(part in ('', '.', '..') for part in name.split('/')):
        raise ValueError('Unsafe archive member: ' + name)
    return p


def no_link(path):
    """Reject links/junctions along an existing path before traversing its contents."""
    p = Path(path)
    for item in (p, *p.parents):
        if item.is_symlink() or (hasattr(item, 'is_junction') and item.is_junction()):
            raise ValueError('Linked archive path is not supported: ' + str(item))


def sealed_files(folder):
    """Verify the complete local result, never a selection of files from .building."""
    folder = Path(folder)
    no_link(folder)
    if folder.name.endswith('.building') or not folder.is_dir():
        raise ValueError('Not a completed result folder: ' + str(folder))
    marker = folder / 'complete.json'
    no_link(marker)
    manifest = load(marker).get('sha256')
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Missing or empty result seal: ' + str(marker))
    for name, sha in manifest.items():
        safe_member(name)
        if name == 'complete.json' or not isinstance(sha, str) or len(sha) != 64:
            raise ValueError('Invalid result seal entry: ' + name)
    actual = set()
    # os.walk does not follow directory symlinks; reject them, including file links.
    for parent, dirs, files in os.walk(folder, followlinks=False):
        for name in dirs + files:
            no_link(Path(parent) / name)
        actual.update((Path(parent) / name).relative_to(folder).as_posix() for name in files
                      if Path(parent) / name != marker)
    if set(manifest) != actual:
        raise ValueError('Missing or additional files in sealed result: ' + str(folder))
    for name, sha in manifest.items():
        if digest(folder / name) != sha:
            raise ValueError('Changed sealed result: ' + str(folder / name))
    return manifest, digest(marker)


def verify_stage(root, stage, provenance=None, source_seals=None):
    """Output and producer-code verification. Archive/source replay is a separate step."""
    root = Path(root); spec = SPEC[stage]; folder = root / spec['output']
    files, seal = sealed_files(folder)
    p = load(folder / 'protocol.json')
    expected_models = CAP_MODELS if stage == 'capsule' else MODELS
    expected = dict(stage=spec['stage'], test_access=False, exploratory=True,
                    validation_images=50, paired_images=49, seeds=[42, 123, 2026],
                    models=expected_models, prior_test_exposure=True)
    if any(p.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected stage/cohort in ' + str(folder / 'protocol.json'))
    if provenance is not None:
        common = {k: v for k, v in provenance.items() if k != 'code_sha256'}
        if any(p.get(k) != v for k, v in common.items()):
            raise ValueError('Current source provenance differs: ' + spec['stage'])
        if any(p.get('code_sha256', {}).get(k) != v for k, v in provenance['code_sha256'].items()):
            raise ValueError('Current source code differs: ' + spec['stage'])
    if any(p.get(key) != sha for key, sha in (source_seals or {}).items()):
        raise ValueError('Current supporting-stage seal differs: ' + spec['stage'])
    code = p.get('code_sha256')
    if not isinstance(code, dict) or not code:
        raise ValueError('Missing producer code fingerprints')
    for group in (code, p.get('capsule_code_sha256', {})):
        for name, sha in group.items():
            safe_member(name)
            if PurePosixPath(name).name != name:
                raise ValueError('Expected a producer module basename')
            path = root / 'src/segmentation/experiments' / name
            no_link(path)
            if digest(path) != sha:
                raise ValueError('Changed producer code: ' + name)
    missing = set(spec['files']) | {'protocol.json'}
    if not missing.issubset(files):
        raise ValueError('Required aggregate missing: ' + spec['stage'])
    if stage == 'capsule' and provenance is not None:
        native = root / 'results/native_capsule_04'
        raw = root / 'results/native_capsule_01'
        if (p.get('capsule_protocol_sha256') != digest(native / 'protocol.json')
                or p.get('raw_protocol_sha256') != digest(raw / 'protocol.json')):
            raise ValueError('Changed capsule source protocol')
        expected_weights = {str(k): digest(native / f'fold_{k}.pth') for k in range(3)}
        if p.get('capsule_weights_sha256') != expected_weights:
            raise ValueError('Changed capsule checkpoints')
        if any(digest(raw / f'fold_{k}.pth') != expected_weights[str(k)] for k in range(3)):
            raise ValueError('Raw and guarded capsule checkpoints differ')
    return dict(folder=str(folder), stage=spec['stage'], source_seal_sha256=seal,
                file_sha256=files, validation='complete local output and producer code',
                input_seals={key: p[key] for key in SOURCE_SEAL_FIELDS.values() if key in p})


def inspect_environment():
    result = dict(python=sys.version.split()[0], executable=sys.executable,
                  platform=platform.platform(), packages={}, cuda_available=False)
    imported = {}
    for name in DEPENDENCIES:
        try:
            module = importlib.import_module(name); imported[name] = module
            result['packages'][name] = dict(status='ok', version=str(getattr(module, '__version__', 'unknown')))
        except Exception as exc:
            result['packages'][name] = dict(status='unavailable', error=f'{type(exc).__name__}: {exc}')
    torch = imported.get('torch')
    if torch is not None:
        try:
            result['cuda_available'] = bool(torch.cuda.is_available())
            result['torch_cuda_build'] = torch.version.cuda
            if result['cuda_available']:
                result['gpu_name'] = torch.cuda.get_device_name(0)
        except Exception as exc:
            result['cuda_error'] = f'{type(exc).__name__}: {exc}'
    return result


def input_paths(stages):
    """Only declared development-result anchors; never traverse a dataset or test split."""
    paths = {
        'common': [
            'results/native_capsule_04/protocol.json', 'results/native_capsule_04/folds.csv',
            'results/native_capsule_04/val', 'results/family_h_01/protocol.json',
            'results/family_h_01/sources.csv', 'results/family_h_02/protocol.json',
            'results/family_h_02/features.csv', 'results/family_h_02/sources.csv',
            'results/family_g_10/context/complete.json',
        ]
    }
    for seed in (42, 123, 2026):
        base = f'results/family_g_03/G3b_F8_k3_deform_a0.5_s{seed}'
        paths['common'].extend(f'{base}/{name}' for name in ('protocol.json', 'summary.json', 'annotations.csv', 'best.pth', 'masks'))
        paths['common'].extend(f'results/family_g_10/{model}_s{seed}/complete.json' for model in MODELS[1:])
    if 'quality' in stages:
        paths['quality'] = ['results/family_h_05/complete.json', 'results/family_h_05/protocol.json']
    if 'profile' in stages:
        paths['profile'] = ['results/family_h_04/complete.json', 'results/family_h_04/features.csv',
                            'results/family_h_05/complete.json', 'results/family_h_05/regions.csv']
        if 'quality' not in stages:
            paths['profile'].extend(['results/family_h_06/complete.json', 'results/family_h_06/quality.csv',
                                     'results/family_h_06/regional_overlap.csv'])
    if 'capsule' in stages:
        paths['capsule'] = ['results/native_capsule_01/protocol.json', 'results/native_capsule_01/val']
        paths['capsule'].extend(f'results/native_capsule_{version:02d}/fold_{k}.pth' for version in (1, 4) for k in range(3))
    return paths


def inspect_inputs(root, stages):
    checks = []
    for group, paths in input_paths(stages).items():
        for relative in paths:
            path = Path(root) / relative
            try:
                no_link(path)
                status = 'ok' if path.exists() else 'missing'
                checks.append(dict(group=group, path=relative, status=status))
            except ValueError as exc:
                checks.append(dict(group=group, path=relative, status='invalid', error=str(exc)))
    return checks


def execute_plan(root, stages, functions, verifier, cuda_available, mode='run', blockers=None):
    """Sequential dependencies, explicit partial success, and no deletion of partial work."""
    outcomes = []; by_stage = {}; blockers = blockers or {}
    for stage in stages:
        spec = SPEC[stage]; out = Path(root) / spec['output']
        row = dict(name=stage, stage=spec['stage'], output=spec['output'], started_at=stamp())
        start = time.perf_counter()
        try:
            if blockers.get('common') or blockers.get(stage):
                issues = blockers.get('common', []) + blockers.get(stage, [])
                row.update(status='blocked_inputs', issues=issues,
                           message=f'{len(issues)} pré-requisitos pendentes. Consulte preflight.json nesta rodada.')
            elif mode != 'collect' and stage == 'profile' and 'quality' in stages and by_stage.get('quality') not in SUCCESS | {'ready'}:
                row.update(status='blocked_dependency', message='H3b precisa concluir ou ser verificado antes de H4a.1.')
            elif out.with_name(out.name + '.building').exists():
                row.update(status='incomplete_output', message='Pasta .building preservada. Confira se há outra execução ativa; após encerrá-la, preserve/renomeie a pasta parcial antes de repetir.')
            elif mode == 'collect':
                if out.exists():
                    info = verifier(stage); row.update(status='verified', source_seal_sha256=info['source_seal_sha256'])
                else:
                    row.update(status='missing_output', message='Resultado completo ainda não disponível.')
            elif stage == 'capsule' and not cuda_available:
                if out.exists():
                    info = verifier(stage); row.update(status='verified', source_seal_sha256=info['source_seal_sha256'],
                                                       message='Resultado existente verificado; nenhum replay CUDA novo foi executado.')
                else:
                    row.update(status='pending_cuda', message='CUDA indisponível. As etapas CPU permanecem independentes.')
            elif mode == 'check':
                if out.exists():
                    info = verifier(stage); row.update(status='verified', source_seal_sha256=info['source_seal_sha256'])
                else:
                    row.update(status='ready', message='Pré-requisitos disponíveis; a execução científica ainda não ocorreu.')
            else:
                existed = out.exists()
                # Verify old outputs before asking the original producer to compare its protocol.
                if existed: verifier(stage)
                functions[stage]()
                info = verifier(stage)
                row.update(status='verified' if existed else 'completed', source_seal_sha256=info['source_seal_sha256'])
        except Exception as exc:
            row.update(status='failed', error_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        row.update(finished_at=stamp(), seconds=round(time.perf_counter() - start, 3))
        outcomes.append(row); by_stage[stage] = row['status']
        print(f"{spec['stage']}: {row['status']}" + (' - ' + row['message'] if row.get('message') else ''), flush=True)
    return outcomes


def overall_status(outcomes, mode):
    values = {r['status'] for r in outcomes}
    if values and values <= SUCCESS: return 'verified' if mode == 'collect' else 'completed'
    if mode == 'check' and values and values <= SUCCESS | {'ready'}: return 'ready'
    if values & (SUCCESS | {'ready'}): return 'partial'
    return 'failed' if 'failed' in values else 'blocked'


def make_bundle(root, target, stages, report, preflight, verifier):
    """Export a fixed aggregate allowlist, with a seal specific to this reduced bundle."""
    target = Path(target)
    if target.exists() or target.with_suffix(target.suffix + '.building').exists():
        raise FileExistsError('Bundle already exists: ' + str(target))
    payload = {}
    sources = []
    verified = {}
    for stage in stages:
        info = verifier(stage); spec = SPEC[stage]; folder = Path(root) / spec['output']
        verified[stage] = info
        for name in (*spec['files'], 'protocol.json'):
            data = (folder / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != info['file_sha256'][name]:
                raise ValueError('Source changed while collecting: ' + str(folder / name))
            payload[spec['stage'] + '/' + name] = data
        source = dict(stage=spec['stage'], output=spec['output'], source_seal_sha256=info['source_seal_sha256'],
                      validation=info['validation'])
        if stage == 'capsule':
            source['analysis_unit'] = 'one capsule prediction per image, technical seed 0; A1 and A2 analyzed separately'
            source['legacy_protocol_seeds'] = '42/123/2026 describe the upstream intrarenal archive, not three capsule replicas'
        sources.append(source)
    if 'quality' in verified and 'profile' in verified:
        quality_inputs = verified['quality']['input_seals']
        profile_inputs = verified['profile']['input_seals']
        if profile_inputs.get('h3b_seal_sha256') != verified['quality']['source_seal_sha256']:
            raise ValueError('H4a.1 references a different H3b result; refusing an inconsistent bundle')
        if any(quality_inputs[key] != profile_inputs[key] for key in quality_inputs.keys() & profile_inputs.keys()):
            raise ValueError('H3b and H4a.1 reference different supporting stages')
    encode = lambda value: json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    payload['run_report.json'] = encode(report)
    payload['preflight.json'] = encode(preflight)
    manifest = dict(schema=1, created_at=stamp(), sources=sources,
                    scope='aggregate subset; original full seals are not bundle manifests',
                    excludes='images, masks, checkpoints, caches and per-image tables',
                    files={name:dict(sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)) for name,data in payload.items()})
    temporary = target.with_suffix(target.suffix + '.building')
    with ZipFile(temporary, 'x', ZIP_DEFLATED) as z:
        for name, data in payload.items(): z.writestr(name, data)
        z.writestr('bundle_manifest.json', encode(manifest))
    verify_bundle(temporary)
    temporary.rename(target)
    return dict(path=str(target), sha256=digest(target), stages=[SPEC[s]['stage'] for s in stages], files=len(payload))


def verify_bundle(path):
    with ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)): raise ValueError('Duplicate bundle member')
        for name in names: safe_member(name)
        manifest = json.loads(z.read('bundle_manifest.json'))
        if set(names) != set(manifest['files']) | {'bundle_manifest.json'}:
            raise ValueError('Bundle membership differs from its manifest')
        for name, item in manifest['files'].items():
            data = z.read(name)
            if len(data) != item['size_bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Changed bundle member: ' + name)
    return manifest


class Tee:
    def __init__(self, original, log): self.original, self.log = original, log
    def write(self, text):
        self.original.write(text); self.log.write(text); self.log.flush()
        return len(text)
    def flush(self): self.original.flush(); self.log.flush()


def run(root, stages, mode, report_dir):
    root = Path(root); report_dir = Path(report_dir)
    report = dict(schema=1, started_at=stamp(), mode=mode, requested_stages=list(stages),
                  runner_sha256=digest(Path(__file__)), test_pixels_read=False,
                  source_validation='not run', model_promotion=False)
    preflight = dict(created_at=stamp(), inputs=[], environment=None, archive=None)
    blockers = {}; callbacks = {}; provenance = None; source_seals = {}
    cuda = False
    if mode != 'collect':
        preflight['environment'] = inspect_environment()
        cuda = preflight['environment']['cuda_available']
        preflight['inputs'] = inspect_inputs(root, stages)
        for row in preflight['inputs']:
            if row['status'] != 'ok': blockers.setdefault(row['group'], []).append(row['path'] + ': ' + row['status'])
        for name, info in preflight['environment']['packages'].items():
            if info['status'] != 'ok': blockers.setdefault('common', []).append('Dependência ' + name + ': ' + info['error'])
        if not blockers.get('common'):
            try:
                from . import cortical_next_audit as previous
                from . import cortical_quality_audit as original
                from . import cortical_profile_audit as corrected
                archive = previous.Archive(); provenance = archive.provenance
                # Only Archive.cases is used: validation pixels, never test inference.
                names = set(); exams = set(); paired = 0
                for name, exam, image, cap, maps, readers in archive.cases():
                    names.add(name); exams.add(exam); paired += int(len(readers) == 2)
                preflight['archive'] = dict(status='verified', validation_images=len(names), validation_exams=len(exams), paired_images=paired,
                    manual_capsules='H4a.1 replays the H3b scalar outputs and records current manual-capsule fingerprints',
                    provenance=provenance)
                report['source_validation'] = 'Archive metadata, seals and current validation images/labels/predictions'
                callbacks = {'quality':lambda:original.quality(archive, original.OUT['quality']),
                             'profile':lambda:corrected.profile(archive, corrected.OUT),
                             'capsule':lambda:original.capsule(archive, original.OUT['capsule'])}
                preflight['supporting_stages'] = []
                support = {'quality':[(previous.OUT['h3'], 'H3a')],
                           'profile':[(previous.OUT['h2b'], 'H2b'), (previous.OUT['h3'], 'H3a')]}
                if 'quality' not in stages:
                    support['profile'].append((original.OUT['quality'], 'H3b'))
                for stage in stages:
                    if blockers.get(stage): continue
                    for folder, source_stage in support.get(stage, []):
                        try:
                            no_link(root / folder)
                            sealed_files(root / folder)
                            seal, _ = original.verified_previous(archive, folder, source_stage)
                            source_seals.setdefault(stage, {})[SOURCE_SEAL_FIELDS[source_stage]] = seal
                            preflight['supporting_stages'].append(dict(consumer=stage, stage=source_stage, status='verified', seal_sha256=seal))
                        except Exception as exc:
                            blockers.setdefault(stage, []).append(source_stage + ': ' + str(exc))
                            preflight['supporting_stages'].append(dict(consumer=stage, stage=source_stage, status='failed', error=str(exc)))
                if 'capsule' in stages and not blockers.get('capsule'):
                    try:
                        native = root / 'results/native_capsule_04'
                        raw = root / 'results/native_capsule_01'
                        config = load(native / 'protocol.json')
                        code_root = root / 'src/segmentation/experiments'
                        if (config.get('sha256', {}).get('native_capsule.py') != digest(code_root / 'native_capsule.py')
                                or config.get('recovery_sha256') != digest(code_root / 'recover_native_capsule.py')
                                or config.get('threshold') != .4 or config.get('tta') != 'horizontal'
                                or config.get('guard') != 'retain original if >=1% of image and candidate >2x original area'):
                            raise ValueError('Cápsula: protocolo ou código de origem diferente.')
                        if any(digest(native / f'fold_{k}.pth') != digest(raw / f'fold_{k}.pth') for k in range(3)):
                            raise ValueError('Cápsula: pesos brutos e protegidos diferentes.')
                        for row in archive.rows:
                            path = raw / 'val' / row['filename']
                            no_link(path)
                            if not path.is_file(): raise FileNotFoundError('Máscara bruta de validação ausente: ' + row['filename'])
                        preflight['capsule_sources'] = dict(status='verified', replay='not performed by preflight')
                    except Exception as exc:
                        blockers.setdefault('capsule', []).append(str(exc))
                        preflight['capsule_sources'] = dict(status='failed', error=str(exc))
            except Exception as exc:
                preflight['archive'] = dict(status='failed', error_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
                blockers.setdefault('common', []).append('Arquivo de desenvolvimento: ' + str(exc))
    else:
        report['source_validation'] = 'sealed outputs and current producer code only; source dataset and CUDA not replayed'
    write_json(report_dir / 'preflight.json', preflight)
    def verifier(stage):
        expected_seals = None
        if mode != 'collect' and provenance is not None:
            expected_seals = dict(source_seals.get(stage, {}))
            # H3b may have been produced earlier in this plan, after preflight.
            if stage == 'profile':
                _, quality_seal = sealed_files(root / SPEC['quality']['output'])
                expected_seals['h3b_seal_sha256'] = quality_seal
        return verify_stage(root, stage, provenance, expected_seals)
    report['stages'] = execute_plan(root, stages, callbacks, verifier, cuda, mode, blockers)
    report['status'] = overall_status(report['stages'], mode)
    report['finished_at'] = stamp()
    report['collection'] = dict(status='not_requested' if mode == 'check' else 'pending')
    write_json(report_dir / 'run_report.json', report)
    ready = [r['name'] for r in report['stages'] if r['status'] in SUCCESS]
    if mode != 'check' and ready:
        try:
            # The embedded report declares the intended bundle without a self-referential ZIP hash.
            bundle_report = dict(report, collection=dict(status='aggregate_snapshot', stages=ready))
            info = make_bundle(root, report_dir / 'cortical_validation_bundle.zip', ready, bundle_report, preflight, verifier)
            report['collection'] = dict(status='completed', **info)
        except Exception as exc:
            report['collection'] = dict(status='failed', error_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
    elif mode != 'check':
        report['collection'] = dict(status='no_complete_stages')
    write_json(report_dir / 'run_report.json', report)
    print('\nSituação da rodada:', report['status'], flush=True)
    print('Diagnóstico:', report_dir / 'run_report.json', flush=True)
    if report['collection']['status'] == 'completed': print('Pacote de agregados:', report['collection']['path'], flush=True)
    elif mode != 'check': print('Coleta:', report['collection']['status'], flush=True)
    success = report['status'] in {'completed', 'verified', 'ready'} and report['collection']['status'] != 'failed'
    return report, 0 if success else 2


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage', choices=('all', 'cpu', *STAGES), default='all')
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='Confere dependências, fontes de validação e selos; não executa análises.')
    mode.add_argument('--collect-only', action='store_true', help='Verifica e reúne resultados completos; não requer dataset nem CUDA.')
    args = cli.parse_args(argv)
    stages = STAGES if args.stage == 'all' else STAGES[:2] if args.stage == 'cpu' else (args.stage,)
    selected_mode = 'check' if args.check_only else 'collect' if args.collect_only else 'run'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    report_dir = ROOT / 'results/cortical_validation' / run_id
    no_link(report_dir)
    report_dir.mkdir(parents=True, exist_ok=False)
    old_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        with (report_dir / 'execution.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                print('Validação cortical: H3b, H4a.1 e G6h.3a | modo', selected_mode, flush=True)
                _, code = run(ROOT, stages, selected_mode, report_dir)
        return code
    finally:
        os.chdir(old_cwd)


if __name__ == '__main__':
    raise SystemExit(main())

"""Windows-friendly execution and aggregate collection for G6h.3b.

Collection is standard-library only. A completed result is never overwritten;
the scientific producer is imported only when a new run or preflight needs it.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from . import cortical_validation as common


ROOT = Path(__file__).resolve().parents[3]
STAGE = 'G6h.3b'
OUTPUT = Path('results/family_g_14')
INNER_MODELS = ('G3b', 'G6g_none', 'G6g_mean', 'G6g_individual')
CAPSULE_MODELS = ('native04', 'prob_035', 'prob_030', 'band_only')
SEEDS = (42, 123, 2026)
SOURCE_STAGES = {'G6h.3a': 'capsule', 'H4a.1': 'profile'}
AGGREGATE_FILES = (
    'overlap_summary.csv', 'overlap_contrasts.csv', 'matched_summary.csv',
    'contrasts.csv', 'coverage.csv', 'feature_coverage.csv',
    'feature_dictionary.csv', 'change_summary.csv', 'change_contrasts.csv',
    'replay_summary.csv',
)
SUCCESS = {'completed', 'verified', 'ready'}


def _fingerprints(root, values, basenames):
    if not isinstance(values, dict) or not values:
        raise ValueError('Missing producer code fingerprints')
    for name, expected in values.items():
        member = common.safe_member(name)
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError('Invalid producer fingerprint: ' + name)
        if basenames:
            if member.name != name:
                raise ValueError('Expected producer module basename: ' + name)
            path = Path(root) / 'src/segmentation/experiments' / name
        else:
            if member.parts[0] != 'src' or member.suffix != '.py':
                raise ValueError('Expected source Python path: ' + name)
            path = Path(root).joinpath(*member.parts)
        common.no_link(path)
        if common.digest(path) != expected:
            raise ValueError('Changed producer code: ' + name)


def _replay_summary(path):
    """A result only closes after every frozen native04 prediction replays."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    expected = {(model, seed) for model in INNER_MODELS for seed in SEEDS}
    seen = set()
    for row in rows:
        key = row['model'], int(row['seed'])
        if key in seen or key not in expected:
            raise ValueError('Unexpected native04 replay cohort')
        seen.add(key)
        if int(row['n_images']) != 50 or int(row['exact_matches']) != 50:
            raise ValueError('Incomplete exact native04 replay')
        if int(row['profile_rows']) != 50 or int(row['profile_matches']) != 50:
            raise ValueError('Incomplete native04 profile replay')
    if seen != expected:
        raise ValueError('Incomplete native04 replay summary')


def verify_output(root, out=None, expected_protocol=None):
    """Check the full local seal, producer bytes, replay gate and source lineage.

    This reads existing outputs and source results. It does not import NumPy,
    PyTorch, image readers or the experiment producer, and never runs inference.
    """
    root = Path(root)
    folder = Path(out) if out is not None else root / OUTPUT
    if not folder.is_absolute():
        folder = root / folder
    files, seal = common.sealed_files(folder)
    protocol = common.load(folder / 'protocol.json')
    required = dict(stage=STAGE, test_access=False, exploratory=True,
                    prior_test_exposure=True, model_promotion=False,
                    validation_images=50, paired_images=49, seeds=list(SEEDS))
    if any(protocol.get(key) != value for key, value in required.items()):
        raise ValueError('Unexpected G6h.3b stage/cohort')
    for field, values in (('inner_models', INNER_MODELS),
                          ('capsule_models', CAPSULE_MODELS)):
        actual = protocol.get(field)
        if not isinstance(actual, list) or len(actual) != len(values) or set(actual) != set(values):
            raise ValueError('Unexpected G6h.3b ' + field)
    models = protocol.get('models')
    expected_models = {model + '__' + capsule for model in INNER_MODELS for capsule in CAPSULE_MODELS}
    if not isinstance(models, list) or len(models) != len(expected_models) or set(models) != expected_models:
        raise ValueError('Unexpected G6h.3b model/capsule product')
    if expected_protocol is not None and protocol != expected_protocol:
        raise ValueError('Current source protocol differs from the completed G6h.3b result')
    _fingerprints(root, protocol.get('code_sha256'), True)
    _fingerprints(root, protocol.get('inference_code_sha256'), False)
    if not (set(AGGREGATE_FILES) | {'protocol.json'}).issubset(files):
        raise ValueError('Required G6h.3b aggregate missing')
    _replay_summary(folder / 'replay_summary.csv')
    source_seals = protocol.get('source_seals')
    if not isinstance(source_seals, dict) or set(source_seals) != set(SOURCE_STAGES):
        raise ValueError('Missing G6h.3a/H4a.1 source lineage')
    sources = {}
    for label, stage in SOURCE_STAGES.items():
        info = common.verify_stage(root, stage)
        if source_seals[label] != info['source_seal_sha256']:
            raise ValueError('Changed supporting-stage seal: ' + label)
        source_protocol = common.load(Path(info['folder']) / 'protocol.json')
        for key in ('h1a_sha256', 'h1b_sha256', 'source_sha256'):
            if key not in source_protocol or protocol.get(key) != source_protocol[key]:
                raise ValueError('Source provenance mismatch: ' + label + ' / ' + key)
        sources[label] = info
    return dict(folder=str(folder), stage=STAGE, source_seal_sha256=seal,
                file_sha256=files, source_seals=source_seals, sources=sources,
                validation='sealed outputs, producer code, source lineage and recorded exact native04 replay; no fresh CUDA replay')


def inspect_inputs(root):
    """Inspect declared development anchors without reading test pixels."""
    paths = set()
    for group in common.input_paths(('profile',)).values():
        paths.update(group)
    for stage in SOURCE_STAGES.values():
        folder = common.SPEC[stage]['output']
        paths.update(folder + '/' + name for name in ('protocol.json', 'complete.json'))
    paths.add('results/family_g_13/masks')
    paths.add('results/family_h_08/profile.csv')
    checks = []
    for relative in sorted(paths):
        path = Path(root) / relative
        try:
            common.no_link(path)
            checks.append(dict(path=relative, status='ok' if path.exists() else 'missing'))
        except ValueError as exc:
            checks.append(dict(path=relative, status='invalid', error=str(exc)))
    return checks


def execute_plan(root, mode, producer=None, context=None, cuda_available=False,
                 blockers=(), verifier=verify_output):
    """State transitions are separate from scientific imports for synthetic tests."""
    if mode not in ('run', 'check', 'collect'):
        raise ValueError('Unknown execution mode')
    out = Path(root) / OUTPUT
    row = dict(name='propagation', stage=STAGE, output=OUTPUT.as_posix(),
               started_at=common.stamp())
    start = time.perf_counter()
    try:
        if out.with_name(out.name + '.building').exists():
            row.update(status='incomplete_output', message='Pasta .building preservada. Confira se outra execução está ativa; após encerrá-la, preserve ou renomeie a pasta parcial antes de repetir.')
        elif out.exists():
            expected = context.protocol if context is not None else None
            info = verifier(root, out, expected)
            row.update(status='verified', source_seal_sha256=info['source_seal_sha256'],
                       message='Resultado completo existente verificado; nenhuma nova inferência CUDA foi executada.')
        elif mode == 'collect':
            row.update(status='missing_output', message='Resultado completo G6h.3b ainda não disponível.')
        elif blockers:
            row.update(status='blocked_inputs', issues=list(blockers),
                       message='Pré-requisitos pendentes. Consulte preflight.json nesta rodada.')
        elif not cuda_available:
            row.update(status='pending_cuda', message='CUDA necessária para reproduzir native04 e inferir as cápsulas candidatas.')
        elif mode == 'check':
            row.update(status='ready', message='Fontes e pré-requisitos conferidos; a inferência científica ainda não ocorreu.')
        else:
            if producer is None or context is None:
                raise ValueError('Scientific producer/context missing')
            producer.propagate(context, out=out)
            info = verifier(root, out, context.protocol)
            row.update(status='completed', source_seal_sha256=info['source_seal_sha256'])
    except Exception as exc:
        row.update(status='failed', error_type=type(exc).__name__, message=str(exc),
                   traceback=traceback.format_exc())
    row.update(finished_at=common.stamp(), seconds=round(time.perf_counter() - start, 3))
    print(STAGE + ': ' + row['status'] + (' - ' + row['message'] if row.get('message') else ''), flush=True)
    return row


def make_bundle(root, target, report, preflight, verifier=verify_output):
    """Only fixed aggregates/protocols enter the shareable bundle."""
    target = Path(target)
    temporary = target.with_suffix(target.suffix + '.building')
    common.no_link(target)
    if target.exists() or temporary.exists():
        raise FileExistsError('Bundle already exists: ' + str(target))
    info = verifier(root)
    folder = Path(info['folder'])
    payload = {}
    for name in (*AGGREGATE_FILES, 'protocol.json'):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != info['file_sha256'][name]:
            raise ValueError('Output changed while collecting: ' + name)
        payload[STAGE + '/' + name] = data
    for label, source in info['sources'].items():
        data = (Path(source['folder']) / 'protocol.json').read_bytes()
        if hashlib.sha256(data).hexdigest() != source['file_sha256']['protocol.json']:
            raise ValueError('Source changed while collecting: ' + label)
        payload['sources/' + label + '/protocol.json'] = data
    encode = lambda value: json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')
    payload['run_report.json'] = encode(report)
    payload['preflight.json'] = encode(preflight)
    # Detect a resealed source/output or code replacement during collection.
    after = verifier(root)
    if (after['source_seal_sha256'] != info['source_seal_sha256']
            or after['source_seals'] != info['source_seals']):
        raise ValueError('Source lineage changed while collecting')
    manifest = dict(schema=1, created_at=common.stamp(), stage=STAGE,
        source_seal_sha256=info['source_seal_sha256'], source_seals=info['source_seals'],
        scope='aggregate subset; source full seals are not bundle manifests',
        excludes='images, masks, checkpoints, caches and per-image tables',
        source_validation=info['validation'],
        files={name:dict(sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
               for name, data in payload.items()})
    with ZipFile(temporary, 'x', ZIP_DEFLATED) as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
        archive.writestr('bundle_manifest.json', encode(manifest))
    common.verify_bundle(temporary)
    temporary.rename(target)
    return dict(path=str(target), sha256=common.digest(target), files=len(payload), stage=STAGE)


def run(root, mode, report_dir):
    root, report_dir = Path(root), Path(report_dir)
    report = dict(schema=1, started_at=common.stamp(), stage=STAGE, mode=mode,
                  runner_sha256=common.digest(Path(__file__)), test_pixels_read=False,
                  model_promotion=False, source_validation='not run')
    preflight = dict(created_at=common.stamp(), inputs=[], environment=None, archive=None)
    producer = context = None
    blockers = []
    cuda = False
    out = root / OUTPUT
    # A completed or interrupted output is handled before any scientific imports.
    has_output = out.exists() or out.with_name(out.name + '.building').exists()
    if mode != 'collect' and not has_output:
        preflight['environment'] = common.inspect_environment()
        cuda = preflight['environment']['cuda_available']
        preflight['inputs'] = inspect_inputs(root)
        blockers.extend(row['path'] + ': ' + row['status'] for row in preflight['inputs'] if row['status'] != 'ok')
        blockers.extend('Dependência ' + name + ': ' + entry.get('error', 'indisponível')
                        for name, entry in preflight['environment']['packages'].items()
                        if entry['status'] != 'ok')
        if not blockers:
            try:
                producer = importlib.import_module('.capsule_propagation_audit', __package__)
                context = producer.prepare()
                preflight['archive'] = dict(status='verified', protocol=context.protocol,
                                            inference='not performed by preflight')
                report['source_validation'] = 'current development sources, source seals and frozen inference inputs; CUDA replay required during production'
            except Exception as exc:
                preflight['archive'] = dict(status='failed', error_type=type(exc).__name__,
                                            message=str(exc), traceback=traceback.format_exc())
                blockers.append('Fontes da propagação: ' + str(exc))
    else:
        report['source_validation'] = 'sealed outputs, current producer code and supporting-stage lineage only; dataset and CUDA not replayed'
    common.write_json(report_dir / 'preflight.json', preflight)
    cleanup_error = None
    try:
        row = execute_plan(root, mode, producer, context, cuda, blockers)
    finally:
        close = getattr(getattr(context, 'backend', None), 'close', None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                cleanup_error = dict(error_type=type(exc).__name__, message=str(exc),
                                     traceback=traceback.format_exc())
    if cleanup_error is not None:
        row.update(status='failed', cleanup=cleanup_error,
                   message='Falha ao liberar os recursos do backend; consulte o diagnóstico.')
    report.update(status=row['status'], stages=[row], finished_at=common.stamp(),
                  collection=dict(status='not_requested' if mode == 'check' else 'pending'))
    common.write_json(report_dir / 'run_report.json', report)
    if mode != 'check' and row['status'] in {'completed', 'verified'}:
        try:
            embedded = dict(report, collection=dict(status='aggregate_snapshot'))
            bundle = make_bundle(root, report_dir / 'capsule_propagation_bundle.zip', embedded, preflight)
            report['collection'] = dict(status='completed', **bundle)
        except Exception as exc:
            report['collection'] = dict(status='failed', error_type=type(exc).__name__,
                                        message=str(exc), traceback=traceback.format_exc())
    elif mode != 'check':
        report['collection'] = dict(status='no_complete_stage')
    common.write_json(report_dir / 'run_report.json', report)
    print('\nSituação da rodada:', report['status'], flush=True)
    print('Diagnóstico:', report_dir / 'run_report.json', flush=True)
    if report['collection']['status'] == 'completed':
        print('Pacote de agregados:', report['collection']['path'], flush=True)
    good = report['status'] in SUCCESS and report['collection']['status'] != 'failed'
    return report, 0 if good else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='Confere fontes e dependências; não executa inferência.')
    modes.add_argument('--collect-only', action='store_true', help='Verifica e reúne resultados completos; dispensa dataset e CUDA.')
    args = parser.parse_args(argv)
    mode = 'check' if args.check_only else 'collect' if args.collect_only else 'run'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    report_dir = ROOT / 'results/capsule_propagation_validation' / run_id
    common.no_link(report_dir)
    report_dir.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        with (report_dir / 'execution.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(common.Tee(sys.stdout, log)), contextlib.redirect_stderr(common.Tee(sys.stderr, log)):
                print('Propagação capsular G6h.3b | modo', mode, flush=True)
                _, code = run(ROOT, mode, report_dir)
        return code
    finally:
        os.chdir(previous)


if __name__ == '__main__':
    raise SystemExit(main())

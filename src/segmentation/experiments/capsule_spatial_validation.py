"""Run or collect the CPU spatial audit of the frozen G6h.3b outputs.

Collection and verification use only the standard library. New runs read saved
predictions and original validation images; they never load a network or CUDA.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from . import capsule_propagation_validation as propagation
from . import cortical_validation as common


ROOT = Path(__file__).resolve().parents[3]
STAGE = 'G6h.3c'
OUTPUT = Path('results/family_g_15')
INNER_MODELS = propagation.INNER_MODELS
CAPSULE_MODELS = propagation.CAPSULE_MODELS
SEEDS = propagation.SEEDS
AGGREGATE_FILES = (
    'audit_summary.csv', 'descriptor_summary.csv', 'feature_availability.csv',
    'exclusion_summary.csv', 'source_replay.csv', 'feature_dictionary.csv',
)
LOCAL_FILES = (
    'exam_summary.csv', 'spatial_metrics.csv', 'descriptor_cases.csv',
    'exclusions.csv', 'viewer.html',
)
CODE_MODULES = (
    'capsule_spatial.py', 'capsule_spatial_audit.py',
    'capsule_spatial_profile.py', 'capsule_spatial_viewer.py',
    'capsule_spatial_validation.py',
)
PROFILE_VALIDATION = 'sealed schema/cohort; descriptor values reused, not recomputed'
OVERLAP_REPLAY_FIELDS = (
    'dice', 'recall', 'precision_known', 'reference_px', 'predicted_px', 'hit_px',
)
SOURCE_REPLAY_COUNTS = dict(
    validation_images=50, paired_images=49, prediction_masks=2400,
    prediction_trace_matches=2400, reader_profiles=99, automatic_profiles=2400,
    profile_rows=2499, profile_schema_matches=2499, image_matches=50,
    manual_matches=99, new_inference=0, overlap_rows_matched=19008,
)
SUCCESS = {'completed', 'verified', 'ready'}


def _source_replay(path):
    """Check saved-source integrity counts, without claiming descriptor replay."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    if (len(rows) != 1 or len(fields) != len(set(fields))
            or set(fields) != set(SOURCE_REPLAY_COUNTS)
            or set(rows[0]) != set(SOURCE_REPLAY_COUNTS)):
        raise ValueError('Invalid saved-source validation schema')
    for field, expected in SOURCE_REPLAY_COUNTS.items():
        try:
            actual = int(rows[0][field])
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid saved-source validation count: ' + field) from exc
        if actual != expected:
            raise ValueError('Incomplete saved-source validation: ' + field)


def verify_output(root, out=None, expected_protocol=None):
    """Verify the sealed audit, its code and its complete G6h.3b lineage.

    This does not read original dataset pixels or import any scientific package.
    The upstream verifier checks G6h.3b, G6h.3a and H4a.1 and the recorded replay.
    """
    root = Path(root)
    folder = Path(out) if out is not None else root / OUTPUT
    if not folder.is_absolute():
        folder = root / folder
    files, seal = common.sealed_files(folder)
    protocol = common.load(folder / 'protocol.json')
    required = dict(stage=STAGE, test_access=False, exploratory=True,
                    prior_test_exposure=True, retraining=False,
                    model_promotion=False, inference=False,
                    source_profile_validation=PROFILE_VALIDATION,
                    spatial_pixels_recomputed=True,
                    overlap_replay_fields=list(OVERLAP_REPLAY_FIELDS),
                    overlap_replay_atol=1e-12,
                    validation_images=50, paired_images=49,
                    validation_exams=40, paired_exams=39, seeds=list(SEEDS))
    if any(protocol.get(key) != value or type(protocol.get(key)) is not type(value)
           for key, value in required.items()):
        raise ValueError('Unexpected G6h.3c stage/cohort or execution policy')
    for field, values in (('inner_models', INNER_MODELS),
                          ('capsule_models', CAPSULE_MODELS)):
        actual = protocol.get(field)
        if not isinstance(actual, list) or len(actual) != len(values) or set(actual) != set(values):
            raise ValueError('Unexpected G6h.3c ' + field)
    expected_models = {model + '__' + capsule for model in INNER_MODELS for capsule in CAPSULE_MODELS}
    models = protocol.get('models')
    if not isinstance(models, list) or len(models) != len(expected_models) or set(models) != expected_models:
        raise ValueError('Unexpected G6h.3c model/capsule product')
    if expected_protocol is not None and protocol != expected_protocol:
        raise ValueError('Current source protocol differs from the completed G6h.3c result')
    code = protocol.get('code_sha256')
    if not isinstance(code, dict) or not set(CODE_MODULES).issubset(code):
        raise ValueError('Missing required spatial audit code fingerprints')
    propagation._fingerprints(root, code, True)
    if not (set(AGGREGATE_FILES) | set(LOCAL_FILES) | {'protocol.json'}).issubset(files):
        raise ValueError('Required G6h.3c aggregate or local audit missing')
    _source_replay(folder / 'source_replay.csv')

    source = propagation.verify_output(root)
    source_protocol_hash = source['file_sha256']['protocol.json']
    if protocol.get('source_seal_sha256') != source['source_seal_sha256']:
        raise ValueError('Changed supporting-stage seal: G6h.3b')
    if protocol.get('source_protocol_sha256') != source_protocol_hash:
        raise ValueError('Changed supporting-stage protocol: G6h.3b')
    source_protocol = common.load(Path(source['folder']) / 'protocol.json')
    for key in ('h1a_sha256', 'h1b_sha256', 'source_sha256'):
        if key not in source_protocol or protocol.get(key) != source_protocol[key]:
            raise ValueError('Source provenance mismatch: G6h.3b / ' + key)
    sources = {'G6h.3b': source, **source['sources']}
    source_seals = {label: info['source_seal_sha256'] for label, info in sources.items()}
    return dict(folder=str(folder), stage=STAGE, source_seal_sha256=seal,
                file_sha256=files, source_seals=source_seals, sources=sources,
                validation='sealed spatial outputs, current audit code and G6h.3b/G6h.3a/H4a.1 lineage; no fresh pixel replay or inference')


def inspect_environment():
    """Import only the CPU dependencies of a new spatial audit."""
    result = dict(python=sys.version.split()[0], executable=sys.executable,
                  platform=platform.platform(), execution='cpu',
                  cuda_required=False, packages={})
    for label, module in (('numpy', 'numpy'), ('scipy', 'scipy'),
                          ('opencv', 'cv2'), ('Pillow', 'PIL')):
        try:
            imported = importlib.import_module(module)
            result['packages'][label] = dict(status='ok', version=str(getattr(imported, '__version__', 'unknown')))
        except Exception as exc:
            result['packages'][label] = dict(status='missing', error_type=type(exc).__name__, error=str(exc))
    return result


def inspect_inputs(root):
    """Check saved source anchors; prepare() resolves exact original image paths."""
    paths = [propagation.OUTPUT / name for name in (
        'complete.json', 'protocol.json', 'profile.csv', 'regional_overlap.csv',
        'changes.csv', 'sources.csv', 'inference_sources.jsonl', 'masks',
    )]
    paths.extend(Path('results/family_g_13') / name for name in ('complete.json', 'protocol.json', 'masks'))
    paths.extend(Path('results/family_h_08') / name for name in ('complete.json', 'protocol.json'))
    checks = []
    for relative in paths:
        path = Path(root) / relative
        try:
            common.no_link(path)
            checks.append(dict(path=relative.as_posix(), status='ok' if path.exists() else 'missing'))
        except ValueError as exc:
            checks.append(dict(path=relative.as_posix(), status='invalid', error=str(exc)))
    return checks


def execute_plan(root, mode, producer=None, context=None, blockers=(), verifier=verify_output):
    """Separate orchestration from scientific imports for deterministic tests."""
    if mode not in ('run', 'check', 'collect'):
        raise ValueError('Unknown execution mode')
    out = Path(root) / OUTPUT
    row = dict(name='spatial_audit', stage=STAGE, output=OUTPUT.as_posix(),
               started_at=common.stamp())
    started = time.perf_counter()
    try:
        if out.with_name(out.name + '.building').exists():
            row.update(status='incomplete_output', message='Pasta .building preservada. Confira se outra execução está ativa; após encerrá-la, preserve ou renomeie a pasta parcial antes de repetir.')
        elif out.exists():
            expected = context.protocol if context is not None else None
            info = verifier(root, out, expected)
            row.update(status='verified', source_seal_sha256=info['source_seal_sha256'],
                       message='Auditoria completa existente verificada; nenhuma nova análise dos pixels foi executada.')
        elif mode == 'collect':
            row.update(status='missing_output', message='Resultado completo G6h.3c ainda não disponível.')
        elif blockers:
            row.update(status='blocked_inputs', issues=list(blockers),
                       message='Pré-requisitos pendentes. Consulte preflight.json nesta rodada.')
        elif mode == 'check':
            if producer is None or context is None:
                raise ValueError('Spatial audit producer/context missing')
            row.update(status='ready', message='Fontes e dependências CPU conferidas; auditoria espacial ainda não executada.')
        else:
            if producer is None or context is None:
                raise ValueError('Spatial audit producer/context missing')
            producer.produce(context, out=out)
            info = verifier(root, out, context.protocol)
            row.update(status='completed', source_seal_sha256=info['source_seal_sha256'],
                       message='Auditoria espacial CPU concluída usando predições salvas; nenhum modelo foi executado ou treinado.')
    except Exception as exc:
        row.update(status='failed', error_type=type(exc).__name__, message=str(exc),
                   traceback=traceback.format_exc())
    row.update(finished_at=common.stamp(), seconds=round(time.perf_counter() - started, 3))
    print(STAGE + ': ' + row['status'] + (' - ' + row['message'] if row.get('message') else ''), flush=True)
    return row


def make_bundle(root, target, report, preflight, verifier=verify_output):
    """Export the fixed table allowlist and provenance; never copy images/viewer."""
    target = Path(target)
    temporary = target.with_suffix(target.suffix + '.building')
    common.no_link(target)
    common.no_link(temporary)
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
    after = verifier(root)
    if (after['source_seal_sha256'] != info['source_seal_sha256']
            or after['source_seals'] != info['source_seals']):
        raise ValueError('Source lineage changed while collecting')
    manifest = dict(schema=1, created_at=common.stamp(), stage=STAGE,
        source_seal_sha256=info['source_seal_sha256'], source_seals=info['source_seals'],
        scope='fixed aggregate subset; source full seals are not bundle manifests',
        excludes='original images, masks, overlays, viewer, checkpoints, caches and per-exam/per-image detail tables',
        source_validation=info['validation'],
        files={name: dict(sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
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
                  inference=False, retraining=False, model_promotion=False,
                  execution='cpu', source_validation='not run')
    preflight = dict(created_at=common.stamp(), inputs=[], environment=None, archive=None)
    producer = context = None
    blockers = []
    out = root / OUTPUT
    has_output = out.exists() or out.with_name(out.name + '.building').exists()
    if mode != 'collect' and not has_output:
        preflight['environment'] = inspect_environment()
        preflight['inputs'] = inspect_inputs(root)
        blockers.extend(row['path'] + ': ' + row['status'] for row in preflight['inputs'] if row['status'] != 'ok')
        blockers.extend('Dependência ' + name + ': ' + entry.get('error', 'indisponível')
                        for name, entry in preflight['environment']['packages'].items()
                        if entry['status'] != 'ok')
        if not blockers:
            try:
                producer = importlib.import_module('.capsule_spatial_audit', __package__)
                context = producer.prepare(root)
                preflight['archive'] = dict(status='verified', protocol=context.protocol,
                                            audit='not produced by preflight', inference=False)
                report['source_validation'] = 'current validation sources and sealed G6h.3b outputs; CPU spatial audit only'
            except Exception as exc:
                preflight['archive'] = dict(status='failed', error_type=type(exc).__name__,
                                            message=str(exc), traceback=traceback.format_exc())
                blockers.append('Fontes da auditoria espacial: ' + str(exc))
    else:
        report['source_validation'] = 'sealed outputs, current audit code and supporting-stage lineage only; no fresh pixel analysis'
    common.write_json(report_dir / 'preflight.json', preflight)
    row = execute_plan(root, mode, producer, context, blockers)
    report.update(status=row['status'], stages=[row], finished_at=common.stamp(),
                  collection=dict(status='not_requested' if mode == 'check' else 'pending'))
    common.write_json(report_dir / 'run_report.json', report)
    if mode != 'check' and row['status'] in {'completed', 'verified'}:
        try:
            embedded = dict(report, collection=dict(status='aggregate_snapshot'))
            bundle = make_bundle(root, report_dir / 'capsule_spatial_bundle.zip', embedded, preflight)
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
        print('Pacote de auditoria:', report['collection']['path'], flush=True)
    return report, 0 if report['status'] in SUCCESS and report['collection']['status'] != 'failed' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='Confere fontes e dependências CPU; não cria a auditoria.')
    modes.add_argument('--collect-only', action='store_true', help='Verifica e reúne auditoria completa; dispensa dataset, NumPy e CUDA.')
    args = parser.parse_args(argv)
    mode = 'check' if args.check_only else 'collect' if args.collect_only else 'run'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    report_dir = ROOT / 'results/capsule_spatial_validation' / run_id
    common.no_link(report_dir)
    report_dir.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        with (report_dir / 'execution.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(common.Tee(sys.stdout, log)), contextlib.redirect_stderr(common.Tee(sys.stderr, log)):
                print('Auditoria espacial G6h.3c | CPU | modo', mode, flush=True)
                _, code = run(ROOT, mode, report_dir)
        return code
    finally:
        os.chdir(previous)


if __name__ == '__main__':
    raise SystemExit(main())

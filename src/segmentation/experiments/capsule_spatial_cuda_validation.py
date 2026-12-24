"""CUDA execution and collection for the frozen G6h.3c spatial audit.

The original CPU producer and its seals remain unchanged. Completed CUDA
outputs can be verified and collected using only the Python standard library.
"""
import argparse
import contextlib
import importlib
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone
from uuid import uuid4

from . import capsule_spatial_validation as cpu


ROOT = Path(__file__).resolve().parents[3]
STAGE = cpu.STAGE
OUTPUT = Path('results/family_g_15_cuda')
DIAGNOSTICS = Path('results/capsule_spatial_cuda_validation')
CODE_MODULES = (*cpu.CODE_MODULES, 'capsule_spatial_torch.py',
                'capsule_spatial_cuda_audit.py', 'capsule_spatial_cuda_validation.py')
AGGREGATE_FILES = cpu.AGGREGATE_FILES
LOCAL_FILES = cpu.LOCAL_FILES
SOURCE_REPLAY_COUNTS = cpu.SOURCE_REPLAY_COUNTS
INNER_MODELS, CAPSULE_MODELS, SEEDS = cpu.INNER_MODELS, cpu.CAPSULE_MODELS, cpu.SEEDS
PROFILE_VALIDATION, OVERLAP_REPLAY_FIELDS = cpu.PROFILE_VALIDATION, cpu.OVERLAP_REPLAY_FIELDS
common, propagation = cpu.common, cpu.propagation


def verify_output(root, out=None, expected_protocol=None):
    """Check scientific lineage plus the recorded CUDA execution contract."""
    folder = Path(out) if out is not None else Path(root) / OUTPUT
    if not folder.is_absolute():
        folder = Path(root) / folder
    info = cpu.verify_output(root, folder, expected_protocol)
    protocol = common.load(folder / 'protocol.json')
    required = dict(execution='cuda', spatial_backend='torch_cuda',
                    cpu_output_preserved=cpu.OUTPUT.as_posix())
    if any(protocol.get(key) != value for key, value in required.items()):
        raise ValueError('Unexpected CUDA audit execution policy')
    if not set(CODE_MODULES).issubset(protocol['code_sha256']):
        raise ValueError('Missing required CUDA audit code fingerprints')
    runtime, parity = protocol.get('backend_runtime'), protocol.get('backend_parity')
    if not isinstance(runtime, dict) or runtime.get('device_type') != 'cuda':
        raise ValueError('Missing CUDA device provenance')
    for key in ('device_string', 'device_name', 'torch_version', 'cuda_runtime_version'):
        if not isinstance(runtime.get(key), str) or not runtime[key].strip():
            raise ValueError('Missing CUDA runtime field: ' + key)
    if not runtime['device_string'].startswith('cuda:'):
        raise ValueError('Invalid recorded CUDA device')
    memory = runtime.get('device_total_memory_bytes')
    if type(memory) is not int or memory <= 0:
        raise ValueError('Invalid recorded CUDA device memory')
    if (not isinstance(parity, dict) or parity.get('status') != 'passed'
            or parity.get('backend_device') != runtime['device_string']):
        raise ValueError('Missing CPU/CUDA parity confirmation')
    for key in ('cases', 'region_checks', 'metric_checks', 'transition_maps_checked'):
        if type(parity.get(key)) is not int or parity[key] <= 0:
            raise ValueError('Incomplete CPU/CUDA parity check: ' + key)
    return dict(info, execution='cuda', backend_runtime=runtime, backend_parity=parity,
                validation='sealed CUDA spatial outputs, recorded parity, current code and G6h.3b/G6h.3a/H4a.1 lineage; no fresh pixel computation')


def inspect_environment():
    """Inspect the selected interpreter and CUDA, without loading any network."""
    result = cpu.inspect_environment()
    result.update(execution='cuda', cuda_required=True,
                  cuda=dict(status='unavailable', message='CUDA ainda não verificada.'))
    try:
        torch = importlib.import_module('torch')
        result['packages']['torch'] = dict(status='ok', version=str(torch.__version__))
    except Exception as exc:
        result['packages']['torch'] = dict(status='missing', error_type=type(exc).__name__, error=str(exc))
        result['cuda']['message'] = 'PyTorch indisponível neste interpretador. Use a .venv que executa seus modelos em CUDA.'
        return result
    try:
        if not torch.cuda.is_available():
            result['cuda'].update(message='PyTorch não disponibilizou CUDA neste interpretador; a auditoria não iniciou em CPU.',
                                  torch_cuda_version=getattr(torch.version, 'cuda', None))
            return result
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        result['cuda'] = dict(status='ok', device='cuda:' + str(index),
            device_name=str(properties.name), total_memory_bytes=int(properties.total_memory),
            runtime_version=str(torch.version.cuda),
            message='GPU detectada; o produtor ainda verificará operações e paridade.')
    except Exception as exc:
        result['cuda'] = dict(status='unavailable', error_type=type(exc).__name__, message=str(exc))
    return result


def execute_plan(root, mode, producer=None, context=None, blockers=(), verifier=verify_output):
    if mode not in ('run', 'check', 'collect'):
        raise ValueError('Unknown execution mode')
    out = Path(root) / OUTPUT
    row = dict(name='spatial_audit_cuda', stage=STAGE, output=OUTPUT.as_posix(),
               requested_device='cuda', started_at=common.stamp())
    started = time.perf_counter()
    try:
        if out.with_name(out.name + '.building').exists():
            row.update(status='incomplete_output', message='Pasta CUDA .building preservada. Confira se outra execução está ativa; preserve ou renomeie o trabalho parcial após encerrá-la.')
        elif out.exists():
            expected = context.protocol if context is not None else None
            info = verifier(root, out, expected)
            row.update(status='verified', source_seal_sha256=info['source_seal_sha256'],
                       message='Auditoria CUDA completa verificada; nenhum cálculo novo de pixels foi executado.')
        elif mode == 'collect':
            row.update(status='missing_output', message='Resultado CUDA completo ainda não disponível em family_g_15_cuda.')
        elif blockers:
            row.update(status='blocked_inputs', issues=list(blockers),
                       message='Pré-requisitos CUDA ou arquivos pendentes; consulte preflight.json.')
        elif producer is None or context is None:
            raise ValueError('CUDA audit producer/context missing')
        elif mode == 'check':
            row.update(status='ready', message='CUDA, paridade sintética e fontes conferidas; auditoria real ainda não executada.')
        else:
            producer.produce(context, out=out)
            info = verifier(root, out, context.protocol)
            row.update(status='completed', source_seal_sha256=info['source_seal_sha256'],
                       message='Contagens espaciais e mapas calculados em CUDA usando predições salvas.')
    except Exception as exc:
        row.update(status='failed', error_type=type(exc).__name__, message=str(exc),
                   traceback=traceback.format_exc())
    row.update(finished_at=common.stamp(), seconds=round(time.perf_counter() - started, 3))
    print(STAGE + ' CUDA: ' + row['status'] + ' - ' + row.get('message', ''), flush=True)
    return row


def make_bundle(root, target, report, preflight, verifier=verify_output):
    return cpu.make_bundle(root, target, report, preflight, verifier=verifier)


def run(root, mode, report_dir):
    root, report_dir = Path(root), Path(report_dir)
    report = dict(schema=1, started_at=common.stamp(), stage=STAGE, mode=mode,
        runner_sha256=common.digest(Path(__file__)), test_pixels_read=False,
        inference=False, retraining=False, model_promotion=False, execution='cuda',
        requested_device='cuda', fresh_spatial_computation=False, source_validation='not run')
    preflight = dict(created_at=common.stamp(), inputs=[], environment=None, archive=None)
    producer = context = None
    blockers = []
    out = root / OUTPUT
    has_output = out.exists() or out.with_name(out.name + '.building').exists()
    if mode != 'collect' and not has_output:
        environment = preflight['environment'] = inspect_environment()
        preflight['inputs'] = cpu.inspect_inputs(root)
        blockers.extend(row['path'] + ': ' + row['status'] for row in preflight['inputs'] if row['status'] != 'ok')
        blockers.extend('Dependência ' + name + ': ' + entry.get('error', 'indisponível')
            for name, entry in environment['packages'].items() if entry['status'] != 'ok')
        if environment['cuda']['status'] != 'ok':
            blockers.append('CUDA: ' + environment['cuda']['message'])
        else:
            print('GPU:', environment['cuda']['device_name'], '|', environment['cuda']['device'], flush=True)
        if not blockers:
            try:
                producer = importlib.import_module('.capsule_spatial_cuda_audit', __package__)
                context = producer.prepare(root, device='cuda')
                preflight['archive'] = dict(status='verified', protocol=context.protocol,
                    audit='not produced by preflight', inference=False)
                report['backend_runtime'] = context.protocol['backend_runtime']
                report['backend_parity'] = context.protocol['backend_parity']
                report['source_validation'] = 'current validation sources and sealed G6h.3b outputs; CUDA parity checked'
                print('Paridade CPU/CUDA:', context.protocol['backend_parity']['status'], flush=True)
            except Exception as exc:
                preflight['archive'] = dict(status='failed', error_type=type(exc).__name__,
                    message=str(exc), traceback=traceback.format_exc())
                blockers.append('Preparação CUDA: ' + str(exc))
    else:
        report['source_validation'] = 'sealed CUDA outputs and lineage only; no fresh pixel computation'
    common.write_json(report_dir / 'preflight.json', preflight)
    row = execute_plan(root, mode, producer, context, blockers)
    report.update(status=row['status'], stages=[row], finished_at=common.stamp(),
        fresh_spatial_computation=row['status'] == 'completed',
        collection=dict(status='not_requested' if mode == 'check' else 'pending'))
    common.write_json(report_dir / 'run_report.json', report)
    if mode != 'check' and row['status'] in {'completed', 'verified'}:
        try:
            embedded = dict(report, collection=dict(status='aggregate_snapshot'))
            bundle = make_bundle(root, report_dir / 'capsule_spatial_cuda_bundle.zip', embedded, preflight)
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
    return report, 0 if report['status'] in cpu.SUCCESS and report['collection']['status'] != 'failed' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda',
        help='CUDA por padrão; cpu usa a implementação original e sua pasta separada.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='Confere CUDA, paridade e fontes sem produzir a auditoria.')
    modes.add_argument('--collect-only', action='store_true', help='Reúne auditoria completa; dispensa GPU e dataset.')
    args = parser.parse_args(argv)
    flags = ['--check-only'] if args.check_only else ['--collect-only'] if args.collect_only else []
    if args.device == 'cpu':
        return cpu.main(flags)
    mode = 'check' if args.check_only else 'collect' if args.collect_only else 'run'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    report_dir = ROOT / DIAGNOSTICS / run_id
    common.no_link(report_dir)
    report_dir.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        with (report_dir / 'execution.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(common.Tee(sys.stdout, log)), contextlib.redirect_stderr(common.Tee(sys.stderr, log)):
                print('Auditoria espacial G6h.3c | CUDA | modo', mode, flush=True)
                _, code = run(ROOT, mode, report_dir)
        return code
    finally:
        os.chdir(previous)


if __name__ == '__main__':
    raise SystemExit(main())

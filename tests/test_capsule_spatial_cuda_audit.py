"""CUDA producer orchestration tests using an explicit NumPy test adapter.

These tests verify integration and preservation, not execution on a GPU. The
Torch backend has separate numerical/parity tests, with real CUDA conditional
on an available device.
"""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.segmentation.experiments import capsule_spatial_audit as cpu
from src.segmentation.experiments import capsule_spatial_cuda_audit as audit
from tests.test_capsule_spatial_audit import fixture, fixture_counts, pil_gray, source_info


class NumpyTestAdapter:
    """Only a test double for the backend boundary; never a CUDA fallback."""
    def __init__(self):
        self.calls = []
        self.metadata = dict(device_type='cuda', device_string='cuda:0',
            device_name='synthetic NumPy adapter; no GPU execution',
            synthetic_adapter=True)
        self.parity = dict(status='passed', synthetic_adapter=True)

    def self_check(self):
        return dict(self.parity)

    def evaluate(self, base_pred, pred, base_cap, cap, ref, manual, sectors, geometry_ok):
        self.calls.append(dict(shape=pred.shape, geometry_ok=geometry_ok))
        regions = {}
        for sector in range(4):
            if sector and not geometry_ok:
                regions[sector] = dict.fromkeys(cpu.spatial.METRIC_FIELDS)
            else:
                roi = None if sector == 0 else sectors == sector
                regions[sector] = cpu.spatial.compare_cortex(
                    base_pred, pred, base_cap, cap, ref, manual, roi)
        changed = cpu.spatial.transition_map(base_pred, pred, base_cap, cap, ref, manual)
        return dict(regions=regions, transition_map=changed)


class CapsuleSpatialCudaAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='spatial_cuda_orchestration_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def tables(self, ctx, backend=None, folder='cuda_fixture', **kwargs):
        out = self.root / folder
        out.mkdir(exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            tables = audit.produce_tables(ctx, out, backend=backend,
                expected_counts=fixture_counts(ctx), **kwargs)
        return tables, out

    def code_files(self):
        directory = self.root / 'src/segmentation/experiments'
        directory.mkdir(parents=True, exist_ok=True)
        for name in audit.CUDA_CODE_MODULES:
            (directory / name).write_text('# synthetic code identity: ' + name + '\n')

    def test_saved_pngs_and_all_four_regions_follow_backend_once_per_comparison(self):
        ctx = fixture(self.root)
        backend = NumpyTestAdapter()
        tables, out = self.tables(ctx, backend)
        # Three manual references x four capsules x two seeds x one model.
        self.assertEqual(len(backend.calls), 24)
        self.assertEqual(len(tables['spatial_metrics']), 72)
        self.assertEqual(tables['source_replay'], [fixture_counts(ctx)])
        self.assertEqual(tables['descriptor_cases'], ctx.profile_tables['descriptor_cases'])
        html = (out / 'viewer.html').read_text()
        self.assertIn('missing_A2', html)
        self.assertEqual(html.count('"reference_available":false'), 6)
        self.assertEqual(html.count('"reference_available":true'), 18)
        self.assertTrue((out / 'assets').is_dir())

    def test_tables_keep_the_complete_cpu_numeric_and_descriptor_contract(self):
        ctx = fixture(self.root)
        tables, _ = self.tables(ctx, NumpyTestAdapter(),
            case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        with contextlib.redirect_stdout(io.StringIO()):
            expected = cpu.produce_tables(ctx, self.root / 'unused_cpu_output',
                expected_counts=fixture_counts(ctx), case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        self.assertEqual(tables, expected)
        self.assertEqual({row['cohort'] for row in tables['audit_summary']},
                         {'available_reader', 'paired_A1_A2'})

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'PyTorch not installed')
    def test_real_torch_cpu_backend_integrates_with_the_producer(self):
        # This executes the actual tensor implementation on CPU. It verifies
        # the backend boundary and arithmetic, not execution on physical CUDA.
        from src.segmentation.experiments.capsule_spatial_torch import TorchSpatialBackend
        ctx = fixture(self.root)
        backend = TorchSpatialBackend(device='cpu')
        tables, _ = self.tables(ctx, backend, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        with contextlib.redirect_stdout(io.StringIO()):
            expected = cpu.produce_tables(ctx, self.root / 'unused_cpu_output',
                expected_counts=fixture_counts(ctx), case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        self.assertEqual(tables, expected)
        self.assertEqual(backend.metadata['device_type'], 'cpu')

    def test_missing_geometry_and_reference_do_not_become_zero_measurements(self):
        ctx = fixture(self.root)
        backend = NumpyTestAdapter()
        tables, _ = self.tables(ctx, backend, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        rows = [row for row in tables['spatial_metrics'] if row['filename'] == ctx.cases[1]['filename']]
        self.assertFalse(any(row['reader'] == 'A2' for row in rows))
        self.assertTrue(all(all(row[field] is None for field in cpu.spatial.METRIC_FIELDS)
                            for row in rows if row['sector']))
        self.assertTrue(all(row['reference_px'] is not None for row in rows if not row['sector']))
        self.assertEqual(sum(not row['geometry_ok'] for row in backend.calls), 8)

    def test_saved_overlap_disagreement_still_blocks_cuda_output(self):
        ctx = fixture(self.root)
        ctx.overlap[next(iter(ctx.overlap))]['dice'] += .01
        with self.assertRaisesRegex(ValueError, 'Saved measurement replay differs'):
            self.tables(ctx, NumpyTestAdapter(), case_writer=lambda *a: {}, viewer_writer=lambda *a: None)

    def test_backend_execution_error_propagates_without_cpu_retry(self):
        ctx = fixture(self.root)
        backend = NumpyTestAdapter()
        with patch.object(backend, 'evaluate', side_effect=RuntimeError('CUDA synthetic OOM')) as run:
            with self.assertRaisesRegex(RuntimeError, 'CUDA synthetic OOM'):
                self.tables(ctx, backend, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        run.assert_called_once()

    def test_incomplete_or_imputed_backend_schema_is_rejected(self):
        ctx = fixture(self.root)
        backend = NumpyTestAdapter()
        original = backend.evaluate
        def bad(*args):
            result = original(*args)
            result['regions'].pop(3)
            return result
        with patch.object(backend, 'evaluate', side_effect=bad):
            with self.assertRaisesRegex(ValueError, 'global and three sector'):
                self.tables(ctx, backend, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        unavailable = {sector: dict.fromkeys(cpu.spatial.METRIC_FIELDS) for sector in range(4)}
        unavailable[1]['new_true_positive_px'] = 0
        with self.assertRaisesRegex(ValueError, 'Unavailable geometry'):
            audit._regions(dict(regions=unavailable, transition_map=None), False)

    def test_prepare_adds_cuda_identity_without_mutating_cpu_protocol_snapshot(self):
        self.code_files()
        old = dict(stage='G6h.3c', execution='cpu', code_sha256={'original.py': 'a' * 64},
                   synthetic_fixture=True)
        snapshot = copy.deepcopy(old)
        ctx = SimpleNamespace(root=self.root, protocol=old)
        backend = NumpyTestAdapter()
        with patch.object(cpu, 'prepare', return_value=ctx) as prepare:
            received = audit.prepare(self.root, backend=backend, image_reader=pil_gray)
        prepare.assert_called_once_with(self.root, image_reader=pil_gray)
        self.assertIs(received, ctx)
        self.assertEqual(old, snapshot)
        self.assertEqual(ctx.protocol['execution'], 'cuda')
        self.assertEqual(ctx.protocol['spatial_backend'], 'torch_cuda')
        self.assertEqual(ctx.protocol['backend_runtime'], backend.metadata)
        self.assertEqual(ctx.protocol['backend_parity']['status'], 'passed')
        self.assertFalse(ctx.protocol['cuda_fallback'])
        self.assertEqual(ctx.protocol['cpu_output_preserved'], 'results/family_g_15')
        self.assertEqual(ctx.protocol['output'], 'results/family_g_15_cuda')
        self.assertEqual(set(ctx.protocol['code_sha256']), {'original.py', *audit.CUDA_CODE_MODULES})
        self.assertIs(ctx.backend, backend)

    def test_prepare_rejects_cpu_backend_or_failed_parity_before_source_read(self):
        backend = NumpyTestAdapter()
        with patch.object(cpu, 'prepare') as prepare:
            with self.assertRaisesRegex(ValueError, 'requires a cuda device'):
                audit.prepare(self.root, device='cpu', backend=backend)
            backend.metadata['device_type'] = 'cpu'
            with self.assertRaisesRegex(ValueError, 'non-CUDA backend'):
                audit.prepare(self.root, backend=backend)
            backend.metadata['device_type'] = 'cuda'
            backend.parity['status'] = 'failed'
            with self.assertRaisesRegex(ValueError, 'did not pass'):
                audit.prepare(self.root, backend=backend)
        prepare.assert_not_called()

    def test_full_synthetic_source_preparation_preserves_original_cohorts(self):
        fixture(self.root, full=True)
        self.code_files()
        with patch.object(cpu.runner.propagation, 'verify_output', side_effect=lambda root: source_info(root)):
            ctx = audit.prepare(self.root, backend=NumpyTestAdapter(), image_reader=pil_gray)
        self.assertEqual(len(ctx.cases), 50)
        self.assertEqual(len(ctx.profile_rows), 2499)
        self.assertEqual(len(ctx.traces), 2400)
        self.assertEqual(len(ctx.overlap), 19008)
        self.assertEqual(set(ctx.protocol['code_sha256']), set(audit.CODE_MODULES))
        self.assertFalse(ctx.protocol['inference'])
        self.assertEqual(ctx.protocol['execution'], 'cuda')

    def test_atomic_failure_preserves_cuda_partial_and_existing_cpu_result(self):
        existing = self.root / 'results/family_g_15'
        existing.mkdir(parents=True)
        (existing / 'preserved.txt').write_bytes(b'previous CPU output')
        ctx = SimpleNamespace(root=self.root, protocol={'synthetic_fixture': True})
        def fail(context, temporary):
            (temporary / 'preserve.txt').write_text('synthetic CUDA partial')
            raise RuntimeError('CUDA synthetic device error')
        with patch.object(audit, 'produce_tables', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'CUDA synthetic device error'):
                audit.produce(ctx)
        self.assertEqual((existing / 'preserved.txt').read_bytes(), b'previous CPU output')
        self.assertFalse((self.root / audit.OUTPUT).exists())
        self.assertTrue((self.root / (str(audit.OUTPUT) + '.building') / 'payload/preserve.txt').is_file())

    def test_final_verification_failure_cannot_publish_a_completed_directory(self):
        ctx = SimpleNamespace(root=self.root, protocol={'synthetic_fixture': True})
        with patch.object(audit, 'produce_tables', return_value={'synthetic': [dict(test='only')]}), \
             patch.object(cpu, 'verify_inputs'), \
             patch.object(audit, '_verify_output', side_effect=ValueError('Synthetic seal failure')):
            with self.assertRaisesRegex(ValueError, 'Synthetic seal failure'):
                audit.produce(ctx)
        self.assertFalse((self.root / audit.OUTPUT).exists())
        self.assertTrue((self.root / (str(audit.OUTPUT) + '.building') / 'payload/complete.json').is_file())

    def test_completed_cuda_output_is_verified_and_never_overwritten(self):
        ctx = SimpleNamespace(root=self.root, protocol={'synthetic_fixture': True})
        out = self.root / audit.OUTPUT
        checked = []
        def verify(root, folder, expected_protocol=None):
            checked.append(Path(folder).name)
            files, seal = cpu.common.sealed_files(folder)
            self.assertIn('synthetic.csv', files)
            self.assertEqual(cpu.common.load(folder / 'protocol.json'), ctx.protocol)
            return {'source_seal_sha256': seal}
        with patch.object(audit, 'produce_tables', return_value={'synthetic': [dict(test='only')]}) as build, \
             patch.object(cpu, 'verify_inputs') as inputs, \
             patch.object(audit, '_verify_output', side_effect=verify):
            audit.produce(ctx)
            before = (out / 'complete.json').read_bytes()
            audit.produce(ctx)
        self.assertEqual(checked, ['payload', 'family_g_15_cuda', 'family_g_15_cuda'])
        self.assertFalse(out.with_name(out.name + '.building').exists())
        build.assert_called_once()
        inputs.assert_called_once()
        self.assertEqual((out / 'complete.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()

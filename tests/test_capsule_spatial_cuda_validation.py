"""CUDA policy, preserved CPU outputs and dependency-free collection fixtures."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from src.segmentation.experiments import capsule_spatial_cuda_validation as runner
from tests import test_capsule_spatial_validation as source_fixtures


class CudaValidationTests(unittest.TestCase):
    def setUp(self):
        self.source = source_fixtures.CapsuleSpatialValidationTests()
        self.source.setUp()
        self.addCleanup(self.source.doCleanups)
        self.root = self.source.root
        for name in runner.CODE_MODULES:
            path = self.root / 'src/segmentation/experiments' / name
            if not path.exists():
                path.write_text('# Explicitly synthetic CUDA provenance fixture.\n', encoding='utf-8')

    def protocol(self):
        result = self.source.protocol()
        result.update(execution='cuda', spatial_backend='torch_cuda',
            cpu_output_preserved=runner.cpu.OUTPUT.as_posix(),
            code_sha256={name: runner.common.digest(self.root / 'src/segmentation/experiments' / name)
                         for name in runner.CODE_MODULES},
            backend_runtime=dict(device_type='cuda', device_string='cuda:0',
                device_name='Synthetic fixture, not measured hardware', torch_version='synthetic',
                cuda_runtime_version='synthetic', device_total_memory_bytes=8 * 1024 ** 3),
            backend_parity=dict(status='passed', cases=2, region_checks=8,
                metric_checks=280, transition_maps_checked=2, backend_device='cuda:0'))
        return result

    def make_output(self, overrides=None):
        folder = self.root / runner.OUTPUT
        folder.mkdir(parents=True, exist_ok=True)
        protocol = self.protocol()
        protocol.update(overrides or {})
        runner.common.write_json(folder / 'protocol.json', protocol)
        for name in (*runner.AGGREGATE_FILES, *runner.LOCAL_FILES):
            (folder / name).write_text('fixture,value\nsynthetic,0\n', encoding='utf-8')
        fields = runner.SOURCE_REPLAY_COUNTS
        (folder / 'source_replay.csv').write_text(','.join(fields) + '\n' +
            ','.join(str(value) for value in fields.values()) + '\n', encoding='utf-8')
        self.source.reseal(folder)
        return folder

    def call(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.execute_plan(self.root, **kwargs)

    def invoke_run(self, mode):
        report_dir = self.root / 'synthetic_diagnostics'
        report_dir.mkdir(exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.run(self.root, mode, report_dir)

    def test_import_does_not_require_torch_or_image_packages(self):
        code = """import sys
from importlib.abc import MetaPathFinder
class Block(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','scipy','cv2','PIL'}:
            raise AssertionError('Scientific import during collection: ' + fullname)
sys.meta_path.insert(0, Block())
from src.segmentation.experiments import capsule_spatial_cuda_validation
"""
        completed = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_default_entrypoint_routes_to_cuda_and_explicit_cpu_to_legacy(self):
        with patch.object(runner, 'ROOT', self.root), patch.object(runner, 'run', return_value=({}, 0)) as execute:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main([]), 0)
        self.assertEqual(execute.call_args.args[:2], (self.root, 'run'))
        self.assertIn(runner.DIAGNOSTICS.as_posix(), execute.call_args.args[2].as_posix())
        with patch.object(runner.cpu, 'main', return_value=0) as legacy:
            self.assertEqual(runner.main(['--device', 'cpu', '--collect-only']), 0)
        legacy.assert_called_once_with(['--collect-only'])

    def test_verified_cuda_and_cpu_outputs_coexist_without_changes(self):
        old = self.source.make_output()
        old_seal = (old / 'complete.json').read_bytes()
        new = self.make_output()
        self.assertNotEqual(old, new)
        producer = SimpleNamespace(produce=Mock(side_effect=AssertionError('Must not re-execute')))
        result = self.call(mode='run', producer=producer)
        self.assertEqual(result['status'], 'verified')
        producer.produce.assert_not_called()
        self.assertEqual((old / 'complete.json').read_bytes(), old_seal)
        runner.cpu.verify_output(self.root)

    def test_verifier_rejects_cpu_provenance_in_cuda_folder(self):
        self.make_output({'execution': 'cpu'})
        with self.assertRaisesRegex(ValueError, 'CUDA audit execution policy'):
            runner.verify_output(self.root)

    def test_verifier_requires_all_cuda_code_fingerprints(self):
        protocol = self.protocol()
        del protocol['code_sha256']['capsule_spatial_torch.py']
        self.make_output(protocol)
        with self.assertRaisesRegex(ValueError, 'CUDA audit code fingerprints'):
            runner.verify_output(self.root)

    def test_changed_cuda_engine_invalidates_existing_seal(self):
        self.make_output()
        (self.root / 'src/segmentation/experiments/capsule_spatial_torch.py').write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Changed producer code'):
            runner.verify_output(self.root)

    def test_missing_failed_or_wrong_device_parity_cannot_be_collected(self):
        for field, value in (('status', 'failed'), ('backend_device', 'cpu'), ('metric_checks', 0)):
            with self.subTest(field=field):
                parity = dict(self.protocol()['backend_parity'], **{field: value})
                self.make_output({'backend_parity': parity})
                with self.assertRaisesRegex(ValueError, 'parity'):
                    runner.verify_output(self.root)

    def test_incomplete_cuda_runtime_metadata_is_rejected(self):
        for field, value in (('device_type', 'cpu'), ('device_string', 'cpu'),
                             ('device_total_memory_bytes', True), ('cuda_runtime_version', None)):
            with self.subTest(field=field):
                runtime = dict(self.protocol()['backend_runtime'], **{field: value})
                self.make_output({'backend_runtime': runtime})
                with self.assertRaises(ValueError):
                    runner.verify_output(self.root)

    def test_unavailable_cuda_blocks_without_cpu_fallback_or_producer_import(self):
        environment = dict(packages={}, cuda=dict(status='unavailable', message='synthetic unavailable GPU'))
        with patch.object(runner, 'inspect_environment', return_value=environment), \
             patch.object(runner.cpu, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', side_effect=AssertionError('Unexpected producer import')), \
             patch.object(runner.cpu, 'run', side_effect=AssertionError('Unexpected CPU fallback')):
            report, code = self.invoke_run('run')
        self.assertEqual((report['status'], code), ('blocked_inputs', 2))
        self.assertFalse(report['fresh_spatial_computation'])
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_environment_reports_missing_torch_in_selected_interpreter(self):
        with patch.object(runner.cpu, 'inspect_environment', return_value={'packages': {}}), \
             patch.object(runner.importlib, 'import_module', side_effect=ImportError('synthetic missing Torch')):
            environment = runner.inspect_environment()
        self.assertEqual(environment['packages']['torch']['status'], 'missing')
        self.assertEqual(environment['cuda']['status'], 'unavailable')
        self.assertTrue(environment['cuda_required'])

    def test_environment_distinguishes_cpu_torch_build_from_working_cuda(self):
        torch = SimpleNamespace(__version__='synthetic+cpu', version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=Mock(return_value=False),
                                 get_device_properties=Mock(side_effect=AssertionError('Unavailable CUDA'))))
        with patch.object(runner.cpu, 'inspect_environment', return_value={'packages': {}}), \
             patch.object(runner.importlib, 'import_module', return_value=torch):
            environment = runner.inspect_environment()
        self.assertEqual(environment['packages']['torch']['status'], 'ok')
        self.assertEqual(environment['cuda']['status'], 'unavailable')
        self.assertIsNone(environment['cuda']['torch_cuda_version'])

    def test_environment_records_reported_device_instead_of_assumed_gpu(self):
        torch = SimpleNamespace(__version__='synthetic+cuda', version=SimpleNamespace(cuda='synthetic'),
            cuda=SimpleNamespace(is_available=Mock(return_value=True), current_device=Mock(return_value=1),
                get_device_properties=Mock(return_value=SimpleNamespace(name='Synthetic GPU 1', total_memory=2048))))
        with patch.object(runner.cpu, 'inspect_environment', return_value={'packages': {}}), \
             patch.object(runner.importlib, 'import_module', return_value=torch):
            environment = runner.inspect_environment()
        self.assertEqual(environment['cuda']['status'], 'ok')
        self.assertEqual(environment['cuda']['device'], 'cuda:1')
        self.assertEqual(environment['cuda']['device_name'], 'Synthetic GPU 1')
        self.assertEqual(environment['cuda']['total_memory_bytes'], 2048)

    def test_check_prepares_cuda_and_parity_without_producing(self):
        environment = dict(packages={}, cuda=dict(status='ok', device_name='synthetic', device='cuda:0'))
        context = SimpleNamespace(protocol=self.protocol())
        producer = SimpleNamespace(prepare=Mock(return_value=context), produce=Mock())
        with patch.object(runner, 'inspect_environment', return_value=environment), \
             patch.object(runner.cpu, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', return_value=producer):
            report, code = self.invoke_run('check')
        producer.prepare.assert_called_once_with(self.root, device='cuda')
        producer.produce.assert_not_called()
        self.assertEqual((report['status'], code), ('ready', 0))
        self.assertEqual(report['backend_parity']['status'], 'passed')

    def test_parity_failure_stops_before_output_creation(self):
        environment = dict(packages={}, cuda=dict(status='ok', device_name='synthetic', device='cuda:0'))
        producer = SimpleNamespace(prepare=Mock(side_effect=RuntimeError('Synthetic parity mismatch')), produce=Mock())
        with patch.object(runner, 'inspect_environment', return_value=environment), \
             patch.object(runner.cpu, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', return_value=producer):
            report, code = self.invoke_run('run')
        self.assertEqual((report['status'], code), ('blocked_inputs', 2))
        producer.produce.assert_not_called()
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_collect_complete_cuda_output_needs_no_device_or_producer(self):
        self.make_output()
        with patch.object(runner, 'inspect_environment', side_effect=AssertionError('GPU must not be probed')), \
             patch.object(runner.importlib, 'import_module', side_effect=AssertionError('Scientific imports must not be used')):
            report, code = self.invoke_run('collect')
        self.assertEqual((report['status'], code), ('verified', 0))
        self.assertFalse(report['fresh_spatial_computation'])
        bundle = Path(report['collection']['path'])
        self.assertEqual(bundle.name, 'capsule_spatial_cuda_bundle.zip')
        with ZipFile(bundle) as archive:
            names = archive.namelist()
            protocol = json.loads(archive.read(runner.STAGE + '/protocol.json'))
        self.assertEqual(protocol['execution'], 'cuda')
        self.assertFalse(any(name.endswith(('viewer.html', 'exam_summary.csv', '.png', '.pth')) for name in names))

    def test_failure_preserves_cuda_partial_and_does_not_run_cpu(self):
        partial = (self.root / runner.OUTPUT).with_name('family_g_15_cuda.building')
        def fail(*args, **kwargs):
            partial.mkdir(parents=True)
            (partial / 'partial.txt').write_text('preserve', encoding='utf-8')
            raise RuntimeError('Synthetic CUDA out of memory')
        with patch.object(runner.cpu, 'run', side_effect=AssertionError('Unexpected CPU fallback')):
            result = self.call(mode='run', producer=SimpleNamespace(produce=fail), context=SimpleNamespace(protocol=self.protocol()))
        self.assertEqual(result['status'], 'failed')
        self.assertEqual((partial / 'partial.txt').read_text(), 'preserve')
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_completed_new_run_is_verified_and_collected(self):
        environment = dict(packages={}, cuda=dict(status='ok', device_name='synthetic', device='cuda:0'))
        context = SimpleNamespace(protocol=self.protocol())
        producer = SimpleNamespace(prepare=Mock(return_value=context),
                                  produce=Mock(side_effect=lambda *a, **k: self.make_output()))
        with patch.object(runner, 'inspect_environment', return_value=environment), \
             patch.object(runner.cpu, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', return_value=producer):
            report, code = self.invoke_run('run')
        self.assertEqual((report['status'], code), ('completed', 0))
        self.assertTrue(report['fresh_spatial_computation'])
        self.assertEqual(report['collection']['status'], 'completed')


if __name__ == '__main__':
    unittest.main()

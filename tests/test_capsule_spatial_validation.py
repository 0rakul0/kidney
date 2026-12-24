"""CPU orchestration, provenance and bounded export checks with synthetic files."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from src.segmentation.experiments import capsule_spatial_validation as runner


class CapsuleSpatialValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='capsule_spatial_synthetic_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.code = self.root / 'src/segmentation/experiments/capsule_spatial_audit.py'
        self.code.parent.mkdir(parents=True)
        for name in runner.CODE_MODULES:
            (self.code.parent / name).write_text('# Explicitly synthetic CPU audit fixture.\n', encoding='utf-8')
        self.anchors = dict(h1a_sha256='a' * 64, h1b_sha256='b' * 64, source_sha256='c' * 64)
        for label, folder in (('G6h.3a', 'family_g_13'), ('H4a.1', 'family_h_08'),
                              ('G6h.3b', 'family_g_14')):
            path = self.root / 'results' / folder
            path.mkdir(parents=True)
            self.write_json(path / 'protocol.json', dict(self.anchors, stage=label))
            (path / 'synthetic.csv').write_bytes(b'fixture,value\nsynthetic,0\n')
            self.reseal(path)
        mocked = patch.object(runner.propagation, 'verify_output', side_effect=self.verify_parent)
        mocked.start()
        self.addCleanup(mocked.stop)

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

    def reseal(self, folder):
        self.write_json(folder / 'complete.json', {'sha256': {
            path.relative_to(folder).as_posix(): runner.common.digest(path)
            for path in sorted(folder.rglob('*'))
            if path.is_file() and path != folder / 'complete.json'
        }})

    def verify_parent(self, root):
        """Inject the upstream contract; its own full verification is tested upstream."""
        def info(label, name):
            folder = Path(root) / 'results' / name
            files, seal = runner.common.sealed_files(folder)
            return dict(stage=label, folder=str(folder), source_seal_sha256=seal,
                        file_sha256=files)
        parent = info('G6h.3b', 'family_g_14')
        parent['sources'] = {label: info(label, folder) for label, folder in (
            ('G6h.3a', 'family_g_13'), ('H4a.1', 'family_h_08'))}
        parent['source_seals'] = {label: value['source_seal_sha256']
                                  for label, value in parent['sources'].items()}
        return parent

    def protocol(self):
        source = self.verify_parent(self.root)
        return dict(self.anchors, stage=runner.STAGE, test_access=False,
            exploratory=True, prior_test_exposure=True, retraining=False,
            model_promotion=False, inference=False,
            source_profile_validation=runner.PROFILE_VALIDATION, spatial_pixels_recomputed=True,
            overlap_replay_fields=list(runner.OVERLAP_REPLAY_FIELDS), overlap_replay_atol=1e-12,
            validation_images=50, paired_images=49, validation_exams=40, paired_exams=39,
            seeds=list(runner.SEEDS), inner_models=list(runner.INNER_MODELS),
            capsule_models=list(runner.CAPSULE_MODELS),
            models=[model + '__' + capsule for model in runner.INNER_MODELS for capsule in runner.CAPSULE_MODELS],
            source_seal_sha256=source['source_seal_sha256'],
            source_protocol_sha256=source['file_sha256']['protocol.json'],
            code_sha256={name: runner.common.digest(self.code.parent / name) for name in runner.CODE_MODULES})

    def make_output(self, overrides=None, extras=None):
        folder = self.root / runner.OUTPUT
        folder.mkdir(parents=True, exist_ok=True)
        protocol = self.protocol()
        protocol.update(overrides or {})
        self.write_json(folder / 'protocol.json', protocol)
        for name in runner.AGGREGATE_FILES:
            (folder / name).write_bytes(b'fixture,value\nsynthetic,0\n')
        for name in runner.LOCAL_FILES:
            (folder / name).write_bytes(b'explicit synthetic local audit fixture\n')
        with (folder / 'source_replay.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(runner.SOURCE_REPLAY_COUNTS))
            writer.writeheader()
            writer.writerow(runner.SOURCE_REPLAY_COUNTS)
        for name, data in (extras or {}).items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.reseal(folder)
        return folder

    def execute(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.execute_plan(self.root, **kwargs)

    def test_new_cpu_run_completes_only_after_output_verification(self):
        producer = SimpleNamespace(produce=Mock(side_effect=lambda *a, **k: self.make_output()))
        result = self.execute(mode='run', producer=producer, context=SimpleNamespace(protocol=self.protocol()))
        self.assertEqual(result['status'], 'completed')
        producer.produce.assert_called_once()
        self.assertEqual(result['source_seal_sha256'], runner.common.digest(self.root / runner.OUTPUT / 'complete.json'))

    def test_check_ready_without_producing_or_creating_audit_output(self):
        producer = SimpleNamespace(produce=Mock())
        result = self.execute(mode='check', producer=producer, context=SimpleNamespace(protocol=self.protocol()))
        self.assertEqual(result['status'], 'ready')
        producer.produce.assert_not_called()
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_check_without_prepared_context_is_not_ready(self):
        result = self.execute(mode='check')
        self.assertEqual(result['status'], 'failed')

    def test_producer_failure_preserves_partial_output(self):
        partial = (self.root / runner.OUTPUT).with_name('family_g_15.building')
        def fail(*args, **kwargs):
            partial.mkdir()
            (partial / 'partial.txt').write_bytes(b'preserved work')
            raise ValueError('Synthetic read failure')
        result = self.execute(mode='run', producer=SimpleNamespace(produce=fail),
                              context=SimpleNamespace(protocol=self.protocol()))
        self.assertEqual(result['status'], 'failed')
        self.assertEqual((partial / 'partial.txt').read_bytes(), b'preserved work')
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_unsealed_producer_result_is_never_completed(self):
        def no_seal(*args, **kwargs):
            folder = self.root / runner.OUTPUT
            folder.mkdir()
            (folder / 'unsealed.txt').write_text('synthetic', encoding='utf-8')
        result = self.execute(mode='run', producer=SimpleNamespace(produce=no_seal),
                              context=SimpleNamespace(protocol=self.protocol()))
        self.assertEqual(result['status'], 'failed')

    def test_complete_result_is_preserved_without_rerunning_producer(self):
        folder = self.make_output()
        before = (folder / 'complete.json').read_bytes()
        producer = SimpleNamespace(produce=Mock(side_effect=AssertionError('Already completed')))
        result = self.execute(mode='run', producer=producer)
        self.assertEqual(result['status'], 'verified')
        producer.produce.assert_not_called()
        self.assertEqual((folder / 'complete.json').read_bytes(), before)

    def test_building_blocks_even_when_a_complete_output_also_exists(self):
        folder = self.make_output()
        building = folder.with_name(folder.name + '.building')
        building.mkdir()
        (building / 'partial.txt').write_bytes(b'preserve partial')
        result = self.execute(mode='collect')
        self.assertEqual(result['status'], 'incomplete_output')
        self.assertEqual((building / 'partial.txt').read_bytes(), b'preserve partial')

    def test_changed_sealed_audit_is_rejected(self):
        folder = self.make_output()
        (folder / runner.AGGREGATE_FILES[0]).write_bytes(b'changed unsealed table')
        with self.assertRaisesRegex(ValueError, 'Changed sealed result'):
            runner.verify_output(self.root)

    def test_changed_audit_code_is_rejected(self):
        self.make_output()
        self.code.write_bytes(b'# Changed scientific audit\n')
        with self.assertRaisesRegex(ValueError, 'Changed producer code'):
            runner.verify_output(self.root)

    def test_omitted_required_code_fingerprint_is_rejected(self):
        code = self.protocol()['code_sha256']
        del code['capsule_spatial_audit.py']
        self.make_output(overrides={'code_sha256': code})
        with self.assertRaisesRegex(ValueError, 'Missing required spatial audit code'):
            runner.verify_output(self.root)

    def test_resealed_parent_output_invalidates_lineage(self):
        self.make_output()
        folder = self.root / runner.propagation.OUTPUT
        (folder / 'synthetic.csv').write_bytes(b'fixture,value\nchanged,1\n')
        self.reseal(folder)
        with self.assertRaisesRegex(ValueError, 'Changed supporting-stage seal'):
            runner.verify_output(self.root)

    def test_wrong_parent_protocol_digest_rejected(self):
        self.make_output(overrides={'source_protocol_sha256': 'f' * 64})
        with self.assertRaisesRegex(ValueError, 'Changed supporting-stage protocol'):
            runner.verify_output(self.root)

    def test_wrong_archive_anchor_rejected_despite_matching_parent_seal(self):
        self.make_output(overrides={'h1a_sha256': 'f' * 64})
        with self.assertRaisesRegex(ValueError, 'Source provenance mismatch'):
            runner.verify_output(self.root)

    def test_unexpected_execution_policy_or_model_product_rejected(self):
        cases = ({'inference': True}, {'test_access': True}, {'retraining': True},
                 {'model_promotion': True}, {'inference': 0}, {'seeds': [42, 123]},
                 {'source_profile_validation': 'descriptors were recomputed'},
                 {'spatial_pixels_recomputed': False},
                 {'models': self.protocol()['models'][:-1]})
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.make_output(overrides=overrides)
                with self.assertRaisesRegex(ValueError, 'Unexpected G6h.3c'):
                    runner.verify_output(self.root)

    def test_incomplete_source_counts_or_new_inference_cannot_be_collected(self):
        folder = self.make_output()
        for key, changed in (('prediction_trace_matches', 2399), ('profile_schema_matches', 2498),
                             ('manual_matches', 98), ('new_inference', 1),
                             ('overlap_rows_matched', 19007)):
            with self.subTest(field=key):
                with (folder / 'source_replay.csv').open('w', newline='', encoding='utf-8') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(runner.SOURCE_REPLAY_COUNTS))
                    writer.writeheader()
                    writer.writerow(dict(runner.SOURCE_REPLAY_COUNTS, **{key: changed}))
                self.reseal(folder)
                with self.assertRaisesRegex(ValueError, 'Incomplete saved-source validation'):
                    runner.verify_output(self.root)

    def test_duplicate_source_replay_rows_are_rejected(self):
        folder = self.make_output()
        path = folder / 'source_replay.csv'
        lines = path.read_text().splitlines()
        path.write_text('\n'.join(lines + lines[1:]) + '\n', encoding='utf-8')
        self.reseal(folder)
        with self.assertRaisesRegex(ValueError, 'Invalid saved-source validation schema'):
            runner.verify_output(self.root)

    def test_current_protocol_difference_is_not_silently_accepted(self):
        self.make_output()
        with self.assertRaisesRegex(ValueError, 'Current source protocol differs'):
            runner.verify_output(self.root, expected_protocol=dict(self.protocol(), new_policy='changed'))

    def test_missing_aggregate_is_rejected_even_after_resealing(self):
        folder = self.make_output()
        (folder / runner.AGGREGATE_FILES[0]).unlink()
        self.reseal(folder)
        with self.assertRaisesRegex(ValueError, 'Required G6h.3c aggregate or local audit missing'):
            runner.verify_output(self.root)

    def test_missing_viewer_cannot_be_called_complete_even_after_resealing(self):
        folder = self.make_output()
        (folder / 'viewer.html').unlink()
        self.reseal(folder)
        with self.assertRaisesRegex(ValueError, 'Required G6h.3c aggregate or local audit missing'):
            runner.verify_output(self.root)

    def test_bundle_is_fixed_subset_without_images_viewer_or_per_image_details(self):
        self.make_output(extras={'viewer.html': b'<html>synthetic local viewer</html>',
            'overlays/synthetic.png': b'not a real image', 'masks/synthetic.png': b'synthetic',
            'profile.csv': b'synthetic per-image profile', 'detail.csv': b'synthetic image detail',
            'exam_summary.csv': b'synthetic per-exam detail', 'descriptor_cases.csv': b'synthetic cases',
            'exclusions.csv': b'synthetic individual exclusions'})
        target = self.root / 'bundle.zip'
        info = runner.make_bundle(self.root, target, {'status': 'synthetic'}, {'fixture': True})
        manifest = runner.common.verify_bundle(target)
        expected = {runner.STAGE + '/' + name for name in (*runner.AGGREGATE_FILES, 'protocol.json')}
        expected.update({'sources/G6h.3b/protocol.json', 'sources/G6h.3a/protocol.json',
                         'sources/H4a.1/protocol.json', 'run_report.json',
                         'preflight.json', 'bundle_manifest.json'})
        with ZipFile(target) as archive:
            self.assertEqual(set(archive.namelist()), expected)
        self.assertEqual(set(manifest['files']), expected - {'bundle_manifest.json'})
        self.assertEqual(info['sha256'], runner.common.digest(target))

    def test_existing_bundle_target_is_preserved(self):
        self.make_output()
        target = self.root / 'bundle.zip'
        target.write_bytes(b'existing artifact')
        with self.assertRaises(FileExistsError):
            runner.make_bundle(self.root, target, {}, {})
        self.assertEqual(target.read_bytes(), b'existing artifact')

    def test_source_change_during_bundle_creation_prevents_publication(self):
        self.make_output()
        calls = 0
        def verifier(*args, **kwargs):
            nonlocal calls
            info = runner.verify_output(*args, **kwargs)
            calls += 1
            if calls == 2:
                info = dict(info, source_seal_sha256='f' * 64)
            return info
        target = self.root / 'bundle.zip'
        with self.assertRaisesRegex(ValueError, 'lineage changed'):
            runner.make_bundle(self.root, target, {}, {}, verifier=verifier)
        self.assertFalse(target.exists())

    def test_collection_and_completed_run_do_not_import_cpu_packages_or_producer(self):
        self.make_output()
        for mode in ('collect', 'run'):
            with self.subTest(mode=mode):
                reports = self.root / ('reports_' + mode)
                reports.mkdir()
                with patch.object(runner, 'inspect_environment', side_effect=AssertionError('No environment probe')), \
                     patch.object(runner.importlib, 'import_module', side_effect=AssertionError('No scientific import')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    report, code = runner.run(self.root, mode, reports)
                self.assertEqual((code, report['status']), (0, 'verified'))
                self.assertEqual(report['collection']['status'], 'completed')
                preflight = runner.common.load(reports / 'preflight.json')
                self.assertIsNone(preflight['environment'])
                self.assertIsNone(preflight['archive'])

    def test_missing_output_collect_returns_nonzero_and_report(self):
        reports = self.root / 'reports'
        reports.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            report, code = runner.run(self.root, 'collect', reports)
        self.assertEqual((code, report['status']), (2, 'missing_output'))
        self.assertTrue((reports / 'run_report.json').is_file())
        self.assertFalse((reports / 'capsule_spatial_bundle.zip').exists())

    def test_check_prepares_current_root_but_does_not_produce(self):
        reports = self.root / 'reports'
        reports.mkdir()
        context = SimpleNamespace(protocol=self.protocol())
        producer = SimpleNamespace(prepare=Mock(return_value=context), produce=Mock())
        environment = dict(execution='cpu', cuda_required=False, packages={'fixture': {'status': 'ok'}})
        with patch.object(runner, 'inspect_environment', return_value=environment), \
             patch.object(runner, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', return_value=producer), \
             contextlib.redirect_stdout(io.StringIO()):
            report, code = runner.run(self.root, 'check', reports)
        self.assertEqual((code, report['status']), (0, 'ready'))
        producer.prepare.assert_called_once_with(self.root)
        producer.produce.assert_not_called()
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_missing_dependency_blocks_without_producer_import(self):
        reports = self.root / 'reports'
        reports.mkdir()
        environment = dict(packages={'opencv': {'status': 'missing', 'error': 'synthetic missing cv2'}})
        with patch.object(runner, 'inspect_environment', return_value=environment), \
             patch.object(runner, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', side_effect=AssertionError('No producer import')), \
             contextlib.redirect_stdout(io.StringIO()):
            report, code = runner.run(self.root, 'run', reports)
        self.assertEqual((code, report['status']), (2, 'blocked_inputs'))
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_source_preparation_error_is_reported_without_starting_audit(self):
        reports = self.root / 'reports'
        reports.mkdir()
        producer = SimpleNamespace(prepare=Mock(side_effect=ValueError('Synthetic invalid source')), produce=Mock())
        with patch.object(runner, 'inspect_environment', return_value={'packages': {}}), \
             patch.object(runner, 'inspect_inputs', return_value=[]), \
             patch.object(runner.importlib, 'import_module', return_value=producer), \
             contextlib.redirect_stdout(io.StringIO()):
            report, code = runner.run(self.root, 'run', reports)
        self.assertEqual((code, report['status']), (2, 'blocked_inputs'))
        self.assertIn('Synthetic invalid source', report['stages'][0]['issues'][0])
        producer.produce.assert_not_called()


if __name__ == '__main__':
    unittest.main()

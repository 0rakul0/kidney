"""Synthetic orchestration, provenance and export checks; no medical/GPU data."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from src.segmentation.experiments import capsule_propagation_validation as runner


class CapsulePropagationValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='capsule_propagation_synthetic_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.code = self.root / 'src/segmentation/experiments/synthetic_producer.py'
        self.code.parent.mkdir(parents=True)
        self.code.write_text('# Explicitly synthetic producer fixture.\n', encoding='utf-8')
        self.backend = self.root / 'src/segmentation/synthetic_backend.py'
        self.backend.write_text('# Explicitly synthetic frozen inference fixture.\n', encoding='utf-8')
        self.provenance = dict(
            h1a_sha256='a' * 64, h1b_sha256='b' * 64, source_sha256='c' * 64,
            test_access=False, exploratory=True, prior_test_exposure=True,
            validation_images=50, paired_images=49, seeds=list(runner.SEEDS),
            code_sha256={self.code.name:runner.common.digest(self.code)},
        )
        for label, stage in runner.SOURCE_STAGES.items():
            spec = runner.common.SPEC[stage]
            folder = self.root / spec['output']
            folder.mkdir(parents=True)
            p = dict(self.provenance, stage=label,
                     models=runner.common.CAP_MODELS if stage == 'capsule' else runner.common.MODELS)
            self.write_json(folder / 'protocol.json', p)
            for name in spec['files']:
                (folder / name).write_bytes(b'fixture,value\nsynthetic,0\n')
            self.reseal(folder)

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

    def reseal(self, folder):
        self.write_json(folder / 'complete.json', {'sha256': {
            path.relative_to(folder).as_posix():runner.common.digest(path)
            for path in sorted(folder.rglob('*'))
            if path.is_file() and path != folder / 'complete.json'
        }})

    def protocol(self):
        return dict(self.provenance, stage=runner.STAGE, model_promotion=False,
            inner_models=list(runner.INNER_MODELS), capsule_models=list(runner.CAPSULE_MODELS),
            models=[m + '__' + c for m in runner.INNER_MODELS for c in runner.CAPSULE_MODELS],
            source_seals={label:runner.common.digest(self.root / runner.common.SPEC[stage]['output'] / 'complete.json')
                          for label, stage in runner.SOURCE_STAGES.items()},
            inference_code_sha256={'src/segmentation/synthetic_backend.py':runner.common.digest(self.backend)})

    def make_output(self, extras=None, overrides=None):
        folder = self.root / runner.OUTPUT
        folder.mkdir(parents=True, exist_ok=True)
        p = self.protocol()
        p.update(overrides or {})
        self.write_json(folder / 'protocol.json', p)
        for name in runner.AGGREGATE_FILES:
            (folder / name).write_bytes(b'fixture,value\nsynthetic,0\n')
        with (folder / 'replay_summary.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=('model','seed','n_images','exact_matches','profile_rows','profile_matches'))
            writer.writeheader()
            for model in runner.INNER_MODELS:
                for seed in runner.SEEDS:
                    writer.writerow(dict(model=model, seed=seed, n_images=50, exact_matches=50,
                                         profile_rows=50, profile_matches=50))
        for name, data in (extras or {}).items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        self.reseal(folder)
        return folder

    def execute(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.execute_plan(self.root, **kwargs)

    def test_new_run_requires_cuda_and_does_not_call_inference(self):
        producer = SimpleNamespace(propagate=Mock(side_effect=AssertionError('No CUDA')))
        result = self.execute(mode='run', producer=producer,
                              context=SimpleNamespace(protocol=self.protocol()), cuda_available=False)
        self.assertEqual(result['status'], 'pending_cuda')
        producer.propagate.assert_not_called()
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_check_reports_ready_without_creating_scientific_outputs(self):
        producer = SimpleNamespace(propagate=Mock())
        result = self.execute(mode='check', producer=producer,
                              context=SimpleNamespace(protocol=self.protocol()), cuda_available=True)
        self.assertEqual(result['status'], 'ready')
        producer.propagate.assert_not_called()
        self.assertFalse((self.root / runner.OUTPUT).exists())

    def test_successful_run_closes_only_after_output_verification(self):
        producer = SimpleNamespace(propagate=Mock(side_effect=lambda *a,**k:self.make_output()))
        result = self.execute(mode='run', producer=producer,
                              context=SimpleNamespace(protocol=self.protocol()), cuda_available=True)
        self.assertEqual(result['status'], 'completed')
        producer.propagate.assert_called_once()
        self.assertEqual(result['source_seal_sha256'],runner.common.digest(self.root / runner.OUTPUT / 'complete.json'))

    def test_complete_output_is_preserved_without_new_inference(self):
        folder = self.make_output()
        before = (folder / 'complete.json').read_bytes()
        producer = SimpleNamespace(propagate=Mock(side_effect=AssertionError('Already complete')))
        result = self.execute(mode='run', producer=producer, cuda_available=False)
        self.assertEqual(result['status'], 'verified')
        producer.propagate.assert_not_called()
        self.assertEqual(before, (folder / 'complete.json').read_bytes())

    def test_building_folder_is_preserved_and_not_treated_as_complete(self):
        folder = self.make_output(extras={'partial.txt':b'synthetic incomplete work'})
        building = folder.with_name(folder.name + '.building')
        folder.rename(building)
        before = (building / 'partial.txt').read_bytes()
        result = self.execute(mode='collect')
        self.assertEqual(result['status'], 'incomplete_output')
        self.assertEqual((building / 'partial.txt').read_bytes(), before)
        self.assertFalse(folder.exists())

    def test_source_resealed_after_production_invalidates_lineage(self):
        self.make_output()
        source = self.root / runner.common.SPEC['capsule']['output']
        (source / 'summary.csv').write_bytes(b'fixture,value\nsynthetic_changed,1\n')
        self.reseal(source)
        with self.assertRaisesRegex(ValueError, 'Changed supporting-stage seal'):
            runner.verify_output(self.root)

    def test_source_from_different_archive_is_rejected_even_if_new_seal_is_linked(self):
        source = self.root / runner.common.SPEC['profile']['output']
        p = runner.common.load(source / 'protocol.json')
        p['source_sha256'] = 'f' * 64
        self.write_json(source / 'protocol.json', p)
        self.reseal(source)
        self.make_output()
        with self.assertRaisesRegex(ValueError, 'Source provenance mismatch'):
            runner.verify_output(self.root)

    def test_changed_inference_code_rejects_otherwise_complete_output(self):
        self.make_output()
        self.backend.write_text('# Changed synthetic implementation.\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Changed producer code'):
            runner.verify_output(self.root)

    def test_incomplete_mask_or_profile_replay_cannot_be_collected(self):
        folder = self.make_output()
        path = folder / 'replay_summary.csv'
        original = path.read_text()
        for replacement in ('50,49,50,50', '50,50,50,49'):
            with self.subTest(replacement=replacement):
                path.write_text(original.replace('50,50,50,50',replacement,1),encoding='utf-8')
                self.reseal(folder)
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    runner.verify_output(self.root)

    def test_wrong_model_product_and_changed_expected_protocol_are_rejected(self):
        wrong = self.protocol()['models'][:-1]
        self.make_output(overrides={'models':wrong})
        with self.assertRaisesRegex(ValueError, 'model/capsule product'):
            runner.verify_output(self.root)
        self.make_output()
        changed = dict(self.protocol(), extra_policy='different')
        with self.assertRaisesRegex(ValueError, 'Current source protocol differs'):
            runner.verify_output(self.root, expected_protocol=changed)

    def test_bundle_excludes_per_image_artifacts_and_has_its_own_manifest(self):
        self.make_output(extras={'masks/synthetic.png':b'not a real image',
                                 'best.pth':b'not real weights',
                                 'profile.csv':b'synthetic per-image table',
                                 'replay.csv':b'synthetic per-image replay'})
        target = self.root / 'bundle.zip'
        info = runner.make_bundle(self.root, target, {'status':'synthetic'}, {'fixture':True})
        manifest = runner.common.verify_bundle(target)
        expected = {runner.STAGE + '/' + n for n in (*runner.AGGREGATE_FILES,'protocol.json')}
        expected.update({'sources/G6h.3a/protocol.json','sources/H4a.1/protocol.json',
                         'run_report.json','preflight.json','bundle_manifest.json'})
        with ZipFile(target) as archive:
            self.assertEqual(set(archive.namelist()),expected)
        self.assertEqual(info['sha256'],runner.common.digest(target))
        self.assertEqual(set(manifest['files']), expected-{'bundle_manifest.json'})

    def test_collection_without_environment_or_producer_import(self):
        self.make_output()
        reports = self.root / 'synthetic_reports'
        reports.mkdir()
        with patch.object(runner.common,'inspect_environment',side_effect=AssertionError('No environment probe')), \
             patch.object(runner.importlib,'import_module',side_effect=AssertionError('No scientific import')), \
             contextlib.redirect_stdout(io.StringIO()):
            report,code = runner.run(self.root,'collect',reports)
        self.assertEqual(code,0)
        self.assertEqual(report['status'],'verified')
        self.assertEqual(report['collection']['status'],'completed')
        preflight=runner.common.load(reports/'preflight.json')
        self.assertIsNone(preflight['environment'])
        self.assertIsNone(preflight['archive'])

    def test_missing_output_collect_returns_nonzero_diagnostic(self):
        reports = self.root / 'synthetic_reports'
        reports.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            report, code = runner.run(self.root,'collect',reports)
        self.assertEqual(code,2)
        self.assertEqual(report['status'],'missing_output')
        self.assertTrue((reports/'run_report.json').is_file())
        self.assertFalse((reports/'capsule_propagation_bundle.zip').exists())

    def test_preflight_closes_backend_without_running_inference(self):
        reports = self.root / 'synthetic_reports'
        reports.mkdir()
        backend = SimpleNamespace(close=Mock())
        context = SimpleNamespace(protocol=self.protocol(),backend=backend)
        producer = SimpleNamespace(prepare=Mock(return_value=context),propagate=Mock())
        environment = dict(cuda_available=True,packages={'synthetic':{'status':'ok'}})
        with patch.object(runner.common,'inspect_environment',return_value=environment), \
             patch.object(runner,'inspect_inputs',return_value=[]), \
             patch.object(runner.importlib,'import_module',return_value=producer), \
             contextlib.redirect_stdout(io.StringIO()):
            report,code=runner.run(self.root,'check',reports)
        self.assertEqual((code,report['status']),(0,'ready'))
        producer.propagate.assert_not_called()
        backend.close.assert_called_once_with()

    def test_bundle_creation_refuses_existing_target(self):
        self.make_output()
        target = self.root / 'bundle.zip'
        target.write_bytes(b'preserve existing artifact')
        with self.assertRaises(FileExistsError):
            runner.make_bundle(self.root,target,{}, {})
        self.assertEqual(target.read_bytes(),b'preserve existing artifact')

    def test_source_change_during_collection_prevents_publication(self):
        self.make_output()
        call_count=0
        def verifier(*args,**kwargs):
            nonlocal call_count
            info=runner.verify_output(*args,**kwargs)
            call_count+=1
            if call_count==2:
                info=dict(info,source_seal_sha256='f'*64)
            return info
        target=self.root/'bundle.zip'
        with self.assertRaisesRegex(ValueError,'lineage changed'):
            runner.make_bundle(self.root,target,{}, {},verifier=verifier)
        self.assertFalse(target.exists())


if __name__ == '__main__':
    unittest.main()

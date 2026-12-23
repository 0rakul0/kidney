"""Synthetic end-to-end scientific-loop tests; no checkpoint or CUDA execution.

The historical-profile fixture is recomputed with the unchanged H1/H2/H3
functions, then serialized as CSV. No production result seal is fabricated.
"""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from src.segmentation.experiments import capsule_propagation as numeric
from src.segmentation.experiments import capsule_propagation_audit as audit
from src.segmentation.experiments import cortical_features as features
from src.segmentation.experiments import cortical_quality as quality
from src.segmentation.experiments import h1_cortical_audit as h1
from src.segmentation.experiments import h1b_cortical_audit as h1b


FIXTURE_SPEC = importlib.util.spec_from_file_location(
    'synthetic_profile_fixture_for_propagation', Path(__file__).with_name('test_cortical_profile.py'))
fixture = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(fixture)


def candidate_masks(base):
    """Three distinct invented additions, using the real G6h.3a expansion rule."""
    probability = np.full(base.shape, .10, dtype=np.float32)
    probability[:base.shape[0] // 3] = .36
    probability[base.shape[0] // 3:2 * base.shape[0] // 3] = .32
    return quality.expand_capsule(base, probability)[0]


class SyntheticFrozenInference:
    """An injected backend that proves the supplied capsule affects prediction."""
    def __init__(self, cases, corrupt_baseline=False):
        self.cases = {case[0]: case for case in cases}
        self.corrupt_baseline = corrupt_baseline
        self.calls = []

    def infer(self, name, image, capsule, model, seed):
        _, _, original, base, maps, _ = self.cases[name]
        if not np.array_equal(image, original):
            raise AssertionError('The loop did not pass the original grayscale image')
        self.calls.append((name, model, seed, capsule.copy()))
        pred = maps[model, seed].copy()
        added = capsule & ~base
        pred[added] = 1
        if self.corrupt_baseline and np.array_equal(capsule, base):
            y, x = np.argwhere(base)[0]
            pred[y, x] = 0 if pred[y, x] else 1
        return pred, dict(synthetic_backend=True, capsule_pixels=int(capsule.sum()))


def make_context(cases, old_rows, corrupt_baseline=False):
    rows = [dict(filename=case[0], exam_id=case[1]) for case in cases]
    sources = {case[0]:dict(paired=str(int(len(case[5]) == 2))) for case in cases}
    ar = SimpleNamespace(a=h1, rows=rows, src=sources, models=tuple(h1b.MODELS),
                         seeds=tuple(h1b.SEEDS), cases=lambda:iter(cases))
    manual_sources = {}
    for name, exam, _, _, _, readers in cases:
        for reader, labels, manual in readers:
            manual_sources[name, exam, reader] = dict(
                filename=name, exam=exam, reader=reader,
                manual_capsule_sha256=h1.bytes_hash(manual),
                reader_labels_sha256=h1.bytes_hash(labels),
                height_px=str(manual.shape[0]), width_px=str(manual.shape[1]))
    models = tuple(audit.arm_name(model,candidate) for model in ar.models for candidate in audit.CAPSULES)
    return SimpleNamespace(ar=ar, backend=SyntheticFrozenInference(cases,corrupt_baseline),
        models=models, manual_sources=manual_sources,
        old_profiles=quality.index_unique(copy.deepcopy(old_rows),quality.profile_key))


class CapsulePropagationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = fixture.synthetic_cases()
        legacy = fixture.synthetic_producer_tables(cls.cases)
        old_rows, cls.fields = quality.build_profiles(*legacy[:4], features.FIELDS)
        cls.old_rows = fixture.csv_roundtrip(old_rows)
        cls.context = make_context(cls.cases, cls.old_rows)
        cls.temporary = tempfile.TemporaryDirectory(prefix='capsule_propagation_loop_synthetic_')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name)
        cls.written = {}

        def writer(path, pred):
            cls.written[path.relative_to(cls.directory).as_posix()] = pred.copy()
            path.write_bytes(b'synthetic mask fixture\n' + pred.tobytes())

        with contextlib.redirect_stdout(io.StringIO()):
            cls.tables = audit.produce_tables(cls.context, cls.directory,
                candidate_loader=lambda ar,name,base:candidate_masks(base),
                mask_writer=writer, bootstrap=32)

    def _abort_run(self, context, *, loader=None):
        with tempfile.TemporaryDirectory(prefix='capsule_propagation_failure_synthetic_') as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                return audit.produce_tables(context,Path(directory),
                    candidate_loader=loader or (lambda ar,name,base:candidate_masks(base)),
                    mask_writer=lambda path,pred:path.write_bytes(b'synthetic fixture'),bootstrap=8)

    def test_every_capsule_reaches_every_frozen_model_seed_and_image(self):
        expected_count = len(self.cases) * len(h1b.MODELS) * len(h1b.SEEDS) * len(audit.CAPSULES)
        self.assertEqual(len(self.context.backend.calls),expected_count)
        self.assertEqual(len(self.written),expected_count)
        for name,_,_,base,_,_ in self.cases:
            expected = candidate_masks(base)
            sizes = [int(expected[c].sum()) for c in audit.CAPSULES]
            self.assertEqual(sizes,sorted(set(sizes)))
            for model in h1b.MODELS:
                for seed in h1b.SEEDS:
                    calls=[cap for n,m,s,cap in self.context.backend.calls if (n,m,s)==(name,model,seed)]
                    self.assertEqual(len(calls),4)
                    for candidate,cap in zip(audit.CAPSULES,calls):
                        np.testing.assert_array_equal(cap,expected[candidate])

    def test_new_pixels_are_classified_and_change_the_recomputed_profile(self):
        name,exam,image,base,maps,_=self.cases[0]
        model,seed=h1b.MODELS[0],h1b.SEEDS[0]
        profiles={(row['model'],row['seed']):row for row in self.tables['profile'] if row['filename']==name}
        baseline=profiles[audit.arm_name(model,'native04'),seed]
        expected=candidate_masks(base)
        self.assertEqual(len(self.fields),41)
        for candidate in audit.CAPSULES[1:]:
            row=profiles[audit.arm_name(model,candidate),seed]
            self.assertTrue(set(self.fields)<=set(row))
            added=expected[candidate]&~base
            self.assertGreater(int(added.sum()),0)
            self.assertEqual(row['cortex__area_px'],baseline['cortex__area_px']+int(added.sum()))
            path=f'masks/{model}/{candidate}/s{seed}/{name}'
            pred=self.written[path]
            self.assertTrue(np.all(pred[added]==1))
            measured=features.describe(image,pred==1,erosion=0)
            self.assertEqual(row['cortex__mean_gray'],measured['mean_gray'])
            self.assertNotEqual(row['cortex__mean_gray'],baseline['cortex__mean_gray'])
            changes=next(r for r in self.tables['changes'] if
                (r['filename'],r['model'],r['seed'],r['reader'])==(name,audit.arm_name(model,candidate),seed,'A1'))
            self.assertEqual(changes['new_label_1_px'],int(added.sum()))
            self.assertEqual(changes['new_label_0_px'],0)
            # In this fixture the manual capsule equals native04: additions are
            # genuinely reclassified but must remain visible as exterior error.
            self.assertEqual(changes['new_cortex_exterior_px'],int(added.sum()))

    def test_all_explicit_pairs_and_three_seeds_are_retained_without_pseudo_exams(self):
        pairs=set(audit.arm_pairs(h1b.MODELS))
        self.assertEqual(len(pairs),16)
        for name in ('contrasts','overlap_contrasts','change_contrasts'):
            with self.subTest(table=name):
                self.assertEqual({(r['model'],r['control']) for r in self.tables[name]},pairs)
        for model in self.context.models:
            self.assertEqual({r['seed'] for r in self.tables['profile'] if r['model']==model},set(h1b.SEEDS))
        replay=self.tables['replay_summary']
        self.assertEqual(len(replay),len(h1b.MODELS)*len(h1b.SEEDS))
        self.assertTrue(all(r['n_images']==r['exact_matches']==r['profile_rows']==r['profile_matches']==4 for r in replay))
        summary=next(r for r in self.tables['overlap_summary'] if r['reference']=='A1__sector_0' and r['metric']=='dice')
        self.assertEqual((summary['n_images'],summary['n_exams']),(4,3))

    def test_reader_profiles_are_not_replicated_and_missing_a2_is_not_fabricated(self):
        readers=[r for r in self.tables['profile'] if r['model'] in ('A1','A2')]
        self.assertEqual(len(readers),7)
        self.assertEqual(len(self.tables['reader_profile_replay']),7)
        self.assertEqual(len(self.tables['sources']),4)
        self.assertTrue(all(r['seed']==0 for r in readers))
        self.assertEqual(len({(r['filename'],r['model']) for r in readers}),7)
        self.assertFalse(any(r['filename']=='synthetic_3.png' and r['model']=='A2' for r in readers))
        self.assertFalse(any(r['filename']=='synthetic_3.png' and r['reference']=='A2_49' for r in self.tables['errors']))

    def test_wrong_baseline_mask_aborts_before_candidate_comparison(self):
        context=make_context(self.cases,self.old_rows,corrupt_baseline=True)
        with self.assertRaisesRegex(ValueError,'Exact native04 inner replay failed'):
            self._abort_run(context)
        self.assertEqual(len(context.backend.calls),1)

    def test_mismatched_archived_baseline_profile_aborts(self):
        context=make_context(self.cases,self.old_rows)
        name,exam=self.cases[0][:2]
        row=context.old_profiles[name,exam,h1b.MODELS[0],h1b.SEEDS[0]]
        row['cortex__mean_gray']=str(float(row['cortex__mean_gray'])+1)
        with self.assertRaisesRegex(ValueError,'H4a.1 profile replay failed'):
            self._abort_run(context)
        self.assertEqual(len(context.backend.calls),1)

    def test_manual_capsule_fingerprint_mismatch_aborts_before_inference(self):
        context=make_context(self.cases,self.old_rows)
        name,exam=self.cases[0][:2]
        context.manual_sources[name,exam,'A1']['manual_capsule_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'Manual source differs'):
            self._abort_run(context)
        self.assertFalse(context.backend.calls)

    def test_invalid_candidate_band_is_rejected_before_any_inference(self):
        base=self.cases[0][3]
        variants=[]
        wrong=candidate_masks(base)
        wrong['prob_030']=wrong['native04'].copy()
        variants.append(wrong)
        wrong=candidate_masks(base)
        wrong['band_only'][0,0]=True
        variants.append(wrong)
        wrong=candidate_masks(base)
        wrong['native04']=wrong['native04'].astype(np.uint8)
        variants.append(wrong)
        for masks in variants:
            with self.subTest(problem=tuple(int(m.sum()) for m in masks.values())):
                context=make_context(self.cases,self.old_rows)
                with self.assertRaises(ValueError):
                    self._abort_run(context,loader=lambda ar,name,cap,masks=masks:masks)
                self.assertFalse(context.backend.calls)


if __name__ == '__main__':
    unittest.main()

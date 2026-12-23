"""Synthetic contracts, not archived study evidence; no GPU/CV2 required."""
import ast
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock
import numpy as np
from src.segmentation.experiments import capsule_propagation_inference as backend

HERE = Path(backend.__file__).parent


def numeric_producers():
    """Execute original numeric function bodies without importing optional CV2."""
    def load(name, namespace):
        path = HERE / name
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, (ast.Assign, ast.FunctionDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        return NS(**{k: v for k, v in namespace.items() if not k.startswith('__')})
    cg = load('continuous_guide.py', dict(np=np, defaultdict=defaultdict))
    return cg, load('g6g_context.py', dict(np=np, cg=cg))


def records(count=7):
    return [dict(name=f'train_{i}.png', exam=f'train_exam_{i}', fold=i % 3,
                 vector=np.arange(1, 9, dtype=float) * (.01 + .003 * i)) for i in range(count)]


def ops_for(counters=None):
    cg, ctx = numeric_producers()
    counters = counters if counters is not None else defaultdict(int)
    def rank_query(image, mask, library, rows, exam, fold):
        counters['rank'] += 1
        eligible = cg.eligible(rows, exam, fold)
        ranked = [dict(name=r['name'], exam=r['exam'], fold=r['fold'],
                       score=.95 - i * (.01 + .0005 * int(mask.sum()))) for i, r in enumerate(eligible)]
        return eligible, ranked
    def project(image, mask, library, **kwargs):
        counters['project'] += 1
        if kwargs != dict(k=3, exclude_fold=None, exclude_exam='query_exam', deformable=True):
            raise AssertionError('Projection policy changed')
        planes = np.zeros((5, *mask.shape), np.float32)
        planes[0], planes[4] = .5 * mask, mask
        return planes, [dict(donor=d.name, donor_exam=d.exam, donor_fold=d.fold, weight=1 / 3)
                        for d in library[:3]]
    return NS(cg=cg, ctx=ctx, rank_query=rank_query, ma=NS(project=project),
        fusion=NS(geometry=lambda k: np.stack((k * .5, k * .25)).astype(np.float32)),
        torch=NS(cuda=NS(is_available=lambda: False)))


def archive_context(ops, details):
    query = dict(filename='query.png', exam='query_exam', split='val', excluded_fold='',
                 active=str(int(details['active'])), n_eligible_exams=str(details['n_eligible_exams']),
                 n_neighbors=str(len(details['neighbors'])))
    for prefix in ('pred_', 'prior_', 'scale_', 'spread_'):
        query.update({prefix + f: str(details[prefix + f]) for f in ops.cg.FIELDS})
    neighbors = [dict(filename='query.png', query_exam='query_exam', split='val', **r)
                 for r in details['neighbors']]
    return query, neighbors


class ContextTests(unittest.TestCase):
    def test_import_has_no_gpu_or_cv2_dependency(self):
        code = ('import sys; from src.segmentation.experiments import capsule_propagation_inference; '
                'assert "torch" not in sys.modules; assert "cv2" not in sys.modules')
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=HERE.parents[2], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_context_equals_original_reconstruction(self):
        ops, rows = ops_for(), records()
        current, details = backend.context_for_query(ops, np.zeros((5, 5), np.uint8), np.ones((5, 5), bool), [], rows, 'query_exam')
        query, neighbors = archive_context(ops, details)
        query.update({'ref_' + f: '9999' for f in ops.cg.FIELDS})
        previous = ops.ctx.recover(rows, query, neighbors, 'query_exam', None)
        for model in backend.VARIANTS:
            self.assertEqual(current[model].dtype, np.float32)
            np.testing.assert_array_equal(current[model], previous[model])

    def test_candidate_changes_individual_but_not_prior(self):
        ops, rows = ops_for(), records()
        image = np.zeros((5, 5), np.uint8)
        base = np.zeros(image.shape, bool)
        base[1:4, 1:4] = True
        a, _ = backend.context_for_query(ops, image, base, [], rows, 'query_exam')
        b, _ = backend.context_for_query(ops, image, np.ones_like(base), [], rows, 'query_exam')
        np.testing.assert_array_equal(a['G6g_mean'], b['G6g_mean'])
        np.testing.assert_array_equal(b['G6g_none'], np.zeros(4, np.float32))
        self.assertFalse(np.array_equal(a['G6g_individual'], b['G6g_individual']))

    def test_original_prior_fallback(self):
        contexts, details = backend.context_for_query(ops_for(), np.zeros((3, 3), np.uint8), np.ones((3, 3), bool), [], records(3), 'query_exam')
        self.assertFalse(details['active'])
        self.assertEqual(details['neighbors'], [])
        np.testing.assert_array_equal(contexts['G6g_individual'], contexts['G6g_mean'])


class TrainingTests(unittest.TestCase):
    def fixture(self):
        image = np.arange(36, dtype=np.uint8).reshape(6, 6)
        cap = np.zeros(image.shape, bool)
        cap[1:5, 1:5] = True
        labels = np.zeros(image.shape, np.uint8)
        labels[1, 1], labels[2, 2], labels[3, 3] = 1, 2, 3
        rows = [dict(filename=f'{split}_{i}.png', exam_id=f'{split}_exam_{i}', split=split,
                     held_out_fold=str(i % 3), full_sha256=backend.array_hash(image))
                for i, split in enumerate(('train', 'val', 'train'))]
        calls, manual = [], {r['filename']: cap.copy() for r in rows}
        def read_labels(name, reader):
            if name.startswith('val'):
                raise AssertionError('Query annotation read')
            calls.append((name, reader))
            return labels.copy(), manual[name].copy(), labels == 1
        ar = NS(a=NS(SOURCE=Path('capsules')), o=NS(FULL=Path('raw'), labels=read_labels,
            pipe=NS(read_gray=lambda path: cap.astype(np.uint8) * 255 if 'capsules' in str(path) else image.copy()),
            dimensions=lambda mask: (np.s_[:, :], mask.shape)))
        ops = NS(ma=NS(make_donor=lambda name, exam, fold, *args: NS(name=name, exam=exam, fold=fold)),
                 cg=NS(reference=lambda *args: (np.arange(8, dtype=float), None, None)))
        hashes, manifest, queries = {}, [], {}
        for row in rows:
            if row['split'] != 'train':
                continue
            n, e = row['filename'], row['exam_id']
            hashes[n] = dict(filename=n, split='train', exam=e, sha256_a=backend.array_hash(labels),
                sha256_b=backend.array_hash(labels), capsule_a=backend.array_hash(cap), capsule_b=backend.array_hash(cap), paired=1)
            manifest.append(dict(filename=n, exam=e, fold=int(row['held_out_fold']), eligible=True,
                image_sha256=backend.array_hash(image), capsule_sha256=backend.array_hash(cap),
                reader1_sha256=backend.array_hash(labels), reader2_sha256=backend.array_hash(labels)))
            queries[n] = dict(image_sha256=backend.array_hash(image), capsule_sha256=backend.array_hash(cap))
        return ar, rows, ops, manifest, hashes, queries, calls, manual

    def test_reads_and_fingerprints_only_train(self):
        ar, rows, ops, manifest, hashes, queries, calls, _ = self.fixture()
        files = []
        donors, vectors = backend.training_library(ar, rows, ops, manifest, hashes, queries, files.append)
        self.assertEqual((len(donors), len(vectors), len(calls), len(files)), (2, 2, 4, 20))
        self.assertTrue(all(n.startswith('train') for n, _ in calls))
        self.assertTrue(all(path.name.startswith('train') for path in files))

    def test_manual_capsule_drift_outside_tissues_aborts(self):
        ar, rows, ops, manifest, hashes, queries, _, manual = self.fixture()
        manual['train_0.png'][0, 0] = True
        with self.assertRaisesRegex(ValueError, 'training annotation/capsule'):
            backend.training_library(ar, rows, ops, manifest, hashes, queries)

    def test_changed_donor_manifest_aborts(self):
        ar, rows, ops, manifest, hashes, queries, _, _ = self.fixture()
        manifest[0]['fold'] = 9
        with self.assertRaisesRegex(ValueError, 'donor library differs'):
            backend.training_library(ar, rows, ops, manifest, hashes, queries)


class Atlas(dict):
    def close(self):
        pass


def engine_fixture():
    name, exam = 'query.png', 'query_exam'
    image = np.arange(49, dtype=np.uint8).reshape(7, 7)
    base = np.zeros(image.shape, bool)
    base[2:5, 2:5] = True
    candidate = np.zeros_like(base)
    candidate[1:6, 1:6] = True
    row = dict(filename=name, exam_id=exam, split='val', held_out_fold='0')
    counters, rows = defaultdict(int), records()
    library = [NS(name=r['name'], exam=r['exam'], fold=r['fold']) for r in rows]
    ops = ops_for(counters)
    def dimensions(mask):
        y, x = np.where(mask)
        crop = np.s_[int(y.min()):int(y.max()) + 1, int(x.min()):int(x.max()) + 1]
        return crop, mask[crop].shape
    def preprocess(case, side):
        _, im, mask, target, crop = case
        if side != 0 or target.any():
            raise AssertionError('Resampling or query annotation entered preprocessing')
        return np.stack((im[crop], im[crop] * mask[crop], mask[crop].astype(np.uint8) * 255, target[crop]))
    ar = NS(a=NS(SOURCE=Path('synthetic_capsules')), o=NS(dimensions=dimensions, preprocess=preprocess,
        pipe=NS(read_gray=lambda path: base.astype(np.uint8) * 255), set_seed=lambda seed: None),
        src={name: dict(image_sha256=backend.array_hash(image), predicted_capsule_sha256=backend.array_hash(base))})
    engine = backend.FrozenInference(ar, cache_size=1)
    engine._prepared, engine._cache_signature = True, 'synthetic-instance-only'
    engine._ops, engine._library, engine._records = ops, library, rows
    engine._rows, engine._indices = {name: row}, {name: 0}
    crop, _ = dimensions(base)
    field, _ = ops.ma.project(image[crop], base[crop], library, k=3, exclude_fold=None, exclude_exam=exam, deformable=True)
    guide = np.concatenate((field, ops.fusion.geometry(base[crop])), axis=0)
    contexts, details = backend.context_for_query(ops, image[crop], base[crop], library, rows, exam)
    old_query, old_neighbors = archive_context(ops, details)
    engine._guide_queries = {name: dict(image_sha256=backend.array_hash(image[crop]), capsule_sha256=backend.array_hash(base[crop]))}
    engine._atlas = Atlas({'0': guide.copy()})
    engine._audit_guide_hashes = {name: {'G3b': backend.array_hash(guide)}}
    engine._old_queries, engine._old_neighbors = {name: old_query}, {name: old_neighbors}
    engine._old_contexts = {(name, m): v.copy() for m, v in contexts.items()}
    engine._checkpoints = {(m, s): backend.Checkpoint(m, s, Path('synthetic_base.pth'), 'a' * 64)
                           for m in backend.MODELS for s in backend.SEEDS}
    engine._forward = Mock(side_effect=lambda query, im, mask, model, seed: np.where(mask, 1, 0).astype(np.uint8))
    counters.clear()
    return engine, name, image, base, candidate, counters


class QueryTests(unittest.TestCase):
    def test_candidate_propagates_to_crop_input_guide_context(self):
        engine, name, image, base, candidate, counts = engine_fixture()
        try:
            p, first = engine.infer(name, image, base, 'G3b', 42)
            q, second = engine.infer(name, image, candidate, 'G6g_individual', 123)
            self.assertTrue(first['native04_assets_replayed'])
            self.assertFalse(second['native04_assets_replayed'])
            self.assertEqual(first['crop_yxyx'], [2, 5, 2, 5])
            self.assertEqual(second['crop_yxyx'], [1, 6, 1, 6])
            for field in ('input_sha256', 'guide_sha256'):
                self.assertNotEqual(first[field], second[field])
            self.assertNotEqual(first['context_sha256']['G6g_individual'], second['context_sha256']['G6g_individual'])
            self.assertEqual(first['context_sha256']['G6g_mean'], second['context_sha256']['G6g_mean'])
            np.testing.assert_array_equal(p > 0, base)
            np.testing.assert_array_equal(q > 0, candidate)
            self.assertEqual(counts['project'], 2)
        finally:
            engine.close()

    def test_baseline_guide_difference_aborts_before_forward(self):
        engine, name, image, base, _, _ = engine_fixture()
        engine._atlas['0'][0, 0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'Exact native04 replay failed: guide'):
            engine.infer(name, image, base, 'G3b', 42)
        engine._forward.assert_not_called()
        engine.close()

    def test_baseline_context_difference_aborts_before_forward(self):
        engine, name, image, base, _, _ = engine_fixture()
        engine._old_contexts[name, 'G6g_individual'][0] += .01
        with self.assertRaisesRegex(ValueError, 'Exact native04 replay failed: archived context'):
            engine.infer(name, image, base, 'G6g_individual', 42)
        engine._forward.assert_not_called()
        engine.close()

    def test_disk_cache_reused_across_models_and_seeds_after_ram_eviction(self):
        engine, name, image, base, candidate, counts = engine_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / 'new_cache'
            engine.set_cache_dir(cache)
            try:
                _, initial = engine.infer(name, image, base, 'G3b', 42)
                engine.infer(name, image, candidate, 'G3b', 42)
                _, reused = engine.infer(name, image, base, 'G6g_individual', 2026)
                self.assertEqual((counts['project'], counts['rank']), (2, 2))
                self.assertEqual(initial['guide_sha256'], reused['guide_sha256'])
                self.assertEqual(initial['context_sha256'], reused['context_sha256'])
                self.assertEqual(len(list(cache.glob('*.npz'))), 2)
                self.assertEqual(len(engine._cache), 1)
            finally:
                engine.close()

    def test_changed_cache_aborts(self):
        engine, name, image, base, candidate, _ = engine_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / 'new_cache'
            engine.set_cache_dir(cache)
            try:
                engine.infer(name, image, base, 'G3b', 42)
                path = next(cache.glob('*.npz'))
                engine.infer(name, image, candidate, 'G3b', 42)
                with path.open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'Changed query inference cache'):
                    engine.infer(name, image, base, 'G3b', 123)
            finally:
                engine.close()

    def test_previous_instance_cache_is_rejected(self):
        engine, _, _, _, _, _ = engine_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                engine.set_cache_dir(temporary)
        engine.close()

    def test_changed_image_and_capsule_shrink_abort(self):
        engine, name, image, base, _, _ = engine_fixture()
        changed = image.copy()
        changed[0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'Changed original query image'):
            engine.infer(name, changed, base, 'G3b', 42)
        smaller = base.copy()
        smaller[2, 2] = False
        with self.assertRaisesRegex(ValueError, 'preserving native04'):
            engine.infer(name, image, smaller, 'G3b', 42)
        engine._forward.assert_not_called()
        engine.close()

    def test_output_outside_candidate_is_rejected(self):
        engine, name, image, base, _, _ = engine_fixture()
        engine._forward = Mock(return_value=np.ones_like(image))
        with self.assertRaisesRegex(ValueError, 'Invalid native frozen output'):
            engine.infer(name, image, base, 'G3b', 42)
        engine.close()


class ResidencyTests(unittest.TestCase):
    def test_one_base_per_seed_and_recheck_weight_before_load(self):
        engine, _, _, _, _, _ = engine_fixture()
        events = []
        class Module:
            def __init__(self, *args):
                events.append(('new_base', id(self)))
            def load_state_dict(self, state, strict):
                if not strict:
                    raise AssertionError('Non-strict checkpoint')
            def to(self, device):
                return self
            def eval(self):
                return self
            def requires_grad_(self, enabled):
                if enabled:
                    raise AssertionError('Unfrozen model')
                return self
        class Continuous(Module):
            def __init__(self, base, variant):
                self.base, self.variant = base, variant
                self.adapter = NS(load_state_dict=lambda state, strict: events.append(('adapter', state, strict)))
        def load(path, *, map_location, weights_only):
            self.assertEqual(map_location, 'cpu')
            self.assertTrue(weights_only)
            events.append(('load', str(path)))
            return str(path)
        engine._remember = lambda path, sha: events.append(('hash', str(path)))
        engine._ops = NS(torch=NS(load=load, cuda=NS(is_available=lambda: True,
            empty_cache=lambda: events.append(('empty_cache',)))), fusion=NS(GuidedFamily=Module),
            FamilyF=lambda arm: arm, ContinuousFamily=Continuous)
        engine._checkpoints = {(m, s): backend.Checkpoint(m, s, Path(f'base_{s}.pth'), 'a',
            Path(f'{m}_{s}.pth') if m != 'G3b' else None, 'b') for m in backend.MODELS for s in backend.SEEDS}
        first = engine._ensure_model('G3b', 42)
        wrapper = engine._ensure_model('G6g_none', 42)
        self.assertIs(wrapper.base, first)
        self.assertIs(engine._ensure_model('G6g_mean', 42), wrapper)
        self.assertIs(engine._ensure_model('G3b', 42), first)
        self.assertEqual(sum(e[0] == 'new_base' for e in events), 1)
        second = engine._ensure_model('G3b', 123)
        self.assertIsNot(second, first)
        self.assertEqual(sum(e[0] == 'new_base' for e in events), 2)
        for i, event in enumerate(events):
            if event[0] == 'load':
                # Construction may occur between byte check and loading.
                self.assertIn(('hash', event[1]), events[:i])
        engine.close()


if __name__ == '__main__':
    unittest.main()

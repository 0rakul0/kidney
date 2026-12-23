"""Frozen native inference with capsule-dependent atlas and continuous context.

Importing this module requires only NumPy. Scientific producers and the CUDA
runtime are loaded by ``prepare``; no training producer is executed. Queries
never load a reader label. Their fourth preprocessing plane is a zero-valued
placeholder, which the original collator excludes from the model input.
"""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import copy
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


MODELS = ('G3b', 'G6g_none', 'G6g_mean', 'G6g_individual')
VARIANTS = MODELS[1:]
SEEDS = (42, 123, 2026)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
AUDIT = Path('results/family_g_09/anatomy')
REPLAY_ATOL = 1e-10  # Existing continuous-context scalar replay tolerance.


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def canonical_hash(value):
    content = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(content).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def unique(rows, key, label):
    result = {}
    for row in rows:
        index = key(row)
        if index in result:
            raise ValueError('Duplicate ' + label + ': ' + str(index))
        result[index] = row
    return result


def exact_array(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise ValueError('Exact native04 replay failed: ' + label)


def validate_query(image, capsule, base, expected_image_sha256):
    image, capsule, base = map(np.asarray, (image, capsule, base))
    if (image.ndim != 2 or image.dtype != np.uint8 or capsule.dtype != np.bool_
            or base.dtype != np.bool_ or capsule.shape != image.shape or base.shape != image.shape
            or np.any(base & ~capsule)):
        raise ValueError('Expected original grayscale and a capsule preserving native04')
    if array_hash(image) != expected_image_sha256:
        raise ValueError('Changed original query image')


def context_for_query(ops, image, capsule, library, records, exam):
    """Recompute retrieval from the query image/capsule and frozen train donors."""
    eligible, ranked = ops.rank_query(image, capsule, library, records, exam, None)
    pred, prior, scale, spread, selected, active = ops.cg.estimate(eligible, ranked)
    if any(r['exam'] == exam for r in eligible + selected):
        raise ValueError('Query exam present in training retrieval')
    _, _, prior_sd = ops.cg.exam_statistics(eligible)
    indices = ops.ctx.INDICES

    def pack(vector, sd):
        result = np.concatenate((vector[indices], sd[indices])).astype(np.float32)
        if result.shape != (4,) or not np.isfinite(result).all() or (result < 0).any():
            raise ValueError('Invalid continuous context')
        return result

    mean = pack(prior, prior_sd)
    contexts = dict(G6g_none=np.zeros(4, np.float32), G6g_mean=mean,
                    G6g_individual=pack(pred, spread) if active else mean.copy())
    details = dict(active=bool(active), n_eligible_exams=len({r['exam'] for r in eligible}),
                   neighbors=[dict(r) for r in selected])
    for prefix, vector in (('pred_', pred), ('prior_', prior), ('scale_', scale), ('spread_', spread)):
        details.update({prefix + field: float(value) for field, value in zip(ops.cg.FIELDS, vector)})
    return contexts, details


def training_library(ar, rows, ops, expected_manifest, annotation_hashes, query_manifest,
                     record_file=lambda path: None):
    """Rebuild original atlas donors and context references; read train only."""
    library, records, manifest = [], [], []
    o = ar.o
    for row in rows:
        if row['split'] != 'train':
            continue
        name, exam = row['filename'], row['exam_id']
        image_path = o.FULL / 'images' / name
        capsule_path = ar.a.SOURCE / 'train' / name
        record_file(image_path)
        record_file(capsule_path)
        image = o.pipe.read_gray(image_path)
        cap = o.pipe.read_gray(capsule_path) > 0
        a, ca, _ = o.labels(name, 1)
        b, cb, _ = o.labels(name, 2)
        if (image.dtype != np.uint8 or image.ndim != 2
                or any(x.shape != image.shape for x in (cap, a, ca, b, cb))
                or array_hash(image) != row['full_sha256']):
            raise ValueError('Changed training source ' + name)
        for reader in (1, 2):
            for tissue in ('capsule', 'cortex', 'medulla', 'central_echo_complex'):
                record_file(o.FULL / 'full_masks' / f'annotator_{reader}' / tissue / name)
        paired = all(np.any(b == label) for label in (1, 2, 3))
        expected = dict(filename=name, split='train', exam=exam, sha256_a=array_hash(a),
                        sha256_b=array_hash(b), capsule_a=array_hash(ca), capsule_b=array_hash(cb),
                        paired=int(paired))
        if annotation_hashes.get(name) != expected:
            raise ValueError('Changed training annotation/capsule ' + name)
        crop, size = o.dimensions(cap)
        if tuple(cap[crop].shape) != tuple(size) or int(cap[crop].sum()) != int(cap.sum()):
            raise ValueError('Invalid training crop ' + name)
        query = query_manifest[name]
        if query['image_sha256'] != array_hash(image[crop]) or query['capsule_sha256'] != array_hash(cap[crop]):
            raise ValueError('Changed original atlas training query ' + name)
        donor = ops.ma.make_donor(name, exam, int(row['held_out_fold']), image[crop], cap[crop],
                                  (a[crop], b[crop]))
        manifest.append(dict(filename=name, exam=exam, fold=int(row['held_out_fold']), eligible=donor is not None,
                             image_sha256=array_hash(image[crop]), capsule_sha256=array_hash(cap[crop]),
                             reader1_sha256=array_hash(a[crop]), reader2_sha256=array_hash(b[crop])))
        if donor is not None:
            vector = ops.cg.reference(a, ca, b, cb, paired)[0]
            library.append(donor)
            records.append(dict(name=name, exam=exam, fold=int(row['held_out_fold']), vector=vector))
    if not library or manifest != expected_manifest:
        raise ValueError('Original training donor library differs')
    return library, records


def _dependencies():
    import cv2
    import torch
    from . import anatomical_multiatlas as ma, anatomical_fusion as fusion
    from . import continuous_guide as cg, g6g_context as ctx, distill_native_inner as d
    from .g6f_continuous import rank_query
    from .family_f import FamilyF
    from .g6g_memory import ContinuousFamily
    return SimpleNamespace(cv2=cv2, torch=torch, ma=ma, fusion=fusion, cg=cg, ctx=ctx,
                           d=d, rank_query=rank_query, FamilyF=FamilyF, ContinuousFamily=ContinuousFamily)


@dataclass(frozen=True)
class Checkpoint:
    model: str
    seed: int
    base: Path
    base_sha256: str
    adapter: Path | None = None
    adapter_sha256: str | None = None


@dataclass(frozen=True)
class PreparedQuery:
    crop: tuple
    size: tuple
    inputs: np.ndarray
    guide: np.ndarray
    contexts: dict
    metadata: dict


class FrozenInference:
    """One frozen composed network on CUDA, small RAM LRU, optional new disk cache.

    ``prepare()`` validates sources/checkpoint bytes on CPU. ``set_cache_dir``
    creates a fresh directory whose parent must exist; a cache from an earlier
    instance/run is never adopted. Cache files may remain in the sealed local
    output but need not be included in an aggregate sharing bundle.
    """
    def __init__(self, ar, *, cache_size=2, cache_dir=None):
        if not isinstance(cache_size, int) or cache_size < 1:
            raise ValueError('cache_size must be positive')
        self.ar = ar
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self._disk_entries = {}
        self._cache_dir = None
        self._prepared = False
        self._closed = False
        self._atlas = None
        self._net = None
        self._active_seed = None
        self._adapter_variant = None
        self._fingerprints = dict(code_sha256={}, files_sha256={})
        self._metadata = {}
        self._checkpoints = {}
        if cache_dir is not None:
            self.set_cache_dir(cache_dir)

    @property
    def fingerprints(self):
        if not self._prepared:
            raise RuntimeError('Call prepare before reading fingerprints')
        return copy.deepcopy(self._fingerprints)

    @property
    def protocol_metadata(self):
        if not self._prepared:
            raise RuntimeError('Call prepare before reading protocol metadata')
        return copy.deepcopy(self._metadata)

    def _remember(self, path, expected=None, *, code=False):
        path = Path(path)
        relative = path.resolve().relative_to(PROJECT_ROOT).as_posix()
        actual = file_hash(path)
        entries = self._fingerprints['code_sha256' if code else 'files_sha256']
        if (expected is not None and actual != expected) or (relative in entries and entries[relative] != actual):
            raise ValueError('Changed inference source: ' + relative)
        entries[relative] = actual
        return actual

    def _json(self, path):
        self._remember(path)
        return self.ar.a.load(path)

    def _code(self, hashes):
        for name, sha in hashes.items():
            if Path(name).name != name or not name.endswith('.py'):
                raise ValueError('Invalid recorded source filename')
            self._remember(Path(__file__).with_name(name), sha, code=True)

    def _sealed(self, folder):
        sha = self.ar.b.verify_seal(folder)
        self._remember(folder / 'complete.json', sha)
        return sha, self._json(folder / 'protocol.json')

    def prepare(self):
        if self._closed:
            raise RuntimeError('Inference backend is closed')
        if self._prepared:
            return self
        try:
            self._prepare()
        except Exception:
            self.close()
            raise
        return self

    def _prepare(self):
        ar, a, b, o = self.ar, self.ar.a, self.ar.b, self.ar.o
        if tuple(ar.models) != MODELS or tuple(ar.seeds) != SEEDS:
            raise ValueError('Expected original G3b/G6g model and seed panel')
        self._ops = _dependencies()
        ops = self._ops
        ops.cv2.setNumThreads(1)
        ops.torch.set_num_threads(2)
        self._remember(Path(__file__), code=True)
        # Include the effective preprocessing/postprocessing and model code,
        # including dependency code not present in every legacy protocol.
        for name in ('train_oof_resolutions.py', 'refine_inner_iou.py', 'train_inner_deeplab.py',
                     'review_cortex_oof.py', 'evaluate_distilled_pipeline.py', 'g6g_memory.py',
                     'g6g_context.py', 'continuous_guide.py', 'g6f_continuous.py',
                     'anatomical_multiatlas.py', 'anatomical_atlas.py', 'anatomical_fusion.py',
                     'anatomical_router.py', 'family_f.py', 'family_hybrid.py', 'scale_experts.py',
                     'cooperative_moe.py', 'distill_native_inner.py'):
            self._remember(Path(__file__).with_name(name), code=True)
        source = self._json(a.SOURCE / 'protocol.json')
        fold_sha = self._remember(a.SOURCE / 'folds.csv', source['sha256']['folds.csv'])
        self._remember(o.ROOT / 'manifest.csv', source['sha256']['manifest.csv'])
        self._remember(a.SOURCE / 'sizes.csv')
        folds = a.read(a.SOURCE / 'folds.csv')
        indexed = unique(folds, lambda r: r['filename'], 'source case')
        train = [r for r in folds if r['split'] == 'train']
        val = [r for r in folds if r['split'] == 'val']
        self._rows = unique(ar.rows, lambda r: r['filename'], 'validation case')
        if (len(folds) != 284 or len(train) != 234 or len(val) != 50 or len(self._rows) != 50
                or set(self._rows) != {r['filename'] for r in val} or set(ar.src) != set(self._rows)
                or {r['exam_id'] for r in train} & {r['exam_id'] for r in val}
                or len({r['exam_id'] for r in val}) != 40):
            raise ValueError('Unexpected development cohort')
        for row in folds:
            name = row['filename']
            if not name or '/' in name or '\\' in name:
                raise ValueError('Invalid source filename')
        for name, row in self._rows.items():
            if row != indexed[name]:
                raise ValueError('Validation manifest differs')
            self._remember(o.FULL / 'images' / name)
            self._remember(a.SOURCE / 'val' / name)
        self._indices = {r['filename']: i for i, r in enumerate(folds)}
        self._guide_folder = a.BASE / 'guides_k3_deform'
        guide_p = self._json(self._guide_folder / 'protocol.json')
        guide_protocol_sha = self._fingerprints['files_sha256'][
            (self._guide_folder / 'protocol.json').resolve().relative_to(PROJECT_ROOT).as_posix()]
        inner = guide_p['protocol']
        expected = dict(k=3, deformable=True, train_only=True, test_access=False, source_sha256=fold_sha)
        if any(inner.get(k) != v for k, v in expected.items()):
            raise ValueError('Unexpected original atlas protocol')
        self._code(inner['code'])
        for name, sha in guide_p['sha256'].items():
            if Path(name).name != name:
                raise ValueError('Invalid atlas cache filename')
            self._remember(self._guide_folder / name, sha)
        atlas_sha = self._remember(self._guide_folder / 'guides.npz', guide_p['sha256']['guides.npz'])
        self._guide_queries = unique(inner['queries'], lambda r: r['filename'], 'atlas query')
        if set(self._guide_queries) != set(indexed):
            raise ValueError('Unexpected atlas query cohort')
        for i, row in enumerate(folds):
            q = self._guide_queries[row['filename']]
            if any(q.get(k) != v for k, v in dict(index=i, split=row['split'], exam=row['exam_id'],
                                                 fold=int(row['held_out_fold'])).items()):
                raise ValueError('Original atlas query index/exam/fold differs')
        self._atlas = np.load(self._guide_folder / 'guides.npz', allow_pickle=False)
        if set(self._atlas.files) != {str(i) for i in range(len(folds))}:
            raise ValueError('Incomplete original atlas cache')
        audit_seal, audit = self._sealed(AUDIT)
        expected = dict(test_access=False, no_training=True, source_sha256=fold_sha,
                        atlas_sha256=atlas_sha, atlas_protocol_sha256=guide_protocol_sha,
                        descriptors=list(ops.cg.FIELDS), neighbors=ops.cg.NEIGHBORS,
                        temperature=ops.cg.TEMPERATURE, min_exams=ops.cg.MIN_EXAMS,
                        scale_floor=ops.cg.SCALE_FLOOR)
        if any(audit.get(k) != v for k, v in expected.items()):
            raise ValueError('Original continuous retrieval protocol differs')
        self._code(audit['code_sha256'])
        annotation_hashes = unique(audit['annotation_hashes'], lambda r: r['filename'], 'annotation source')
        if set(annotation_hashes) != set(indexed):
            raise ValueError('Unexpected continuous-reference source cohort')
        for row in folds:
            r = annotation_hashes[row['filename']]
            if r['split'] != row['split'] or r['exam'] != row['exam_id']:
                raise ValueError('Annotation source metadata differs')
        self._library, self._records = training_library(ar, folds, ops, inner['library'],
            annotation_hashes, self._guide_queries, self._remember)
        self._remember(AUDIT / 'queries.csv')
        self._remember(AUDIT / 'neighbors.csv')
        queries = unique(a.read(AUDIT / 'queries.csv'), lambda r: r['filename'], 'continuous query')
        if set(queries) != set(indexed):
            raise ValueError('Unexpected continuous query cohort')
        # Reference/a/b descriptor columns never enter query inference.
        allowed = {'filename', 'exam', 'split', 'excluded_fold', 'active', 'n_eligible_exams', 'n_neighbors'}
        allowed |= {p + f for p in ('pred_', 'prior_', 'scale_', 'spread_') for f in ops.cg.FIELDS}
        self._old_queries = {n: {k: v for k, v in q.items() if k in allowed} for n, q in queries.items()}
        self._old_neighbors = defaultdict(list)
        for row in a.read(AUDIT / 'neighbors.csv'):
            if row['filename'] not in queries:
                raise ValueError('Unexpected archived neighbor query')
            self._old_neighbors[row['filename']].append(row)
        self._audit_guide_hashes = audit['guide_hashes']
        context_folder = b.G6G / 'context'
        context_seal, context_p = self._sealed(context_folder)
        expected = dict(test_access=False, features=list(ops.ctx.CONTEXT_FIELDS),
                        source_sha256=fold_sha, atlas_sha256=atlas_sha, audit_sha256=audit_seal)
        if any(context_p.get(k) != v for k, v in expected.items()):
            raise ValueError('Original G6g context provenance differs')
        self._code(context_p['code_sha256'])
        self._remember(context_folder / 'contexts.csv')
        contexts = unique(a.read(context_folder / 'contexts.csv'),
                          lambda r: (r['filename'], r['variant']), 'G6g context')
        if set(contexts) != {(n, m) for n in indexed for m in VARIANTS}:
            raise ValueError('Incomplete original G6g contexts')
        self._old_contexts = {}
        ordered = train + val
        packed = []
        for row in ordered:
            for model in VARIANTS:
                r = contexts[row['filename'], model]
                fold = str(row['held_out_fold']) if row['split'] == 'train' else ''
                if r['exam'] != row['exam_id'] or r['split'] != row['split'] or r['fold'] != fold:
                    raise ValueError('Original G6g context metadata differs')
                vector = np.array([float(r[f]) for f in ops.ctx.CONTEXT_FIELDS], np.float32)
                if not np.isfinite(vector).all() or (vector < 0).any():
                    raise ValueError('Invalid archived context vector')
                self._old_contexts[row['filename'], model] = vector
                packed.append(vector)
        if array_hash(np.stack(packed)) != context_p['context_sha256']:
            raise ValueError('Archived context bytes differ')
        self._prepare_checkpoints(context_seal, atlas_sha, guide_protocol_sha)
        packages = {}
        for package in ('numpy', 'scipy', 'torch', 'torchvision', 'timm', 'transformers'):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = 'unavailable'
        packages['opencv'] = str(ops.cv2.__version__)
        self._metadata = dict(models=list(MODELS), seeds=list(SEEDS), no_training=True,
            query_annotations_used=False, test_access=False, train_images=234,
            eligible_donors=len(self._library), eligible_donor_exams=len({r.exam for r in self._library}),
            atlas='same train library; recompute k3 deformable query projection and geometry',
            context='recompute original G6f.1 rank_query and estimate; four float32 G6g values',
            context_fallback='original algorithm: eligible-exam prior when fewer than five selected exams',
            preprocessing='original native crop, CLAHE 2/(8,8), image/image*mask/mask, original padding',
            internal_tta='none', precision='fp32', batch=1, model_mode='eval; all parameters frozen',
            postprocessing='original softmax then argmax at native size; zero outside candidate capsule',
            native04_replay='exact original 7-plane guide and float32 contexts; legacy scalar tolerance 1e-10; masks checked by producer',
            residency='one base plus at most one adapter on CUDA', packages=packages)
        self._cache_signature = canonical_hash(dict(fingerprints=self._fingerprints, metadata=self._metadata))
        self._prepared = True

    def _prepare_checkpoints(self, context_seal, atlas_sha, guide_protocol_sha):
        ar, a, b = self.ar, self.ar.a, self.ar.b
        for seed in SEEDS:
            folder, _, _, archive = a.baseline(seed, set(self._rows))
            p, summary = self._json(folder / 'protocol.json'), self._json(folder / 'summary.json')
            if (p.get('guide_folder') != self._guide_folder.name or p.get('atlas_sha256') != atlas_sha
                    or p.get('atlas_protocol_sha256') != guide_protocol_sha):
                raise ValueError('G3b checkpoint uses another atlas')
            self._code({n: v for n, v in p['sha256'].items() if n.endswith('.py')})
            self._code({n: p[k] for n, k in (('anatomical_router.py', 'router_sha256'),
                ('anatomical_fusion.py', 'fusion_sha256'), ('multiatlas_guides.py', 'guide_code_sha256'))})
            base_sha = self._remember(folder / 'best.pth', archive['weights_sha256'])
            for name in ('annotations.csv', 'geometry.csv', f"val_{summary['epoch']}.csv"):
                self._remember(folder / name, p['sha256'].get(name))
            self._checkpoints['G3b', seed] = Checkpoint('G3b', seed, folder / 'best.pth', base_sha)
            for model in VARIANTS:
                run = b.G6G / f'{model}_s{seed}'
                _, rp = self._sealed(run)
                selected = self._json(run / 'summary.json')
                expected = dict(variant=model, seed=seed, test_access=False,
                                baseline_sha256=base_sha, context_sha256=context_seal, precision='fp32')
                if any(rp.get(k) != v for k, v in expected.items()):
                    raise ValueError('G6g checkpoint provenance differs')
                self._code(rp['code_sha256'])
                adapter_sha = self._remember(run / 'best_adapter.pth', selected['sha256'])
                ep = self._json(run / 'exports' / 'protocol.json')
                if ep != dict(epoch=selected['epoch'], adapter_sha256=adapter_sha,
                              protocol_sha256=file_hash(run / 'protocol.json')):
                    raise ValueError('G6g selected export differs')
                self._checkpoints[model, seed] = Checkpoint(model, seed, folder / 'best.pth', base_sha,
                                                           run / 'best_adapter.pth', adapter_sha)

    def set_cache_dir(self, path):
        if self._closed or self._cache_dir is not None or self._disk_entries:
            raise RuntimeError('Disk cache is already configured or backend closed')
        path = Path(path)
        path.mkdir(parents=False, exist_ok=False)
        self._cache_dir = path
        return self

    def _baseline_replay(self, name, image, cap, crop, guide, contexts, retrieval):
        q = self._guide_queries[name]
        if q['image_sha256'] != array_hash(image[crop]) or q['capsule_sha256'] != array_hash(cap[crop]):
            raise ValueError('Exact native04 replay failed: original crop ' + name)
        exact_array(guide, self._atlas[str(self._indices[name])], 'guide ' + name)
        if array_hash(guide) != self._audit_guide_hashes[name]['G3b']:
            raise ValueError('Exact native04 replay failed: audited guide ' + name)
        query = self._old_queries[name]
        old = self._old_neighbors[name]
        reconstructed = self._ops.ctx.recover(self._records, query, old, self._rows[name]['exam_id'], None)
        if int(query['active']) != int(retrieval['active']) or len(old) != len(retrieval['neighbors']):
            raise ValueError('Exact native04 replay failed: retrieval status ' + name)
        for current, previous in zip(retrieval['neighbors'], old):
            if (current['name'] != previous['name'] or current['exam'] != previous['exam']
                    or int(current['fold']) != int(previous['fold'])
                    or any(not np.isclose(float(current[f]), float(previous[f]), rtol=0, atol=REPLAY_ATOL)
                           for f in ('score', 'weight'))):
                raise ValueError('Exact native04 replay failed: ranked neighbors ' + name)
        for prefix in ('pred_', 'prior_', 'scale_', 'spread_'):
            for field in self._ops.cg.FIELDS:
                if not np.isclose(retrieval[prefix + field], float(query[prefix + field]), rtol=0, atol=REPLAY_ATOL):
                    raise ValueError('Exact native04 replay failed: continuous estimate ' + name)
        for model in VARIANTS:
            exact_array(contexts[model], reconstructed[model], 'reconstructed context ' + name)
            exact_array(contexts[model], self._old_contexts[name, model], 'archived context ' + name)

    def _build_query(self, name, image, cap, base):
        o, ops, row = self.ar.o, self._ops, self._rows[name]
        crop, size = o.dimensions(cap)
        size = tuple(map(int, size))
        if cap[crop].shape != size or int(cap[crop].sum()) != int(cap.sum()):
            raise ValueError('Candidate crop does not contain the whole capsule')
        placeholder = np.zeros(image.shape, np.uint8)
        item = o.preprocess((row, image, cap, placeholder, crop), side=0)
        inputs = item.numpy() if hasattr(item, 'numpy') else np.asarray(item)
        if inputs.dtype != np.uint8 or inputs.shape != (4, *size) or np.any(inputs[3]):
            raise ValueError('Unexpected native preprocessing output')
        field, donors = ops.ma.project(image[crop], cap[crop], self._library, k=3,
            exclude_fold=None, exclude_exam=row['exam_id'], deformable=True)
        allowed = {d.name: d for d in self._library}
        if (len(donors) > 3 or len({d['donor_exam'] for d in donors}) != len(donors)
                or any(d['donor'] not in allowed or d['donor_exam'] == row['exam_id']
                       or d['donor_exam'] != allowed[d['donor']].exam
                       or int(d['donor_fold']) != int(allowed[d['donor']].fold) for d in donors)):
            raise ValueError('Invalid candidate atlas donor provenance')
        guide = np.concatenate((field, ops.fusion.geometry(cap[crop])), axis=0)
        if (guide.dtype != np.float32 or guide.shape != (7, *size) or not np.isfinite(guide).all()
                or np.any(guide[:, ~cap[crop]]) or np.any((guide < 0) | (guide > 1))):
            raise ValueError('Invalid candidate guide')
        contexts, retrieval = context_for_query(ops, image[crop], cap[crop], self._library,
                                                 self._records, row['exam_id'])
        baseline = np.array_equal(cap, base)
        if baseline:
            self._baseline_replay(name, image, cap, crop, guide, contexts, retrieval)
        ys, xs = crop
        bounds = [int(0 if ys.start is None else ys.start), int(image.shape[0] if ys.stop is None else ys.stop),
                  int(0 if xs.start is None else xs.start), int(image.shape[1] if xs.stop is None else xs.stop)]
        metadata = dict(filename=name, exam=row['exam_id'], image_sha256=array_hash(image),
            capsule_sha256=array_hash(cap), baseline_capsule_sha256=array_hash(base), crop_yxyx=bounds,
            crop_height=size[0], crop_width=size[1], input_sha256=array_hash(inputs[:3]),
            guide_sha256=array_hash(guide), context_sha256={m: array_hash(v) for m, v in contexts.items()},
            native04_assets_replayed=bool(baseline), atlas_donors=[dict(d) for d in donors],
            retrieval=retrieval, query_annotations_used=False)
        return PreparedQuery(crop, size, np.array(inputs, copy=True), guide, contexts, metadata)

    def _read_disk(self, key):
        entry = self._disk_entries[key]
        npz, meta = self._cache_dir / (key + '.npz'), self._cache_dir / (key + '.json')
        if file_hash(npz) != entry['npz_sha256'] or file_hash(meta) != entry['metadata_sha256']:
            raise ValueError('Changed query inference cache')
        saved = json.loads(meta.read_text(encoding='utf-8'))
        if saved['signature'] != self._cache_signature or saved['key'] != key:
            raise ValueError('Inference cache provenance differs')
        with np.load(npz, allow_pickle=False) as values:
            if set(values.files) != {'inputs', 'guide', 'contexts'}:
                raise ValueError('Unexpected query inference cache arrays')
            inputs, guide, vectors = (values[n] for n in ('inputs', 'guide', 'contexts'))
        size = tuple(saved['size'])
        if (inputs.dtype != np.uint8 or inputs.shape != (4, *size) or np.any(inputs[3])
                or guide.dtype != np.float32 or guide.shape != (7, *size)
                or vectors.dtype != np.float32 or vectors.shape != (3, 4)
                or not np.isfinite(guide).all() or not np.isfinite(vectors).all()):
            raise ValueError('Invalid query inference cache arrays')
        contexts = {m: vectors[i] for i, m in enumerate(VARIANTS)}
        metadata = saved['metadata']
        if (array_hash(inputs[:3]) != metadata['input_sha256'] or array_hash(guide) != metadata['guide_sha256']
                or any(array_hash(v) != metadata['context_sha256'][m] for m, v in contexts.items())):
            raise ValueError('Inference cache scalar/array mismatch')
        y0, y1, x0, x1 = metadata['crop_yxyx']
        return PreparedQuery((slice(y0, y1), slice(x0, x1)), size, inputs, guide, contexts, metadata)

    def _write_disk(self, key, query):
        npz, meta = self._cache_dir / (key + '.npz'), self._cache_dir / (key + '.json')
        with npz.open('xb') as stream:
            np.savez_compressed(stream, inputs=query.inputs, guide=query.guide,
                                contexts=np.stack([query.contexts[m] for m in VARIANTS]))
        saved = dict(key=key, signature=self._cache_signature, size=list(query.size), metadata=query.metadata)
        with meta.open('x', encoding='utf-8') as stream:
            json.dump(saved, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        self._disk_entries[key] = dict(npz_sha256=file_hash(npz), metadata_sha256=file_hash(meta))

    def _query(self, name, image, capsule):
        if name not in self._rows:
            raise ValueError('Query is not in the fixed validation cohort')
        base_path = self.ar.a.SOURCE / 'val' / name
        base = self.ar.o.pipe.read_gray(base_path) > 0
        source = self.ar.src[name]
        if array_hash(base) != source['predicted_capsule_sha256']:
            raise ValueError('Changed native04 query capsule')
        validate_query(image, capsule, base, source['image_sha256'])
        key = canonical_hash(dict(name=name, image=array_hash(image), capsule=array_hash(capsule),
                                  signature=self._cache_signature))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        query = self._read_disk(key) if key in self._disk_entries else self._build_query(name, image, capsule, base)
        if self._cache_dir is not None and key not in self._disk_entries:
            self._write_disk(key, query)
        self._cache[key] = query
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return query

    def _release_model(self):
        self._net = None
        self._active_seed = None
        self._adapter_variant = None
        gc.collect()
        if hasattr(self, '_ops') and self._ops.torch.cuda.is_available():
            self._ops.torch.cuda.empty_cache()

    def _ensure_model(self, model, seed):
        ops, cp = self._ops, self._checkpoints[model, seed]
        if not ops.torch.cuda.is_available():
            raise RuntimeError('CUDA required for exact frozen intrarenal inference')
        if self._active_seed != seed:
            self._release_model()
            self.ar.o.set_seed(seed)
            self._remember(cp.base, cp.base_sha256)
            base = ops.fusion.GuidedFamily(ops.FamilyF(8), 'G3b', .5)
            state = ops.torch.load(cp.base, map_location='cpu', weights_only=True)
            base.load_state_dict(state, strict=True)
            del state
            self._net = base.to('cuda').eval().requires_grad_(False)
            self._active_seed = seed
        if model == 'G3b':
            return self._net.base if self._adapter_variant is not None else self._net
        if self._adapter_variant != model:
            self._remember(cp.adapter, cp.adapter_sha256)
            state = ops.torch.load(cp.adapter, map_location='cpu', weights_only=True)
            if self._adapter_variant is None:
                network = ops.ContinuousFamily(self._net, model)
                network.adapter.load_state_dict(state, strict=True)
                self._net = network.to('cuda').eval().requires_grad_(False)
            else:
                self._net.adapter.load_state_dict(state, strict=True)
                self._net.variant = model
                self._net.eval().requires_grad_(False)
            del state
            self._adapter_variant = model
        return self._net

    def _forward(self, query, image, capsule, model, seed):
        ops, o = self._ops, self.ar.o
        network = self._ensure_model(model, seed)
        h, w = query.size
        # As in the original exports: batch one, fp32, no internal TTA/autocast.
        with ops.torch.inference_mode():
            x, _, _ = o.collate([ops.torch.from_numpy(query.inputs)])
            if x.device.type != 'cuda' or x.dtype != ops.torch.float32:
                raise ValueError('Unexpected native inference device/precision')
            g = ops.fusion.pack_guides([query.guide], x.shape[-2:], x.device)
            if model == 'G3b':
                z = network(x, [(h, w)], guide=g)
            else:
                v = ops.torch.as_tensor(query.contexts[model], device=x.device, dtype=ops.torch.float32)[None]
                z = network(x, [(h, w)], guide=g, descriptor=v)
            if not ops.torch.isfinite(z).all():
                raise ValueError('Nonfinite frozen prediction')
            placeholder = np.zeros(image.shape, np.uint8)
            case = (self._rows[query.metadata['filename']], image, capsule, placeholder, query.crop)
            return ops.d.full_labels(z[0, :, :h, :w].softmax(0), case)

    def infer(self, name, image, capsule, model, seed):
        self.prepare()
        if (model, seed) not in self._checkpoints:
            raise ValueError('Unknown frozen model/seed')
        image, capsule = np.asarray(image), np.asarray(capsule)
        query = self._query(name, image, capsule)
        prediction = np.asarray(self._forward(query, image, capsule, model, seed))
        if (prediction.dtype != np.uint8 or prediction.shape != image.shape
                or not np.isin(prediction, [0, 1, 2, 3]).all() or np.any((prediction > 0) & ~capsule)):
            raise ValueError('Invalid native frozen output')
        cp = self._checkpoints[model, seed]
        metadata = copy.deepcopy(query.metadata)
        metadata.update(model=model, seed=seed, mask_sha256=array_hash(prediction),
                        base_checkpoint_sha256=cp.base_sha256, adapter_checkpoint_sha256=cp.adapter_sha256)
        return prediction, metadata

    def close(self):
        self._release_model()
        if self._atlas is not None:
            self._atlas.close()
            self._atlas = None
        self._cache.clear()
        self._closed = True

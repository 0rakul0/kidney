"""G6h.3b: propagate sealed capsule candidates through frozen inner models.

Inference uses the candidate capsule. The primary measurement frame remains
native04 for every arm and reader, preserving the 41 H4a.1 descriptor targets.
No checkpoint is trained, selected or overwritten by this experiment.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import cortical_quality as quality
from . import cortical_validation as validation


STAGE = 'G6h.3b'
OUT = Path('results/family_g_14')
CAPSULE_SOURCE = Path('results/family_g_13')
PROFILE_SOURCE = Path('results/family_h_08')
CAPSULES = ('native04', 'prob_035', 'prob_030', 'band_only')
PROFILE_ATOL = 1e-9
BOOTSTRAP = 10000


def arm_name(model, capsule):
    if '__' in model or capsule not in CAPSULES:
        raise ValueError('Invalid propagation arm')
    return model + '__' + capsule


def arm_pairs(models):
    pairs = []
    for model in models:
        pairs.extend((arm_name(model, candidate), arm_name(model, 'native04'))
                     for candidate in CAPSULES[1:])
        pairs.append((arm_name(model, 'prob_030'), arm_name(model, 'prob_035')))
    return tuple(pairs)


def safe_filename(name):
    validation.safe_member(name)
    if Path(name).name != name:
        raise ValueError('Expected one image basename')
    return name


def check_candidates(base, masks):
    """Validate the sealed candidate lattice, dimensions and fixed band."""
    if base.ndim != 2 or base.dtype != np.bool_ or set(masks) != set(CAPSULES):
        raise ValueError('Invalid candidate cohort')
    for name, mask in masks.items():
        if mask.dtype != np.bool_ or mask.shape != base.shape:
            raise ValueError('Candidate dimensions or dtype differ: ' + name)
    if not np.array_equal(masks['native04'], base):
        raise ValueError('G6h.3a native04 differs from the intrarenal source')
    for left, right in zip(CAPSULES, CAPSULES[1:]):
        if np.any(masks[left] & ~masks[right]):
            raise ValueError('Candidate nesting differs: ' + left + ' / ' + right)
    expected, _ = quality.expand_capsule(base, np.ones(base.shape, np.float32))
    if not np.array_equal(masks['band_only'], expected['band_only']):
        raise ValueError('Geometric control differs from the fixed G6h.3a band')


def load_candidates(ar, name, base):
    masks = {}
    for candidate in CAPSULES:
        path = CAPSULE_SOURCE / 'masks' / candidate / safe_filename(name)
        raw = ar.o.pipe.read_gray(path)
        if raw.dtype != np.uint8 or not np.isin(raw, (0, 255)).all():
            raise ValueError('Invalid sealed capsule mask: ' + str(path))
        masks[candidate] = raw > 0
    check_candidates(base, masks)
    return masks


def compare_profile(computed, archived, *, context=''):
    """Compare all original H4a.1 values, including availability and support."""
    for key, old in archived.items():
        if key not in computed:
            raise ValueError('Missing baseline profile field: ' + key)
        value = computed[key]
        if value is None:
            same = old is None or old == ''
        elif isinstance(value, str):
            same = value == old
        else:
            number = quality.number(old)
            same = number is not None and np.isclose(number, value, rtol=0, atol=PROFILE_ATOL)
        if not same:
            raise ValueError('H4a.1 profile replay failed: ' + context + ' / ' + key)


def tissue_values(pred, ref, manual):
    """Track the other tissues as well as the cortical primary endpoint."""
    result = {}
    known = (ref > 0) | ~manual
    for label, prefix in ((2, 'medulla'), (3, 'cec')):
        p, y = pred == label, ref == label
        hit, npred, nref = int((p & y).sum()), int(p.sum()), int(y.sum())
        nk = int((p & known).sum())
        result[prefix + '_iou'] = hit / (npred + nref - hit) if npred + nref - hit else None
        result[prefix + '_dice'] = 2 * hit / (npred + nref) if npred + nref else None
        result[prefix + '_recall'] = hit / nref if nref else None
        result[prefix + '_precision_known'] = hit / nk if nk else None
    return result


def _check_manual_sources(ar, name, exam, readers, recorded):
    for reader, labels, manual in readers:
        key = name, exam, reader
        if key not in recorded:
            raise ValueError('Manual capsule source not recorded in H4a.1')
        row = recorded[key]
        expected = dict(manual_capsule_sha256=ar.a.bytes_hash(manual),
                        reader_labels_sha256=ar.a.bytes_hash(labels),
                        height_px=int(manual.shape[0]), width_px=int(manual.shape[1]))
        if any(str(row[k]) != str(v) for k, v in expected.items()):
            raise ValueError('Manual source differs from H4a.1: ' + name + ' / ' + reader)


def prepare():
    """Validate sources and frozen inference inputs; do not run a GPU forward."""
    from . import cortical_next_audit as previous
    from . import cortical_quality_audit as legacy
    from . import capsule_propagation as numeric
    from . import capsule_propagation_inference as inference
    from . import capsule_propagation_validation as runner

    ar = previous.Archive()
    supporting = {}
    for folder, stage, key in (
            (previous.OUT['h2b'], 'H2b', 'h2b_seal_sha256'),
            (previous.OUT['h3'], 'H3a', 'h3a_seal_sha256'),
            (legacy.OUT['quality'], 'H3b', 'h3b_seal_sha256')):
        validation.sealed_files(folder)
        supporting[key], _ = legacy.verified_previous(ar, folder, stage)
    root = Path.cwd()
    profile_info = validation.verify_stage(root, 'profile', ar.provenance, supporting)
    capsule_info = validation.verify_stage(root, 'capsule', ar.provenance)
    old_rows = ar.a.read(PROFILE_SOURCE / 'profile.csv')
    old_profiles = quality.index_unique(old_rows, quality.profile_key)
    manual_sources = quality.index_unique(ar.a.read(PROFILE_SOURCE / 'sources.csv'),
        lambda row: (row['filename'], row['exam'], row['reader']))
    expected_profiles, expected_manual = set(), set()
    for name, exam, image, base, maps, readers in ar.cases():
        safe_filename(name)
        load_candidates(ar, name, base)
        _check_manual_sources(ar, name, exam, readers, manual_sources)
        expected_profiles.update((name, exam, model, seed) for model, seed in maps)
        expected_manual.update((name, exam, reader) for reader, _, _ in readers)
    if set(old_profiles) != expected_profiles or set(manual_sources) != expected_manual:
        raise ValueError('Unexpected H4a.1 source cohort')
    dictionary = numeric.feature_dictionary()
    old_dictionary = ar.a.read(PROFILE_SOURCE / 'feature_dictionary.csv')
    if ([row['feature'] for row in dictionary] != [row['feature'] for row in old_dictionary]
            or len(dictionary) != 41):
        raise ValueError('The profile fields differ from H4a.1')
    backend = inference.FrozenInference(ar).prepare()
    models = tuple(arm_name(model, candidate) for model in ar.models for candidate in CAPSULES)
    own_files = (__file__, numeric.__file__, inference.__file__, validation.__file__, runner.__file__)
    code = dict(ar.provenance['code_sha256'])
    code.update(ar.a.load(PROFILE_SOURCE / 'protocol.json')['code_sha256'])
    code.update({Path(path).name: validation.digest(path) for path in own_files})
    code[Path(quality.__file__).name] = validation.digest(quality.__file__)
    protocol = dict(ar.provenance, stage=STAGE, models=list(models), inner_models=list(ar.models),
        capsule_models=list(CAPSULES), code_sha256=code, model_promotion=False, retraining=False,
        validation_exams=40, paired_exams=39,
        source_seals={'G6h.3a': capsule_info['source_seal_sha256'],
                      'H4a.1': profile_info['source_seal_sha256']},
        source_profiles_sha256=validation.digest(PROFILE_SOURCE / 'profile.csv'),
        manual_sources_sha256=validation.digest(PROFILE_SOURCE / 'sources.csv'),
        inference_code_sha256=backend.fingerprints['code_sha256'],
        inference_files_sha256=backend.fingerprints['files_sha256'],
        frozen_inference=backend.protocol_metadata,
        primary='cortical segmentation and descriptor error after frozen inference; not a disease score',
        measurement_geometry='native04 fixed for all models, capsule arms and readers; sectors and near_05 height',
        inference_geometry='candidate capsule propagated to crop, guides, retrieval context and final support',
        image_measurement='original uint8 grayscale; inference preprocessing is not used for descriptors',
        source_erosion_pixels={'cortex': 0, 'relative': 1, 'regions': 0},
        feature_count=41, bootstrap=BOOTSTRAP,
        aggregation='matched common images across capsule/model arms and seeds; equal exam weight; MAE before seed/reader means',
        contrast_pairs=[list(pair) for pair in arm_pairs(ar.models)],
        replay_required=dict(native_masks=600, model_profiles=600, reader_profiles=99),
        replay_masks='exact pixel equality to archived G3b/G6g native04 before candidate comparison',
        replay_profile_rtol=0, replay_profile_atol=PROFILE_ATOL,
        selection='none; both probability thresholds remain exploratory candidates; band_only geometric control')
    return SimpleNamespace(ar=ar, backend=backend, protocol=protocol, models=models,
                           old_profiles=old_profiles, manual_sources=manual_sources)


def _panel_row(key, reference, metric, value):
    return dict(model=key['model'], seed=key['seed'], exam=key['exam'],
                filename=key['filename'], reference=reference, metric=metric, value=value)


def produce_tables(ctx, tmp, *, candidate_loader=load_candidates, mask_writer=None,
                   bootstrap=BOOTSTRAP):
    """Scientific loop; injectable I/O enables a real synthetic integration test."""
    from . import capsule_propagation as numeric

    ar, backend = ctx.ar, ctx.backend
    tmp = Path(tmp)
    if mask_writer is None:
        import cv2

        def mask_writer(path, value):
            if not cv2.imwrite(str(path), value):
                raise OSError('Cannot save prediction: ' + str(path))

    profiles, details, overlap_panel = [], [], []
    changes, change_panel, replay, readers_replay, input_rows = [], [], [], [], []
    fields = tuple(row['feature'] for row in numeric.feature_dictionary())
    reference_done = set()
    pairs = arm_pairs(ar.models)
    with (tmp / 'inference_sources.jsonl').open('x', encoding='utf-8') as traces:
        for inner_model in ar.models:
            for seed in ar.seeds:
                counts = dict(model=inner_model, seed=seed, n_images=0, exact_matches=0,
                              profile_rows=0, profile_matches=0)
                for name, exam, image, base, archived_maps, readers in ar.cases():
                    masks = candidate_loader(ar, name, base)
                    check_candidates(base, masks)
                    expected = archived_maps[inner_model, seed]
                    if name not in reference_done:
                        _check_manual_sources(ar, name, exam, readers, ctx.manual_sources)
                        for reader, labels, manual in readers:
                            row = dict(filename=name, exam=exam, model=reader, seed=0,
                                       **numeric.measure_profile(image, labels, manual, base))
                            compare_profile(row, ctx.old_profiles[name, exam, reader, 0],
                                            context=name + ' / ' + reader)
                            profiles.append(row)
                            readers_replay.append(dict(filename=name, exam=exam, reader=reader,
                                                       profile_matches=1))
                        input_rows.append(dict(filename=name, exam=exam, image_sha256=ar.a.bytes_hash(image),
                                               native04_sha256=ar.a.bytes_hash(base)))
                        reference_done.add(name)
                    for candidate in CAPSULES:
                        cap = masks[candidate]
                        pred, metadata = backend.infer(name, image, cap, inner_model, seed)
                        if (pred.dtype != np.uint8 or pred.shape != image.shape
                                or not np.isin(pred, (0, 1, 2, 3)).all() or np.any((pred > 0) & ~cap)):
                            raise ValueError('Invalid native inner prediction: ' + name)
                        if candidate == 'native04':
                            counts['n_images'] += 1
                            if not np.array_equal(pred, expected):
                                raise ValueError('Exact native04 inner replay failed: '
                                                 + name + ' / ' + inner_model + ' / ' + str(seed))
                            counts['exact_matches'] += 1
                        model = arm_name(inner_model, candidate)
                        key = dict(filename=name, exam=exam, model=model, seed=seed)
                        measured = numeric.measure_profile(image, pred, cap, base)
                        row = dict(**key, **measured)
                        if candidate == 'native04':
                            counts['profile_rows'] += 1
                            compare_profile(dict(row, model=inner_model),
                                ctx.old_profiles[name, exam, inner_model, seed],
                                context=name + ' / ' + inner_model + ' / ' + str(seed))
                            counts['profile_matches'] += 1
                        if any(field not in measured for field in fields):
                            raise ValueError('Incomplete recomputed profile')
                        profiles.append(row)
                        target = tmp / 'masks' / inner_model / candidate / ('s' + str(seed)) / safe_filename(name)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        mask_writer(target, pred)
                        trace = dict(**key, inner_model=inner_model, capsule=candidate,
                            capsule_sha256=ar.a.bytes_hash(cap), prediction_sha256=ar.a.bytes_hash(pred),
                            native04_replayed=candidate == 'native04', inference=metadata)
                        traces.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + '\n')
                        traces.flush()
                        for reader, ref, manual in readers:
                            for overlap in numeric.overlap_metrics(pred, cap, ref, manual, base):
                                overlap = dict(overlap)
                                sector = overlap.pop('sector')
                                if sector == 0:
                                    overlap.update(tissue_values(pred, ref, manual))
                                details.append(dict(**key, reader=reader, sector=sector, **overlap))
                                for field, value in overlap.items():
                                    overlap_panel.append(_panel_row(key, reader + '__sector_' + str(sector), field, value))
                            changed = numeric.change_metrics(expected, pred, base, cap, ref, manual)
                            changes.append(dict(**key, reader=reader, **changed))
                            for field in numeric.CHANGE_PANEL_FIELDS:
                                change_panel.append(_panel_row(key, reader, field, changed[field]))
                    print(f'{STAGE} {inner_model} s{seed}: {counts["n_images"]}/{len(ar.rows)}', flush=True)
                if counts['n_images'] != len(ar.rows):
                    raise ValueError('Incomplete native04 replay cohort')
                replay.append(counts)
    expected_readers = sum(1 + int(ar.src[row['filename']]['paired']) for row in ar.rows)
    if len(readers_replay) != expected_readers:
        raise ValueError('Incomplete reader profile replay')
    tables = numeric.profile_statistics(profiles, ar.rows, ar.src, ctx.models, ar.seeds, pairs, bootstrap=bootstrap)
    tables['overlap_summary'], tables['overlap_contrasts'] = numeric.panel_statistics(
        overlap_panel, ctx.models, ar.seeds, pairs, bootstrap=bootstrap)
    tables['change_summary'], tables['change_contrasts'] = numeric.panel_statistics(
        change_panel, ctx.models, ar.seeds, pairs, bootstrap=bootstrap)
    tables.update(profile=profiles, feature_dictionary=numeric.feature_dictionary(),
                  regional_overlap=details, changes=changes, replay_summary=replay,
                  reader_profile_replay=readers_replay, sources=input_rows)
    return tables


def _write_table(path, rows):
    """Preserve explicit nulls and the union schema of regional/global metrics."""
    import csv
    if not rows:
        raise ValueError('Refusing an empty scientific table: ' + str(path))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_frozen_files(ctx):
    """Refuse publication if a frozen input changed during a long GPU run."""
    for group in ('code_sha256', 'files_sha256'):
        for name, expected in ctx.backend.fingerprints[group].items():
            member = validation.safe_member(name)
            path = Path.cwd().joinpath(*member.parts)
            validation.no_link(path)
            if validation.digest(path) != expected:
                raise ValueError('Frozen inference input changed during execution: ' + name)
    for name, expected in ctx.protocol['code_sha256'].items():
        path = Path(__file__).with_name(name)
        if validation.digest(path) != expected:
            raise ValueError('Scientific producer changed during execution: ' + name)
    for folder, stage in ((CAPSULE_SOURCE, 'G6h.3a'), (PROFILE_SOURCE, 'H4a.1')):
        _, seal = validation.sealed_files(folder)
        if seal != ctx.protocol['source_seals'][stage]:
            raise ValueError('Supporting stage changed during execution: ' + stage)


def propagate(ctx, out=OUT):
    """Publish only after complete baseline replay and all paired analyses."""
    from . import capsule_propagation_validation as runner

    out = Path(out)
    validation.no_link(out)
    tmp = out.with_name(out.name + '.building')
    if tmp.exists():
        raise FileExistsError('Partial result preserved: ' + str(tmp))
    if out.exists():
        runner.verify_output(Path.cwd(), out, expected_protocol=ctx.protocol)
        ctx.backend.close()
        return
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        ctx.backend.set_cache_dir(tmp / 'inference_cache')
        tables = produce_tables(ctx, tmp)
        for name, rows in tables.items():
            _write_table(tmp / (name + '.csv'), rows)
        verify_frozen_files(ctx)
        validation.write_json(tmp / 'protocol.json', ctx.protocol)
        files = {path.relative_to(tmp).as_posix(): validation.digest(path)
                 for path in sorted(tmp.rglob('*')) if path.is_file()}
        validation.write_json(tmp / 'complete.json', dict(sha256=files))
        tmp.rename(out)
        runner.verify_output(Path.cwd(), out, expected_protocol=ctx.protocol)
        print('Saved', out, flush=True)
    finally:
        ctx.backend.close()

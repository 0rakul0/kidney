"""G6h.3c: inspect saved intrarenal predictions and their cortical errors on CPU.

No training or inference module is imported. The 41 descriptor values are
reused from the sealed G6h.3b profiles; only their aggregation is reproduced.
Native spatial overlap and transition maps are recomputed from saved masks and
the participating manual references, with native04 as the fixed geometry.
"""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import capsule_spatial as spatial
from . import capsule_spatial_profile as profiles
from . import capsule_spatial_validation as runner
from . import capsule_spatial_viewer as viewer
from . import cortical_validation as common


STAGE = runner.STAGE
SOURCE = Path('results/family_g_14')
CAPSULE_SOURCE = Path('results/family_g_13')
MANUAL_SOURCE = Path('results/family_h_08')
FOLDS = Path('results/native_capsule_04/folds.csv')
FOCUS_FEATURES = (
    'cortex__mean_gray', 'cortex__p90_gray', 'cortex_cec__global__ratio_pct',
    'cortex_medulla__global__ratio_pct', 'cortex_medulla__near_05__ratio_pct',
    'sector_2__area_px', 'sector_2__mean_gray', 'sector_2__glcm_contrast',
)
READERS = ('A1', 'A2')


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read_gray(path):
    """Match the original cv2 grayscale reader, without loading its training module."""
    import cv2
    value = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if value is None:
        raise ValueError('Cannot read original grayscale image: ' + str(path))
    return value


def _gray(reader, path):
    value = reader(path)
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.ndim != 2 or not all(value.shape)):
        raise ValueError('Expected nonempty native uint8 grayscale: ' + str(path))
    return value


def _basename(name):
    member = common.safe_member(name)
    if member.name != name:
        raise ValueError('Expected one image basename: ' + str(name))
    return name


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    if (not fields or len(fields) != len(set(fields))
            or any(None in row or any(value is None for value in row.values()) for row in rows)):
        raise ValueError('Invalid CSV schema: ' + str(path))
    return rows


def _index(rows, key, label):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError('Duplicate ' + label + ' identity: ' + str(identity))
        result[identity] = row
    return result


def _number(value):
    if value is None or value == '':
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite saved measurement')
    return result


def _same(actual, saved, atol, label):
    expected = _number(saved)
    if actual is None or expected is None:
        valid = actual is None and expected is None
    else:
        valid = math.isfinite(float(actual)) and abs(float(actual) - expected) <= atol
    if not valid:
        raise ValueError('Saved measurement replay differs: ' + label)


def _remember(root, hashes, relative, expected=None):
    relative = common.safe_member(str(relative).replace('\\', '/')).as_posix()
    path = Path(root) / relative
    common.no_link(path)
    actual = common.digest(path)
    if expected is not None and actual != expected:
        raise ValueError('Changed input bytes: ' + relative)
    if relative in hashes and hashes[relative] != actual:
        raise ValueError('Input changed while preparing: ' + relative)
    hashes[relative] = actual
    return path


def _manual(root, image_path, name, reader, read_image, hashes=None):
    folder = image_path.parent.parent / 'full_masks' / ('annotator_' + reader[1:])
    arrays = []
    for part in ('capsule', 'cortex', 'medulla', 'central_echo_complex'):
        path = folder / part / name
        common.no_link(path)
        if hashes is not None:
            _remember(root, hashes, path.relative_to(root).as_posix())
        arrays.append(_gray(read_image, path) > 0)
    capsule, cortex, medulla, cec = arrays
    if any(value.shape != capsule.shape for value in arrays):
        raise ValueError('Manual annotation shapes differ: ' + name + ' / ' + reader)
    labels = np.zeros(capsule.shape, np.uint8)
    # This order is the original review_cortex_oof.labels convention.
    for label, region in enumerate((cortex, medulla, cec), 1):
        labels[region & capsule] = label
    return labels, capsule


def _verify_manual(row, labels, capsule, shape):
    expected = dict(height_px=shape[0], width_px=shape[1],
                    manual_capsule_sha256=array_hash(capsule),
                    reader_labels_sha256=array_hash(labels))
    if (labels.shape != shape or capsule.shape != shape
            or any(str(row.get(key)) != str(value) for key, value in expected.items())):
        raise ValueError('Manual source differs from H4a.1: ' + row['filename'] + ' / ' + row['reader'])
    if not all(np.any(labels == label) for label in (1, 2, 3)):
        raise ValueError('Participating reference lacks a recorded tissue: ' + row['filename'])


def _read_capsules(ctx, name, reader):
    masks = {}
    for capsule in ctx.capsules:
        path = ctx.root / CAPSULE_SOURCE / 'masks' / capsule / _basename(name)
        raw = _gray(reader, path)
        if not np.isin(raw, (0, 255)).all():
            raise ValueError('Capsule mask is not binary 0/255: ' + str(path))
        masks[capsule] = raw > 0
    base = masks['native04']
    if any(mask.shape != base.shape for mask in masks.values()):
        raise ValueError('Candidate capsule shapes differ: ' + name)
    for left, right in zip(ctx.capsules, ctx.capsules[1:]):
        if np.any(masks[left] & ~masks[right]):
            raise ValueError('Candidate capsule nesting differs: ' + name)
    if array_hash(base) != ctx.image_sources[name]['native04_sha256']:
        raise ValueError('native04 array differs from G6h.3b: ' + name)
    return masks


def _read_case(ctx, case, reader):
    name, exam = case['filename'], case['exam']
    image = _gray(reader, ctx.image_paths[name])
    if array_hash(image) != ctx.image_sources[name]['image_sha256']:
        raise ValueError('Original image array differs from G6h.3b: ' + name)
    masks = _read_capsules(ctx, name, reader)
    if masks['native04'].shape != image.shape:
        raise ValueError('Original image and native capsule shapes differ: ' + name)
    references = {}
    for annotator in READERS if case['paired'] else ('A1',):
        labels, manual = _manual(ctx.root, ctx.image_paths[name], name, annotator, reader)
        _verify_manual(ctx.manual_sources[name, exam, annotator], labels, manual, image.shape)
        references[annotator] = (labels, manual)
    return image, masks, references


def _descriptor_replay(diagnostics, dictionary, archived):
    """Confirm the reused values reconstruct the original matched-cohort MAEs."""
    erosion = {row['feature']: int(row['source_erosion_px']) for row in dictionary}
    old = _index(archived, lambda row: (row['model'], row['feature'], int(row['erosion'])), 'matched summary')
    for row in diagnostics['descriptor_summary']:
        for field, capsule in (('baseline_mae', 'native04'), ('candidate_mae', row['capsule'])):
            identity = (row['inner_model'] + '__' + capsule, row['feature'], erosion[row['feature']])
            if identity not in old:
                raise ValueError('Missing G6h.3b matched summary row: ' + str(identity))
            reference = old[identity]
            for count in ('n_images', 'n_exams', 'n_valid_images', 'n_valid_exams'):
                if int(reference[count]) != row[count]:
                    raise ValueError('Descriptor matched cohort changed: ' + str(identity) + ' / ' + count)
            _same(row[field], reference['mae'], 1e-8, str(identity) + ' / ' + field)


def prepare(root, *, image_reader=None):
    """Resolve and validate the 50 development cases without loading a network.

    image_reader is injectable solely for synthetic tests. Production uses the
    original OpenCV grayscale decoding and verifies both file and array hashes.
    """
    root = Path(root).resolve()
    reader = image_reader or read_gray
    code = {name: common.digest(root / 'src/segmentation/experiments' / name)
            for name in runner.CODE_MODULES}
    source = runner.propagation.verify_output(root)
    source_protocol = common.load(root / SOURCE / 'protocol.json')
    inputs = {}
    def table(folder, name):
        path = folder / name
        _remember(root, inputs, path.as_posix())
        return read_csv(root / path)

    folds_path = _remember(root, inputs, FOLDS.as_posix(), source_protocol['source_sha256'])
    folds = _index(read_csv(folds_path), lambda row: row['filename'], 'fold')
    validation = [row for row in folds.values() if row['split'] == 'val']
    if len(validation) != 50 or len({row['exam_id'] for row in validation}) != 40:
        raise ValueError('Unexpected validation image/exam cohort')
    if any(row['split'] not in ('train', 'val') for row in folds.values()):
        raise ValueError('Unexpected development split in recorded folds')
    training_exams = {row['exam_id'] for row in folds.values() if row['split'] == 'train'}
    if training_exams.intersection(row['exam_id'] for row in validation):
        raise ValueError('Training/validation exam overlap')
    image_sources = _index(table(SOURCE, 'sources.csv'), lambda row: row['filename'], 'image source')
    expected_names = {row['filename'] for row in validation}
    if set(image_sources) != expected_names:
        raise ValueError('G6h.3b image source cohort differs from validation folds')
    manual_sources = _index(table(MANUAL_SOURCE, 'sources.csv'),
                            lambda row: (row['filename'], row['exam'], row['reader']), 'manual source')
    expected_a1 = {(row['filename'], row['exam_id'], 'A1') for row in validation}
    actual_a1 = {key for key in manual_sources if key[2] == 'A1'}
    if actual_a1 != expected_a1 or any(key[2] not in READERS for key in manual_sources):
        raise ValueError('Unexpected A1/manual reference cohort')
    cases = []
    for row in sorted(validation, key=lambda value: value['filename']):
        name, exam = _basename(row['filename']), row['exam_id']
        old = image_sources[name]
        if old['exam'] != exam or old['image_sha256'] != row['full_sha256']:
            raise ValueError('Original source identity differs from folds: ' + name)
        cases.append(dict(filename=name, exam=exam, paired=(name, exam, 'A2') in manual_sources))
    expected_manual = {(row['filename'], row['exam'], reader)
                       for row in cases for reader in (READERS if row['paired'] else ('A1',))}
    paired = [row for row in cases if row['paired']]
    if (set(manual_sources) != expected_manual or len(paired) != 49
            or len({row['exam'] for row in paired}) != 39):
        raise ValueError('Unexpected paired A2 image/exam cohort')

    recorded_inputs = source_protocol.get('inference_files_sha256')
    if not isinstance(recorded_inputs, dict):
        raise ValueError('G6h.3b lacks original image file fingerprints')
    image_paths = {}
    for case in cases:
        name = case['filename']
        paths = [relative for relative in recorded_inputs
                 if common.safe_member(relative).name == name
                 and common.safe_member(relative).parent.name == 'images']
        if len(paths) != 1:
            raise ValueError('Original validation image path is missing or ambiguous: ' + name)
        path = _remember(root, inputs, paths[0], recorded_inputs[paths[0]])
        image_paths[name] = path
        image = _gray(reader, path)
        if array_hash(image) != image_sources[name]['image_sha256']:
            raise ValueError('Original image array differs from G6h.3b: ' + name)
        for annotator in READERS if case['paired'] else ('A1',):
            labels, manual = _manual(root, path, name, annotator, reader, inputs)
            _verify_manual(manual_sources[name, case['exam'], annotator], labels, manual, image.shape)

    inner_models, capsules, seeds = runner.INNER_MODELS, runner.CAPSULE_MODELS, runner.SEEDS
    models = tuple(inner + '__' + capsule for inner in inner_models for capsule in capsules)
    trace_path = _remember(root, inputs, (SOURCE / 'inference_sources.jsonl').as_posix())
    with trace_path.open(encoding='utf-8-sig') as handle:
        traces = _index((json.loads(line) for line in handle if line.strip()),
                        lambda row: (row['filename'], row['exam'], row['inner_model'],
                                     row['capsule'], int(row['seed'])), 'prediction trace')
    expected_traces = {(row['filename'], row['exam'], inner, capsule, seed)
                       for row in cases for inner in inner_models for capsule in capsules for seed in seeds}
    if set(traces) != expected_traces:
        raise ValueError('Unexpected G6h.3b prediction trace cohort')
    ctx = SimpleNamespace(root=root, cases=cases, image_sources=image_sources,
        image_paths=image_paths, manual_sources=manual_sources, inner_models=inner_models,
        capsules=capsules, seeds=seeds, traces=traces, image_reader=reader)
    for case in cases:
        name, exam = case['filename'], case['exam']
        for capsule in capsules:
            relative = CAPSULE_SOURCE / 'masks' / capsule / name
            _remember(root, inputs, relative.as_posix(), source['sources']['G6h.3a']['file_sha256'][relative.relative_to(CAPSULE_SOURCE).as_posix()])
        masks = _read_capsules(ctx, name, reader)
        for inner in inner_models:
            for seed in seeds:
                for capsule in capsules:
                    trace = traces[name, exam, inner, capsule, seed]
                    if (trace.get('model') != inner + '__' + capsule
                            or trace.get('native04_replayed') is not (capsule == 'native04')
                            or trace.get('capsule_sha256') != array_hash(masks[capsule])):
                        raise ValueError('Prediction trace/capsule differs: ' + name)
                    relative = Path('masks') / inner / capsule / ('s' + str(seed)) / name
                    _remember(root, inputs, (SOURCE / relative).as_posix(), source['file_sha256'][relative.as_posix()])

    dictionary = table(SOURCE, 'feature_dictionary.csv')
    original_dictionary = table(MANUAL_SOURCE, 'feature_dictionary.csv')
    if (dictionary != original_dictionary or len(dictionary) != 41
            or len({row['feature'] for row in dictionary}) != 41
            or not set(FOCUS_FEATURES).issubset(row['feature'] for row in dictionary)):
        raise ValueError('Canonical 41-feature dictionary differs from H4a.1')
    profile_rows = table(SOURCE, 'profile.csv')
    diagnostics = profiles.profile_diagnostics(profile_rows, dictionary, cases, inner_models, capsules, seeds)
    for row in profile_rows:
        valid = sum(_number(row[entry['feature']]) is not None for entry in dictionary)
        if int(row['profile_total_features']) != 41 or int(row['profile_available_features']) != valid:
            raise ValueError('Profile support/schema differs: ' + row['filename'])
    _descriptor_replay(diagnostics, dictionary, table(SOURCE, 'matched_summary.csv'))
    overlap = _index(table(SOURCE, 'regional_overlap.csv'),
                     lambda row: (row['filename'], row['exam'], row['model'], int(row['seed']),
                                  row['reader'], int(row['sector'])), 'regional overlap')
    expected_overlap = {(name, exam, model, seed, reader, sector)
                        for name, exam, reader in expected_manual
                        for model in models for seed in seeds for sector in range(4)}
    if set(overlap) != expected_overlap:
        raise ValueError('Unexpected G6h.3b regional overlap cohort')
    if any(not set(runner.OVERLAP_REPLAY_FIELDS).issubset(row) for row in overlap.values()):
        raise ValueError('Missing saved overlap field')
    protocol = dict(stage=STAGE, test_access=False, exploratory=True,
        prior_test_exposure=True, retraining=False, model_promotion=False, inference=False,
        validation_images=50, paired_images=49, validation_exams=40, paired_exams=39,
        seeds=list(seeds), inner_models=list(inner_models), capsule_models=list(capsules), models=list(models),
        h1a_sha256=source_protocol['h1a_sha256'], h1b_sha256=source_protocol['h1b_sha256'],
        source_sha256=source_protocol['source_sha256'], source_seal_sha256=source['source_seal_sha256'],
        source_protocol_sha256=source['file_sha256']['protocol.json'], code_sha256=code,
        input_files_sha256=inputs, source_profile_validation=runner.PROFILE_VALIDATION,
        spatial_pixels_recomputed=True, overlap_replay_fields=list(runner.OVERLAP_REPLAY_FIELDS),
        overlap_replay_atol=1e-12, descriptor_aggregate_replay_atol=1e-8,
        feature_count=41, viewer_focus_features=list(FOCUS_FEATURES), execution='cpu',
        measurement_geometry='native04 fixed for all arms/readers; original PCA geometric thirds',
        missing_reference='A2 absent is a placeholder in the viewer, never a negative reference',
        missing_geometry='sector 0 retained; sectors 1..3 are None, never zero-imputed',
        aggregation='seeds then images within exam; equal exam weight; no new confidence intervals',
        audit_cohorts='available_reader; paired_A1_A2 uses common reference availability, with metric-specific valid counts',
        descriptor_aggregation='absolute errors before seed/reader means; original all-16-arm common cohort',
        selection='none; descriptive spatial audit, not a disease score')
    ctx.protocol, ctx.source_info = protocol, source
    ctx.dictionary, ctx.profile_rows, ctx.profile_tables, ctx.overlap = dictionary, profile_rows, diagnostics, overlap
    return ctx


def _prediction(ctx, case, inner, capsule, seed, cap, reader):
    path = ctx.root / SOURCE / 'masks' / inner / capsule / ('s' + str(seed)) / case['filename']
    pred = _gray(reader, path)
    trace = ctx.traces[case['filename'], case['exam'], inner, capsule, seed]
    if (pred.shape != cap.shape or not np.isin(pred, (0, 1, 2, 3)).all()
            or np.any((pred > 0) & ~cap)
            or array_hash(pred) != trace['prediction_sha256']
            or array_hash(cap) != trace['capsule_sha256']):
        raise ValueError('Saved prediction differs from G6h.3b trace: ' + str(path))
    return pred


def _overlap_values(values):
    return dict(dice=values['candidate_dice'], recall=values['candidate_recall'],
                precision_known=values['candidate_precision_known'],
                reference_px=values['reference_px'], predicted_px=values['candidate_cortex_px'],
                hit_px=values['candidate_true_positive_px'])


def _audit_summary(exam_rows, cohort):
    groups = defaultdict(list)
    for row in exam_rows:
        groups[row['inner_model'], row['capsule'], row['reader'], row['sector']].append(row)
    result = []
    for (inner, capsule, reader, sector), rows in sorted(groups.items()):
        for field in spatial.METRIC_FIELDS:
            valid = [row for row in rows if row[field] is not None]
            result.append(dict(inner_model=inner, capsule=capsule, reader=reader, sector=sector,
                cohort=cohort, metric=field, n_images=sum(row['n_images'] for row in rows),
                n_exams=len(rows), n_valid_images=sum(row[field + '__n_valid_images'] for row in rows),
                n_valid_exams=len(valid), mean=math.fsum(row[field] for row in valid) / len(valid) if valid else None))
    return result


def produce_tables(ctx, tmp, *, image_reader=None, sector_function=None,
                   case_writer=None, viewer_writer=None, expected_counts=None):
    """Recompute spatial correctness with injectable I/O for small labeled fixtures.

    Production never overrides expected_counts. Tests can use an explicitly
    synthetic reduced cohort without weakening the fixed publication contract.
    """
    if sector_function is None:
        from .cortical_next import sectors as sector_function
    reader = image_reader or ctx.image_reader
    case_writer = case_writer or viewer.write_case
    viewer_writer = viewer_writer or viewer.write_viewer
    expected_counts = runner.SOURCE_REPLAY_COUNTS if expected_counts is None else expected_counts
    spatial_rows, geometry_rows, records = [], [], []
    seen_overlap = set()
    image_count = manual_count = prediction_count = 0
    for case in ctx.cases:
        name, exam = case['filename'], case['exam']
        image, masks, references = _read_case(ctx, case, reader)
        image_count += 1
        manual_count += len(references)
        base_cap = masks['native04']
        sectors, geometry = sector_function(base_cap)
        geometry_rows.append(dict(filename=name, exam=exam, **geometry))
        for inner in ctx.inner_models:
            for seed in ctx.seeds:
                baseline = _prediction(ctx, case, inner, 'native04', seed, base_cap, reader)
                for capsule in ctx.capsules:
                    cap = masks[capsule]
                    prediction = baseline if capsule == 'native04' else _prediction(ctx, case, inner, capsule, seed, cap, reader)
                    prediction_count += 1
                    for annotator in READERS:
                        if annotator not in references:
                            if capsule != 'native04':
                                metadata = dict(filename=name, exam=exam, inner_model=inner, capsule=capsule,
                                    seed=seed, reader=annotator, paired=False, availability='missing_A2',
                                    **dict.fromkeys(spatial.METRIC_FIELDS))
                                records.append(case_writer(tmp, name, image, baseline, prediction, base_cap, cap,
                                    None, None, sectors, None, metadata))
                            continue
                        ref, manual = references[annotator]
                        global_values = None
                        for sector in range(4):
                            if sector and geometry['status'] != 'ok':
                                values = dict.fromkeys(spatial.METRIC_FIELDS)
                            else:
                                roi = None if sector == 0 else sectors == sector
                                values = spatial.compare_cortex(baseline, prediction, base_cap, cap, ref, manual, roi)
                            key = (name, exam, inner + '__' + capsule, seed, annotator, sector)
                            if key not in ctx.overlap or key in seen_overlap:
                                raise ValueError('Unexpected spatial replay identity: ' + str(key))
                            for field, value in _overlap_values(values).items():
                                _same(value, ctx.overlap[key][field], 1e-12, str(key) + ' / ' + field)
                            seen_overlap.add(key)
                            if sector == 0:
                                global_values = values
                            if capsule != 'native04':
                                spatial_rows.append(dict(filename=name, exam=exam, inner_model=inner,
                                    capsule=capsule, seed=seed, reader=annotator, sector=sector, **values))
                        if capsule != 'native04':
                            changed = spatial.transition_map(baseline, prediction, base_cap, cap, ref, manual)
                            metadata = dict(filename=name, exam=exam, inner_model=inner, capsule=capsule,
                                seed=seed, reader=annotator, paired=case['paired'], availability='reference_available',
                                **global_values)
                            records.append(case_writer(tmp, name, image, baseline, prediction, base_cap, cap,
                                ref, manual, sectors, changed, metadata))
        print(STAGE + ' fontes e mapas: ' + str(image_count) + '/' + str(len(ctx.cases)), flush=True)
    if seen_overlap != set(ctx.overlap):
        raise ValueError('Incomplete regional-overlap replay')
    actual = dict(validation_images=image_count, paired_images=sum(case['paired'] for case in ctx.cases),
        prediction_masks=prediction_count, prediction_trace_matches=prediction_count,
        reader_profiles=sum(row['model'] in READERS for row in ctx.profile_rows),
        automatic_profiles=sum(row['model'] not in READERS for row in ctx.profile_rows),
        profile_rows=len(ctx.profile_rows), profile_schema_matches=len(ctx.profile_rows),
        image_matches=image_count, manual_matches=manual_count, new_inference=0,
        overlap_rows_matched=len(seen_overlap))
    if actual != expected_counts:
        raise ValueError('Incomplete spatial source audit: ' + str(actual))
    group_fields = ('inner_model', 'capsule', 'reader', 'sector')
    exams = spatial.aggregate_exams(spatial_rows, ctx.seeds, spatial.METRIC_FIELDS, group_fields)
    paired_names = {case['filename'] for case in ctx.cases if case['paired']}
    paired_rows = [row for row in spatial_rows if row['filename'] in paired_names]
    paired_exams = spatial.aggregate_exams(paired_rows, ctx.seeds, spatial.METRIC_FIELDS, group_fields) if paired_rows else []
    audit = _audit_summary(exams, 'available_reader') + _audit_summary(paired_exams, 'paired_A1_A2')
    focus = [dict(row, aggregation='image_seed_reader') for row in ctx.profile_tables['descriptor_cases']
             if row['feature'] in FOCUS_FEATURES]
    focus.extend(dict(row, aggregation='exam_common_cohort_both_readers', n_seeds=len(ctx.seeds))
                 for row in ctx.profile_tables['descriptor_exam_summary'] if row['feature'] in FOCUS_FEATURES)
    viewer_writer(tmp, records, exams, focus, ctx.protocol)
    return dict(ctx.profile_tables, spatial_metrics=spatial_rows, exam_summary=exams,
                paired_exam_summary=paired_exams, audit_summary=audit, source_replay=[actual],
                feature_dictionary=ctx.dictionary, geometry=geometry_rows)


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('Required output table unexpectedly empty: ' + str(path))
    fields = list(rows[0])
    if any(set(row) != set(fields) for row in rows):
        raise ValueError('Output table has inconsistent schema: ' + str(path))
    with Path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs(ctx):
    for name, expected in ctx.protocol['input_files_sha256'].items():
        path = ctx.root / common.safe_member(name)
        common.no_link(path)
        if common.digest(path) != expected:
            raise ValueError('Input changed during spatial audit: ' + name)
    for name, expected in ctx.protocol['code_sha256'].items():
        path = ctx.root / 'src/segmentation/experiments' / name
        common.no_link(path)
        if common.digest(path) != expected:
            raise ValueError('Audit code changed during execution: ' + name)
    source = runner.propagation.verify_output(ctx.root)
    if (source['source_seal_sha256'] != ctx.protocol['source_seal_sha256']
            or source['file_sha256']['protocol.json'] != ctx.protocol['source_protocol_sha256']):
        raise ValueError('Source lineage changed during spatial audit')


def produce(ctx, out=None):
    """Seal and publish a new G6h.3c folder only after all CPU replay checks."""
    out = ctx.root / runner.OUTPUT if out is None else Path(out)
    if not out.is_absolute():
        out = ctx.root / out
    common.no_link(out)
    temporary = out.with_name(out.name + '.building')
    common.no_link(temporary)
    if temporary.exists():
        raise FileExistsError('Partial spatial audit preserved: ' + str(temporary))
    if out.exists():
        runner.verify_output(ctx.root, out, expected_protocol=ctx.protocol)
        return
    temporary.mkdir(parents=True, exist_ok=False)
    tables = produce_tables(ctx, temporary)
    for name, rows in tables.items():
        _write_csv(temporary / (name + '.csv'), rows)
    verify_inputs(ctx)
    common.write_json(temporary / 'protocol.json', ctx.protocol)
    seal = {path.relative_to(temporary).as_posix(): common.digest(path)
            for path in sorted(temporary.rglob('*')) if path.is_file()}
    common.write_json(temporary / 'complete.json', dict(sha256=seal))
    temporary.rename(out)
    runner.verify_output(ctx.root, out, expected_protocol=ctx.protocol)

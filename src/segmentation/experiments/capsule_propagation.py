"""Pure measurements for G6h.3b frozen intrarenal capsule propagation.

This module performs no inference, reads no dataset or archive, and writes no
files. Scientific imports are lazy and do not require Torch or OpenCV. Crops
and guides used for inference may change with the candidate capsule; descriptor
geometry remains the supplied native04 capsule for every arm and both readers.

Public API:
  measure_profile(image, pred, candidate_cap, measurement_geometry_cap) -> dict
  feature_dictionary() -> list[dict]
  overlap_metrics(pred, candidate_cap, ref, manual_cap,
                  measurement_geometry_cap) -> list[dict] (sectors 0..3)
  change_metrics(base_pred, pred, base_cap, candidate_cap, ref, manual_cap) -> dict
  profile_statistics(rows, manifest, sources, models, seeds, pairs,
                     bootstrap=10000) -> dict[str, list[dict]]
  panel_statistics(rows, models, seeds, pairs, bootstrap=10000)
      -> (summary, contrasts)

Profile rows carry filename/exam/model/seed plus measure_profile's fields.
Automatic model IDs may combine intrarenal model and capsule arm. A1/A2 rows
occur once per image at seed 0. manifest and sources use the existing Archive
schemas (exam_id and the paired flag). Profile MAEs use the feature-specific
intersection of all models, seeds and both readers; absolute errors precede
averaging. Contrasts contain exactly the explicit pairs. A2_vs_A1 always has a
summary and can be requested as a contrast endpoint, without seed replication.
"""
from collections import Counter, defaultdict
import math


HUMAN = 'A2_vs_A1'
# A baseline with no added domain has zero for these fields whenever reference
# cortex exists. Conditional precision/unknown ratios are intentionally excluded
# so they cannot silently empty a common panel containing native04.
CHANGE_PANEL_FIELDS = (
    'added_capsule_px',
    *(f'new_label_{label}_px' for label in range(4)),
    *(f'new_reference_{part}_px' for part in ('cortex', 'other_tissue', 'unknown', 'exterior')),
    *(f'new_cortex_{part}_px' for part in ('cortex', 'other_tissue', 'unknown', 'exterior')),
    'cortex_gained_px', 'cortex_lost_px', 'cortex_net_change_px',
    'changed_inside_base_px', 'cortex_gained_inside_base_px', 'cortex_lost_inside_base_px',
    'new_cortex_recovered_fraction', 'new_potential_cortex_fraction',
    'new_cortex_wrong_fraction_of_reference',
)


def _scientific():
    import numpy as np
    from . import cortical_features as features
    from . import cortical_next as core
    from . import cortical_quality as quality
    return np, features, core, quality


def _fields(features, quality):
    return (tuple('cortex__' + field for field in features.FIELDS)
            + tuple(f'{comparison}__{method}__{field}'
                    for comparison, method in quality.RELATIVE
                    for field in quality.REL_FIELDS)
            + tuple(f'sector_{sector}__{field}' for sector in (1, 2, 3)
                    for field in quality.REGION_FIELDS))


def feature_dictionary():
    """Return the H4a.1 formula sources, erosion and units for all 41 fields.

Source names identify the descriptor formulas. Values in this experiment are
recomputed from the supplied masks, not copied from historical profile tables.
"""
    _, features, _, quality = _scientific()
    from .cortical_profile_audit import feature_dictionary as describe_fields
    return describe_fields(_fields(features, quality))


def measure_profile(image, pred, candidate_cap, measurement_geometry_cap):
    """Measure 41 canonical descriptors and their availability on a full image.

    image is the original native uint8 grayscale. candidate_cap is the support
    of pred (or the manual capsule for a reader). measurement_geometry_cap is
    always native04: its sectors and row-height tolerance are shared across arms.
    Missing values remain None, including unavailable tissue or texture support.
    The caller adds filename, exam, model and seed; no reference enters an
    automatic profile measurement.
    """
    np, features, core, quality = _scientific()
    image, pred, candidate_cap, geometry = map(
        np.asarray, (image, pred, candidate_cap, measurement_geometry_cap))
    if (image.ndim != 2 or image.dtype != np.uint8
            or any(value.shape != image.shape for value in (pred, candidate_cap, geometry))
            or candidate_cap.dtype != np.bool_ or geometry.dtype != np.bool_
            or not np.isin(pred, (0, 1, 2, 3)).all()
            or np.any((pred > 0) & ~candidate_cap)):
        raise ValueError('Expected aligned native grayscale, labels and boolean capsules')
    sectors, _ = core.sectors(geometry)
    global_values = features.describe(image, pred == 1, erosion=0)
    result = {'cortex__' + field: global_values[field] for field in features.FIELDS}
    relative = {}
    for comparison, label in core.h2.COMPARISONS:
        relative[comparison] = {row['method']: row for row in
                                core.adaptive(image, pred, label, geometry, erosion=1)}
    support = {}
    for comparison, method in quality.RELATIVE:
        values = relative[comparison][method]
        prefix = f'{comparison}__{method}'
        result.update({prefix + '__' + field: values[field] for field in quality.REL_FIELDS})
        support.update({prefix + '__' + field: values[field] for field in
                        ('status', 'matched_weight_px', 'cortex_matched_fraction',
                         'reference_matched_fraction', 'mean_abs_offset_px')})
    for sector, values in core.sector_values(image, pred, sectors, features.describe):
        result.update({f'sector_{sector}__{field}': values[field]
                       for field in quality.REGION_FIELDS})
    flags = quality.intrinsic_quality(pred, candidate_cap, sectors)
    result.update(support)
    # These names match the integrated H4a.1 profile, including its missingness.
    result.update(qc_availability=flags['availability'],
                  qc_valid_sectors=flags['valid_sectors'],
                  qc_cortex_capsule_fraction=flags['cortex_capsule_fraction'],
                  qc_unclassified_capsule_fraction=flags['unclassified_capsule_fraction'],
                  profile_available_features=sum(result[field] is not None
                                                 for field in _fields(features, quality)),
                  profile_total_features=len(_fields(features, quality)))
    return result


def overlap_metrics(pred, candidate_cap, ref, manual_cap, measurement_geometry_cap):
    """Full-frame and shared-sector cortical overlap, preserving unknown labels.

    Sector zero is the entire image, including reference pixels outside the
    candidate capsule. Sectors 1..3 use native04 geometry; if unavailable their
    measures are None. Reference zero inside the manual capsule is unknown,
    whereas pixels outside that manual capsule are separately counted exterior.
    """
    np, _, core, quality = _scientific()
    pred, candidate_cap, ref, manual_cap, geometry = map(
        np.asarray, (pred, candidate_cap, ref, manual_cap, measurement_geometry_cap))
    if geometry.shape != pred.shape:
        raise ValueError('Measurement geometry shape differs from prediction')
    sectors, meta = core.sectors(geometry)
    result = []
    for sector in (0, 1, 2, 3):
        roi = np.ones_like(candidate_cap, dtype=bool) if sector == 0 else sectors == sector
        values = quality.overlap_values(pred, ref, candidate_cap, manual_cap, roi)
        if sector and meta['status'] != 'ok':
            values = dict.fromkeys(values)
        result.append(dict(sector=sector, **values))
    return result


def change_metrics(base_pred, pred, base_cap, candidate_cap, ref, manual_cap):
    """Separate new-domain classification from changes inside the old capsule.

    Unlike a selective 0->1 edit, frozen-network propagation can relabel any old
    pixel after crops/guides change. The 4x4 inside_*_to_* counts expose that
    behavior. New-domain reference partitions and new predicted-cortex partitions
    are exhaustive and disjoint; unknown annotations are never made negative.
    Ratios with an empty denominator are None, not zero.
    """
    np, _, _, _ = _scientific()
    base_pred, pred, base_cap, candidate_cap, ref, manual_cap = map(
        np.asarray, (base_pred, pred, base_cap, candidate_cap, ref, manual_cap))
    if (base_pred.ndim != 2
            or any(value.shape != base_pred.shape
                   for value in (pred, base_cap, candidate_cap, ref, manual_cap))
            or any(value.dtype != np.bool_ for value in (base_cap, candidate_cap, manual_cap))
            or any(not np.isin(value, (0, 1, 2, 3)).all() for value in (base_pred, pred, ref))
            or np.any(base_cap & ~candidate_cap)
            or np.any((base_pred > 0) & ~base_cap)
            or np.any((pred > 0) & ~candidate_cap)
            or np.any((ref > 0) & ~manual_cap)):
        raise ValueError('Invalid aligned propagation labels, nested capsules or reference')

    def count(mask):
        return int(mask.sum())

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    new = candidate_cap & ~base_cap
    cortex = pred == 1
    old_cortex = base_pred == 1
    gained = cortex & ~old_cortex
    lost = old_cortex & ~cortex
    new_cortex = new & cortex
    reference_parts = {'cortex': ref == 1, 'other_tissue': np.isin(ref, (2, 3)),
                       'unknown': manual_cap & (ref == 0), 'exterior': ~manual_cap}
    new_reference = {name: count(new & region) for name, region in reference_parts.items()}
    new_cortex_parts = {name: count(new_cortex & region) for name, region in reference_parts.items()}
    nnew, ncortex, nreference = count(new), count(new_cortex), count(ref == 1)
    known = sum(new_cortex_parts[name] for name in ('cortex', 'other_tissue', 'exterior'))
    result = dict(base_capsule_px=count(base_cap), candidate_capsule_px=count(candidate_cap),
                  added_capsule_px=nnew, reference_cortex_px=nreference,
                  base_cortex_px=count(old_cortex), candidate_cortex_px=count(cortex),
                  cortex_gained_px=count(gained), cortex_lost_px=count(lost),
                  cortex_net_change_px=count(cortex) - count(old_cortex),
                  changed_inside_base_px=count((pred != base_pred) & base_cap),
                  cortex_gained_inside_base_px=count(gained & base_cap),
                  cortex_lost_inside_base_px=count(lost & base_cap))
    result.update({f'new_label_{label}_px': count(new & (pred == label)) for label in range(4)})
    result.update({f'new_reference_{name}_px': value for name, value in new_reference.items()})
    result.update({f'new_cortex_{name}_px': value for name, value in new_cortex_parts.items()})
    result.update({f'inside_{old}_to_{current}_px': count(base_cap & (base_pred == old) & (pred == current))
                   for old in range(4) for current in range(4)})
    result.update(
        new_domain_classified_fraction=ratio(nnew - result['new_label_0_px'], nnew),
        new_cortex_precision_known=ratio(new_cortex_parts['cortex'], known),
        new_cortex_unknown_fraction=ratio(new_cortex_parts['unknown'], ncortex),
        new_cortex_recovered_fraction=ratio(new_cortex_parts['cortex'], nreference),
        new_cortex_recovery_of_available=ratio(new_cortex_parts['cortex'], new_reference['cortex']),
        new_potential_cortex_fraction=ratio(new_reference['cortex'], nreference),
        new_cortex_wrong_fraction_of_reference=ratio(
            new_cortex_parts['other_tissue'] + new_cortex_parts['exterior'], nreference),
        changed_inside_base_fraction=ratio(result['changed_inside_base_px'], result['base_capsule_px']))
    return result


def _number(value):
    if value is None or value == '':
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite measurement')
    return result


def _seed(value):
    if isinstance(value, bool):
        raise ValueError('Invalid seed')
    try:
        seed = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid seed') from exc
    if not isinstance(value, str) and seed != value:
        raise ValueError('Invalid seed')
    return seed


def _configuration(models, seeds, pairs, human=False):
    models, seeds, pairs = tuple(models), tuple(_seed(seed) for seed in seeds), tuple(tuple(pair) for pair in pairs)
    if (not models or len(set(models)) != len(models)
            or any(not isinstance(model, str) or not model for model in models)
            or not seeds or len(set(seeds)) != len(seeds)):
        raise ValueError('Expected distinct nonempty models and seeds')
    endpoints = set(models) | ({HUMAN} if human else set())
    if (len(set(pairs)) != len(pairs)
            or any(len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= endpoints for pair in pairs)):
        raise ValueError('Invalid explicit contrast pair')
    if human and set(models) & {'A1', 'A2', HUMAN}:
        raise ValueError('Reader identifiers cannot be automatic models')
    return models, seeds, pairs


def _bias(values, exams):
    groups = defaultdict(list)
    for value, exam in zip(values, exams):
        groups[exam].append(value)
    return (sum(sum(group) / len(group) for group in groups.values()) / len(groups)
            if groups else None)


def panel_statistics(rows, models, seeds, pairs, bootstrap=10000):
    """Torch-free equivalent of the existing common-case scalar panel.

    Rows have model, seed, exam, filename, reference, metric and value. Each
    reference/metric must contain every model/seed/case exactly once, even when
    value is None. A case missing any value is excluded for every model. Seeds
    are averaged within image, images within exam, and exams weighted equally.
    """
    from .h1b_cortical_audit import aggregate
    models, seeds, pairs = _configuration(models, seeds, pairs)
    groups = defaultdict(dict)
    case_exams = {}
    for row in rows:
        if case_exams.setdefault(row['filename'], row['exam']) != row['exam']:
            raise ValueError('Filename assigned to different exams')
        group = groups[row['reference'], row['metric']]
        key = row['model'], _seed(row['seed']), row['exam'], row['filename']
        if key in group:
            raise ValueError('Duplicate panel row')
        group[key] = _number(row['value'])
    summary, contrasts = [], []
    for (reference, metric), data in sorted(groups.items()):
        cases = sorted({(exam, name) for _, _, exam, name in data})
        if set(data) != {(model, seed, exam, name) for model in models for seed in seeds
                         for exam, name in cases}:
            raise ValueError('Incomplete matched panel')
        values = {model: [] for model in models}
        exams = []
        for exam, name in cases:
            raw = {model: [data[model, seed, exam, name] for seed in seeds] for model in models}
            if any(value is None for group in raw.values() for value in group):
                continue
            exams.append(exam)
            for model, group in raw.items():
                values[model].append(sum(group) / len(group))
        common = dict(reference=reference, metric=metric, n_images=len(cases),
                      n_exams=len({exam for exam, _ in cases}), n_valid_images=len(exams),
                      n_valid_exams=len(set(exams)))
        for model in models:
            mean, lo, hi = aggregate(values[model], exams, bootstrap)
            summary.append(dict(model=model, **common, mean=mean,
                                image_mean=sum(values[model]) / len(exams) if exams else None,
                                p025=lo, p975=hi))
        for model, control in pairs:
            delta = [x - y for x, y in zip(values[model], values[control])]
            mean, lo, hi = aggregate(delta, exams, bootstrap)
            contrasts.append(dict(model=model, control=control, **common,
                                  delta=mean, p025=lo, p975=hi))
    return summary, contrasts


def profile_statistics(rows, manifest, sources, models, seeds, pairs, bootstrap=10000):
    """Paired 41-feature errors, exact explicit contrasts and availability tables.

    The complete cohort is checked before statistics. A1-only cases remain in
    errors and coverage, but paired MAE summaries use only A1/A2 paired cases.
    Every feature uses a common cohort across all automatic models, their seeds,
    and both readers. This can shrink coverage when another arm is unavailable;
    feature_coverage reports each arm's own availability on the full cohort.
    """
    _, features, _, quality = _scientific()
    from .cortical_profile_audit import build_error_rows
    from .h1b_cortical_audit import aggregate
    models, seeds, pairs = _configuration(models, seeds, pairs, human=True)
    fields = _fields(features, quality)
    manifest = list(manifest)
    names = [row['filename'] for row in manifest]
    if not names or len(names) != len(set(names)) or set(sources) != set(names):
        raise ValueError('Unexpected or duplicate profile manifest/source cohort')
    normalized = []
    for row in rows:
        item = dict(row, seed=_seed(row['seed']))
        item.update({field: _number(row[field]) for field in fields})
        normalized.append(item)
    errors = build_error_rows(normalized, fields, manifest, sources, models, seeds)
    groups = defaultdict(dict)
    for row in errors:
        groups[row['erosion'], row['feature']][
            row['model'], row['seed'], row['reference'], row['exam'], row['filename']] = row['error']
    paired = sorted((row['exam_id'], row['filename']) for row in manifest
                    if int(sources[row['filename']]['paired']) == 1)
    summary, contrasts = [], []
    for (erosion, field), data in sorted(groups.items()):
        absolute = {model: [] for model in (*models, HUMAN)}
        signed = {model: [] for model in models}
        exams = []
        for exam, name in paired:
            human = data[HUMAN, 0, 'paired_49', exam, name]
            raw = {model: [data[model, seed, reader, exam, name] for seed in seeds
                           for reader in ('A1_50', 'A2_49')] for model in models}
            if human is None or any(value is None for group in raw.values() for value in group):
                continue
            exams.append(exam)
            absolute[HUMAN].append(abs(human))
            for model, group in raw.items():
                signed[model].append(sum(group) / len(group))
                absolute[model].append(sum(abs(value) for value in group) / len(group))
        common = dict(erosion=erosion, feature=field, n_images=len(paired),
                      n_exams=len({exam for exam, _ in paired}), n_valid_images=len(exams),
                      n_valid_exams=len(set(exams)))
        for model in (HUMAN, *models):
            mae, lo, hi = aggregate(absolute[model], exams, bootstrap)
            summary.append(dict(model=model, **common,
                                bias=None if model == HUMAN else _bias(signed[model], exams),
                                mae=mae, mae_p025=lo, mae_p975=hi))
        for model, control in pairs:
            delta = [x - y for x, y in zip(absolute[model], absolute[control])]
            mean, lo, hi = aggregate(delta, exams, bootstrap)
            contrasts.append(dict(model=model, control=control, **common,
                                  delta_mae=mean, p025=lo, p975=hi))
    counts = Counter((row['model'], row['seed'], row['qc_availability']) for row in normalized)
    coverage = [dict(model=model, seed=seed, availability=status, n_images=count)
                for (model, seed, status), count in sorted(counts.items())]
    feature_coverage = []
    by_model = defaultdict(list)
    for row in normalized:
        by_model[row['model'], row['seed']].append(row)
    for (model, seed), group in sorted(by_model.items()):
        for field in fields:
            valid = [row for row in group if row[field] is not None]
            feature_coverage.append(dict(model=model, seed=seed, feature=field,
                                         n_images=len(group), n_exams=len({row['exam'] for row in group}),
                                         n_valid_images=len(valid),
                                         n_valid_exams=len({row['exam'] for row in valid})))
    return dict(errors=errors, matched_summary=summary, contrasts=contrasts,
                coverage=coverage, feature_coverage=feature_coverage)

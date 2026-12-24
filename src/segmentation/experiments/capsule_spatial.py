"""NumPy-only cortical transition audit for G6h.3c.

This module performs no inference, reads no files, and changes no input arrays.
Reference zero inside the manual capsule is unknown, not a negative label.
Outside that capsule, and on reference labels 2/3, a cortical prediction is a
known false positive. Dice retains all predicted cortex, including unknown
pixels, while precision_known excludes unknown pixels from its denominator.

Public API:
  compare_cortex(base_pred, pred, base_cap, cap, ref, manual, roi=None) -> dict
  transition_map(base_pred, pred, base_cap, cap, ref, manual) -> uint8 array
  aggregate_exams(rows, seeds, metric_fields,
                  group_fields=('inner_model', 'capsule', 'reader')) -> list

Rows for aggregation use filename/exam/seed, the grouping fields, and every
requested metric. Aggregation is seeds -> image -> exam, with an explicit
valid-image count for each metric. No independent samples or confidence
intervals are created by this audit.
"""
from collections import defaultdict
import math
from numbers import Integral, Real


TRANSITION_LABELS = {
    0: 'no displayed cortical transition',
    1: 'correct cortex gained inside baseline capsule',
    2: 'correct cortex lost inside baseline capsule',
    3: 'known cortical error added inside baseline capsule',
    4: 'known cortical error removed inside baseline capsule',
    5: 'correct cortex recovered in added band',
    6: 'known cortical error in added band',
    7: 'cortical change on unknown reference inside baseline capsule',
    8: 'new predicted cortex on unknown reference in added band',
    9: 'reference cortex not recovered in added band',
}

METRIC_FIELDS = (
    'roi_px', 'base_capsule_px', 'candidate_capsule_px', 'added_capsule_px',
    'reference_px', 'new_reference_px',
    'baseline_cortex_px', 'candidate_cortex_px',
    'baseline_true_positive_px', 'candidate_true_positive_px',
    'baseline_known_false_positive_px', 'candidate_known_false_positive_px',
    'baseline_unknown_predicted_px', 'candidate_unknown_predicted_px',
    'inside_true_positive_gain_px', 'inside_true_positive_loss_px',
    'inside_known_false_positive_added_px', 'inside_known_false_positive_removed_px',
    'inside_unknown_cortex_gained_px', 'inside_unknown_cortex_lost_px',
    'new_true_positive_px', 'new_known_false_positive_px',
    'new_unknown_predicted_px', 'new_missed_reference_px',
    'baseline_dice', 'candidate_dice', 'dice_delta',
    'baseline_recall', 'candidate_recall', 'recall_delta',
    'baseline_precision_known', 'candidate_precision_known', 'precision_known_delta',
    'new_recall_contribution', 'inside_recall_contribution',
)


def _validate(base_pred, pred, base_cap, cap, ref, manual, roi=None):
    import numpy as np

    values = tuple(np.asarray(value) for value in
                   (base_pred, pred, base_cap, cap, ref, manual))
    base_pred, pred, base_cap, cap, ref, manual = values
    if base_pred.ndim != 2 or any(value.shape != base_pred.shape for value in values):
        raise ValueError('Expected aligned two-dimensional spatial inputs')
    if any(value.dtype != np.bool_ for value in (base_cap, cap, manual)):
        raise ValueError('Capsules must have boolean dtype')
    if any(value.dtype.kind not in 'iu' or not np.isin(value, (0, 1, 2, 3)).all()
           for value in (base_pred, pred, ref)):
        raise ValueError('Labels must be integers in 0..3')
    if np.any(base_cap & ~cap):
        raise ValueError('Candidate capsule must contain the baseline capsule')
    if np.any((base_pred > 0) & ~base_cap) or np.any((pred > 0) & ~cap):
        raise ValueError('Predictions must remain inside their respective capsules')
    if np.any((ref > 0) & ~manual):
        raise ValueError('Reference labels must remain inside the manual capsule')
    if roi is None:
        roi = np.ones(base_pred.shape, dtype=bool)
    else:
        roi = np.asarray(roi)
        if roi.shape != base_pred.shape or roi.dtype != np.bool_:
            raise ValueError('ROI must be an aligned boolean array')
    return (*values, roi)


def _parts(base_pred, pred, base_cap, cap, ref, manual):
    """Disjoint cortical events; changes between labels 0/2/3 are not events."""
    true_cortex = ref == 1
    known_negative = (ref == 2) | (ref == 3) | ~manual
    unknown = manual & (ref == 0)
    gained = (pred == 1) & (base_pred != 1)
    lost = (base_pred == 1) & (pred != 1)
    added = cap & ~base_cap
    return {
        'inside_true_positive_gain_px': base_cap & gained & true_cortex,
        'inside_true_positive_loss_px': base_cap & lost & true_cortex,
        'inside_known_false_positive_added_px': base_cap & gained & known_negative,
        'inside_known_false_positive_removed_px': base_cap & lost & known_negative,
        'inside_unknown_cortex_gained_px': base_cap & gained & unknown,
        'inside_unknown_cortex_lost_px': base_cap & lost & unknown,
        'new_true_positive_px': added & (pred == 1) & true_cortex,
        'new_known_false_positive_px': added & (pred == 1) & known_negative,
        'new_unknown_predicted_px': added & (pred == 1) & unknown,
        'new_missed_reference_px': added & (pred != 1) & true_cortex,
    }


def _divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _delta(candidate, baseline):
    return candidate - baseline if candidate is not None and baseline is not None else None


def compare_cortex(base_pred, pred, base_cap, cap, ref, manual, roi=None):
    """Measure cortical gains/losses relative to a reference, optionally in ROI.

    All inputs are validated over the full image, even if the ROI is smaller.
    Integer labels are 0..3 and all capsules/ROI are boolean. Candidate support
    must contain baseline support. An empty denominator yields None, never an
    imputed zero or perfect score. An empty ROI is valid and has zero counts.

    recall_delta is constructed as new_recall_contribution plus
    inside_recall_contribution. The identity is exact for the returned floats;
    its value equals candidate_recall - baseline_recall up to floating-point
    rounding. Both contributions use the entire reference cortex IN THE ROI,
    including reference cortex outside the candidate capsule, as denominator.
    """
    base_pred, pred, base_cap, cap, ref, manual, roi = _validate(
        base_pred, pred, base_cap, cap, ref, manual, roi)

    def count(mask):
        return int((mask & roi).sum())

    added = cap & ~base_cap
    true_cortex = ref == 1
    known_negative = (ref == 2) | (ref == 3) | ~manual
    unknown = manual & (ref == 0)
    result = {
        'roi_px': int(roi.sum()),
        'base_capsule_px': count(base_cap),
        'candidate_capsule_px': count(cap),
        'added_capsule_px': count(added),
        'reference_px': count(true_cortex),
        'new_reference_px': count(added & true_cortex),
    }
    for prefix, labels in (('baseline', base_pred), ('candidate', pred)):
        cortex = labels == 1
        n = count(cortex)
        tp = count(cortex & true_cortex)
        fp = count(cortex & known_negative)
        result.update({
            prefix + '_cortex_px': n,
            prefix + '_true_positive_px': tp,
            prefix + '_known_false_positive_px': fp,
            prefix + '_unknown_predicted_px': count(cortex & unknown),
            prefix + '_dice': _divide(2 * tp, n + result['reference_px']),
            prefix + '_recall': _divide(tp, result['reference_px']),
            prefix + '_precision_known': _divide(tp, tp + fp),
        })
    result.update({name: count(mask) for name, mask in
                   _parts(base_pred, pred, base_cap, cap, ref, manual).items()})
    for metric in ('dice', 'precision_known'):
        result[metric + '_delta'] = _delta(result['candidate_' + metric],
                                          result['baseline_' + metric])
    result['new_recall_contribution'] = _divide(result['new_true_positive_px'],
                                               result['reference_px'])
    result['inside_recall_contribution'] = _divide(
        result['inside_true_positive_gain_px'] - result['inside_true_positive_loss_px'],
        result['reference_px'])
    result['recall_delta'] = (
        result['new_recall_contribution'] + result['inside_recall_contribution']
        if result['reference_px'] else None)
    # Stable schema and order for CSV producers; no reference correctness is
    # inferred from a raw change in a model's class label.
    return {name: result[name] for name in METRIC_FIELDS}


def transition_map(base_pred, pred, base_cap, cap, ref, manual):
    """Return the disjoint audit codes in TRANSITION_LABELS, as native uint8.

    Zero means no displayed cortical event, not a true-negative classification.
    Code 7 combines gains and losses on unknown reference; compare_cortex keeps
    their separate counts. Code 9 shows missed reference cortex only in the
    added band; unexposed cortex outside the candidate remains code zero.
    """
    import numpy as np

    base_pred, pred, base_cap, cap, ref, manual, _ = _validate(
        base_pred, pred, base_cap, cap, ref, manual)
    parts = _parts(base_pred, pred, base_cap, cap, ref, manual)
    masks = (
        parts['inside_true_positive_gain_px'],
        parts['inside_true_positive_loss_px'],
        parts['inside_known_false_positive_added_px'],
        parts['inside_known_false_positive_removed_px'],
        parts['new_true_positive_px'],
        parts['new_known_false_positive_px'],
        parts['inside_unknown_cortex_gained_px'] | parts['inside_unknown_cortex_lost_px'],
        parts['new_unknown_predicted_px'],
        parts['new_missed_reference_px'],
    )
    result = np.zeros(base_pred.shape, dtype=np.uint8)
    for code, mask in enumerate(masks, 1):
        result[mask] = code
    return result


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, (Integral, str)):
        raise ValueError('Seeds must be integers or integer CSV strings')
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError('Invalid seed') from exc


def _number(value):
    if value is None or isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError('Metric values must be finite numbers or None')
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError('Invalid numeric metric') from exc
    if not math.isfinite(number):
        raise ValueError('Nonfinite metric')
    return number


def _group_sort_key(values):
    """Keep integer and string group IDs distinct with deterministic ordering."""
    return tuple((0, value) if isinstance(value, str) else (1, value) for value in values)


def aggregate_exams(rows, seeds, metric_fields,
                    group_fields=('inner_model', 'capsule', 'reader')):
    """Return one row per observed group/exam, averaging seeds before images.

    Every observed group/filename must have each requested seed exactly once.
    Missing rows, duplicate rows, foreign seeds and contradictory exam IDs fail
    closed. No A2 group/image is invented if its reference is unavailable.
    Group values may be nonempty strings or integers (not booleans), allowing
    sectors 0..3 to retain their integer IDs. filename/exam remain strings.
    A wholly absent image/group can only be detected by the caller's manifest:
    this function is not given that manifest and does not infer a reader cohort
    from another reader's data.

    Each metric must be present as a key. If ANY seed value is None for an
    image, that image's value is unavailable for this metric. The exam mean uses
    available images, with <metric>__n_valid_images recording that denominator;
    it is None when no image is available. n_images is the full structural
    image count and n_seeds is the requested seed count, not independent N.

    The returned exam rows can be ranked descriptively. This function neither
    pools all image rows into an overall score nor computes new intervals.
    """
    seeds = tuple(_seed(value) for value in seeds)
    metric_fields, group_fields = tuple(metric_fields), tuple(group_fields)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected distinct nonempty seeds')
    if (not metric_fields or not group_fields
            or any(not isinstance(name, str) or not name for name in (*metric_fields, *group_fields))
            or len(set(metric_fields)) != len(metric_fields)
            or len(set(group_fields)) != len(group_fields)):
        raise ValueError('Expected distinct nonempty metric and grouping fields')
    reserved = {'filename', 'exam', 'seed', 'n_images', 'n_seeds'}
    if (reserved.intersection(group_fields) or reserved.intersection(metric_fields)
            or set(group_fields).intersection(metric_fields)
            or {name + '__n_valid_images' for name in metric_fields}
            .intersection((*metric_fields, *group_fields, *reserved))):
        raise ValueError('Conflicting metric, group or generated field names')
    image_rows, filename_exams = {}, {}
    for row in rows:
        required = (*group_fields, 'filename', 'exam', 'seed', *metric_fields)
        if any(name not in row for name in required):
            raise ValueError('Incomplete spatial row schema')
        group = tuple(row[name] for name in group_fields)
        if any(not ((isinstance(value, str) and value)
                    or (isinstance(value, Integral) and not isinstance(value, bool)))
               for value in group):
            raise ValueError('Group identifiers must be nonempty strings or nonboolean integers')
        group = tuple(int(value) if isinstance(value, Integral) else value for value in group)
        filename, exam = row['filename'], row['exam']
        if any(not isinstance(value, str) or not value for value in (filename, exam)):
            raise ValueError('Expected nonempty string filename and exam identifiers')
        if filename_exams.setdefault(filename, exam) != exam:
            raise ValueError('Filename assigned to different exams')
        seed = _seed(row['seed'])
        if seed not in seeds:
            raise ValueError('Unexpected seed in spatial rows')
        values = image_rows.setdefault((*group, filename), {})
        if seed in values:
            raise ValueError('Duplicate group/image/seed spatial row')
        values[seed] = {name: _number(row[name]) for name in metric_fields}
    if not image_rows:
        raise ValueError('No spatial rows to aggregate')
    exam_rows = defaultdict(list)
    for key, data in sorted(image_rows.items(), key=lambda item: _group_sort_key(item[0])):
        if set(data) != set(seeds):
            raise ValueError('Incomplete seeds for spatial group/image')
        image = {}
        for name in metric_fields:
            values = [data[seed][name] for seed in seeds]
            image[name] = (None if any(value is None for value in values)
                           else math.fsum(values) / len(values))
        exam_rows[(*key[:-1], filename_exams[key[-1]])].append(image)
    result = []
    for key, images in sorted(exam_rows.items(), key=lambda item: _group_sort_key(item[0])):
        row = dict(zip(group_fields, key[:-1]))
        row.update(exam=key[-1], n_images=len(images), n_seeds=len(seeds))
        for name in metric_fields:
            values = [image[name] for image in images if image[name] is not None]
            row[name] = math.fsum(values) / len(values) if values else None
            row[name + '__n_valid_images'] = len(values)
        result.append(row)
    return result

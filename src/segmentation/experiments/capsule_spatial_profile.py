"""Standard-library-only, reference-aware diagnostics of sealed G6h.3b profiles.

This postprocessing neither measures images nor changes descriptors, models or
thresholds. It validates the exact configured cohort and preserves missing
values. Absolute errors precede averaging over readers and seeds, then images
within an exam, then equally weighted exams. No new intervals or disease score
are computed. The scientific producer supplies its canonical 41-field
dictionary; the same implementation accepts smaller dictionaries for fixtures.
"""
from collections import defaultdict
import math
from numbers import Integral, Real


BASELINE_CAPSULE = 'native04'
READERS = ('A1', 'A2')


def _labels(values, name):
    values = tuple(values)
    if (not values or any(not isinstance(value, str) or not value for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('Expected distinct nonempty ' + name)
    return values


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, (Integral, str)):
        raise ValueError('Invalid profile seed')
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError('Invalid profile seed') from exc


def _number(value):
    if value is None or isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError('Expected finite profile value or None')
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError('Invalid numeric profile value') from exc
    if not math.isfinite(result):
        raise ValueError('Nonfinite profile value')
    return result


def _mean(values):
    values = tuple(values)
    return math.fsum(values) / len(values) if values else None


def _absolute_error(value, reference):
    return abs(value - reference) if value is not None and reference is not None else None


def _validate(profile_rows, dictionary, case_rows, inner_models, capsules, seeds):
    inner_models = _labels(inner_models, 'inner models')
    capsules = _labels(capsules, 'capsules')
    if (BASELINE_CAPSULE not in capsules or len(capsules) < 2
            or any('__' in value for value in (*inner_models, *capsules))):
        raise ValueError('Expected native04, candidate capsules and unambiguous model labels')
    seeds = tuple(_seed(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected distinct nonempty profile seeds')
    entries = list(dictionary)
    if not entries or any('feature' not in row or 'unit' not in row for row in entries):
        raise ValueError('Feature dictionary must contain feature and unit')
    fields = _labels((row['feature'] for row in entries), 'dictionary features')
    if any(not isinstance(row['unit'], str) or not row['unit'] for row in entries):
        raise ValueError('Every feature must have an explicit unit')
    if set(fields).intersection(('filename', 'exam', 'model', 'seed')):
        raise ValueError('Feature names conflict with profile identity')
    units = {row['feature']: row['unit'] for row in entries}
    error_units = {row['feature']: row.get('error_unit',
                                         'percentage_points' if row['unit'] == 'percent' else row['unit'])
                   for row in entries}
    if any(not isinstance(unit, str) or not unit for unit in error_units.values()):
        raise ValueError('Every supplied error unit must be a nonempty string')
    cases = {}
    for row in case_rows:
        if any(name not in row for name in ('filename', 'exam', 'paired')):
            raise ValueError('Incomplete profile case schema')
        filename, exam, paired = row['filename'], row['exam'], row['paired']
        if (not isinstance(filename, str) or not filename
                or not isinstance(exam, str) or not exam or type(paired) is not bool):
            raise ValueError('Case filename/exam must be strings and paired must be boolean')
        if filename in cases:
            raise ValueError('Repeated profile case')
        cases[filename] = dict(filename=filename, exam=exam, paired=paired)
    if not cases:
        raise ValueError('Empty profile cohort')
    models = tuple(inner + '__' + cap for inner in inner_models for cap in capsules)
    expected = {(name, model, seed) for name in cases for model in models for seed in seeds}
    expected.update((name, 'A1', 0) for name in cases)
    expected.update((name, 'A2', 0) for name, case in cases.items() if case['paired'])
    index = {}
    for row in profile_rows:
        if any(name not in row for name in ('filename', 'exam', 'model', 'seed', *fields)):
            raise ValueError('Incomplete profile row schema or missing descriptor field')
        filename, exam, model = row['filename'], row['exam'], row['model']
        if (not isinstance(filename, str) or not isinstance(model, str)
                or filename not in cases or exam != cases[filename]['exam']):
            raise ValueError('Unexpected profile image or inconsistent exam')
        key = (filename, model, _seed(row['seed']))
        if key not in expected:
            raise ValueError('Unexpected profile model, seed or unavailable reader')
        if key in index:
            raise ValueError('Duplicate profile image/model/seed')
        index[key] = {field: _number(row[field]) for field in fields}
    if set(index) != expected:
        raise ValueError('Incomplete configured profile cohort')
    return inner_models, capsules, seeds, fields, units, error_units, cases, models, index


def profile_diagnostics(profile_rows, dictionary, case_rows, inner_models, capsules, seeds):
    """Return local descriptor errors, missingness and matched exam summaries.

    Inputs:
      profile_rows: filename/exam/model/seed plus every dictionary feature.
        A1 is present at seed 0 for every case, A2 only where paired=True;
        automatic IDs are <inner_model>__<capsule> for the full Cartesian
        product of models, capsules, seeds and cases.
      dictionary: unique feature/unit entries. error_unit is preserved when
        present; otherwise percent maps to percentage_points and other units
        stay unchanged. This is label metadata only, never numeric rescaling.
      case_rows: exact cohort entries with filename/exam and boolean paired.

    Return keys:
      descriptor_cases: each actual reader, candidate, seed and feature. Local
        errors remain available even when another source excludes the feature
        from the global matched panel. status is 'ok' or one or more of
        missing_baseline/missing_candidate/missing_reference joined with '|'.
        paired_eligible is structural A2 availability; common_eligible also
        requires this feature in BOTH readers and ALL configured model/seeds.
      exclusions: one row per missing source field, plus one missing_A2 row
        (feature='*') per unpaired image, without multiplying missing sources
        by contrast or reader. reader='' denotes an automatic source.
      feature_availability: model/seed/feature totals and valid counts in that
        source's own expected cohort, without case/exam identifiers.
      exclusion_summary: feature/reason counts, without case/exam identifiers.
      descriptor_summary: candidate versus native04 MAEs in the feature's
        global common cohort, with paired-cohort n_images/n_exams and matched
        n_valid_images/n_valid_exams, giving each exam equal weight.
      descriptor_exam_summary: the same matching within every paired exam;
        n_images is that exam's paired image count, n_valid_images its common
        count, and all MAEs are None if that exam has no common image.

    Numeric None and empty CSV strings mean unavailable. Missing row/field
    keys, duplicate identities, nonnumeric values and nonfinite numbers fail
    closed. No reference or model value is imputed and no units are pooled.
    """
    (inner_models, capsules, seeds, fields, units, error_units, cases, models, index) = _validate(
        profile_rows, dictionary, case_rows, inner_models, capsules, seeds)
    names = sorted(cases)
    candidates = tuple(cap for cap in capsules if cap != BASELINE_CAPSULE)
    paired = [name for name in names if cases[name]['paired']]
    paired_exams = defaultdict(list)
    for name in paired:
        paired_exams[cases[name]['exam']].append(name)

    common = {}
    for field in fields:
        for name in names:
            common[field, name] = (
                cases[name]['paired']
                and all(index[name, reader, 0][field] is not None for reader in READERS)
                and all(index[name, model, seed][field] is not None
                        for model in models for seed in seeds))

    exclusions = []
    for name in names:
        if not cases[name]['paired']:
            exclusions.append(dict(filename=name, exam=cases[name]['exam'], model='A2', seed=0,
                                   reader='A2', feature='*', reason='missing_A2'))
    for (name, model, seed), values in sorted(index.items()):
        if model in READERS:
            reason, reader = 'missing_reference', model
        else:
            reason = ('missing_baseline' if model.endswith('__' + BASELINE_CAPSULE)
                      else 'missing_candidate')
            reader = ''
        for field in fields:
            if values[field] is None:
                exclusions.append(dict(filename=name, exam=cases[name]['exam'], model=model,
                                       seed=seed, reader=reader, feature=field, reason=reason))

    feature_availability = []
    for model in (*READERS, *models):
        source_names = paired if model == 'A2' else names
        source_seeds = (0,) if model in READERS else seeds
        for seed in source_seeds:
            for field in fields:
                valid = [name for name in source_names if index[name, model, seed][field] is not None]
                feature_availability.append(dict(
                    model=model, seed=seed, feature=field, unit=units[field],
                    n_images=len(source_names), n_exams=len({cases[name]['exam'] for name in source_names}),
                    n_valid_images=len(valid), n_valid_exams=len({cases[name]['exam'] for name in valid})))
    exclusion_groups = defaultdict(list)
    for row in exclusions:
        exclusion_groups[row['feature'], row['reason']].append(row)
    exclusion_summary = [dict(feature=field, reason=reason,
                              n_images=len({row['filename'] for row in rows}),
                              n_exams=len({row['exam'] for row in rows}), n_missing_rows=len(rows))
                         for (field, reason), rows in sorted(exclusion_groups.items())]

    descriptor_cases = []
    for name in names:
        readers = READERS if cases[name]['paired'] else ('A1',)
        for inner in inner_models:
            baseline_model = inner + '__' + BASELINE_CAPSULE
            for cap in candidates:
                for seed in seeds:
                    baseline = index[name, baseline_model, seed]
                    candidate = index[name, inner + '__' + cap, seed]
                    for reader in readers:
                        reference = index[name, reader, 0]
                        for field in fields:
                            b, c, r = baseline[field], candidate[field], reference[field]
                            be, ce = _absolute_error(b, r), _absolute_error(c, r)
                            missing = [label for label, value in
                                       (('missing_baseline', b), ('missing_candidate', c),
                                        ('missing_reference', r)) if value is None]
                            descriptor_cases.append(dict(
                                filename=name, exam=cases[name]['exam'], inner_model=inner,
                                capsule=cap, seed=seed, reader=reader, feature=field, unit=units[field],
                                error_unit=error_units[field],
                                baseline_value=b, candidate_value=c, reference_value=r,
                                baseline_absolute_error=be, candidate_absolute_error=ce,
                                delta_absolute_error=(ce - be if ce is not None and be is not None else None),
                                status='|'.join(missing) if missing else 'ok',
                                common_eligible=common[field, name], paired_eligible=cases[name]['paired']))

    descriptor_summary, descriptor_exam_summary = [], []
    for inner in inner_models:
        for cap in candidates:
            for field in fields:
                image_values = {}
                for name in paired:
                    if not common[field, name]:
                        continue
                    baseline_errors, candidate_errors = [], []
                    for seed in seeds:
                        b = index[name, inner + '__' + BASELINE_CAPSULE, seed][field]
                        c = index[name, inner + '__' + cap, seed][field]
                        for reader in READERS:
                            reference = index[name, reader, 0][field]
                            baseline_errors.append(abs(b - reference))
                            candidate_errors.append(abs(c - reference))
                    image_values[name] = (_mean(baseline_errors), _mean(candidate_errors))
                exam_values = []
                for exam, exam_names in sorted(paired_exams.items()):
                    valid = [image_values[name] for name in exam_names if name in image_values]
                    bmean = _mean(value[0] for value in valid)
                    cmean = _mean(value[1] for value in valid)
                    delta = _mean(value[1] - value[0] for value in valid)
                    descriptor_exam_summary.append(dict(
                        inner_model=inner, capsule=cap, feature=field, unit=units[field], exam=exam,
                        error_unit=error_units[field],
                        n_images=len(exam_names), n_valid_images=len(valid),
                        baseline_mae=bmean, candidate_mae=cmean, delta_mae=delta))
                    if valid:
                        exam_values.append((bmean, cmean, delta))
                descriptor_summary.append(dict(
                    inner_model=inner, capsule=cap, feature=field, unit=units[field],
                    error_unit=error_units[field],
                    n_images=len(paired), n_exams=len(paired_exams),
                    n_valid_images=len(image_values), n_valid_exams=len(exam_values),
                    baseline_mae=_mean(value[0] for value in exam_values),
                    candidate_mae=_mean(value[1] for value in exam_values),
                    delta_mae=_mean(value[2] for value in exam_values)))
    return dict(descriptor_cases=descriptor_cases, exclusions=exclusions,
                feature_availability=feature_availability, exclusion_summary=exclusion_summary,
                descriptor_summary=descriptor_summary, descriptor_exam_summary=descriptor_exam_summary)

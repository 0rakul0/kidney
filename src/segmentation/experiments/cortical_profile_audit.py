"""H4a.1: preserve legacy producers and correct profile measurement metadata.

The numerical descriptors and paired statistics are unchanged from H4a.
Relative descriptors retain their actual one-pixel source erosion. H3b scalar
outputs are replayed before consumption; manual-capsule fingerprints describe
this audit, not a historical fingerprint that the legacy protocol did not save.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import cortical_features as features
from . import cortical_next as core
from . import cortical_next_audit as prev
from . import cortical_quality as q
from . import cortical_quality_audit as legacy


OUT = Path('results/family_h_08')
REPLAY_ATOL = 1e-12


def feature_dictionary(fields):
    """Describe source erosion and units of values and their signed errors."""
    rows = []
    for field in fields:
        parts = field.split('__')
        metric = parts[-1]
        if len(parts) == 2 and parts[0] == 'cortex' and metric in features.FIELDS:
            source, erosion = 'H1b', 0
        elif (len(parts) == 2 and parts[0] in ('sector_1', 'sector_2', 'sector_3')
              and metric in q.REGION_FIELDS):
            source, erosion = 'H3a', 0
        elif (len(parts) == 3 and tuple(parts[:2]) in q.RELATIVE
              and metric in q.REL_FIELDS):
            source, erosion = 'H2b', 1
        else:
            raise ValueError('Unknown profile feature: ' + field)
        unit = ('pixels' if metric == 'area_px' else
                'fraction' if metric == 'area_fraction' else
                'percent' if metric.endswith('_pct') else
                'gray_levels' if metric.endswith('_gray') else
                'bits' if metric == 'entropy_bits' else 'dimensionless')
        rows.append(dict(feature=field, unit=unit, source=source,
                         source_erosion_px=erosion,
                         error_unit='percentage_points' if unit == 'percent' else unit,
                         interpretation='exploratory image descriptor, not disease'))
    if len({r['feature'] for r in rows}) != len(rows):
        raise ValueError('Duplicate profile feature')
    return rows


def build_error_rows(rows, fields, manifest, sources, models, seeds):
    """Use the legacy error formula, grouped by each descriptor's source erosion."""
    idx = q.index_unique(rows, q.profile_key)
    dictionary = feature_dictionary(fields)
    groups = {erosion: tuple(r['feature'] for r in dictionary
                            if r['source_erosion_px'] == erosion)
              for erosion in sorted({r['source_erosion_px'] for r in dictionary})}
    cases = []
    expected = set()
    seen = set()
    for row in manifest:
        name, exam = row['filename'], row['exam_id']
        if (name, exam) in seen:
            raise ValueError('Duplicate profile manifest case')
        seen.add((name, exam))
        paired_value = int(sources[name]['paired'])
        if paired_value not in (0, 1):
            raise ValueError('Invalid paired-reader flag')
        paired = paired_value == 1
        keys = [('A1', 0)] + ([('A2', 0)] if paired else [])
        keys += [(model, seed) for model in models for seed in seeds]
        expected.update((name, exam, model, seed) for model, seed in keys)
        cases.append((name, exam, paired, keys))
    if set(idx) != expected:
        raise ValueError('Unexpected profile cohort')
    errors = []
    for name, exam, paired, keys in cases:
        measured = {(model, seed): idx[name, exam, model, seed]
                    for model, seed in keys}
        for erosion, group in groups.items():
            errors.extend(prev.errors_for(measured, models, seeds, group,
                                          name, exam, erosion, paired))
    return errors


def _check_replayed_row(computed, archived, seen, key, table):
    if key in seen:
        raise ValueError('Duplicate H3b replay source: ' + table)
    if key not in archived:
        raise ValueError('Unexpected H3b replay key: ' + table)
    saved = archived[key]
    if set(saved) != set(computed):
        raise ValueError('H3b replay schema mismatch: ' + table)
    for field, value in computed.items():
        old = saved[field]
        if value is None:
            same = old is None or old == ''
        elif isinstance(value, str):
            same = old == value
        else:
            number = q.number(old)
            if isinstance(value, (int, np.integer, bool, np.bool_)):
                same = number is not None and number == value
            else:
                same = number is not None and np.isclose(
                    number, value, rtol=0, atol=REPLAY_ATOL)
        if not same:
            raise ValueError('H3b replay mismatch: ' + table + ' / ' + field)
    seen.add(key)


def replay_h3b(ar, quality_rows, overlap_rows):
    """Replay sealed H3b scalars and fingerprint participating manual capsules.

    The caller verifies the H3b seal first. This function reads only the
    validation cases supplied by the existing Archive; it generates neither a
    gallery nor bootstrap statistics. Agreement demonstrates compatibility with
    recorded scalar results, not byte identity of unrecorded historical masks.
    """
    quality = q.index_unique(quality_rows, q.profile_key)

    def overlap_key(row):
        return (*q.profile_key(row), row['reader'], int(row['sector']))

    overlap = q.index_unique(overlap_rows, overlap_key)
    if not quality or not overlap:
        raise ValueError('Empty H3b replay source')
    seen_quality, seen_overlap = set(), set()
    sources = []
    for name, exam, image, cap, maps, readers in ar.cases():
        sectors, geometry = core.sectors(cap)
        manual = {reader: capsule for reader, _, capsule in readers}
        for reader, labels, capsule in readers:
            sources.append(dict(filename=name, exam=exam, reader=reader,
                                height_px=int(capsule.shape[0]), width_px=int(capsule.shape[1]),
                                manual_capsule_sha256=ar.a.bytes_hash(capsule),
                                reader_labels_sha256=ar.a.bytes_hash(labels)))
        for (model, seed), pred in maps.items():
            key = dict(filename=name, exam=exam, model=model, seed=seed)
            values = q.intrinsic_quality(pred, manual.get(model, cap), sectors)
            row = dict(**key, **values)
            _check_replayed_row(row, quality, seen_quality, q.profile_key(row), 'quality')
            if model not in ar.models:
                continue
            for reader, ref, capsule in readers:
                for sector in (0, 1, 2, 3):
                    roi = np.ones_like(cap) if sector == 0 else sectors == sector
                    values = q.overlap_values(pred, ref, cap, capsule, roi)
                    if sector and geometry['status'] != 'ok':
                        values = {field: None for field in values}
                    row = dict(**key, reader=reader, sector=sector, **values)
                    _check_replayed_row(row, overlap, seen_overlap, overlap_key(row),
                                        'regional_overlap')
    if seen_quality != set(quality) or seen_overlap != set(overlap):
        raise ValueError('Incomplete H3b replay cohort')
    sources.sort(key=lambda r: (r['filename'], r['exam'], r['reader']))
    q.index_unique(sources, lambda r: (r['filename'], r['exam'], r['reader']))
    canonical = json.dumps(sources, sort_keys=True, ensure_ascii=False,
                           separators=(',', ':'), allow_nan=False).encode('utf-8')
    return sources, hashlib.sha256(canonical).hexdigest()


def profile(ar, out=OUT):
    """Publish H4a.1 separately, without changing any legacy input or output."""
    a, b = ar.a, ar.b
    out = Path(out)
    h2seal, _ = legacy.verified_previous(ar, prev.OUT['h2b'], 'H2b')
    h3seal, _ = legacy.verified_previous(ar, prev.OUT['h3'], 'H3a')
    qcseal, _ = legacy.verified_previous(ar, legacy.OUT['quality'], 'H3b')
    quality_rows = a.read(legacy.OUT['quality'] / 'quality.csv')
    overlap_rows = a.read(legacy.OUT['quality'] / 'regional_overlap.csv')
    sources, sources_sha = replay_h3b(ar, quality_rows, overlap_rows)
    h1path = b.OUT / 'features.csv'
    p = legacy.protocol(
        ar, 'H4a.1', models=list(ar.models), h1b_features_sha256=a.digest(h1path),
        h2b_seal_sha256=h2seal, h3a_seal_sha256=h3seal, h3b_seal_sha256=qcseal,
        profile='per native image/model/seed; reader profiles separate; no imputation or disease score',
        relative='CEC global; medulla global and near_05 complementary; selected after H2b exploratory results; independent validation pending',
        erosions='H1b and H3a 0; H2b 1', source_erosion_pixels={'H1b': 0, 'H2b': 1, 'H3a': 0},
        metadata_correction='same H4a numerical formulas; errors and aggregates use source erosion; percentage errors are percentage points',
        replayed_h3b=True, replay_quality_rows=len(quality_rows), replay_overlap_rows=len(overlap_rows),
        replay_atol=REPLAY_ATOL, replay_rtol=0,
        manual_capsule_sources_sha256=sources_sha,
        source_fingerprint_format='SHA256 of sorted sources records as UTF-8 JSON, sorted keys, compact separators, ensure_ascii=False',
        source_fingerprint_scope='current audit participating A1/A2 manual capsules and labels; compatible scalar H3b replay; not proof of unrecorded historical capsule hashes',
        bootstrap=10000)
    p['code_sha256'][Path(__file__).name] = a.digest(Path(__file__))
    tmp = legacy.begin(ar, out, p)
    if tmp is None:
        return
    rows, fields = q.build_profiles(a.read(h1path), a.read(prev.OUT['h2b'] / 'features.csv'),
                                    a.read(prev.OUT['h3'] / 'regions.csv'), quality_rows, a.h.FIELDS)
    errors = build_error_rows(rows, fields, ar.rows, ar.src, ar.models, ar.seeds)
    summary, contrasts = b.matched_errors(errors)
    counts = Counter((r['model'], r['seed'], r['qc_availability']) for r in rows)
    coverage = [dict(model=model, seed=seed, availability=status, n_images=count)
                for (model, seed, status), count in sorted(counts.items())]
    feature_coverage = []
    for model, seed in sorted({(r['model'], r['seed']) for r in rows}):
        group = [r for r in rows if (r['model'], r['seed']) == (model, seed)]
        for field in fields:
            valid = [r for r in group if r[field] is not None]
            feature_coverage.append(dict(model=model, seed=seed, feature=field,
                                         n_images=len(group), n_valid_images=len(valid),
                                         n_exams=len({r['exam'] for r in group}),
                                         n_valid_exams=len({r['exam'] for r in valid})))
    legacy.finish(ar, tmp, out, p, dict(profile=rows, feature_dictionary=feature_dictionary(fields),
                                      matched_summary=summary, contrasts=contrasts, errors=errors,
                                      coverage=coverage, feature_coverage=feature_coverage, sources=sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    profile(prev.Archive(), args.output)


if __name__ == '__main__':
    main()

"""Synthetic integration tests; no real dataset or historical seal is fabricated."""
import copy
import csv
import io
import unittest
from types import SimpleNamespace

import numpy as np

from src.segmentation.experiments import cortical_features as features
from src.segmentation.experiments import cortical_next as core
from src.segmentation.experiments import cortical_next_audit as previous
from src.segmentation.experiments import cortical_profile_audit as profile
from src.segmentation.experiments import cortical_quality as quality
from src.segmentation.experiments import h1_cortical_audit as h1
from src.segmentation.experiments import h1b_cortical_audit as h1b


def csv_roundtrip(rows):
    """Use the same CSV string/empty-value representation as the real producers."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    buffer.seek(0)
    return list(csv.DictReader(buffer))


def synthetic_cases():
    """Four invented images, with repeated exams and one unavailable A2."""
    yy, xx = np.ogrid[:80, :120]
    cap = ((yy - 40) / 28) ** 2 + ((xx - 60) / 47) ** 2 <= 1
    labels = np.zeros(cap.shape, np.uint8)
    labels[cap] = 1
    labels[cap & (((yy - 40) / 17) ** 2 + ((xx - 54) / 26) ** 2 <= 1)] = 2
    labels[cap & (((yy - 40) / 13) ** 2 + ((xx - 76) / 11) ** 2 <= 1)] = 3
    labels[(yy >= 38) & (yy <= 42) & (xx >= 54) & (xx <= 58)] = 0
    cases = []
    for index, exam in enumerate(('exam_1', 'exam_1', 'exam_2', 'exam_3')):
        image = np.broadcast_to(np.clip(25 + 2 * xx + yy + index * 7, 0, 255), cap.shape).astype(np.uint8)
        readers = [('A1', labels.copy(), cap.copy())]
        maps = {('A1', 0): readers[0][1]}
        if index != 3:
            second = np.roll(labels, 1, axis=1)
            second[~cap] = 0
            readers.append(('A2', second, cap.copy()))
            maps['A2', 0] = second
        for model_index, model in enumerate(h1b.MODELS):
            for seed_index, seed in enumerate(h1b.SEEDS):
                pred = np.roll(labels, (model_index + seed_index + index) % 4 - 1, axis=1)
                pred[~cap] = 0
                if index == 3 and model == 'G6g_individual' and seed == 2026:
                    pred[:] = 0
                maps[model, seed] = pred
        cases.append((f'synthetic_{index}.png', exam, image, cap.copy(), maps, readers))
    return cases


def synthetic_producer_tables(cases):
    """Generate fields with the unmodified H1/H2/H3 scientific functions."""
    global_rows, relative_rows, regional_rows, quality_rows, overlaps = [], [], [], [], []
    for name, exam, image, cap, maps, readers in cases:
        sectors, geometry = core.sectors(cap)
        manual = {reader: mask for reader, _, mask in readers}
        for (model, seed), pred in maps.items():
            key = dict(filename=name, exam=exam, model=model, seed=seed)
            for erosion in (0, 1):
                global_rows.append(dict(**key, erosion=erosion,
                                        **features.describe(image, pred == 1, erosion)))
                for comparison, label in core.h2.COMPARISONS:
                    for values in core.adaptive(image, pred, label, cap, erosion):
                        relative_rows.append(dict(**key, comparison=comparison,
                                                  erosion=erosion, **values))
            regional_rows.extend(dict(**key, sector=sector, **values)
                                 for sector, values in core.sector_values(image, pred, sectors, features.describe))
            quality_rows.append(dict(**key, **quality.intrinsic_quality(pred, manual.get(model, cap), sectors)))
            if model not in h1b.MODELS:
                continue
            for reader, ref, capsule in readers:
                for sector in (0, 1, 2, 3):
                    roi = np.ones_like(cap) if sector == 0 else sectors == sector
                    values = quality.overlap_values(pred, ref, cap, capsule, roi)
                    if sector and geometry['status'] != 'ok':
                        values = {field: None for field in values}
                    overlaps.append(dict(**key, reader=reader, sector=sector, **values))
    return tuple(csv_roundtrip(rows) for rows in
                 (global_rows, relative_rows, regional_rows, quality_rows, overlaps))


def synthetic_archive(cases):
    """Only the cases API is modeled; no production archive/protocol is claimed."""
    return SimpleNamespace(a=h1, models=h1b.MODELS, seeds=h1b.SEEDS,
                           cases=lambda: iter(cases))


class CorticalProfileIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = synthetic_cases()
        cls.tables = synthetic_producer_tables(cls.cases)
        cls.rows, cls.fields = quality.build_profiles(*cls.tables[:4], features.FIELDS)
        cls.manifest = [dict(filename=case[0], exam_id=case[1]) for case in cls.cases]
        cls.sources = {case[0]: dict(paired=str(int(len(case[5]) == 2))) for case in cls.cases}
        cls.errors = profile.build_error_rows(cls.rows, cls.fields, cls.manifest,
                                             cls.sources, h1b.MODELS, h1b.SEEDS)
        cls.summary, cls.contrasts = h1b.matched_errors(cls.errors, bootstrap=64)

    def test_producer_csv_schemas_and_missing_values(self):
        self.assertEqual(len(self.rows), 55)
        self.assertEqual(len(self.fields), 41)
        empty = next(row for row in self.rows if row['filename'] == 'synthetic_3.png'
                     and row['model'] == 'G6g_individual' and row['seed'] == 2026)
        self.assertEqual(empty['cortex__area_px'], 0)
        self.assertIsNone(empty['cortex__mean_gray'])
        self.assertIsNone(empty['cortex_medulla__near_05__ratio_pct'])
        self.assertEqual(empty['qc_availability'], 'insufficient_cortex')
        self.assertEqual(empty['profile_available_features'], 4)
        self.assertFalse(any(row['filename'] == 'synthetic_3.png' and row['model'] == 'A2'
                             for row in self.rows))

    def test_actual_erosion_in_errors_summaries_and_contrasts(self):
        dictionary = {row['feature']: row for row in profile.feature_dictionary(self.fields)}
        self.assertEqual(sum(row['source_erosion_px'] == 1 for row in dictionary.values()), 9)
        for table in (self.errors, self.summary, self.contrasts):
            self.assertTrue(table)
            for row in table:
                self.assertEqual(row['erosion'], dictionary[row['feature']]['source_erosion_px'])
        self.assertEqual(len(self.summary), 205)
        self.assertEqual(len(self.contrasts), 369)

    def test_values_and_errors_have_explicit_units(self):
        dictionary = {row['feature']: row for row in profile.feature_dictionary(self.fields)}
        ratio = dictionary['cortex_cec__global__ratio_pct']
        self.assertEqual((ratio['source'], ratio['source_erosion_px'], ratio['unit'], ratio['error_unit']),
                         ('H2b', 1, 'percent', 'percentage_points'))
        contrast = dictionary['cortex_medulla__near_05__contrast_pct']
        self.assertEqual(contrast['error_unit'], 'percentage_points')
        for field, unit in (('cortex__area_px', 'pixels'), ('sector_1__area_fraction', 'fraction'),
                            ('cortex_medulla__global__difference_gray', 'gray_levels'),
                            ('cortex__entropy_bits', 'bits')):
            self.assertEqual(dictionary[field]['unit'], unit)
            self.assertEqual(dictionary[field]['error_unit'], unit)

    def test_numerical_equivalence_to_legacy_h4a(self):
        idx = quality.index_unique(self.rows, quality.profile_key)
        old_errors = []
        for row in self.manifest:
            name, exam = row['filename'], row['exam_id']
            paired = int(self.sources[name]['paired']) == 1
            keys = [('A1', 0)] + ([('A2', 0)] if paired else [])
            keys += [(model, seed) for model in h1b.MODELS for seed in h1b.SEEDS]
            measured = {(model, seed): idx[name, exam, model, seed] for model, seed in keys}
            # Exact legacy H4a call: all fields incorrectly labeled erosion=0.
            old_errors.extend(previous.errors_for(measured, h1b.MODELS, h1b.SEEDS,
                                                  self.fields, name, exam, 0, paired))
        old_summary, old_contrasts = h1b.matched_errors(old_errors, bootstrap=64)

        def without_erosion(rows, keys):
            return {tuple(row[key] for key in keys): {key: value for key, value in row.items()
                                                      if key != 'erosion'} for row in rows}

        self.assertTrue(any(row['error'] is not None and row['error'] != 0 for row in self.errors))
        comparisons = ((self.errors, old_errors, ('filename', 'exam', 'model', 'seed', 'reference', 'feature')),
                       (self.summary, old_summary, ('model', 'feature')),
                       (self.contrasts, old_contrasts, ('model', 'control', 'feature')))
        for new, old, keys in comparisons:
            self.assertEqual(without_erosion(new, keys), without_erosion(old, keys))

    def test_missing_and_duplicate_sources_still_rejected(self):
        glob, relative, regions, flags = self.tables[:4]
        selected = next(row for row in relative if int(row['erosion']) == 1
                        and (row['comparison'], row['method']) in quality.RELATIVE)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            quality.build_profiles(glob, relative + [selected], regions, flags, features.FIELDS)
        missing = [row for row in relative if row is not selected]
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            quality.build_profiles(glob, missing, regions, flags, features.FIELDS)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            profile.build_error_rows(self.rows + self.rows[:1], self.fields, self.manifest,
                                     self.sources, h1b.MODELS, h1b.SEEDS)
        with self.assertRaisesRegex(ValueError, 'Unexpected profile cohort'):
            profile.build_error_rows(self.rows[1:], self.fields, self.manifest,
                                     self.sources, h1b.MODELS, h1b.SEEDS)

    def test_replay_matches_scalars_and_current_capsule_fingerprints(self):
        archive = synthetic_archive(self.cases)
        sources, digest = profile.replay_h3b(archive, self.tables[3], self.tables[4])
        self.assertEqual(len(sources), 7)
        self.assertEqual(len(digest), 64)
        current = {(name, exam, reader): h1.bytes_hash(capsule)
                   for name, exam, _, _, _, readers in self.cases for reader, _, capsule in readers}
        self.assertEqual({(row['filename'], row['exam'], row['reader']): row['manual_capsule_sha256']
                          for row in sources}, current)
        shuffled, second_digest = profile.replay_h3b(archive, self.tables[3][::-1], self.tables[4][::-1])
        self.assertEqual((sources, digest), (shuffled, second_digest))

    def test_changed_manual_capsule_outside_annotated_tissues_stops_replay(self):
        changed = copy.deepcopy(self.cases)
        name, exam, image, cap, maps, readers = changed[0]
        ref = readers[0][1]
        manual = readers[0][2]
        y, x = np.argwhere(manual & (ref == 0))[0]
        manual[y, x] = False
        self.assertEqual(h1.bytes_hash(ref), h1.bytes_hash(self.cases[0][5][0][1]))
        self.assertFalse(np.any((ref > 0) & ~manual))
        with self.assertRaisesRegex(ValueError, 'H3b replay mismatch'):
            profile.replay_h3b(synthetic_archive(changed), self.tables[3], self.tables[4])

    def test_replay_rejects_partial_duplicate_and_changed_archived_scalars(self):
        archive = synthetic_archive(self.cases)
        with self.assertRaisesRegex(ValueError, 'Unexpected H3b replay key'):
            profile.replay_h3b(archive, self.tables[3][1:], self.tables[4])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            profile.replay_h3b(archive, self.tables[3] + self.tables[3][:1], self.tables[4])
        altered = copy.deepcopy(self.tables[4])
        row = next(row for row in altered if row['recall'] != '')
        row['recall'] = str(float(row['recall']) + .01)
        with self.assertRaisesRegex(ValueError, 'regional_overlap / recall'):
            profile.replay_h3b(archive, self.tables[3], altered)


if __name__ == '__main__':
    unittest.main()

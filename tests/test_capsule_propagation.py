"""Synthetic G6h.3b measurements; no real inference or historical data claimed."""
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

from src.segmentation.experiments import capsule_propagation as propagation

SCIENTIFIC_AVAILABLE = (importlib.util.find_spec('numpy') is not None
                        and importlib.util.find_spec('scipy') is not None)
if SCIENTIFIC_AVAILABLE:
    import numpy as np
    from src.segmentation.experiments import cortical_features as features
    from src.segmentation.experiments import cortical_next as core
    from src.segmentation.experiments import cortical_quality as quality
    from src.segmentation.experiments import cortical_profile_audit as legacy_profile
    from src.segmentation.experiments import h1b_cortical_audit as legacy_statistics


MODELS = ('G6g_individual__native04', 'G6g_individual__prob_035')
SEEDS = (42, 123, 2026)
PAIRS = ((MODELS[1], MODELS[0]),)


def scene():
    """Invented native image and anatomical labels on an anisotropic capsule."""
    yy, xx = np.ogrid[:80, :120]
    cap = ((yy - 40) / 28) ** 2 + ((xx - 60) / 45) ** 2 <= 1
    labels = np.zeros(cap.shape, np.uint8)
    labels[cap] = 1
    labels[cap & (((yy - 40) / 17) ** 2 + ((xx - 53) / 25) ** 2 <= 1)] = 2
    labels[cap & (((yy - 40) / 13) ** 2 + ((xx - 76) / 10) ** 2 <= 1)] = 3
    image = np.broadcast_to((25 + 2 * xx + yy) % 256, cap.shape).astype(np.uint8)
    return image, labels, cap


def legacy_measurement(image, pred, cap, geometry):
    """Compose the existing H1/H2/H3 functions and actual profile join schema."""
    key = dict(filename='synthetic.png', exam='exam_1', model=MODELS[1], seed=42)
    sectors, _ = core.sectors(geometry)
    glob = [dict(**key, erosion=erosion, **features.describe(image, pred == 1, erosion))
            for erosion in (0, 1)]
    relative = [dict(**key, erosion=erosion, comparison=comparison, **values)
                for erosion in (0, 1)
                for comparison, label in core.h2.COMPARISONS
                for values in core.adaptive(image, pred, label, geometry, erosion)]
    regional = [dict(**key, sector=sector, **values)
                for sector, values in core.sector_values(image, pred, sectors, features.describe)]
    flags = [dict(**key, **quality.intrinsic_quality(pred, cap, sectors))]
    rows, fields = quality.build_profiles(glob, relative, regional, flags, features.FIELDS)
    return {name: value for name, value in rows[0].items() if name not in key}, fields


def profile_fixture():
    """Explicit scalar fixtures isolate pairing, absolute errors and exam weight.

    They are mathematical profile values, not measurements of a claimed dataset.
    Two images share E1, a third belongs to E2, and a fourth has A1 only. Equal
    values across features make the expected aggregation transparent.
    """
    fields = tuple(row['feature'] for row in propagation.feature_dictionary())
    manifest = [dict(filename=f'case_{index}.png', exam_id=exam)
                for index, exam in enumerate(('E1', 'E1', 'E2', 'E3'))]
    sources = {row['filename']: dict(paired='0' if index == 3 else '1')
               for index, row in enumerate(manifest)}
    rows = []
    for index, case in enumerate(manifest):
        name, exam = case['filename'], case['exam_id']
        values = [('A1', 0, 8.)]
        if index != 3:
            values.append(('A2', 0, 12.))
        for model in MODELS:
            for seed_index, seed in enumerate(SEEDS):
                if index < 2:
                    value = (6., 10., 14.)[seed_index] if model == MODELS[0] else 10.
                elif index == 2:
                    value = 22. if model == MODELS[0] else 16.
                else:
                    value = 99.  # Excluded from paired MAEs, retained in coverage.
                values.append((model, seed, value))
        for model, seed, value in values:
            rows.append(dict(filename=name, exam=exam, model=model, seed=seed,
                             **{field: value for field in fields},
                             qc_availability='available_regions', qc_valid_sectors=3,
                             profile_available_features=41, profile_total_features=41))
    return rows, manifest, sources


def propagation_fixture():
    """Eight new pixels, four new cortical predictions, and two old relabels."""
    base_cap = np.zeros((2, 6), bool)
    base_cap[0, :4] = True
    cap = np.ones_like(base_cap)
    base = np.array([[1, 2, 3, 0, 0, 0], [0, 0, 0, 0, 0, 0]], np.uint8)
    pred = np.array([[2, 1, 3, 0, 1, 1], [1, 1, 0, 2, 3, 0]], np.uint8)
    ref = np.array([[1, 2, 3, 0, 1, 2], [0, 0, 1, 2, 3, 0]], np.uint8)
    manual = np.ones_like(base_cap)
    manual[1, 1] = False
    return base, pred, base_cap, cap, ref, manual


class LazyImportTests(unittest.TestCase):
    def test_import_needs_no_scientific_library_or_network_runtime(self):
        root = Path(__file__).resolve().parents[1]
        command = ('import sys; '
                   'from src.segmentation.experiments import capsule_propagation; '
                   'assert not set(("numpy", "scipy", "torch", "cv2")) & set(sys.modules)')
        result = subprocess.run([sys.executable, '-c', command], cwd=root,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(SCIENTIFIC_AVAILABLE, 'NumPy/SciPy required for scientific fixtures')
class MeasurementTests(unittest.TestCase):
    def test_41_fields_and_support_equal_unmodified_legacy_functions(self):
        image, pred, geometry = scene()
        cap = geometry.copy()
        cap[25:55, 102:111] = True
        pred = pred.copy()
        pred[cap & ~geometry] = 1
        before = [value.copy() for value in (image, pred, cap, geometry)]
        actual = propagation.measure_profile(image, pred, cap, geometry)
        expected, fields = legacy_measurement(image, pred, cap, geometry)
        self.assertEqual(len(fields), 41)
        self.assertEqual(actual, expected)
        self.assertEqual(actual['profile_total_features'], 41)
        for old, current in zip(before, (image, pred, cap, geometry)):
            np.testing.assert_array_equal(old, current)

    def test_fixed_measurement_geometry_is_independent_of_candidate_support(self):
        image, pred, geometry = scene()
        expanded = geometry.copy()
        expanded[10:70, 100:118] = True
        baseline = propagation.measure_profile(image, pred, geometry, geometry)
        candidate = propagation.measure_profile(image, pred, expanded, geometry)
        fields = [row['feature'] for row in propagation.feature_dictionary()]
        for field in fields:
            self.assertEqual(candidate[field], baseline[field], field)
        self.assertLess(candidate['qc_cortex_capsule_fraction'], baseline['qc_cortex_capsule_fraction'])
        self.assertEqual(candidate['qc_valid_sectors'], baseline['qc_valid_sectors'])

    def test_dictionary_preserves_erosions_units_and_formula_sources(self):
        image, pred, cap = scene()
        _, fields = legacy_measurement(image, pred, cap, cap)
        dictionary = propagation.feature_dictionary()
        self.assertEqual(dictionary, legacy_profile.feature_dictionary(fields))
        self.assertEqual(sum(row['source_erosion_px'] == 0 for row in dictionary), 32)
        self.assertEqual(sum(row['source_erosion_px'] == 1 for row in dictionary), 9)
        ratio = next(row for row in dictionary if row['feature'] == 'cortex_cec__global__ratio_pct')
        self.assertEqual((ratio['unit'], ratio['error_unit'], ratio['source']),
                         ('percent', 'percentage_points', 'H2b'))

    def test_empty_cortex_keeps_zero_area_and_missing_descriptors_distinct(self):
        image, pred, cap = scene()
        pred[:] = 0
        row = propagation.measure_profile(image, pred, cap, cap)
        self.assertEqual(row['cortex__area_px'], 0)
        self.assertIsNone(row['cortex__mean_gray'])
        self.assertIsNone(row['cortex_medulla__near_05__ratio_pct'])
        self.assertEqual(row['profile_available_features'], 4)
        self.assertEqual(row['qc_availability'], 'insufficient_cortex')
        self.assertEqual(row['qc_valid_sectors'], 0)

    def test_insufficient_texture_pairs_do_not_impute_zero_texture(self):
        image, _, geometry = scene()
        cap = np.ones_like(geometry)
        pred = np.zeros(image.shape, np.uint8)
        pred[10:34:3, 10:34:3] = 1  # 64 isolated pixels, no neighboring pair.
        row = propagation.measure_profile(image, pred, cap, geometry)
        self.assertEqual(row['cortex__area_px'], 64)
        self.assertIsNotNone(row['cortex__mean_gray'])
        for field in ('glcm_contrast', 'glcm_homogeneity', 'glcm_energy'):
            self.assertIsNone(row['cortex__' + field])

    def test_unavailable_geometry_keeps_global_profile_but_no_sector_measures(self):
        image = np.full((20, 20), 40, np.uint8)
        cap = np.ones(image.shape, bool)  # Isotropic, no defined PCA major axis.
        row = propagation.measure_profile(image, cap.astype(np.uint8), cap, cap)
        self.assertEqual(row['cortex__mean_gray'], 40.)
        self.assertEqual(row['qc_availability'], 'unavailable_geometry')
        self.assertTrue(all(value is None for field, value in row.items()
                            if field.startswith('sector_')))

    def test_rejects_preprocessed_image_and_prediction_outside_current_capsule(self):
        image, pred, cap = scene()
        with self.assertRaisesRegex(ValueError, 'native grayscale'):
            propagation.measure_profile(image.astype(float) / 255, pred, cap, cap)
        pred[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'native grayscale'):
            propagation.measure_profile(image, pred, cap, cap)


@unittest.skipUnless(SCIENTIFIC_AVAILABLE, 'NumPy/SciPy required for scientific fixtures')
class PropagationPartitionTests(unittest.TestCase):
    def test_new_domain_and_cortical_partitions_are_exhaustive(self):
        values = propagation.change_metrics(*propagation_fixture())
        self.assertEqual(values['added_capsule_px'], 8)
        self.assertEqual([values[f'new_label_{label}_px'] for label in range(4)], [2, 4, 1, 1])
        parts = ('cortex', 'other_tissue', 'unknown', 'exterior')
        self.assertEqual([values[f'new_reference_{part}_px'] for part in parts], [2, 3, 2, 1])
        self.assertEqual([values[f'new_cortex_{part}_px'] for part in parts], [1, 1, 1, 1])
        self.assertEqual(sum(values[f'new_label_{label}_px'] for label in range(4)), 8)
        self.assertEqual(sum(values[f'new_cortex_{part}_px'] for part in parts), 4)
        self.assertAlmostEqual(values['new_cortex_precision_known'], 1 / 3)
        self.assertEqual(values['new_cortex_unknown_fraction'], .25)
        self.assertAlmostEqual(values['new_cortex_recovered_fraction'], 1 / 3)
        self.assertEqual(values['new_cortex_recovery_of_available'], .5)

    def test_changed_old_labels_are_measured_instead_of_silently_frozen(self):
        values = propagation.change_metrics(*propagation_fixture())
        self.assertEqual(values['changed_inside_base_px'], 2)
        self.assertEqual(values['inside_1_to_2_px'], 1)
        self.assertEqual(values['inside_2_to_1_px'], 1)
        self.assertEqual(sum(values[f'inside_{old}_to_{new}_px'] for old in range(4) for new in range(4)), 4)
        self.assertEqual((values['cortex_gained_px'], values['cortex_lost_px'], values['cortex_net_change_px']), (5, 1, 4))
        self.assertEqual(values['cortex_gained_inside_base_px'], 1)
        self.assertEqual(values['cortex_lost_inside_base_px'], 1)

    def test_native04_baseline_has_defined_zero_panel_fields(self):
        base, _, cap, _, ref, manual = propagation_fixture()
        values = propagation.change_metrics(base, base, cap, cap, ref, manual)
        self.assertTrue(all(values[field] == 0 for field in propagation.CHANGE_PANEL_FIELDS))
        self.assertIsNone(values['new_cortex_precision_known'])
        self.assertIsNone(values['new_cortex_unknown_fraction'])
        self.assertIsNone(values['new_domain_classified_fraction'])
        self.assertNotIn('new_cortex_precision_known', propagation.CHANGE_PANEL_FIELDS)

    def test_new_capsule_pixels_are_not_automatically_cortical_predictions(self):
        base, _, base_cap, cap, ref, manual = propagation_fixture()
        values = propagation.change_metrics(base, base, base_cap, cap, ref, manual)
        self.assertEqual(values['added_capsule_px'], 8)
        self.assertEqual(values['new_reference_cortex_px'], 2)
        self.assertEqual(values['new_label_0_px'], 8)
        self.assertEqual(values['new_label_1_px'], 0)
        self.assertEqual(values['new_cortex_recovered_fraction'], 0)
        self.assertIsNone(values['new_cortex_precision_known'])

    def test_overlap_retains_reference_outside_candidate_and_unknown_inside_manual(self):
        _, pred, geometry, cap, ref, manual = propagation_fixture()
        cap[1, 2] = False  # Reference cortex here must remain in the denominator.
        rows = propagation.overlap_metrics(pred, cap, ref, manual, geometry)
        global_row = rows[0]
        self.assertEqual(global_row['reference_px'], 3)
        self.assertEqual(global_row['missed_inside_px'], 1)
        self.assertEqual(global_row['missed_outside_px'], 1)
        self.assertEqual(global_row['added_unknown_px'], 1)
        self.assertEqual(global_row['added_other_tissue_px'], 2)
        self.assertEqual(global_row['added_exterior_px'], 1)
        self.assertAlmostEqual(global_row['precision_known'], .25)
        self.assertTrue(all(value is None for row in rows[1:] for key, value in row.items() if key != 'sector'))

    def test_non_nested_capsules_and_out_of_support_labels_are_rejected(self):
        args = list(propagation_fixture())
        args[3][0, 0] = False
        with self.assertRaisesRegex(ValueError, 'nested capsules'):
            propagation.change_metrics(*args)


@unittest.skipUnless(SCIENTIFIC_AVAILABLE, 'NumPy/SciPy required for scientific fixtures')
class ProfileStatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.manifest, cls.sources = profile_fixture()
        cls.result = propagation.profile_statistics(cls.rows, cls.manifest, cls.sources,
                                                   MODELS, SEEDS, PAIRS, bootstrap=64)

    def test_absolute_error_before_readers_seeds_and_equal_exam_weight(self):
        rows = {row['model']: row for row in self.result['matched_summary']
                if row['feature'] == 'cortex__mean_gray'}
        self.assertAlmostEqual(rows[MODELS[0]]['mae'], 23 / 3)
        self.assertAlmostEqual(rows[MODELS[0]]['bias'], 6)
        self.assertAlmostEqual(rows[MODELS[1]]['mae'], 4)
        self.assertAlmostEqual(rows[MODELS[1]]['bias'], 3)
        self.assertEqual(rows['A2_vs_A1']['mae'], 4)
        self.assertEqual((rows[MODELS[0]]['n_valid_images'], rows[MODELS[0]]['n_valid_exams']), (3, 2))
        delta = next(row for row in self.result['contrasts'] if row['feature'] == 'cortex__mean_gray')
        self.assertAlmostEqual(delta['delta_mae'], -11 / 3)
        self.assertEqual((delta['model'], delta['control']), PAIRS[0])

    def test_human_disagreement_is_recorded_once_not_once_per_seed(self):
        human = [row for row in self.result['errors'] if row['model'] == 'A2_vs_A1']
        self.assertEqual(len(human), 3 * 41)
        self.assertEqual({row['seed'] for row in human}, {0})
        self.assertEqual(len(self.result['matched_summary']), 3 * 41)
        self.assertEqual(len(self.result['contrasts']), 41)
        unpaired_errors = [row for row in self.result['errors'] if row['filename'] == 'case_3.png']
        self.assertTrue(unpaired_errors)
        self.assertEqual({row['reference'] for row in unpaired_errors}, {'A1_50'})

    def test_missing_one_arm_seed_excludes_case_for_every_paired_model(self):
        rows = copy.deepcopy(self.rows)
        field = 'sector_3__mean_gray'
        changed = next(row for row in rows if row['filename'] == 'case_2.png'
                       and row['model'] == MODELS[1] and row['seed'] == 123)
        changed[field] = None
        result = propagation.profile_statistics(rows, self.manifest, self.sources, MODELS, SEEDS, PAIRS, bootstrap=64)
        summary = [row for row in result['matched_summary'] if row['feature'] == field]
        self.assertTrue(all(row['n_valid_images'] == 2 and row['n_valid_exams'] == 1 for row in summary))
        self.assertTrue(all(row['mae_p025'] is None and row['mae_p975'] is None for row in summary))
        own = next(row for row in result['feature_coverage'] if row['model'] == MODELS[1]
                   and row['seed'] == 123 and row['feature'] == field)
        self.assertEqual((own['n_images'], own['n_valid_images']), (4, 3))
        self.assertTrue(any(row['error'] is None for row in result['errors'] if row['feature'] == field))

    def test_no_valid_case_stays_unavailable_without_zero_imputation(self):
        rows = copy.deepcopy(self.rows)
        field = 'cortex__glcm_contrast'
        for row in rows:
            if row['model'] == MODELS[1]:
                row[field] = None
        result = propagation.profile_statistics(rows, self.manifest, self.sources, MODELS, SEEDS, PAIRS, bootstrap=32)
        target = [row for row in result['matched_summary'] if row['feature'] == field]
        self.assertTrue(all(row['mae'] is None and row['n_valid_images'] == 0 for row in target))

    def test_error_erosions_and_coverage_include_each_reader_once(self):
        dictionary = {row['feature']: row for row in propagation.feature_dictionary()}
        for table in ('errors', 'matched_summary', 'contrasts'):
            for row in self.result[table]:
                self.assertEqual(row['erosion'], dictionary[row['feature']]['source_erosion_px'])
        reader = [row for row in self.result['feature_coverage'] if row['model'] == 'A2']
        self.assertEqual(len(reader), 41)
        self.assertTrue(all(row['seed'] == 0 and row['n_images'] == 3 for row in reader))

    def test_numerical_summary_matches_existing_h1b_statistical_definition(self):
        mapping = dict(zip(MODELS, ('G3b', 'G6g_individual')))
        rows = [dict(row, model=mapping.get(row['model'], row['model'])) for row in self.rows]
        models = tuple(mapping[model] for model in MODELS)
        pairs = ((models[1], models[0]),)
        result = propagation.profile_statistics(rows, self.manifest, self.sources, models, SEEDS, pairs, bootstrap=64)
        summary, contrasts = legacy_statistics.matched_errors(result['errors'], models=models, seeds=SEEDS, bootstrap=64)
        expected = {(row['model'], row['feature']): row for row in summary}
        for row in result['matched_summary']:
            old = expected[row['model'], row['feature']]
            for field in ('bias', 'mae', 'mae_p025', 'mae_p975'):
                if old[field] is None:
                    self.assertIsNone(row[field])
                else:
                    self.assertAlmostEqual(row[field], old[field])
        expected = {row['feature']: row for row in contrasts
                    if (row['model'], row['control']) == pairs[0]}
        for row in result['contrasts']:
            for field in ('delta_mae', 'p025', 'p975'):
                self.assertAlmostEqual(row[field], expected[row['feature']][field])

    def test_incomplete_duplicate_or_reassigned_cases_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected profile cohort'):
            propagation.profile_statistics(self.rows[1:], self.manifest, self.sources, MODELS, SEEDS, PAIRS)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            propagation.profile_statistics(self.rows + self.rows[:1], self.manifest, self.sources, MODELS, SEEDS, PAIRS)
        rows = copy.deepcopy(self.rows)
        rows[0]['exam'] = 'unrelated_exam'
        with self.assertRaisesRegex(ValueError, 'Unexpected profile cohort'):
            propagation.profile_statistics(rows, self.manifest, self.sources, MODELS, SEEDS, PAIRS)
        manifest = self.manifest + [dict(filename='case_0.png', exam_id='other_exam')]
        with self.assertRaisesRegex(ValueError, 'manifest/source cohort'):
            propagation.profile_statistics(self.rows, manifest, self.sources, MODELS, SEEDS, PAIRS)

    def test_nonfinite_values_and_unknown_pairs_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['cortex__mean_gray'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            propagation.profile_statistics(rows, self.manifest, self.sources, MODELS, SEEDS, PAIRS)
        with self.assertRaisesRegex(ValueError, 'contrast pair'):
            propagation.profile_statistics(self.rows, self.manifest, self.sources, MODELS, SEEDS,
                                           ((MODELS[1], 'not_a_model'),))


@unittest.skipUnless(SCIENTIFIC_AVAILABLE, 'NumPy/SciPy required for scientific fixtures')
class ScalarPanelTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for index, exam in enumerate(('E1', 'E1', 'E2', 'E3')):
            for model in MODELS:
                for seed_index, seed in enumerate(SEEDS):
                    value = ((1., 2., 3.)[seed_index] if index < 2 else 10. if index == 2 else 999.)
                    value -= int(model == MODELS[1])
                    if index == 3 and model == MODELS[1] and seed == 123:
                        value = None
                    self.rows.append(dict(model=model, seed=seed, exam=exam, filename=f'case_{index}.png',
                                          reference='A1', metric='synthetic_score', value=value))

    def test_explicit_pair_and_equal_exam_weight_on_common_seed_complete_cases(self):
        summary, contrasts = propagation.panel_statistics(self.rows, MODELS, SEEDS, PAIRS, bootstrap=64)
        rows = {row['model']: row for row in summary}
        self.assertEqual(rows[MODELS[0]]['mean'], 6)
        self.assertAlmostEqual(rows[MODELS[0]]['image_mean'], 14 / 3)
        self.assertEqual(rows[MODELS[1]]['mean'], 5)
        self.assertEqual((rows[MODELS[0]]['n_images'], rows[MODELS[0]]['n_valid_images'],
                          rows[MODELS[0]]['n_valid_exams']), (4, 3, 2))
        self.assertEqual((contrasts[0]['delta'], contrasts[0]['p025'], contrasts[0]['p975']), (-1, -1, -1))

    def test_csv_values_preserve_none_and_bootstrap_is_repeatable(self):
        csv_rows = [dict(row, seed=str(row['seed']), value='' if row['value'] is None else str(row['value']))
                    for row in self.rows]
        expected = propagation.panel_statistics(self.rows, MODELS, SEEDS, PAIRS, bootstrap=64)
        self.assertEqual(propagation.panel_statistics(csv_rows, MODELS, SEEDS, PAIRS, bootstrap=64), expected)

    def test_missing_duplicate_and_wrong_exam_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            propagation.panel_statistics(self.rows[1:], MODELS, SEEDS, PAIRS)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            propagation.panel_statistics(self.rows + self.rows[:1], MODELS, SEEDS, PAIRS)
        rows = copy.deepcopy(self.rows)
        rows[0]['exam'] = 'wrong_exam'
        with self.assertRaisesRegex(ValueError, 'different exams'):
            propagation.panel_statistics(rows, MODELS, SEEDS, PAIRS)


if __name__ == '__main__':
    unittest.main()

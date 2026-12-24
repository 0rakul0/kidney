"""Synthetic, reference-aware cortical transitions; no GPU or real cohort."""
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

from src.segmentation.experiments import capsule_spatial as spatial

NUMPY_AVAILABLE = importlib.util.find_spec('numpy') is not None
if NUMPY_AVAILABLE:
    import numpy as np


def scene():
    """All nine map codes, known tissue/exterior, unknown and unexposed cortex."""
    base = np.array([[0, 1, 0, 1, 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)
    pred = np.array([[1, 2, 1, 0, 1, 2, 1, 3, 1, 1, 1, 1, 2, 0, 0]], dtype=np.uint8)
    ref = np.array([[1, 1, 2, 0, 0, 0, 1, 3, 1, 2, 0, 0, 1, 1, 1]], dtype=np.uint8)
    base_cap = np.zeros(base.shape, dtype=bool)
    base_cap[0, :8] = True
    cap = np.ones(base.shape, dtype=bool)
    cap[0, -1] = False
    manual = np.ones(base.shape, dtype=bool)
    manual[0, [3, 10]] = False
    return base, pred, base_cap, cap, ref, manual


def rows_fixture():
    rows = []
    for filename, exam, values in (
            ('a.png', 'E1', (0., 3., 6.)),
            ('b.png', 'E1', (12., 15., 18.)),
            ('c.png', 'E2', (30., 30., 30.))):
        for seed, value in zip((42, 123, 2026), values):
            rows.append(dict(inner_model='G6g_individual', capsule='prob_030',
                             reader='A1', filename=filename, exam=exam, seed=seed,
                             value=value, optional=value + 1))
    return rows


class ImportTests(unittest.TestCase):
    def test_import_does_not_load_inference_or_scientific_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        command = ('import sys; from src.segmentation.experiments import capsule_spatial; '
                   'assert not set(("numpy", "scipy", "torch", "cv2")) & set(sys.modules)')
        result = subprocess.run([sys.executable, '-c', command], cwd=root,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(NUMPY_AVAILABLE, 'NumPy required for spatial fixtures')
class SpatialTests(unittest.TestCase):
    def test_map_codes_separate_correct_known_error_and_unknown_events(self):
        inputs = scene()
        before = [value.copy() for value in inputs]
        actual = spatial.transition_map(*inputs)
        expected = np.array([[1, 2, 3, 4, 7, 7, 0, 0, 5, 6, 6, 8, 9, 9, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(set(spatial.TRANSITION_LABELS), set(range(10)))
        for original, current in zip(before, inputs):
            np.testing.assert_array_equal(original, current)

    def test_reference_aware_counts_and_exact_recall_decomposition(self):
        result = spatial.compare_cortex(*scene())
        self.assertEqual(tuple(result), spatial.METRIC_FIELDS)
        self.assertEqual(result['reference_px'], 7)
        self.assertEqual(result['new_reference_px'], 3)
        self.assertEqual(result['baseline_true_positive_px'], 2)
        self.assertEqual(result['candidate_true_positive_px'], 3)
        self.assertEqual(result['baseline_cortex_px'], 4)
        self.assertEqual(result['candidate_cortex_px'], 8)
        expected = {
            'inside_true_positive_gain_px': 1,
            'inside_true_positive_loss_px': 1,
            'inside_known_false_positive_added_px': 1,
            'inside_known_false_positive_removed_px': 1,
            'inside_unknown_cortex_gained_px': 1,
            'inside_unknown_cortex_lost_px': 1,
            'new_true_positive_px': 1,
            'new_known_false_positive_px': 2,
            'new_unknown_predicted_px': 1,
            'new_missed_reference_px': 2,
        }
        for name, value in expected.items():
            self.assertEqual(result[name], value, name)
        self.assertEqual(result['baseline_dice'], 4 / 11)
        self.assertEqual(result['candidate_dice'], 6 / 15)
        self.assertEqual(result['baseline_precision_known'], 2 / 3)
        self.assertEqual(result['candidate_precision_known'], 3 / 6)
        self.assertEqual(result['new_recall_contribution'], 1 / 7)
        self.assertEqual(result['inside_recall_contribution'], 0.)
        self.assertEqual(result['recall_delta'], result['new_recall_contribution']
                         + result['inside_recall_contribution'])
        self.assertAlmostEqual(result['recall_delta'], result['candidate_recall']
                               - result['baseline_recall'])

    def test_roi_keeps_reference_cortex_outside_candidate_in_denominator(self):
        inputs = scene()
        roi = np.zeros(inputs[0].shape, dtype=bool)
        roi[0, [8, 14]] = True
        result = spatial.compare_cortex(*inputs, roi=roi)
        self.assertEqual(result['roi_px'], 2)
        self.assertEqual(result['reference_px'], 2)
        self.assertEqual(result['candidate_recall'], .5)
        self.assertEqual(result['new_recall_contribution'], .5)
        self.assertEqual(result['inside_recall_contribution'], 0.)
        self.assertEqual(result['candidate_dice'], 2 / 3)

    def test_known_errors_are_not_assigned_to_unknown_reference(self):
        base = np.array([[0, 0]], dtype=np.uint8)
        pred = np.array([[1, 1]], dtype=np.uint8)
        ref = np.zeros_like(base)
        cap = np.ones(base.shape, dtype=bool)
        manual = np.array([[True, False]])
        result = spatial.compare_cortex(base, pred, cap, cap, ref, manual)
        self.assertEqual(result['inside_unknown_cortex_gained_px'], 1)
        self.assertEqual(result['inside_known_false_positive_added_px'], 1)
        self.assertEqual(result['candidate_precision_known'], 0.)
        manual[:] = True
        unknown_only = spatial.compare_cortex(base, pred, cap, cap, ref, manual)
        self.assertIsNone(unknown_only['candidate_precision_known'])
        self.assertEqual(unknown_only['candidate_dice'], 0.)
        self.assertIsNone(unknown_only['recall_delta'])

    def test_new_correct_pixels_do_not_cancel_hidden_internal_losses(self):
        base = np.array([[1, 1, 0]], dtype=np.uint8)
        pred = np.array([[2, 2, 1]], dtype=np.uint8)
        ref = np.ones_like(base)
        base_cap = np.array([[True, True, False]])
        cap = np.ones(base.shape, dtype=bool)
        result = spatial.compare_cortex(base, pred, base_cap, cap, ref, cap)
        self.assertEqual(result['new_recall_contribution'], 1 / 3)
        self.assertEqual(result['inside_recall_contribution'], -2 / 3)
        self.assertEqual(result['recall_delta'], -1 / 3)

    def test_empty_capsules_and_roi_keep_unavailable_ratios_missing(self):
        labels = np.zeros((2, 3), dtype=np.uint8)
        empty = np.zeros(labels.shape, dtype=bool)
        for inputs, roi in (((labels, labels, empty, empty, labels, empty), None),
                            (scene(), np.zeros((1, 15), dtype=bool))):
            with self.subTest(roi=roi is not None):
                result = spatial.compare_cortex(*inputs, roi=roi)
                for name, value in result.items():
                    if name == 'roi_px':
                        self.assertEqual(value, 6 if roi is None else 0)
                    elif name.endswith('_px'):
                        self.assertEqual(value, 0, name)
                    else:
                        self.assertIsNone(value, name)

    def test_empty_prediction_has_zero_recall_when_reference_exists(self):
        base = np.zeros((2, 3), dtype=np.uint8)
        ref = np.ones_like(base)
        cap = np.ones(base.shape, dtype=bool)
        result = spatial.compare_cortex(base, base, cap, cap, ref, cap)
        self.assertEqual(result['baseline_dice'], 0.)
        self.assertEqual(result['baseline_recall'], 0.)
        self.assertEqual(result['recall_delta'], 0.)
        self.assertIsNone(result['baseline_precision_known'])

    def test_invalid_arrays_fail_even_outside_roi(self):
        mutations = []
        inputs = list(scene()); inputs[1] = inputs[1][:, :-1]; mutations.append(inputs)
        inputs = list(scene()); inputs[2] = inputs[2].astype(np.uint8); mutations.append(inputs)
        inputs = list(scene()); inputs[0] = inputs[0].astype(float); mutations.append(inputs)
        inputs = list(scene()); inputs[1][0, 0] = 4; mutations.append(inputs)
        inputs = list(scene()); inputs[3][0, 0] = False; mutations.append(inputs)
        inputs = list(scene()); inputs[0][0, 8] = 1; mutations.append(inputs)
        inputs = list(scene()); inputs[1][0, 14] = 1; mutations.append(inputs)
        inputs = list(scene()); inputs[4][0, 3] = 2; mutations.append(inputs)
        for index, inputs in enumerate(mutations):
            with self.subTest(index=index), self.assertRaises(ValueError):
                spatial.compare_cortex(*inputs, roi=np.zeros((1, 15), dtype=bool))
            with self.subTest(map_index=index), self.assertRaises(ValueError):
                spatial.transition_map(*inputs)
        for roi in (np.ones((1, 15), np.uint8), np.ones((15, 1), bool)):
            with self.assertRaises(ValueError):
                spatial.compare_cortex(*scene(), roi=roi)


class AggregationTests(unittest.TestCase):
    seeds = (42, 123, 2026)

    def test_equal_seed_then_image_weight_within_each_exam(self):
        rows = rows_fixture()
        before = copy.deepcopy(rows)
        actual = spatial.aggregate_exams(rows, self.seeds, ('value', 'optional'))
        self.assertEqual(rows, before)
        self.assertEqual([(r['exam'], r['value'], r['n_images'], r['n_seeds']) for r in actual],
                         [('E1', 9., 2, 3), ('E2', 30., 1, 3)])
        self.assertEqual(actual[0]['value__n_valid_images'], 2)
        self.assertEqual(sum(r['value'] for r in actual) / len(actual), 19.5)

    def test_one_missing_seed_value_makes_image_unavailable_not_zero(self):
        rows = rows_fixture()
        rows[0]['optional'] = None
        for row in rows:
            if row['exam'] == 'E2':
                row['optional'] = ''
        actual = spatial.aggregate_exams(rows, self.seeds, ('value', 'optional'))
        self.assertEqual(actual[0]['value'], 9.)
        self.assertEqual(actual[0]['optional'], 16.)
        self.assertEqual(actual[0]['optional__n_valid_images'], 1)
        self.assertEqual(actual[1]['optional__n_valid_images'], 0)
        self.assertIsNone(actual[1]['optional'])

    def test_unavailable_reader_is_not_invented_or_forced_into_another_cohort(self):
        rows = rows_fixture()
        rows.extend(dict(row, reader='A2') for row in rows_fixture() if row['filename'] != 'a.png')
        actual = spatial.aggregate_exams(rows, self.seeds, ('value',))
        a2 = [row for row in actual if row['reader'] == 'A2']
        self.assertEqual([(r['exam'], r['n_images'], r['value']) for r in a2],
                         [('E1', 1, 15.), ('E2', 1, 30.)])

    def test_duplicate_missing_or_foreign_seed_rows_fail(self):
        duplicate = rows_fixture(); duplicate.append(dict(duplicate[0]))
        missing = rows_fixture()[1:]
        foreign = rows_fixture(); foreign[0]['seed'] = 999
        conflicting_exam = rows_fixture(); conflicting_exam[0]['exam'] = 'E9'
        missing_metric = rows_fixture(); del missing_metric[0]['value']
        for rows in (duplicate, missing, foreign, conflicting_exam, missing_metric, []):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                spatial.aggregate_exams(rows, self.seeds, ('value',))

    def test_nonfinite_metrics_and_bad_configuration_fail(self):
        for invalid in (float('nan'), float('inf'), -float('inf'), True, 'n/a'):
            rows = rows_fixture(); rows[0]['value'] = invalid
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                spatial.aggregate_exams(rows, self.seeds, ('value',))
        for seeds, fields in (((), ('value',)), ((42, 42), ('value',)),
                              ((True,), ('value',)), (self.seeds, ()),
                              (self.seeds, ('value', 'value')),
                              (self.seeds, ('exam',)),
                              (self.seeds, ('value', 'value__n_valid_images'))):
            with self.subTest(seeds=seeds, fields=fields), self.assertRaises(ValueError):
                spatial.aggregate_exams(rows_fixture(), seeds, fields)

    def test_csv_seeds_and_numbers_are_accepted_without_implicit_imputation(self):
        rows = rows_fixture()
        for row in rows:
            row['seed'] = str(row['seed'])
            row['value'] = str(row['value'])
        actual = spatial.aggregate_exams(rows, tuple(map(str, self.seeds)), ('value',))
        self.assertEqual([row['value'] for row in actual], [9., 30.])

    def test_integer_sectors_remain_separate_with_identical_exam_weighting(self):
        rows = [dict(row, sector=sector, value=row['value'] + 100 * sector)
                for sector in (0, 1) for row in rows_fixture()]
        actual = spatial.aggregate_exams(
            rows, self.seeds, ('value',), group_fields=('inner_model', 'capsule', 'reader', 'sector'))
        self.assertEqual([(row['sector'], row['exam'], row['value'], row['n_images']) for row in actual],
                         [(0, 'E1', 9., 2), (0, 'E2', 30., 1),
                          (1, 'E1', 109., 2), (1, 'E2', 130., 1)])
        self.assertTrue(all(type(row['sector']) is int and row['n_seeds'] == 3 for row in actual))
        for invalid in (True, False, 0., None, ''):
            broken = copy.deepcopy(rows); broken[0]['sector'] = invalid
            with self.subTest(sector=invalid), self.assertRaises(ValueError):
                spatial.aggregate_exams(broken, self.seeds, ('value',),
                                        group_fields=('inner_model', 'capsule', 'reader', 'sector'))

    def test_integer_groups_do_not_relax_filename_or_exam_identity(self):
        for field in ('filename', 'exam'):
            rows = [dict(row, sector=0) for row in rows_fixture()]
            rows[0][field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                spatial.aggregate_exams(rows, self.seeds, ('value',),
                                        group_fields=('inner_model', 'capsule', 'reader', 'sector'))


if __name__ == '__main__':
    unittest.main()

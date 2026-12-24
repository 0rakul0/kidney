"""Exact synthetic cohort, missingness and weighting for G6h.3c descriptors."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest

from src.segmentation.experiments import capsule_spatial_profile as diagnostic


INNER = ('G3b', 'G6g_individual')
CAPSULES = ('native04', 'prob_035', 'band_only')
SEEDS = (42, 123)
DICTIONARY = [dict(feature='gray', unit='gray_levels'),
              dict(feature='area', unit='pixels'),
              dict(feature='ratio', unit='percent')]


def fixture():
    """Two images in E1, one in E2, one A1-only image outside the paired panel."""
    cases = [dict(filename=name, exam=exam, paired=paired) for name, exam, paired in
             (('a.png', 'E1', True), ('b.png', 'E1', True),
              ('c.png', 'E2', True), ('d.png', 'E3', False))]
    reference = {'a.png': (0., 4.), 'b.png': (0., 4.), 'c.png': (10., 14.), 'd.png': (20.,)}
    baseline = {'a.png': (-2., 6.), 'b.png': (-6., 10.), 'c.png': (22., 22.), 'd.png': (100., 100.)}
    candidate = {'a.png': (2., 2.), 'b.png': (6., 6.), 'c.png': (16., 16.), 'd.png': (200., 200.)}
    rows = []
    for case in cases:
        name, exam = case['filename'], case['exam']
        for reader, value in zip(('A1', 'A2'), reference[name]):
            rows.append(dict(filename=name, exam=exam, model=reader, seed=0,
                             **{entry['feature']: value for entry in DICTIONARY}))
        for inner in INNER:
            for cap in CAPSULES:
                values = baseline[name] if cap == 'native04' else candidate[name]
                for seed, value in zip(SEEDS, values):
                    rows.append(dict(filename=name, exam=exam, model=inner + '__' + cap, seed=seed,
                                     **{entry['feature']: value for entry in DICTIONARY}))
    return rows, copy.deepcopy(DICTIONARY), cases


def run_fixture(rows=None, dictionary=None, cases=None, inner=INNER, capsules=CAPSULES, seeds=SEEDS):
    original = fixture()
    return diagnostic.profile_diagnostics(original[0] if rows is None else rows,
                                          original[1] if dictionary is None else dictionary,
                                          original[2] if cases is None else cases,
                                          inner, capsules, seeds)


class ProfileTests(unittest.TestCase):
    def summary(self, result, field='gray'):
        return next(row for row in result['descriptor_summary']
                    if (row['inner_model'], row['capsule'], row['feature']) == ('G3b', 'prob_035', field))

    def test_stdlib_import_does_not_load_numeric_or_inference_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        command = ('import sys; from src.segmentation.experiments import capsule_spatial_profile; '
                   'assert not set(("numpy", "scipy", "torch", "cv2")) & set(sys.modules)')
        result = subprocess.run([sys.executable, '-c', command], cwd=root,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_abs_precedes_seed_reader_mean_then_images_then_equal_exams(self):
        result = run_fixture()
        row = self.summary(result)
        self.assertEqual((row['n_images'], row['n_exams'], row['n_valid_images'], row['n_valid_exams']),
                         (3, 2, 3, 2))
        self.assertEqual((row['baseline_mae'], row['candidate_mae'], row['delta_mae']), (8., 3.5, -4.5))
        exams = [row for row in result['descriptor_exam_summary']
                 if (row['inner_model'], row['capsule'], row['feature']) == ('G3b', 'prob_035', 'gray')]
        self.assertEqual([(row['exam'], row['n_images'], row['baseline_mae'], row['candidate_mae'])
                          for row in exams], [('E1', 2, 6., 3.), ('E2', 1, 10., 4.)])

    def test_case_rows_retain_local_valid_errors_outside_paired_panel(self):
        result = run_fixture()
        # 4 candidates * 2 seeds * 7 actual reader/image observations * 3 features.
        self.assertEqual(len(result['descriptor_cases']), 168)
        unpaired = [row for row in result['descriptor_cases'] if row['filename'] == 'd.png']
        self.assertTrue(unpaired)
        self.assertEqual({row['reader'] for row in unpaired}, {'A1'})
        self.assertTrue(all(not row['paired_eligible'] and not row['common_eligible']
                            and row['status'] == 'ok' for row in unpaired))
        self.assertEqual(unpaired[0]['baseline_absolute_error'], 80.)
        self.assertEqual(unpaired[0]['candidate_absolute_error'], 180.)
        self.assertEqual(unpaired[0]['delta_absolute_error'], 100.)
        self.assertFalse(any(row['capsule'] == 'native04' for row in result['descriptor_cases']))

    def test_missing_other_arm_excludes_global_panel_without_erasing_local_values(self):
        rows, dictionary, cases = fixture()
        source = next(row for row in rows if (row['filename'], row['model'], row['seed'])
                      == ('c.png', 'G6g_individual__band_only', 123))
        source['area'] = None
        result = run_fixture(rows, dictionary, cases)
        local = next(row for row in result['descriptor_cases']
                     if (row['filename'], row['inner_model'], row['capsule'], row['seed'],
                         row['reader'], row['feature']) == ('c.png', 'G3b', 'prob_035', 42, 'A1', 'area'))
        self.assertFalse(local['common_eligible'])
        self.assertTrue(local['paired_eligible'])
        self.assertEqual((local['status'], local['baseline_absolute_error'], local['candidate_absolute_error']),
                         ('ok', 12., 6.))
        summary = self.summary(result, 'area')
        self.assertEqual((summary['n_valid_images'], summary['n_valid_exams']), (2, 1))
        self.assertEqual((summary['baseline_mae'], summary['candidate_mae'], summary['delta_mae']), (6., 3., -3.))
        excluded_exam = next(row for row in result['descriptor_exam_summary']
                             if (row['exam'], row['inner_model'], row['capsule'], row['feature'])
                             == ('E2', 'G3b', 'prob_035', 'area'))
        self.assertEqual(excluded_exam['n_valid_images'], 0)
        self.assertIsNone(excluded_exam['delta_mae'])
        self.assertEqual(len([row for row in result['exclusions'] if row['feature'] == 'area']), 1)

    def test_missing_values_preserve_independent_errors_and_explicit_status(self):
        rows, dictionary, cases = fixture()
        for row in rows:
            if row['filename'] == 'a.png':
                if row['model'] == 'G3b__native04' and row['seed'] == 42:
                    row['gray'] = ''
                if row['model'] == 'G3b__prob_035' and row['seed'] == 42:
                    row['ratio'] = None
                if row['model'] == 'A2':
                    row['ratio'] = None
        result = run_fixture(rows, dictionary, cases)
        local = next(row for row in result['descriptor_cases']
                     if (row['filename'], row['inner_model'], row['capsule'], row['seed'],
                         row['reader'], row['feature']) == ('a.png', 'G3b', 'prob_035', 42, 'A1', 'gray'))
        self.assertEqual(local['status'], 'missing_baseline')
        self.assertIsNone(local['baseline_absolute_error'])
        self.assertEqual(local['candidate_absolute_error'], 2.)
        self.assertIsNone(local['delta_absolute_error'])
        other = next(row for row in result['descriptor_cases']
                     if (row['filename'], row['inner_model'], row['capsule'], row['seed'],
                         row['reader'], row['feature']) == ('a.png', 'G3b', 'prob_035', 42, 'A2', 'ratio'))
        self.assertEqual(other['status'], 'missing_candidate|missing_reference')
        self.assertIsNone(other['candidate_absolute_error'])
        self.assertIsNone(other['baseline_absolute_error'])
        self.assertEqual(len(result['exclusions']), 4)  # Three source fields and structural A2 absence.

    def test_source_availability_and_exclusion_summary_do_not_leak_case_ids(self):
        rows, dictionary, cases = fixture()
        for row in rows:
            if row['filename'] == 'a.png' and row['model'] == 'G3b__prob_035':
                row['gray'] = None
        result = run_fixture(rows, dictionary, cases)
        summary = next(row for row in result['exclusion_summary']
                       if (row['feature'], row['reason']) == ('gray', 'missing_candidate'))
        self.assertEqual(summary, dict(feature='gray', reason='missing_candidate',
                                       n_images=1, n_exams=1, n_missing_rows=2))
        a2 = next(row for row in result['feature_availability']
                  if (row['model'], row['feature']) == ('A2', 'gray'))
        self.assertEqual((a2['n_images'], a2['n_exams']), (3, 2))
        automatic = next(row for row in result['feature_availability']
                         if (row['model'], row['seed'], row['feature']) == ('G3b__prob_035', 42, 'gray'))
        self.assertEqual((automatic['n_images'], automatic['n_exams'], automatic['n_valid_images'],
                          automatic['n_valid_exams']), (4, 3, 3, 3))
        for collection in ('feature_availability', 'exclusion_summary'):
            self.assertTrue(all('filename' not in row and 'exam' not in row for row in result[collection]))

    def test_completely_unpaired_cohort_has_no_invented_common_mae(self):
        rows, dictionary, cases = fixture()
        rows = [row for row in rows if row['model'] != 'A2']
        for case in cases:
            case['paired'] = False
        result = run_fixture(rows, dictionary, cases)
        self.assertTrue(all(row['n_valid_images'] == 0 and row['baseline_mae'] is None
                            and row['candidate_mae'] is None for row in result['descriptor_summary']))
        self.assertEqual(result['descriptor_exam_summary'], [])
        self.assertEqual(len(result['exclusions']), 4)
        self.assertTrue(all(row['reader'] == 'A1' for row in result['descriptor_cases']))

    def test_exact_cohort_rejects_missing_duplicate_and_unexpected_sources(self):
        original, dictionary, cases = fixture()
        bad = []
        bad.append(original[1:])
        bad.append(original + [dict(original[0])])
        extra = copy.deepcopy(original); extra[0]['seed'] = 1; bad.append(extra)
        extra = copy.deepcopy(original); extra[0]['exam'] = 'other_exam'; bad.append(extra)
        extra = copy.deepcopy(original); extra[0]['model'] = 'unknown'; bad.append(extra)
        extra = copy.deepcopy(original); extra[0]['filename'] = 'unknown.png'; bad.append(extra)
        extra = copy.deepcopy(original); del extra[0]['gray']; bad.append(extra)
        extra = copy.deepcopy(original)
        extra.append(dict(filename='d.png', exam='E3', model='A2', seed=0, gray=1., area=1., ratio=1.))
        bad.append(extra)
        for rows in bad:
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                run_fixture(rows, dictionary, cases)

    def test_nonfinite_and_nonnumeric_values_fail_instead_of_becoming_exclusions(self):
        for value in (float('nan'), float('inf'), -float('inf'), 'unknown', True):
            rows, dictionary, cases = fixture()
            rows[0]['gray'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                run_fixture(rows, dictionary, cases)

    def test_repeated_case_feature_models_capsules_and_seeds_are_rejected(self):
        rows, dictionary, cases = fixture()
        with self.assertRaises(ValueError):
            run_fixture(rows, dictionary, cases + [dict(cases[0])])
        with self.assertRaises(ValueError):
            run_fixture(rows, dictionary + [dict(dictionary[0])], cases)
        with self.assertRaises(ValueError):
            run_fixture(inner=INNER + (INNER[0],))
        with self.assertRaises(ValueError):
            run_fixture(capsules=CAPSULES + ('native04',))
        with self.assertRaises(ValueError):
            run_fixture(seeds=(42, 42))
        with self.assertRaises(ValueError):
            run_fixture(capsules=('prob_035', 'band_only'))
        cases[0]['paired'] = '1'
        with self.assertRaises(ValueError):
            run_fixture(rows, dictionary, cases)

    def test_numeric_csv_strings_and_input_order_preserve_output_without_mutation(self):
        rows, dictionary, cases = fixture()
        expected = run_fixture(rows, dictionary, cases)
        for row in rows:
            row['seed'] = str(row['seed'])
            for entry in dictionary:
                row[entry['feature']] = str(row[entry['feature']])
        before = copy.deepcopy((rows, dictionary, cases))
        actual = run_fixture(list(reversed(rows)), dictionary, list(reversed(cases)), seeds=('42', '123'))
        self.assertEqual(actual, expected)
        self.assertEqual((rows, dictionary, cases), before)
        self.assertEqual({row['unit'] for row in actual['descriptor_summary']},
                         {'gray_levels', 'pixels', 'percent'})

    def test_ratio_error_delta_uses_percentage_points_without_numeric_conversion(self):
        rows, dictionary, cases = fixture()
        for row in rows:
            if row['filename'] == 'a.png' and row['seed'] == 42:
                if row['model'] == 'G3b__native04':
                    row['ratio'] = 5.
                elif row['model'] == 'G3b__prob_035':
                    row['ratio'] = 6.
        result = run_fixture(rows, dictionary, cases)
        point = next(row for row in result['descriptor_cases']
                     if (row['filename'], row['inner_model'], row['capsule'], row['seed'],
                         row['reader'], row['feature']) == ('a.png', 'G3b', 'prob_035', 42, 'A1', 'ratio'))
        self.assertEqual((point['unit'], point['error_unit']), ('percent', 'percentage_points'))
        self.assertEqual((point['baseline_value'], point['candidate_value'], point['reference_value']),
                         (5., 6., 0.))
        self.assertEqual((point['baseline_absolute_error'], point['candidate_absolute_error'],
                          point['delta_absolute_error']), (5., 6., 1.))
        for collection in ('descriptor_summary', 'descriptor_exam_summary'):
            self.assertTrue(all(row['error_unit'] == 'percentage_points' and row['unit'] == 'percent'
                                for row in result[collection] if row['feature'] == 'ratio'))

    def test_explicit_error_units_and_fraction_fallback_are_preserved(self):
        rows, dictionary, cases = fixture()
        dictionary[0]['error_unit'] = 'declared_gray_error'
        dictionary[1]['unit'] = 'fraction'
        result = run_fixture(rows, dictionary, cases)
        for collection in ('descriptor_cases', 'descriptor_summary', 'descriptor_exam_summary'):
            for row in result[collection]:
                if row['feature'] == 'gray':
                    self.assertEqual((row['unit'], row['error_unit']), ('gray_levels', 'declared_gray_error'))
                elif row['feature'] == 'area':
                    self.assertEqual((row['unit'], row['error_unit']), ('fraction', 'fraction'))


if __name__ == '__main__':
    unittest.main()

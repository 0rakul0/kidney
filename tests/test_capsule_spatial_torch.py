"""Device parity for the spatial audit; CUDA tests run only on real CUDA."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.segmentation.experiments import capsule_spatial as reference
from src.segmentation.experiments.capsule_spatial_torch import (
    COUNT_FIELDS, TorchSpatialBackend, _finish_counts,
)

TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None
if TORCH_AVAILABLE:
    import torch
CUDA_AVAILABLE = TORCH_AVAILABLE and torch.cuda.is_available()


def scene():
    base = np.array([[0, 1, 0, 1, 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0]], np.uint8)
    pred = np.array([[1, 2, 1, 0, 1, 2, 1, 3, 1, 1, 1, 1, 2, 0, 0]], np.uint8)
    ref = np.array([[1, 1, 2, 0, 0, 0, 1, 3, 1, 2, 0, 0, 1, 1, 1]], np.uint8)
    base_cap = np.arange(15)[None, :] < 8
    cap = np.arange(15)[None, :] < 14
    manual = ~np.isin(np.arange(15)[None, :], (3, 10))
    sectors = (np.arange(15)[None, :] % 3 + 1).astype(np.uint8)
    return (base, pred, base_cap, cap, ref, manual), sectors


def expected_regions(inputs, sectors, geometry_ok):
    return {sector: (dict.fromkeys(reference.METRIC_FIELDS)
                     if sector and not geometry_ok else reference.compare_cortex(
                         *inputs, roi=None if sector == 0 else sectors == sector))
            for sector in range(4)}


class ImportAndContractTests(unittest.TestCase):
    def test_module_import_does_not_import_torch_or_numpy(self):
        command = ('import sys; from src.segmentation.experiments import capsule_spatial_torch; '
                   'assert not set(("numpy", "torch", "cv2", "scipy")) & set(sys.modules)')
        run = subprocess.run([sys.executable, '-c', command],
                             cwd=Path(__file__).resolve().parents[1],
                             capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_unknown_device_is_rejected_before_import(self):
        with patch.dict(sys.modules, {'torch': None}):
            for device in ('auto', 'cuda:-1', 'cuda:0:1', 'mps', 'cpu:0', '', None, 0):
                with self.subTest(device=device), self.assertRaises(ValueError):
                    TorchSpatialBackend(device)

    def test_missing_torch_has_explicit_error(self):
        with patch.dict(sys.modules, {'torch': None}):
            with self.assertRaisesRegex(RuntimeError, 'PyTorch is required'):
                TorchSpatialBackend('cuda')

    def test_unavailable_cuda_never_uses_a_cpu_backend(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {'torch': fake}):
            with self.assertRaisesRegex(RuntimeError, 'no CPU fallback'):
                TorchSpatialBackend('cuda')

    def test_integer_count_conversion_preserves_reference_ratios_and_missing_values(self):
        inputs, sectors = scene()
        for roi in (None, sectors == 1, np.zeros_like(sectors, dtype=bool)):
            expected = reference.compare_cortex(*inputs, roi=roi)
            actual = _finish_counts({key: expected[key] for key in COUNT_FIELDS})
            self.assertEqual(actual, expected)
            self.assertEqual(tuple(actual), reference.METRIC_FIELDS)
        # A deliberately large integer confirms no float32 conversion occurs.
        counts = dict.fromkeys(COUNT_FIELDS, 0)
        counts.update(reference_px=2 ** 25 + 1, baseline_cortex_px=1,
                      baseline_true_positive_px=1)
        actual = _finish_counts(counts)
        self.assertEqual(actual['baseline_recall'], 1 / (2 ** 25 + 1))
        self.assertEqual(actual['reference_px'], 2 ** 25 + 1)


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch required for real Torch CPU parity')
class TorchCpuParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = TorchSpatialBackend('cpu')

    def assert_parity(self, inputs, sectors, geometry_ok=True):
        before = [value.copy() for value in (*inputs, sectors)]
        actual = self.backend.evaluate(*inputs, sectors, geometry_ok)
        self.assertEqual(actual['regions'], expected_regions(inputs, sectors, geometry_ok))
        np.testing.assert_array_equal(actual['transition_map'], reference.transition_map(*inputs))
        self.assertEqual(actual['transition_map'].dtype, np.uint8)
        self.assertEqual(actual['transition_map'].shape, inputs[0].shape)
        for original, current in zip(before, (*inputs, sectors)):
            np.testing.assert_array_equal(original, current)
        return actual

    def test_all_transition_codes_and_known_counts(self):
        inputs, sectors = scene()
        actual = self.assert_parity(inputs, sectors)
        np.testing.assert_array_equal(actual['transition_map'],
            np.array([[1, 2, 3, 4, 7, 7, 0, 0, 5, 6, 6, 8, 9, 9, 0]], np.uint8))
        self.assertEqual(actual['regions'][0]['reference_px'], 7)
        self.assertEqual(actual['regions'][0]['new_known_false_positive_px'], 2)
        self.assertEqual(actual['regions'][0]['inside_true_positive_loss_px'], 1)
        self.assertEqual(actual['regions'][0]['new_recall_contribution'], 1 / 7)

    def test_random_nested_masks_match_every_metric_exactly(self):
        rng = np.random.default_rng(20261224)
        for shape in ((7, 13), (31, 19), (2, 3)):
            for _ in range(3):
                bc = rng.random(shape) < .6
                cap = bc | (rng.random(shape) < .3)
                manual = rng.random(shape) < .8
                base = rng.integers(0, 4, shape, dtype=np.uint8); base[~bc] = 0
                pred = rng.integers(0, 4, shape, dtype=np.uint8); pred[~cap] = 0
                ref = rng.integers(0, 4, shape, dtype=np.uint8); ref[~manual] = 0
                sectors = rng.integers(1, 4, shape, dtype=np.uint8)
                self.assert_parity((base, pred, bc, cap, ref, manual), sectors)

    def test_unavailable_geometry_keeps_global_metrics_and_null_sectors(self):
        inputs, sectors = scene()
        result = self.assert_parity(inputs, np.zeros_like(sectors), False)
        self.assertEqual(result['regions'][0]['reference_px'], 7)
        for sector in (1, 2, 3):
            self.assertTrue(all(value is None for value in result['regions'][sector].values()))

    def test_empty_support_empty_sectors_and_empty_image_keep_ratio_semantics(self):
        for shape in ((3, 4), (0, 0)):
            labels = np.zeros(shape, np.uint8)
            cap = np.zeros(shape, bool)
            sectors = np.ones(shape, np.uint8)
            available = bool(labels.size)
            result = self.assert_parity((labels, labels, cap, cap, labels, cap), sectors, available)
            self.assertIsNone(result['regions'][0]['candidate_recall'])
            if available:
                self.assertEqual(result['regions'][2]['roi_px'], 0)
                self.assertIsNone(result['regions'][2]['candidate_dice'])

    def test_missing_reference_denominators_are_not_imputed(self):
        labels = np.zeros((3, 4), np.uint8)
        pred = np.ones_like(labels)
        cap = np.ones(labels.shape, bool)
        actual = self.assert_parity((labels, pred, cap, cap, labels, cap), np.ones_like(labels))
        metrics = actual['regions'][0]
        self.assertIsNone(metrics['candidate_precision_known'])
        self.assertIsNone(metrics['candidate_recall'])
        self.assertEqual(metrics['candidate_dice'], 0.)

    def test_readonly_negative_stride_integer_inputs_are_not_modified(self):
        inputs, sectors = scene()
        inputs = tuple(value[:, ::-1] for value in inputs)
        inputs = tuple(value.astype(np.int64) if index in (0, 1, 4) else value
                       for index, value in enumerate(inputs))
        for value in inputs:
            value.flags.writeable = False
        self.assert_parity(inputs, sectors[:, ::-1])

    def test_invalid_labels_support_and_sector_geometry_are_rejected(self):
        inputs, sectors = scene()
        for mutation in ('label', 'shape', 'support', 'manual', 'dtype'):
            values = [value.copy() for value in inputs]
            if mutation == 'label': values[1][0, 0] = 4
            elif mutation == 'shape': values[0] = values[0][:, :-1]
            elif mutation == 'support': values[3][0, 0] = False
            elif mutation == 'manual': values[4][0, 3] = 1
            else: values[2] = values[2].astype(np.uint8)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.backend.evaluate(*values, sectors, True)
        for bad_map, geometry in ((sectors.astype(np.int64), True),
                                  (sectors[:, :-1], True), (np.zeros_like(sectors), True),
                                  (sectors, False), (sectors, 1),
                                  (np.full_like(sectors, 4), True)):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                self.backend.evaluate(*inputs, bad_map, geometry)

    def test_metadata_and_self_check_are_json_serializable_and_exact(self):
        result = self.backend.self_check()
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['region_checks'], 12)
        self.assertEqual(result['metric_checks'], 12 * len(reference.METRIC_FIELDS))
        self.assertEqual(result['transition_maps_checked'], 3)
        self.assertFalse(result['dataset_access'])
        self.assertEqual(self.backend.metadata['device_type'], 'cpu')
        self.assertEqual(self.backend.metadata['device_string'], 'cpu')
        self.assertEqual(self.backend.metadata['reduction_dtype'], 'int64')
        json.dumps(dict(runtime=self.backend.metadata, probe=result), allow_nan=False)

    def test_runtime_failure_propagates_without_hidden_fallback(self):
        inputs, sectors = scene()
        with patch.object(torch, 'as_tensor', side_effect=RuntimeError('synthetic allocation failure')):
            with self.assertRaisesRegex(RuntimeError, 'synthetic allocation failure'):
                self.backend.evaluate(*inputs, sectors, True)

    def test_backend_retains_no_prediction_tensors_between_calls(self):
        inputs, sectors = scene()
        before = set(vars(self.backend))
        self.backend.evaluate(*inputs, sectors, True)
        self.backend.evaluate(*inputs, sectors, True)
        self.assertEqual(set(vars(self.backend)), before)
        self.assertFalse(any(torch.is_tensor(value) for value in vars(self.backend).values()))


@unittest.skipUnless(CUDA_AVAILABLE, 'Real CUDA hardware required; never simulated by CPU')
class TorchCudaParityTests(unittest.TestCase):
    def test_real_cuda_matches_cpu_metrics_maps_and_startup_probe(self):
        backend = TorchSpatialBackend('cuda')
        self.assertEqual(backend.metadata['device_type'], 'cuda')
        self.assertGreater(backend.metadata['device_total_memory_bytes'], 0)
        self.assertEqual(backend.self_check()['status'], 'passed')
        inputs, sectors = scene()
        actual = backend.evaluate(*inputs, sectors, True)
        self.assertEqual(actual['regions'], expected_regions(inputs, sectors, True))
        np.testing.assert_array_equal(actual['transition_map'], reference.transition_map(*inputs))

    def test_real_cuda_random_large_image_parity(self):
        backend = TorchSpatialBackend('cuda')
        rng = np.random.default_rng(42)
        shape = (513, 769)
        bc = rng.random(shape) < .6
        cap = bc | (rng.random(shape) < .2)
        manual = rng.random(shape) < .9
        base = rng.integers(0, 4, shape, dtype=np.uint8); base[~bc] = 0
        pred = rng.integers(0, 4, shape, dtype=np.uint8); pred[~cap] = 0
        ref = rng.integers(0, 4, shape, dtype=np.uint8); ref[~manual] = 0
        sectors = rng.integers(1, 4, shape, dtype=np.uint8)
        inputs = base, pred, bc, cap, ref, manual
        actual = backend.evaluate(*inputs, sectors, True)
        self.assertEqual(actual['regions'], expected_regions(inputs, sectors, True))
        np.testing.assert_array_equal(actual['transition_map'], reference.transition_map(*inputs))


if __name__ == '__main__':
    unittest.main()

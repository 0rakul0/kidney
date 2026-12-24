"""Integer Torch/CUDA backend for the frozen G6h.3c spatial definitions.

Only boolean mask operations, int64 counts and the transition map run on the
requested device. Ratios use the same Python arithmetic as capsule_spatial.
No networks, floating point reductions, autocast, training or hidden CPU
fallback are involved. Importing this module does not import Torch or NumPy.
"""
import re

from . import capsule_spatial as reference


COUNT_FIELDS = tuple(name for name in reference.METRIC_FIELDS if name.endswith('_px'))


def _finish_counts(counts):
    """Convert exact integer counts with the unchanged reference arithmetic."""
    result = dict(counts)
    for prefix in ('baseline', 'candidate'):
        n = result[prefix + '_cortex_px']
        tp = result[prefix + '_true_positive_px']
        fp = result[prefix + '_known_false_positive_px']
        result[prefix + '_dice'] = reference._divide(2 * tp, n + result['reference_px'])
        result[prefix + '_recall'] = reference._divide(tp, result['reference_px'])
        result[prefix + '_precision_known'] = reference._divide(tp, tp + fp)
    for metric in ('dice', 'precision_known'):
        result[metric + '_delta'] = reference._delta(
            result['candidate_' + metric], result['baseline_' + metric])
    result['new_recall_contribution'] = reference._divide(
        result['new_true_positive_px'], result['reference_px'])
    result['inside_recall_contribution'] = reference._divide(
        result['inside_true_positive_gain_px'] - result['inside_true_positive_loss_px'],
        result['reference_px'])
    result['recall_delta'] = (
        result['new_recall_contribution'] + result['inside_recall_contribution']
        if result['reference_px'] else None)
    return {name: result[name] for name in reference.METRIC_FIELDS}


class TorchSpatialBackend:
    """Evaluate one comparison and its four regions on an explicit device.

    ``cpu`` is supported for implementation tests. The production CUDA runner
    requires ``metadata['device_type'] == 'cuda'``. The backend never changes
    device after a CUDA error and does not retain tensors between comparisons.
    """

    def __init__(self, device='cuda'):
        if not isinstance(device, str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) is None:
            raise ValueError('Spatial device must be cpu, cuda or cuda:<index>')
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError('PyTorch is required for the requested spatial backend') from exc

        self._torch = torch
        if device.startswith('cuda'):
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable in this PyTorch environment; no CPU fallback')
            index = int(device.split(':')[1]) if ':' in device else torch.cuda.current_device()
            if index >= torch.cuda.device_count():
                raise ValueError('Requested CUDA device index is unavailable: ' + str(index))
            self.device = torch.device('cuda:' + str(index))
            properties = torch.cuda.get_device_properties(self.device)
            name = str(properties.name)
            memory = int(properties.total_memory)
            capability = [int(properties.major), int(properties.minor)]
        else:
            self.device = torch.device('cpu')
            index, name, memory, capability = None, 'CPU (Torch test backend)', None, None
        # Exercise allocation and exact reduction before declaring a usable GPU.
        with torch.inference_mode():
            probe = torch.tensor([1, 2, 4], dtype=torch.int64, device=self.device)
            if int(probe.sum(dtype=torch.int64).item()) != 7:
                raise RuntimeError('Spatial device failed the integer reduction probe')
        self.metadata = dict(
            device_type=self.device.type, device_string=str(self.device),
            device_index=index, device_name=name, device_total_memory_bytes=memory,
            device_compute_capability=capability, torch_version=str(torch.__version__),
            cuda_runtime_version=getattr(torch.version, 'cuda', None),
            reduction_dtype='int64', floating_point_reductions=False,
            ratios='unchanged Python arithmetic after exact integer reduction',
            allocation_probe='passed', cpu_fallback=False,
            memory_policy='one comparison; no retained prediction tensors',
        )

    def evaluate(self, base_pred, pred, base_cap, cap, ref, manual, sectors, geometry_ok):
        """Return all 35 metrics per region and the native uint8 transition map.

        Region 0 always covers the full image. If geometry is unavailable,
        regions 1..3 contain None for every field. Otherwise each geometric
        sector includes the same pixels as the NumPy reference, including
        reference cortex outside the candidate capsule in its denominator.
        """
        import numpy as np

        validated = reference._validate(base_pred, pred, base_cap, cap, ref, manual)
        base_pred, pred, base_cap, cap, ref, manual, _ = validated
        if type(geometry_ok) is not bool:
            raise ValueError('Geometry availability must be an explicit boolean')
        sectors = np.asarray(sectors)
        if (sectors.shape != base_pred.shape or sectors.dtype != np.uint8
                or not np.isin(sectors, (0, 1, 2, 3)).all()):
            raise ValueError('Sectors must be aligned uint8 labels in 0..3')
        if geometry_ok and (not sectors.size or np.any(sectors == 0)):
            raise ValueError('Available geometry must assign every image pixel a sector')
        if not geometry_ok and np.any(sectors != 0):
            raise ValueError('Unavailable geometry must use the zero sector map')

        torch = self._torch
        # Copies also accept negative strides and read-only arrays without
        # aliasing input data in the Torch CPU validation path.
        arrays = (
            (base_pred, np.uint8), (pred, np.uint8), (base_cap, np.bool_),
            (cap, np.bool_), (ref, np.uint8), (manual, np.bool_),
            (sectors, np.uint8),
        )
        with torch.inference_mode():
            b, p, bc, cc, r, m, s = tuple(
                torch.as_tensor(np.array(value, dtype=dtype, copy=True, order='C'),
                                device=self.device)
                for value, dtype in arrays)
            true_cortex = r == 1
            known_negative = (r == 2) | (r == 3) | ~m
            unknown = m & (r == 0)
            baseline_cortex, candidate_cortex = b == 1, p == 1
            gained = candidate_cortex & ~baseline_cortex
            lost = baseline_cortex & ~candidate_cortex
            added = cc & ~bc
            parts = {
                'inside_true_positive_gain_px': bc & gained & true_cortex,
                'inside_true_positive_loss_px': bc & lost & true_cortex,
                'inside_known_false_positive_added_px': bc & gained & known_negative,
                'inside_known_false_positive_removed_px': bc & lost & known_negative,
                'inside_unknown_cortex_gained_px': bc & gained & unknown,
                'inside_unknown_cortex_lost_px': bc & lost & unknown,
                'new_true_positive_px': added & candidate_cortex & true_cortex,
                'new_known_false_positive_px': added & candidate_cortex & known_negative,
                'new_unknown_predicted_px': added & candidate_cortex & unknown,
                'new_missed_reference_px': added & ~candidate_cortex & true_cortex,
            }
            masks = dict(
                roi_px=torch.ones_like(bc), base_capsule_px=bc,
                candidate_capsule_px=cc, added_capsule_px=added,
                reference_px=true_cortex, new_reference_px=added & true_cortex,
            )
            for prefix, cortex in (('baseline', baseline_cortex), ('candidate', candidate_cortex)):
                masks.update({
                    prefix + '_cortex_px': cortex,
                    prefix + '_true_positive_px': cortex & true_cortex,
                    prefix + '_known_false_positive_px': cortex & known_negative,
                    prefix + '_unknown_predicted_px': cortex & unknown,
                })
            masks.update(parts)
            # At most one 24-channel boolean mask stack and one region mask
            # operation are live; no [regions, channels, height, width] batch.
            stacked = torch.stack([masks[name] for name in COUNT_FIELDS])
            counts = [stacked.sum(dim=(1, 2), dtype=torch.int64)]
            if geometry_ok:
                for sector in (1, 2, 3):
                    counts.append((stacked & (s == sector).unsqueeze(0)).sum(
                        dim=(1, 2), dtype=torch.int64))
            integer_rows = torch.stack(counts).cpu().tolist()
            regions = {
                sector: _finish_counts(dict(zip(COUNT_FIELDS, (int(n) for n in row))))
                for sector, row in enumerate(integer_rows)
            }
            if not geometry_ok:
                regions.update({sector: dict.fromkeys(reference.METRIC_FIELDS)
                                for sector in (1, 2, 3)})
            transition_masks = (
                parts['inside_true_positive_gain_px'],
                parts['inside_true_positive_loss_px'],
                parts['inside_known_false_positive_added_px'],
                parts['inside_known_false_positive_removed_px'],
                parts['new_true_positive_px'], parts['new_known_false_positive_px'],
                parts['inside_unknown_cortex_gained_px'] | parts['inside_unknown_cortex_lost_px'],
                parts['new_unknown_predicted_px'], parts['new_missed_reference_px'],
            )
            transitions = torch.zeros_like(b, dtype=torch.uint8)
            for code, mask in enumerate(transition_masks, 1):
                transitions.masked_fill_(mask, code)
            transition_map = transitions.cpu().numpy().copy()
        return dict(regions=regions, transition_map=transition_map)

    def self_check(self):
        """Verify exact CPU/device parity on synthetic masks before production.

        This probe contains every transition code, unknown reference, known
        exterior errors, unexposed reference cortex, unavailable geometry,
        empty sectors and empty support. It does not access dataset files.
        """
        import numpy as np

        b = np.array([0, 1, 0, 1, 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0], np.uint8).reshape(3, 5)
        p = np.array([1, 2, 1, 0, 1, 2, 1, 3, 1, 1, 1, 1, 2, 0, 0], np.uint8).reshape(3, 5)
        r = np.array([1, 1, 2, 0, 0, 0, 1, 3, 1, 2, 0, 0, 1, 1, 1], np.uint8).reshape(3, 5)
        bc = (np.arange(15) < 8).reshape(3, 5)
        cc = (np.arange(15) < 14).reshape(3, 5)
        m = ~np.isin(np.arange(15), (3, 10)).reshape(3, 5)
        sectors = (np.arange(15) % 3 + 1).astype(np.uint8).reshape(3, 5)
        zero = np.zeros((3, 5), np.uint8)
        empty = np.zeros((3, 5), bool)
        cases = (
            ((b, p, bc, cc, r, m), sectors, True),
            ((b, p, bc, cc, r, m), zero, False),
            ((zero, zero, empty, empty, zero, empty), np.ones_like(zero), True),
        )
        checks = 0
        for inputs, sector_map, geometry_ok in cases:
            actual = self.evaluate(*inputs, sector_map, geometry_ok)
            expected_map = reference.transition_map(*inputs)
            if (actual['transition_map'].dtype != np.uint8
                    or not np.array_equal(actual['transition_map'], expected_map)):
                raise RuntimeError('CPU/device spatial parity probe failed: transition map')
            for sector in range(4):
                expected = (dict.fromkeys(reference.METRIC_FIELDS)
                            if sector and not geometry_ok else reference.compare_cortex(
                                *inputs, roi=None if sector == 0 else sector_map == sector))
                if actual['regions'][sector] != expected:
                    raise RuntimeError('CPU/device spatial parity probe failed: region ' + str(sector))
                checks += len(reference.METRIC_FIELDS)
        return dict(status='passed', cases=len(cases), region_checks=4 * len(cases),
                    metric_checks=checks, transition_maps_checked=len(cases),
                    backend_device=str(self.device), equality='exact', dataset_access=False)

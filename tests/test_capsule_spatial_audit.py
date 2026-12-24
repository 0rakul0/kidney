"""Synthetic file-to-pixel integration for G6h.3c; no clinical data or networks."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.segmentation.experiments import capsule_spatial_audit as audit
from src.segmentation.experiments import capsule_spatial_profile as profiles
from src.segmentation.experiments import cortical_next as geometry
from src.segmentation.experiments import cortical_quality as legacy_overlap


def pil_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('L')).copy()


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_png(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(value, np.uint8)).save(path)


def dictionary(full=False):
    if not full:
        return [dict(feature='cortex__mean_gray', unit='gray_levels', source_erosion_px=0),
                dict(feature='sector_2__area_px', unit='pixels', source_erosion_px=0)]
    global_fields = ('area_px', 'mean_gray', 'median_gray', 'std_gray', 'iqr_gray', 'p10_gray',
                     'p90_gray', 'entropy_bits', 'glcm_contrast', 'glcm_homogeneity', 'glcm_energy')
    regional_fields = ('area_px', 'area_fraction', 'mean_gray', 'p90_gray', 'std_gray', 'entropy_bits', 'glcm_contrast')
    fields = [('cortex__' + field, 0) for field in global_fields]
    fields += [(prefix + '__' + field, 1)
               for prefix in ('cortex_cec__global', 'cortex_medulla__global', 'cortex_medulla__near_05')
               for field in ('ratio_pct', 'difference_gray', 'contrast_pct')]
    fields += [('sector_' + str(sector) + '__' + field, 0)
               for sector in (1, 2, 3) for field in regional_fields]
    return [dict(feature=field, unit='synthetic_units', source_erosion_px=erosion) for field, erosion in fields]


def reseal(folder):
    audit.common.write_json(folder / 'complete.json', {'sha256': {
        path.relative_to(folder).as_posix(): audit.common.digest(path)
        for path in folder.rglob('*') if path.is_file() and path.name != 'complete.json'
    }})


def source_info(root):
    def info(stage, relative):
        folder = root / relative
        files, seal = audit.common.sealed_files(folder)
        return dict(stage=stage, folder=str(folder), file_sha256=files, source_seal_sha256=seal)
    result = info('G6h.3b', audit.SOURCE)
    result['sources'] = {'G6h.3a': info('G6h.3a', audit.CAPSULE_SOURCE),
                         'H4a.1': info('H4a.1', audit.MANUAL_SOURCE)}
    result['source_seals'] = {key: row['source_seal_sha256'] for key, row in result['sources'].items()}
    return result


def fixture(root, full=False):
    """Write invented PNG sources and saved tables, clearly marked synthetic.

    The full shape has the production cohort counts solely to exercise prepare;
    descriptor values are invented constants, not clinical measurements.
    """
    inners = audit.runner.INNER_MODELS if full else ('G3b',)
    seeds = audit.runner.SEEDS if full else (42, 123)
    capsules = audit.runner.CAPSULE_MODELS
    total = 50 if full else 2
    entries = dictionary(full)
    cases, image_sources, manual_sources, traces, overlap, profile_rows = [], {}, {}, {}, {}, []
    image_paths, original_hashes, folds = {}, {}, []
    for i in range(total):
        name = 'synthetic_' + str(i).zfill(2) + '.png'
        exam = 'fixture_exam_' + str(i if i < 40 else i - 40)
        paired = i != (39 if full else 1)
        case = dict(filename=name, exam=exam, paired=paired)
        cases.append(case)
        image = np.arange(12 * 20, dtype=np.uint8).reshape(12, 20)
        image_path = root / 'synthetic_dataset/images' / name
        save_png(image_path, image)
        image_paths[name] = image_path
        original_hashes[image_path.relative_to(root).as_posix()] = audit.common.digest(image_path)
        masks = {}
        # Case 1 is deliberately geometrically ambiguous (a square capsule).
        bounds = ((3, 9, 7, 13), (2, 10, 6, 14), (1, 11, 5, 15), (0, 12, 4, 16)) if i == 1 else (
            (3, 9, 5, 15), (2, 10, 4, 16), (1, 11, 3, 17), (0, 12, 2, 18))
        for capsule, (y0, y1, x0, x1) in zip(capsules, bounds):
            mask = np.zeros(image.shape, bool)
            mask[y0:y1, x0:x1] = True
            masks[capsule] = mask
            save_png(root / audit.CAPSULE_SOURCE / 'masks' / capsule / name, mask * 255)
        base = masks['native04']
        image_sources[name] = dict(filename=name, exam=exam, image_sha256=audit.array_hash(image),
                                   native04_sha256=audit.array_hash(base))
        folds.append(dict(filename=name, exam_id=exam, split='val', full_sha256=audit.array_hash(image)))
        refs = {}
        for reader in audit.READERS if paired else ('A1',):
            manual = np.zeros(image.shape, bool); manual[1:11, 3:17] = True
            cortex = np.zeros_like(manual); cortex[1:11, 3:6] = True
            cortex[3, 7] = True
            medulla = np.zeros_like(manual); medulla[4:8, 8:10] = True; medulla[2, 15] = True
            cec = np.zeros_like(manual); cec[4:8, 11:13] = True
            # Deliberate overlaps test the original 1 -> 2 -> 3 priority.
            cortex[4, 8] = True; cortex[4, 11] = True; medulla[4, 11] = True
            if reader == 'A2':
                cortex[2, 5] = False
            folder = root / 'synthetic_dataset/full_masks' / ('annotator_' + reader[1:])
            for part, value in zip(('capsule', 'cortex', 'medulla', 'central_echo_complex'),
                                    (manual, cortex, medulla, cec)):
                save_png(folder / part / name, value * 255)
            labels = np.zeros(image.shape, np.uint8)
            for label, region in enumerate((cortex, medulla, cec), 1):
                labels[region & manual] = label
            refs[reader] = (labels, manual)
            manual_sources[name, exam, reader] = dict(filename=name, exam=exam, reader=reader,
                height_px=image.shape[0], width_px=image.shape[1],
                manual_capsule_sha256=audit.array_hash(manual), reader_labels_sha256=audit.array_hash(labels))
            profile_rows.append(dict(filename=name, exam=exam, model=reader, seed=0,
                **{entry['feature']: 0 if reader == 'A1' else 2 for entry in entries},
                profile_total_features=len(entries), profile_available_features=len(entries)))
        sectors, meta = geometry.sectors(base)
        for inner in inners:
            for seed in seeds:
                baseline = np.zeros(image.shape, np.uint8)
                for y, x, label in ((3, 5, 1), (3, 7, 1), (4, 8, 1), (5, 8, 2), (5, 11, 3)):
                    if base[y, x]: baseline[y, x] = label
                for arm, capsule in enumerate(capsules):
                    cap = masks[capsule]
                    pred = baseline.copy()
                    if capsule != 'native04':
                        for y, x, label in ((3, 5, 0), (4, 5, 1), (4, 8, 2), (2, 5, 1), (2, 15, 1), (2, 8, 1)):
                            if cap[y, x]: pred[y, x] = label
                    if capsule in ('prob_030', 'band_only') and cap[1, 5]: pred[1, 5] = 1
                    if capsule == 'band_only' and cap[0, 5]: pred[0, 5] = 1
                    save_png(root / audit.SOURCE / 'masks' / inner / capsule / ('s' + str(seed)) / name, pred)
                    trace = dict(filename=name, exam=exam, model=inner + '__' + capsule, inner_model=inner,
                        capsule=capsule, seed=seed, prediction_sha256=audit.array_hash(pred),
                        capsule_sha256=audit.array_hash(cap), native04_replayed=capsule == 'native04')
                    traces[name, exam, inner, capsule, seed] = trace
                    profile_rows.append(dict(filename=name, exam=exam, model=inner + '__' + capsule, seed=seed,
                        **{entry['feature']: arm + 1 for entry in entries},
                        profile_total_features=len(entries), profile_available_features=len(entries)))
                    for reader, (ref, manual) in refs.items():
                        for sector in range(4):
                            roi = np.ones_like(base) if sector == 0 else sectors == sector
                            measured = legacy_overlap.overlap_values(pred, ref, cap, manual, roi)
                            if sector and meta['status'] != 'ok': measured = dict.fromkeys(measured)
                            row = dict(filename=name, exam=exam, model=inner + '__' + capsule,
                                       seed=seed, reader=reader, sector=sector, **measured)
                            overlap[name, exam, inner + '__' + capsule, seed, reader, sector] = row
    profile_tables = profiles.profile_diagnostics(profile_rows, entries, cases, inners, capsules, seeds)
    ctx = SimpleNamespace(root=root, cases=cases, image_sources=image_sources, manual_sources=manual_sources,
        image_paths=image_paths, inner_models=inners, capsules=capsules, seeds=seeds, traces=traces,
        dictionary=entries, profile_rows=profile_rows, profile_tables=profile_tables,
        overlap=overlap, image_reader=pil_gray, protocol={'stage': 'G6h.3c', 'synthetic_fixture': True})
    if full:
        write_csv(root / audit.FOLDS, folds)
        write_csv(root / audit.SOURCE / 'sources.csv', image_sources.values())
        write_csv(root / audit.MANUAL_SOURCE / 'sources.csv', manual_sources.values())
        write_csv(root / audit.SOURCE / 'profile.csv', profile_rows)
        write_csv(root / audit.SOURCE / 'regional_overlap.csv', overlap.values())
        for source in (audit.SOURCE, audit.MANUAL_SOURCE):
            write_csv(root / source / 'feature_dictionary.csv', entries)
        with (root / audit.SOURCE / 'inference_sources.jsonl').open('w', encoding='utf-8') as handle:
            for trace in traces.values(): handle.write(json.dumps(trace) + '\n')
        matched = []
        for inner in inners:
            for arm, capsule in enumerate(capsules):
                for entry in entries:
                    matched.append(dict(model=inner + '__' + capsule, feature=entry['feature'],
                        erosion=entry['source_erosion_px'], n_images=49, n_exams=39,
                        n_valid_images=49, n_valid_exams=39, mae=max(1, arm)))
        write_csv(root / audit.SOURCE / 'matched_summary.csv', matched)
        source_protocol = dict(synthetic_fixture=True, h1a_sha256='a' * 64, h1b_sha256='b' * 64,
            source_sha256=audit.common.digest(root / audit.FOLDS), inference_files_sha256=original_hashes)
        for source in (audit.SOURCE, audit.CAPSULE_SOURCE, audit.MANUAL_SOURCE):
            audit.common.write_json(root / source / 'protocol.json', source_protocol)
            reseal(root / source)
        code = root / 'src/segmentation/experiments'; code.mkdir(parents=True)
        for name in audit.runner.CODE_MODULES:
            (code / name).write_bytes((Path(audit.__file__).parent / name).read_bytes())
    return ctx


def fixture_counts(ctx):
    n = len(ctx.cases); paired = sum(case['paired'] for case in ctx.cases)
    predictions = n * len(ctx.inner_models) * len(ctx.capsules) * len(ctx.seeds)
    refs = n + paired
    return dict(validation_images=n, paired_images=paired, prediction_masks=predictions,
        prediction_trace_matches=predictions, reader_profiles=refs, automatic_profiles=predictions,
        profile_rows=len(ctx.profile_rows), profile_schema_matches=len(ctx.profile_rows),
        image_matches=n, manual_matches=refs, new_inference=0, overlap_rows_matched=len(ctx.overlap))


class CapsuleSpatialAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='spatial_producer_synthetic_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def build(self, full=False):
        return fixture(self.root, full)

    def tables(self, ctx, **kwargs):
        output = self.root / 'synthetic_output'; output.mkdir(exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            tables = audit.produce_tables(ctx, output, expected_counts=fixture_counts(ctx), **kwargs)
        return tables, output

    def test_saved_pngs_to_spatial_tables_and_real_viewer_without_inference(self):
        ctx = self.build()
        tables, output = self.tables(ctx)
        self.assertEqual(len(tables['spatial_metrics']), 72)
        self.assertEqual(tables['source_replay'], [fixture_counts(ctx)])
        self.assertTrue((output / 'viewer.html').is_file())
        html = (output / 'viewer.html').read_text()
        self.assertIn('missing_A2', html)
        self.assertIn('exam_common_cohort_both_readers', html)
        self.assertEqual(html.count('"reference_available":false'), 6)
        self.assertEqual(html.count('"reference_available":true'), 18)
        row = next(r for r in tables['spatial_metrics'] if r['filename'] == ctx.cases[0]['filename']
                   and r['capsule'] == 'prob_035' and r['reader'] == 'A1' and r['seed'] == 42 and r['sector'] == 0)
        self.assertEqual(row['inside_true_positive_gain_px'], 1)
        self.assertEqual(row['inside_true_positive_loss_px'], 1)
        self.assertEqual(row['inside_known_false_positive_removed_px'], 1)
        self.assertEqual(row['new_true_positive_px'], 1)
        self.assertEqual(row['new_known_false_positive_px'], 1)
        self.assertEqual(row['new_unknown_predicted_px'], 1)
        self.assertAlmostEqual(row['recall_delta'], row['new_recall_contribution'] + row['inside_recall_contribution'])
        self.assertEqual({r['cohort'] for r in tables['audit_summary']}, {'available_reader', 'paired_A1_A2'})
        self.assertEqual(tables['descriptor_cases'], ctx.profile_tables['descriptor_cases'])

    def test_missing_geometry_produces_none_and_preserves_global_metrics(self):
        ctx = self.build()
        tables, _ = self.tables(ctx, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)
        rows = [row for row in tables['spatial_metrics'] if row['filename'] == ctx.cases[1]['filename']]
        self.assertTrue(all(all(row[field] is None for field in audit.spatial.METRIC_FIELDS)
                            for row in rows if row['sector'] != 0))
        self.assertTrue(all(row['reference_px'] is not None for row in rows if row['sector'] == 0))
        self.assertFalse(any(row['reader'] == 'A2' for row in rows))

    def test_changed_prediction_array_rejected_before_publishing_metrics(self):
        ctx = self.build()
        path = self.root / audit.SOURCE / 'masks/G3b/prob_035/s42' / ctx.cases[0]['filename']
        pred = pil_gray(path); pred[3, 5] = 1; save_png(path, pred)
        with self.assertRaisesRegex(ValueError, 'Saved prediction differs'):
            self.tables(ctx, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)

    def test_changed_manual_reference_rejected_by_original_array_hash(self):
        ctx = self.build()
        path = self.root / 'synthetic_dataset/full_masks/annotator_1/cortex' / ctx.cases[0]['filename']
        mask = pil_gray(path); mask[2, 5] = 0; save_png(path, mask)
        with self.assertRaisesRegex(ValueError, 'Manual source differs'):
            self.tables(ctx, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)

    def test_saved_overlap_disagreement_is_not_hidden(self):
        ctx = self.build()
        key = next(iter(ctx.overlap))
        ctx.overlap[key]['dice'] += .01
        with self.assertRaisesRegex(ValueError, 'Saved measurement replay differs'):
            self.tables(ctx, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)

    def test_null_geometry_cannot_match_archived_zero(self):
        ctx = self.build()
        key = next(key for key in ctx.overlap if key[0] == ctx.cases[1]['filename'] and key[-1] == 1)
        ctx.overlap[key]['reference_px'] = 0
        with self.assertRaisesRegex(ValueError, 'Saved measurement replay differs'):
            self.tables(ctx, case_writer=lambda *a: {}, viewer_writer=lambda *a: None)

    def test_manual_overlap_order_reproduces_original_annotation_convention(self):
        ctx = self.build()
        case = ctx.cases[0]
        labels, _ = audit._manual(self.root, ctx.image_paths[case['filename']], case['filename'], 'A1', pil_gray)
        self.assertEqual(labels[4, 8], 2)
        self.assertEqual(labels[4, 11], 3)

    def test_descriptor_replay_rejects_changed_mae_or_denominator(self):
        ctx = self.build()
        rows = []
        for capsule, value in zip(ctx.capsules, (1, 1, 2, 3)):
            for feature in ctx.dictionary:
                rows.append(dict(model='G3b__' + capsule, feature=feature['feature'], erosion=0,
                    n_images=1, n_exams=1, n_valid_images=1, n_valid_exams=1, mae=value))
        audit._descriptor_replay(ctx.profile_tables, ctx.dictionary, rows)
        rows[0]['mae'] = 4
        with self.assertRaisesRegex(ValueError, 'Saved measurement replay differs'):
            audit._descriptor_replay(ctx.profile_tables, ctx.dictionary, rows)
        rows[0]['mae'] = 1; rows[0]['n_valid_exams'] = 2
        with self.assertRaisesRegex(ValueError, 'Descriptor matched cohort changed'):
            audit._descriptor_replay(ctx.profile_tables, ctx.dictionary, rows)

    def test_full_synthetic_prepare_checks_paths_references_and_2499_profile_rows(self):
        self.build(full=True)
        with patch.object(audit.runner.propagation, 'verify_output', side_effect=lambda root: source_info(root)):
            ctx = audit.prepare(self.root, image_reader=pil_gray)
        self.assertEqual(len(ctx.cases), 50)
        self.assertEqual(len(ctx.profile_rows), 2499)
        self.assertEqual(len(ctx.manual_sources), 99)
        self.assertEqual(len(ctx.traces), 2400)
        self.assertEqual(len(ctx.overlap), 19008)
        self.assertEqual(ctx.protocol['source_profile_validation'], audit.runner.PROFILE_VALIDATION)
        self.assertFalse(ctx.protocol['inference'])
        # The producer resolved exact original paths; it did not need checkpoints.
        self.assertIn('synthetic_dataset/images/synthetic_00.png', ctx.protocol['input_files_sha256'])
        self.assertFalse(any(path.endswith('.pth') for path in ctx.protocol['input_files_sha256']))

    def test_atomic_producer_preserves_building_on_failure(self):
        ctx = SimpleNamespace(root=self.root, protocol={'synthetic_fixture': True})
        out = self.root / 'results/family_g_15'
        def fail(context, temporary):
            (temporary / 'preserve.txt').write_text('synthetic partial', encoding='utf-8')
            raise ValueError('Synthetic processing failure')
        with patch.object(audit, 'produce_tables', side_effect=fail):
            with self.assertRaisesRegex(ValueError, 'Synthetic processing failure'):
                audit.produce(ctx, out)
        self.assertFalse(out.exists())
        self.assertEqual((out.with_name(out.name + '.building') / 'preserve.txt').read_text(), 'synthetic partial')

    def test_atomic_producer_seals_before_final_verification_and_never_overwrites(self):
        ctx = SimpleNamespace(root=self.root, protocol={'synthetic_fixture': True})
        out = self.root / 'results/family_g_15'
        def build(context, temporary):
            (temporary / 'viewer.html').write_text('<html>synthetic fixture</html>', encoding='utf-8')
            return {'synthetic': [dict(fixture='explicitly synthetic')]}
        def verify(root, folder, expected_protocol=None):
            files, seal = audit.common.sealed_files(folder)
            self.assertIn('viewer.html', files)
            self.assertEqual(audit.common.load(folder / 'protocol.json'), ctx.protocol)
            return {'source_seal_sha256': seal}
        with patch.object(audit, 'produce_tables', side_effect=build) as builder, \
             patch.object(audit, 'verify_inputs') as inputs, \
             patch.object(audit.runner, 'verify_output', side_effect=verify):
            audit.produce(ctx, out)
            before = (out / 'complete.json').read_bytes()
            audit.produce(ctx, out)
        builder.assert_called_once()
        inputs.assert_called_once()
        self.assertEqual((out / 'complete.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()

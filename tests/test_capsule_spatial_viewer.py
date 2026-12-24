"""Synthetic label, missingness and offline HTML tests; no clinical data."""
import copy
from html.parser import HTMLParser
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from src.segmentation.experiments import capsule_spatial_viewer as viewer

IMAGE_AVAILABLE = (importlib.util.find_spec('numpy') is not None
                   and importlib.util.find_spec('PIL') is not None)
if IMAGE_AVAILABLE:
    import numpy as np
    from PIL import Image


def scene():
    """Each nonzero transition code is assigned independently by hand."""
    image = (np.arange(18).reshape(3, 6) * 11).astype(np.uint8)
    base_cap = np.zeros_like(image, dtype=bool)
    base_cap[:2] = True
    cap = np.ones_like(base_cap)
    base = np.array([[0, 1, 0, 1, 1, 0], [1, 2, 3, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0]], dtype=np.uint8)
    pred = np.array([[1, 0, 1, 0, 0, 1], [1, 2, 3, 0, 0, 0],
                     [1, 1, 1, 2, 1, 0]], dtype=np.uint8)
    ref = np.array([[1, 1, 2, 2, 0, 0], [1, 2, 3, 0, 0, 0],
                    [1, 3, 0, 1, 0, 0]], dtype=np.uint8)
    manual = np.ones_like(base_cap)
    manual[0, 5] = manual[2, 4] = False
    sectors = np.tile(np.array([1, 1, 2, 2, 3, 3], np.uint8), (3, 1))
    changes = np.array([[1, 2, 3, 4, 7, 3], [0, 0, 0, 0, 0, 0],
                        [5, 6, 8, 9, 6, 0]], dtype=np.uint8)
    metadata = dict(filename='synthetic.png', exam='E1', inner_model='G3b',
                    capsule='prob_035', reader='A1', seed=42,
                    availability='partial_regions')
    return [image, base, pred, base_cap, cap, ref, manual, sectors, changes, metadata]


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_data = False
        self.data = ''
        self.sources = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.in_data = tag == 'script' and attrs.get('id') == 'audit-data'
        if 'src' in attrs:
            self.sources.append(attrs['src'])

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_data = False

    def handle_data(self, data):
        if self.in_data:
            self.data += data


class ImportTests(unittest.TestCase):
    def test_import_does_not_load_gpu_image_or_network_runtime(self):
        command = ('import sys; from src.segmentation.experiments import capsule_spatial_viewer; '
                   'assert not set(("numpy", "PIL", "torch", "cv2", "requests")) & set(sys.modules)')
        result = subprocess.run([sys.executable, '-c', command],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(IMAGE_AVAILABLE, 'NumPy and Pillow required')
class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.out = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, values=None, case_id='synthetic.png'):
        return viewer.write_case(self.out, case_id, *(scene() if values is None else values))

    def test_arrays_are_lossless_at_native_shape_with_correct_palettes(self):
        values = scene()
        before = [array.copy() for array in values[:-1]]
        record = self.write(values)
        for name, index in [('image', 0), ('base_pred', 1), ('pred', 2),
                            ('base_cap', 3), ('cap', 4), ('ref', 5),
                            ('manual', 6), ('sectors', 7), ('changes', 8)]:
            with Image.open(self.out / record['assets'][name]) as png:
                self.assertEqual(png.size, (6, 3))
                np.testing.assert_array_equal(np.asarray(png), values[index])
                if name != 'image':
                    self.assertEqual(png.mode, 'P')
                    self.assertEqual(png.info['transparency'], 0)
                if name == 'changes':
                    palette = png.getpalette()
                    for code, color in viewer.TRANSITION_COLORS.items():
                        self.assertEqual(palette[code * 3:code * 3 + 3], list(color))
        for original, current in zip(before, values[:-1]):
            np.testing.assert_array_equal(original, current)
        self.assertEqual(record['transition_counts'],
                         {'0': 7, '1': 1, '2': 1, '3': 2, '4': 1,
                          '5': 1, '6': 2, '7': 1, '8': 1, '9': 1})
        self.assertEqual(record['metadata']['exam_id'], 'E1')
        self.assertEqual(record['metadata']['model'], 'G3b')
        self.assertEqual(record['metadata']['candidate'], 'prob_035')

    def test_same_pixels_deduplicate_across_cases_seeds_and_readers(self):
        first = self.write()
        count = len(list((self.out / 'assets').glob('*.png')))
        other = scene()
        other[-1].update(filename='second.png', reader='A2', seed=2026)
        second = self.write(other, case_id='second.png')
        self.assertEqual(first['assets'], second['assets'])
        self.assertNotEqual(first['record_id'], second['record_id'])
        self.assertEqual(count, len(list((self.out / 'assets').glob('*.png'))))

    def test_transition_semantics_reject_wrong_colors_for_correct_pixels(self):
        values = scene()
        values[8][0, 0] = 3  # A true cortical gain cannot be a known false gain.
        with self.assertRaisesRegex(ValueError, 'transition label meanings'):
            self.write(values)
        self.assertFalse((self.out / 'assets').exists())

    def test_shape_dtype_and_label_errors_fail_before_any_assets(self):
        cases = []
        values = scene(); values[0] = values[0].astype(float) / 255; cases.append(values)
        values = scene(); values[2] = values[2][:2]; cases.append(values)
        values = scene(); values[2][0, 0] = 255; cases.append(values)
        values = scene(); values[8][0, 0] = 10; cases.append(values)
        values = scene(); values[4][0, 0] = False; cases.append(values)
        values = scene(); values[1][2, 0] = 1; cases.append(values)
        values = scene(); values[5][0, 5] = 1; cases.append(values)
        for index, values in enumerate(cases):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.write(values)
        self.assertFalse((self.out / 'assets').exists())

    def test_absent_reader_and_geometry_remain_unavailable(self):
        values = scene()
        values[5] = values[6] = values[8] = None
        values[7] = None
        values[-1].update(reader='A2', availability='missing_A2',
                          dice_delta=None, nonfinite=float('nan'))
        record = self.write(values)
        self.assertFalse(record['reference_available'])
        self.assertFalse(record['geometry_available'])
        self.assertNotIn('ref', record['assets'])
        self.assertNotIn('changes', record['assets'])
        self.assertTrue(all(value is None for value in record['transition_counts'].values()))
        self.assertIsNone(record['metadata']['dice_delta'])
        self.assertIsNone(record['metadata']['nonfinite'])
        values[5] = scene()[5]
        with self.assertRaisesRegex(ValueError, 'all None'):
            self.write(values)

    def test_hostile_filename_is_text_and_cannot_escape_paths_or_json(self):
        hostile = '../../</script><img src=x onerror=alert(1)>&__TITLE__\u2028.png'
        values = scene()
        values[-1].update(filename=hostile, note='<svg onload=alert(1)>')
        record = self.write(values, case_id=hostile)
        rows = [dict(exam='E1', inner_model='G3b', capsule='prob_035', reader='A1',
                     seed=42, filename=hostile, feature='sector_2__mean_gray',
                     baseline_value=None, candidate_value=0, status='missing_baseline')]
        viewer.write_viewer(self.out, [record], [], rows, {'note': hostile})
        document = (self.out / 'viewer.html').read_text(encoding='utf-8')
        self.assertNotIn(hostile, document)
        self.assertNotIn('<svg onload=', document)
        parser = Document(); parser.feed(document)
        data = json.loads(parser.data)
        self.assertEqual(data['records'][0]['case_id'], hostile)
        self.assertEqual(data['protocol']['note'], hostile)
        self.assertIsNone(data['descriptor_rows'][0]['baseline_value'])
        self.assertEqual(data['descriptor_rows'][0]['candidate_value'], 0)
        self.assertEqual(parser.sources, [])
        for relative in record['assets'].values():
            self.assertRegex(relative, r'^assets/[0-9a-f]{64}\.png$')
        self.assertNotIn('fetch(', document)
        self.assertNotIn('getImageData(', document)
        self.assertNotIn('innerHTML', document)
        self.assertIn("connect-src 'none'", document)

    def test_viewer_rejects_external_missing_and_traversal_assets(self):
        record = self.write()
        for path in ('https://example.invalid/image.png', '../escape.png',
                     'assets/' + '0' * 64 + '.png'):
            bad = copy.deepcopy(record)
            bad['assets']['image'] = path
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    viewer.write_viewer(self.out, [bad], [], [], {})

    def test_existing_asset_corruption_is_detected(self):
        record = self.write()
        target = self.out / record['assets']['pred']
        Image.new('L', (6, 3), 0).save(target)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.write()

    def test_javascript_syntax_and_explicit_exam_ranking(self):
        record = self.write()
        viewer.write_viewer(self.out, [record], [], [], {})
        document = (self.out / 'viewer.html').read_text(encoding='utf-8')
        code = re.search(r'<script>\s*(.*?)</script>', document, re.DOTALL).group(1)
        self.assertIn('Number(row.sector)===0', code)
        self.assertIn('inside_true_positive_gain_px', code)
        self.assertIn('inside_true_positive_loss_px', code)
        node = shutil.which('node')
        if node is None:
            self.skipTest('Node unavailable for JavaScript syntax verification')
        script = self.out / 'viewer-script.js'
        script.write_text(code, encoding='utf-8')
        result = subprocess.run([node, '--check', str(script)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()

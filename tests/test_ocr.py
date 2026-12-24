# -*- coding: utf-8 -*-
"""Unit tests for OCREngine and BaseTask OCR wiring (fake rapidocr — no model)."""
import unittest

import numpy as np

import vision.ocr as ocr_mod
from tasks.base_task import BaseTask
from vision.ocr import OCREngine


class FakeResult:
    def __init__(self, txts, boxes=None):
        self.txts = tuple(txts)
        self.boxes = boxes


class FakeRapidOCR:
    instances = 0
    last_params = None
    last_image_shape = None
    next_result = None

    def __init__(self, params=None, **kwargs):
        FakeRapidOCR.instances += 1
        FakeRapidOCR.last_params = params

    def __call__(self, image):
        FakeRapidOCR.last_image_shape = getattr(image, 'shape', None)
        if FakeRapidOCR.next_result is not None:
            return FakeRapidOCR.next_result
        return FakeResult(('Gift Available', 'Claim', 'x50'))


class TestOCREngine(unittest.TestCase):
    def setUp(self):
        self._orig_rapidocr = ocr_mod.RapidOCR
        self._orig_instance = OCREngine._instance
        OCREngine._instance = None
        ocr_mod.RapidOCR = FakeRapidOCR
        FakeRapidOCR.instances = 0
        FakeRapidOCR.last_params = None
        FakeRapidOCR.last_image_shape = None
        FakeRapidOCR.next_result = None

    def tearDown(self):
        ocr_mod.RapidOCR = self._orig_rapidocr
        OCREngine._instance = self._orig_instance
        FakeRapidOCR.next_result = None

    def _img(self):
        return np.zeros((10, 10, 3), np.uint8)

    def test_shared_returns_same_instance(self):
        self.assertIs(OCREngine.shared(), OCREngine.shared())

    def test_lazy_load_creates_model_once(self):
        engine = OCREngine()
        self.assertEqual(FakeRapidOCR.instances, 0)
        engine.extract_texts(self._img())
        engine.extract_texts(self._img())
        self.assertEqual(FakeRapidOCR.instances, 1)
        self.assertEqual(FakeRapidOCR.last_params, {'Global.use_cls': False})

    def test_extract_texts(self):
        engine = OCREngine()
        self.assertEqual(engine.extract_texts(self._img()), ['Gift Available', 'Claim', 'x50'])
        self.assertEqual(engine.extract_texts(None), [])

    def test_check_text_exists(self):
        engine = OCREngine()
        self.assertTrue(engine.check_text_exists(self._img(), 'Gift'))
        self.assertTrue(engine.check_text_exists(self._img(), 'Claim'))
        self.assertFalse(engine.check_text_exists(self._img(), 'gold'))
        self.assertFalse(engine.check_text_exists(None, 'Gift'))

    def test_oob_scan_area_returns_empty_without_calling_ocr(self):
        engine = OCREngine()
        small = np.zeros((90, 160, 3), np.uint8)
        self.assertEqual(engine.extract_texts(small, scan_area=(300, 1400, 500, 1500)), [])
        self.assertIsNone(engine.get_text_position(small, '跳過', scan_area=(300, 1400, 500, 1500)))
        self.assertEqual(FakeRapidOCR.instances, 0)

    def test_get_text_position_handles_numpy_polygon_and_scan_area(self):
        # RapidOCR 3.x returns result.boxes as a (N, 4, 2) numpy ndarray.
        poly_boxes = np.array([
            [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]],
            [[60.0, 70.0], [110.0, 72.0], [108.0, 95.0], [58.0, 93.0]],
        ], dtype=np.float32)
        FakeRapidOCR.next_result = FakeResult(('其他', '跳過'), boxes=poly_boxes)

        engine = OCREngine()
        img = np.zeros((400, 300, 3), np.uint8)
        bbox = engine.get_text_position(img, '跳過', scan_area=(100, 50, 260, 200))
        self.assertEqual(FakeRapidOCR.last_image_shape, (150, 160, 3))
        # Polygon bounds [58, 70, 110, 95] + offset (100, 50)
        self.assertEqual(bbox, [158, 120, 210, 145])

    def test_ocr_min_score_exception_guard_and_verbose_default(self):
        from io import StringIO
        from unittest import mock

        poly_boxes = np.array([
            [[10.0, 20.0], [50.0, 20.0], [50.0, 40.0], [10.0, 40.0]],
            [[60.0, 70.0], [110.0, 70.0], [110.0, 90.0], [60.0, 90.0]],
        ], dtype=np.float32)

        class ScoredResult:
            def __init__(self, txts, boxes, scores):
                self.txts = txts
                self.boxes = boxes
                self.scores = scores

        FakeRapidOCR.next_result = ScoredResult(('低信心', '高信心'), poly_boxes, (0.4, 0.95))
        engine = OCREngine()
        img = np.zeros((200, 200, 3), np.uint8)

        # verbose defaults to False -> quiet unless debug=True
        self.assertFalse(engine.verbose)
        buf_quiet = StringIO()
        with mock.patch('sys.stdout', buf_quiet):
            self.assertEqual(engine.extract_texts(img, min_score=0.7), ['高信心'])
        self.assertEqual(buf_quiet.getvalue(), '')

        buf_dbg = StringIO()
        with mock.patch('sys.stdout', buf_dbg):
            self.assertIsNone(engine.get_text_position(img, '低信心', min_score=0.7, debug=True))
        self.assertIn('[OCR]', buf_dbg.getvalue())

        # Exception inside _run_ocr is caught and returns [] / None
        with mock.patch.object(engine, '_run_ocr', side_effect=RuntimeError('degenerate crop')):
            self.assertEqual(engine.extract_texts(img), [])
            self.assertIsNone(engine.get_text_position(img, '高信心'))

        # case_sensitive=False matches 'OK'/'Confirm' against lowercase keywords
        FakeRapidOCR.next_result = ScoredResult(('OK', 'Confirm'), poly_boxes, (0.99, 0.99))
        self.assertIsNone(engine.get_text_position(img, 'ok', case_sensitive=True))
        self.assertIsNotNone(engine.get_text_position(img, 'ok', case_sensitive=False))
        self.assertIsNotNone(engine.get_text_position(img, 'confirm', case_sensitive=False))

    def test_min_score_and_none_empty_text_guards(self):
        class ScoredResult:
            def __init__(self, txts, boxes, scores):
                self.txts = txts
                self.boxes = boxes
                self.scores = scores

        boxes = np.array([
            [[0, 0], [10, 0], [10, 10], [0, 10]],
            [[10, 0], [20, 0], [20, 10], [10, 10]],
            [[20, 0], [30, 0], [30, 10], [20, 10]],
            [[30, 0], [40, 0], [40, 10], [30, 10]],
            [[40, 0], [50, 0], [50, 10], [40, 10]],
            [[50, 20], [90, 20], [90, 40], [50, 40]],
        ], dtype=np.float32)
        FakeRapidOCR.next_result = ScoredResult(
            (None, '', 'Low', 'BadScore', 'NanScore', 'Good'),
            boxes,
            (0.99, 0.99, 0.3, 'not-a-number', float('nan'), 0.95),
        )
        engine = OCREngine()
        img = np.zeros((200, 200, 3), np.uint8)

        # extract_texts filters None/empty texts and handles bad/NaN scores & bad min_score
        self.assertEqual(engine.extract_texts(img, min_score=0.7), ['Good'])
        self.assertEqual(engine.extract_texts(img, min_score=0.0), ['Low', 'BadScore', 'NanScore', 'Good'])
        self.assertEqual(engine.extract_texts(img, min_score='bad'), ['Low', 'BadScore', 'NanScore', 'Good'])
        self.assertEqual(engine.extract_texts(img, min_score=None), ['Low', 'BadScore', 'NanScore', 'Good'])
        self.assertEqual(engine.extract_texts(img, min_score=float('nan')), ['Low', 'BadScore', 'NanScore', 'Good'])

        # None/empty target_text guarded cleanly in get_text_position and check_text_exists
        self.assertIsNone(engine.get_text_position(img, None))
        self.assertIsNone(engine.get_text_position(img, ''))
        self.assertIsNone(engine.get_text_position(img, None, case_sensitive=False))
        self.assertIsNone(engine.get_text_position(img, '', case_sensitive=False))
        self.assertFalse(engine.check_text_exists(img, None))
        self.assertFalse(engine.check_text_exists(img, ''))

        # Bad/NaN scores are rejected under min_score > 0 without raising
        self.assertIsNone(engine.get_text_position(img, 'BadScore', min_score=0.7))
        self.assertIsNone(engine.get_text_position(img, 'NanScore', min_score=0.7))
        self.assertEqual(engine.get_text_position(img, 'Good', min_score=0.7), [50, 20, 90, 40])
        self.assertEqual(engine.get_text_position(img, 'Good', min_score='bad'), [50, 20, 90, 40])


class FakeSharedOCR:
    def __init__(self):
        self.checked = []

    def check_text_exists(self, image, target_text, scan_area=None):
        self.checked.append(target_text)
        return target_text == 'gift'


class TestBaseTaskOCR(unittest.TestCase):
    def setUp(self):
        self._orig_instance = OCREngine._instance
        OCREngine._instance = FakeSharedOCR()

    def tearDown(self):
        OCREngine._instance = self._orig_instance

    def test_check_text_exists_uses_shared_engine(self):
        class DummyDriver:
            def screenshot(self):
                return np.zeros((10, 10, 3), np.uint8)

        task = BaseTask(DummyDriver())
        self.assertTrue(task.check_text_exists('gift'))
        self.assertFalse(task.check_text_exists('flower'))
        self.assertEqual(OCREngine._instance.checked, ['gift', 'flower'])


if __name__ == '__main__':
    unittest.main()

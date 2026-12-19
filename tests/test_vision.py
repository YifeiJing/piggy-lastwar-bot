# -*- coding: utf-8 -*-
"""Regression tests for vision/matcher.py and vision/detector.py (no GPU/model)."""
import os
import tempfile
import threading
import unittest

import cv2
import numpy as np

from vision.detector import GameObjectDetector
from vision.matcher import TemplateMatcher


class TestTemplateMatcher(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        TemplateMatcher.clear_cache()
        # High-contrast pattern so TM_CCOEFF_NORMED is deterministic
        rng = np.random.RandomState(7)
        self.tpl = rng.randint(0, 256, (40, 60, 3), dtype=np.uint8)
        self.tpl_path = os.path.join(self._tmp.name, 'tpl.png')
        cv2.imwrite(self.tpl_path, self.tpl)

    def tearDown(self):
        TemplateMatcher.clear_cache()
        self._tmp.cleanup()

    def test_missing_template_and_none_screen_return_none_or_empty(self):
        screen = np.zeros((100, 100, 3), dtype=np.uint8)
        missing = os.path.join(self._tmp.name, 'does_not_exist.png')
        self.assertIsNone(TemplateMatcher.find_template(screen, missing))
        self.assertIsNone(TemplateMatcher.find_template(None, self.tpl_path))
        self.assertEqual(TemplateMatcher.find_all_templates(screen, missing), [])
        self.assertEqual(TemplateMatcher.find_all_templates(None, self.tpl_path), [])

    def test_oob_scan_area_and_small_screen_return_none_or_empty(self):
        screen = np.zeros((200, 200, 3), dtype=np.uint8)
        self.assertIsNone(TemplateMatcher.find_template(screen, self.tpl_path, scan_area=(300, 300, 400, 400)))
        self.assertEqual(TemplateMatcher.find_all_templates(screen, self.tpl_path, scan_area=(300, 300, 400, 400)), [])
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertIsNone(TemplateMatcher.find_template(tiny, self.tpl_path))
        self.assertEqual(TemplateMatcher.find_all_templates(tiny, self.tpl_path), [])

    def test_scaled_roi_returns_accurate_screen_coordinates(self):
        # Reference 900x1600 screen rendered at scale=0.5 -> 450x800 screen
        scale = 0.5
        screen = np.zeros((800, 450, 3), dtype=np.uint8)
        scaled_tpl = cv2.resize(self.tpl, (30, 20), interpolation=cv2.INTER_AREA)
        # Place scaled template at screen coords (x=120..150, y=220..240)
        # In reference coords that is inside scan_area=(200, 400, 400, 600)
        screen[220:240, 120:150] = scaled_tpl
        pos = TemplateMatcher.find_template(
            screen, self.tpl_path, threshold=0.8, scan_area=(200, 400, 400, 600), scale=scale
        )
        self.assertIsNotNone(pos)
        self.assertEqual(pos, (135, 230))

    def test_find_template_img_bgr_gray_roi_scale_and_guards(self):
        # BGR screen + BGR template
        screen = np.zeros((300, 300, 3), dtype=np.uint8)
        screen[80:120, 100:160] = self.tpl
        pos = TemplateMatcher.find_template_img(screen, self.tpl, threshold=0.9)
        self.assertEqual(pos, (130, 100))

        # Grayscale screen + grayscale template
        gray_screen = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        gray_tpl = cv2.cvtColor(self.tpl, cv2.COLOR_BGR2GRAY)
        self.assertEqual(
            TemplateMatcher.find_template_img(gray_screen, gray_tpl, threshold=0.9),
            (130, 100),
        )

        # Scaled ROI (scale=0.5)
        scaled_screen = np.zeros((800, 450, 3), dtype=np.uint8)
        scaled_tpl = cv2.resize(self.tpl, (30, 20), interpolation=cv2.INTER_AREA)
        scaled_screen[220:240, 120:150] = scaled_tpl
        self.assertEqual(
            TemplateMatcher.find_template_img(
                scaled_screen, self.tpl, threshold=0.8, scan_area=(200, 400, 400, 600), scale=0.5
            ),
            (135, 230),
        )

        # Guard cases: None, empty, oversized template, OOB scan_area
        self.assertIsNone(TemplateMatcher.find_template_img(None, self.tpl))
        self.assertIsNone(TemplateMatcher.find_template_img(screen, None))
        self.assertIsNone(TemplateMatcher.find_template_img(np.zeros((0, 0, 3), dtype=np.uint8), self.tpl))
        self.assertIsNone(TemplateMatcher.find_template_img(screen, np.zeros((0, 0, 3), dtype=np.uint8)))
        self.assertIsNone(TemplateMatcher.find_template_img(np.zeros((10, 10, 3), dtype=np.uint8), self.tpl))
        self.assertIsNone(TemplateMatcher.find_template_img(screen, self.tpl, scan_area=(500, 500, 600, 600)))


class _FakeSession:
    def __init__(self, output):
        self._output = output

    def run(self, _names, _feed):
        return [self._output]


class TestGameObjectDetector(unittest.TestCase):
    def _make_detector(self, raw_preds, conf_thres=0.5, iou_thres=0.45):
        """raw_preds: list of (cx, cy, w, h, score_cls0, score_cls1) in 640x640 letterbox coords."""
        det = object.__new__(GameObjectDetector)
        det.conf_thres = conf_thres
        det.iou_thres = iou_thres
        det.input_name = 'images'
        det.input_shape = (640, 640)
        det._infer_lock = threading.Lock()
        arr = np.array(raw_preds, dtype=np.float32).T[np.newaxis, ...]  # [1, 6, N]
        det.session = _FakeSession(arr)
        return det

    def test_none_and_empty_frame_return_empty(self):
        det = self._make_detector([[320, 320, 40, 40, 0.9, 0.1]])
        self.assertEqual(det.detect(None), [])
        self.assertEqual(det.detect(np.zeros((0, 0, 3), dtype=np.uint8)), [])

    def test_nms_and_descending_confidence_sorting(self):
        # Anchor 0: low-conf overlapping class 0 at (320, 320)
        # Anchor 1: high-conf overlapping class 1 at (322, 321) -> must beat Anchor 0 via NMS
        # Anchor 2: medium-conf non-overlapping class 0 at (100, 100)
        preds = [
            [320.0, 320.0, 60.0, 60.0, 0.55, 0.10],
            [322.0, 321.0, 60.0, 60.0, 0.05, 0.92],
            [100.0, 100.0, 40.0, 40.0, 0.78, 0.02],
        ]
        det = self._make_detector(preds, conf_thres=0.5, iou_thres=0.45)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        results = det.detect(frame)

        # Overlapping lower-confidence box suppressed; sorted descending by confidence
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]['class_id'], 1)
        self.assertAlmostEqual(results[0]['confidence'], 0.92, places=2)
        self.assertEqual(results[1]['class_id'], 0)
        self.assertAlmostEqual(results[1]['confidence'], 0.78, places=2)


if __name__ == '__main__':
    unittest.main()

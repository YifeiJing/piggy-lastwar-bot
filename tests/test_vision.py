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

    def test_find_template_img_guards_non_finite_match_value(self):
        from unittest import mock

        screen = np.full((100, 100, 3), 128, dtype=np.uint8)
        tmpl = np.full((20, 20, 3), 128, dtype=np.uint8)
        with mock.patch('vision.matcher.cv2.minMaxLoc', return_value=(0.0, float('nan'), (0, 0), (10, 10))):
            self.assertIsNone(TemplateMatcher.find_template_img(screen, tmpl, threshold=0.5))

    def test_unicode_template_path_loads_and_matches(self):
        uni_path = os.path.join(self._tmp.name, '中文_模板.png')
        ok, buf = cv2.imencode('.png', self.tpl)
        self.assertTrue(ok)
        buf.tofile(uni_path)

        screen = np.zeros((240, 240, 3), dtype=np.uint8)
        screen[60:100, 80:140] = self.tpl

        self.assertEqual(TemplateMatcher.find_template(screen, uni_path, threshold=0.9), (110, 80))
        self.assertEqual(TemplateMatcher.find_template_color(screen, uni_path, threshold=0.9), (110, 80))
        self.assertIn((110, 80), TemplateMatcher.find_all_templates(screen, uni_path, threshold=0.9))

        bgra_tpl = np.dstack([self.tpl, np.full((40, 60), 255, dtype=np.uint8)])
        masked_path = os.path.join(self._tmp.name, '中文_遮罩.png')
        ok_m, buf_m = cv2.imencode('.png', bgra_tpl)
        self.assertTrue(ok_m)
        buf_m.tofile(masked_path)

        hits = TemplateMatcher.find_all_masked(screen, masked_path, threshold=0.9)
        self.assertEqual(len(hits), 1)
        self.assertEqual((hits[0][0], hits[0][1]), (110, 80))

    def test_find_all_templates_converts_bgra_to_bgr_for_color_matching(self):
        rng = np.random.RandomState(42)
        color_tpl = np.zeros((40, 60, 3), dtype=np.uint8)
        color_tpl[:20, :, 2] = rng.randint(120, 255, (20, 60), dtype=np.uint8)  # bright red top
        color_tpl[20:, :, 0] = rng.randint(120, 255, (20, 60), dtype=np.uint8)  # bright blue bottom
        color_tpl_path = os.path.join(self._tmp.name, 'color_tpl.png')
        cv2.imwrite(color_tpl_path, color_tpl)

        # Grayscale-identical decoy: matches in gray space, but differs in BGR color space
        gray_decoy = cv2.cvtColor(cv2.cvtColor(color_tpl, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

        screen_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
        screen_bgr[40:80, 40:100] = color_tpl
        screen_bgr[160:200, 160:220] = gray_decoy
        screen_bgra = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2BGRA)

        hits = TemplateMatcher.find_all_templates(screen_bgra, color_tpl_path, threshold=0.95)
        self.assertIn((70, 60), hits)
        self.assertFalse(any(abs(x - 190) <= 5 and abs(y - 180) <= 5 for x, y in hits))

    def test_template_cache_keys_normalize_equivalent_paths_for_regular_and_masked(self):
        from unittest import mock
        import vision.matcher as matcher_mod

        sub_dir = os.path.join(self._tmp.name, 'sub')
        os.makedirs(sub_dir, exist_ok=True)
        alt_path = os.path.join(sub_dir, '..', 'tpl.png')
        slash_path = self.tpl_path.replace('\\', '/')

        bgra_tpl = np.dstack([self.tpl, np.full((40, 60), 255, dtype=np.uint8)])
        masked_path = os.path.join(self._tmp.name, 'masked_tpl.png')
        cv2.imwrite(masked_path, bgra_tpl)
        masked_alt = os.path.join(sub_dir, '..', 'masked_tpl.png')
        masked_slash = masked_path.replace('\\', '/')

        TemplateMatcher.clear_cache()
        with mock.patch.object(matcher_mod, '_read_image', wraps=matcher_mod._read_image) as mock_read:
            t1 = TemplateMatcher._load_template(self.tpl_path, grayscale=True)
            t2 = TemplateMatcher._load_template(alt_path, grayscale=True)
            t3 = TemplateMatcher._load_template(slash_path, grayscale=True)
            if os.name == 'nt':
                t4 = TemplateMatcher._load_template(self.tpl_path.upper(), grayscale=True)
                self.assertIs(t1, t4)
            self.assertIsNotNone(t1)
            self.assertIs(t1, t2)
            self.assertIs(t1, t3)
            self.assertEqual(mock_read.call_count, 1)

            m1 = TemplateMatcher._load_masked_template(masked_path)
            m2 = TemplateMatcher._load_masked_template(masked_alt)
            m3 = TemplateMatcher._load_masked_template(masked_slash)
            if os.name == 'nt':
                m4 = TemplateMatcher._load_masked_template(masked_path.upper())
                self.assertIs(m1, m4)
            self.assertIsNotNone(m1)
            self.assertIs(m1, m2)
            self.assertIs(m1, m3)
            self.assertEqual(mock_read.call_count, 2)

        self.assertEqual(len(TemplateMatcher._template_cache), 2)

    def test_min_brightness_ratio_rejects_dimmed_modal_scrim_match(self):
        # Normal-brightness match passes both default and min_brightness_ratio=0.65
        bright_screen = np.zeros((200, 200, 3), dtype=np.uint8)
        bright_screen[60:100, 70:130] = self.tpl
        self.assertEqual(
            TemplateMatcher.find_template(bright_screen, self.tpl_path, threshold=0.9, min_brightness_ratio=0.65),
            (100, 80),
        )

        # Simulated semi-transparent modal scrim (40% brightness): TM_CCOEFF_NORMED
        # still matches near 1.0, but min_brightness_ratio=0.65 rejects it.
        dimmed_screen = np.zeros((200, 200, 3), dtype=np.uint8)
        dimmed_screen[60:100, 70:130] = np.clip(self.tpl.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
        self.assertEqual(
            TemplateMatcher.find_template(dimmed_screen, self.tpl_path, threshold=0.9),
            (100, 80),
        )
        self.assertIsNone(
            TemplateMatcher.find_template(dimmed_screen, self.tpl_path, threshold=0.9, min_brightness_ratio=0.65)
        )
        self.assertIsNone(
            TemplateMatcher.find_template_img(dimmed_screen, self.tpl, threshold=0.9, min_brightness_ratio=0.65)
        )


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

    def test_sub_2d_and_empty_arrays_return_empty(self):
        det = self._make_detector([[320, 320, 40, 40, 0.9, 0.1]])
        self.assertEqual(det.detect(np.array(1, dtype=np.uint8)), [])
        self.assertEqual(det.detect(np.array([1, 2, 3], dtype=np.uint8)), [])
        self.assertEqual(det.detect(np.zeros((0,), dtype=np.uint8)), [])
        self.assertEqual(det.detect(np.zeros((0, 10), dtype=np.uint8)), [])
        self.assertEqual(det.detect(np.zeros((10, 0, 3), dtype=np.uint8)), [])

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

    def test_degenerate_edge_boxes_dropped_before_nms_and_cpu_fallback(self):
        from unittest import mock
        import vision.detector as det_mod

        # Degenerate off-screen box (-50, 320, 20, 20) clamps to x1=0, x2=0 -> MUST be dropped before NMS
        preds = [
            [-50.0, 320.0, 20.0, 20.0, 0.99, 0.01],
            [200.0, 200.0, 40.0, 40.0, 0.10, 0.85],
        ]
        det = self._make_detector(preds, conf_thres=0.5, iou_thres=0.45)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        results = det.detect(frame)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['class_id'], 1)
        self.assertAlmostEqual(results[0]['confidence'], 0.85, places=2)

        # InferenceSession failure on CUDA falls back to ['CPUExecutionProvider'] and caches it
        calls = []

        class FakeInput:
            name = 'images'
            shape = [1, 3, 640, 640]

        class FakeCPUSession:
            def get_inputs(self):
                return [FakeInput()]

        def fake_session_ctor(path, providers=None):
            calls.append(list(providers or []))
            if providers != ['CPUExecutionProvider']:
                raise RuntimeError('CUDA init failed')
            return FakeCPUSession()

        fake_model_path = os.path.join(tempfile.gettempdir(), 'fake_det_cpu_fb.onnx')
        orig_cache = dict(det_mod.GameObjectDetector._session_cache)
        try:
            det_mod.GameObjectDetector._session_cache.clear()
            with (
                mock.patch.object(det_mod.ort, 'get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider']),
                mock.patch.object(det_mod.ort, 'InferenceSession', side_effect=fake_session_ctor),
            ):
                d = det_mod.GameObjectDetector(fake_model_path)
            self.assertEqual(calls, [['CUDAExecutionProvider', 'CPUExecutionProvider'], ['CPUExecutionProvider']])
            self.assertIsInstance(d.session, FakeCPUSession)
        finally:
            det_mod.GameObjectDetector._session_cache.clear()
            det_mod.GameObjectDetector._session_cache.update(orig_cache)

    def test_preprocess_bit_exact_and_detect_nan_row_semantics(self):
        # 1. Verify preprocess() is bit-exact with float32 division by 255.0 (no 1-ULP drift)
        det = self._make_detector([[320, 320, 40, 40, 0.9, 0.1]])
        rng = np.random.RandomState(123)
        img = rng.randint(0, 256, (160, 90, 3), dtype=np.uint8)
        # Ensure all 256 byte values appear in the image
        img.reshape(-1)[:256] = np.arange(256, dtype=np.uint8)

        blob, scale, pad_x, pad_y = det.preprocess(img)
        self.assertEqual(blob.dtype, np.float32)
        self.assertTrue(blob.flags['C_CONTIGUOUS'])

        # Reference calculation matching previous implementation
        h, w = img.shape[:2]
        in_h, in_w = det.input_shape
        ref_scale = min(in_h / h, in_w / w)
        nh, nw = max(1, int(h * ref_scale)), max(1, int(w * ref_scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        ref_pad_x = (in_w - nw) // 2
        ref_pad_y = (in_h - nh) // 2
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[ref_pad_y:ref_pad_y + nh, ref_pad_x:ref_pad_x + nw] = resized
        ref_blob = np.expand_dims(
            np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0,
            axis=0,
        )
        self.assertEqual((scale, pad_x, pad_y), (ref_scale, ref_pad_x, ref_pad_y))
        self.assertTrue(np.array_equal(blob, ref_blob))

        # 2. Verify detect() drops rows containing NaN even if another class score >= conf_thres
        preds = [
            [120.0, 120.0, 40.0, 40.0, float('nan'), 0.95],  # np.max is NaN -> MUST be filtered out
            [220.0, 220.0, 40.0, 40.0, 0.92, float('nan')],  # np.max is NaN -> MUST be filtered out
            [320.0, 320.0, 40.0, 40.0, 0.20, 0.10],          # below conf_thres
            [420.0, 420.0, 50.0, 50.0, 0.15, 0.88],          # valid cls 1
            [520.0, 520.0, 30.0, 30.0, 0.77, 0.30],          # valid cls 0
        ]
        det_nan = self._make_detector(preds, conf_thres=0.5, iou_thres=0.45)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        results = det_nan.detect(frame)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]['class_id'], 1)
        self.assertAlmostEqual(results[0]['confidence'], 0.88, places=5)
        self.assertEqual(results[0]['box'], [395, 395, 445, 445])
        self.assertEqual(results[1]['class_id'], 0)
        self.assertAlmostEqual(results[1]['confidence'], 0.77, places=5)
        self.assertEqual(results[1]['box'], [505, 505, 535, 535])

        # 3. All rows below threshold or NaN returns [] cleanly
        det_empty = self._make_detector(
            [
                [120.0, 120.0, 40.0, 40.0, float('nan'), 0.99],
                [320.0, 320.0, 40.0, 40.0, 0.10, 0.20],
            ],
            conf_thres=0.5,
        )
        self.assertEqual(det_empty.detect(frame), [])


class TestDeadSquadMaskedMatching(unittest.TestCase):
    def test_find_all_masked_detects_skull_on_multiple_dead_heroes_and_skips_alive(self):
        from config import ASSETS_DIR

        skull_path = os.path.join(ASSETS_DIR, 'squad_dead_skull.png')
        carlie_die = cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_carlie_die.png'))
        carlie_alive = cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_carlie_alive.png'))
        kane_die = cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_kane_die.png'))
        kane_alive = cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_kane_alive.png'))
        self.assertIsNotNone(carlie_die)
        self.assertIsNotNone(kane_die)

        # Place 2 dead portraits and 2 alive portraits inside the left sidebar ROI (10, 340, 115, 760)
        canvas = np.full((900, 300, 3), 40, dtype=np.uint8)
        cd = cv2.resize(carlie_die, (70, 70))
        kd = cv2.resize(kane_die, (70, 70))
        ca = cv2.resize(carlie_alive, (70, 70))
        ka = cv2.resize(kane_alive, (70, 70))
        canvas[360:430, 25:95] = cd
        canvas[460:530, 25:95] = ca
        canvas[560:630, 25:95] = kd
        canvas[660:730, 25:95] = ka

        hits = TemplateMatcher.find_all_masked(
            canvas, skull_path, threshold=0.82, scan_area=(10, 340, 115, 760)
        )
        self.assertEqual(len(hits), 2)
        hit_ys = sorted(h[1] for h in hits)
        self.assertAlmostEqual(hit_ys[0], 395, delta=2)
        self.assertAlmostEqual(hit_ys[1], 595, delta=2)
        for h in hits:
            self.assertGreaterEqual(h[4], 0.95)

    def test_match_masked_portrait_identifies_true_hero_under_skull(self):
        from config import ASSETS_DIR

        skull_path = os.path.join(ASSETS_DIR, 'squad_dead_skull.png')
        loaded = TemplateMatcher._load_masked_template(skull_path)
        self.assertIsNotNone(loaded)
        _, skull_mask = loaded
        visible_mask = cv2.erode(
            np.where(skull_mask == 0, np.uint8(255), np.uint8(0)),
            np.ones((3, 3), np.uint8),
            iterations=1,
        )

        cd = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_carlie_die.png')), (70, 70))
        kd = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_kane_die.png')), (70, 70))
        ca = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_carlie_alive.png')), (70, 70))[1:41, 7:65]
        ka = cv2.resize(cv2.imread(os.path.join(ASSETS_DIR, 'sq_status_kane_alive.png')), (70, 70))[0:40, 6:64]

        self.assertGreater(TemplateMatcher.match_masked_portrait(cd, ca, visible_mask), 0.80)
        self.assertLess(TemplateMatcher.match_masked_portrait(cd, ka, visible_mask), 0.60)
        self.assertGreater(TemplateMatcher.match_masked_portrait(kd, ka, visible_mask), 0.80)
        self.assertLess(TemplateMatcher.match_masked_portrait(kd, ca, visible_mask), 0.60)


if __name__ == '__main__':
    unittest.main()

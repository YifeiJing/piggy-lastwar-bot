# -*- coding: utf-8 -*-
"""Tests for the screenshot coordinate-grid overlay."""
import unittest

import numpy as np

from vision.annotate import GRID_COLOR, LABEL_BG, LABEL_FG, annotate_coordinates


class TestAnnotateCoordinates(unittest.TestCase):
    def _noise(self, h=1600, w=900):
        return np.random.RandomState(1).randint(0, 256, (h, w, 3), dtype=np.uint8)

    def test_grid_lines_drawn_at_expected_positions(self):
        img = self._noise()
        out = annotate_coordinates(img)
        # vertical line at x=300, horizontal line at y=500
        self.assertTrue(np.array_equal(out[500, 300], GRID_COLOR))
        self.assertTrue(np.array_equal(out[500, 600], GRID_COLOR))
        self.assertTrue(np.array_equal(out[900, 300], GRID_COLOR))

    def test_labels_drawn_in_corner(self):
        out = annotate_coordinates(self._noise())
        corner = out[0:20, 0:30]
        self.assertTrue(np.any(np.all(corner == LABEL_FG, axis=2)))
        self.assertTrue(np.any(np.all(corner == LABEL_BG, axis=2)))

    def test_input_not_mutated_and_shape_preserved(self):
        img = self._noise(h=400, w=300)
        original = img.copy()
        out = annotate_coordinates(img)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.array_equal(img, original))

    def test_none_step_validation_grayscale_bgr_and_no_zero_overlap(self):
        self.assertIsNone(annotate_coordinates(None))
        self.assertIsNone(annotate_coordinates(np.zeros((0, 0, 3), dtype=np.uint8)))
        with self.assertRaises(ValueError):
            annotate_coordinates(self._noise(h=200, w=200), step=0)

        gray = np.full((300, 300), 120, dtype=np.uint8)
        out = annotate_coordinates(gray, step=100)
        self.assertEqual(out.shape, (300, 300, 3))
        self.assertTrue(np.array_equal(out[100, 200], GRID_COLOR))
        # y-axis label starts at step=100, so (0..18, 0..24) contains only a single '0' label without overlap
        self.assertTrue(np.any(np.all(out[100:120, 0:40] == LABEL_FG, axis=2)))

    def test_bgra_input_converted_to_bgr_and_annotated(self):
        bgr = self._noise(h=300, w=300)
        bgra = np.dstack([bgr, np.full((300, 300), 255, dtype=np.uint8)])
        original = bgra.copy()
        out = annotate_coordinates(bgra, step=100)
        self.assertEqual(out.shape, (300, 300, 3))
        self.assertTrue(np.array_equal(bgra, original))
        self.assertTrue(np.array_equal(out[100, 200], GRID_COLOR))
        corner = out[0:20, 0:30]
        self.assertTrue(np.any(np.all(corner == LABEL_FG, axis=2)))
        self.assertTrue(np.any(np.all(corner == LABEL_BG, axis=2)))


if __name__ == '__main__':
    unittest.main()

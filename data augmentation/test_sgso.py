"""Run with python test_sgso.py from the data augmentation directory."""

import unittest

import cv2
import numpy as np

from sgso import skeleton_guided_smart_occlusion


class TestSGSO(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((48, 64), dtype=np.uint8)
        self.p[12, 25:30] = [3, 4, 5, 6, 7]
        self.p[0, 0:2] = [2, 7]
        self.s = np.zeros_like(self.p)
        self.s[1, 1] = 255
        self.k = np.full((17, 3), -1.0)
        # Reversed x order and unequal shoulder rows exercise sorting and floor.
        self.k[5:7] = [[40, 9, 1], [24, 6, 1]]
        self.k[11:13] = [[38, 20, 1], [26, 20, 1]]
        self.k[13:15] = [[30, 31, 1], [36, 34, 1]]

    def check_polygon(self, left, right, row, alpha=1.0):
        p, s = skeleton_guided_smart_occlusion(
            self.p, self.s, self.k, expansion_pixels=14,
            occlusion_length_ratio=alpha,
        )
        polygon = np.int32([[20, 6], [44, 9], [right, row], [left, row]])
        mask = cv2.fillPoly(np.zeros_like(self.p), [polygon], 255)
        expected = np.where(mask, 11, self.p)
        for label in (3, 4, 5, 6):
            expected[self.p == label] = label
        expected[self.p == 2] = 11
        np.testing.assert_array_equal(p, expected)
        np.testing.assert_array_equal(s, np.maximum(self.s, mask))
        self.assertEqual((p[0, 0], s[0, 0]), (11, 0))
        self.assertEqual(p[0, 1], 7)

    def test_parsing_endpoints_and_global_label_2(self):
        # floor((9 + 6) / 2) + floor(0.9 * (34 - 7)) = 31.
        self.p[31, [17, 45]] = 1
        self.k[11:13] = -1  # Hips are unnecessary for a nonempty row.
        self.check_polygon(3, 59, 31, alpha=0.9)

    def test_hip_fallback_with_one_knee(self):
        self.k[14] = -1
        self.check_polygon(12, 52, 31)

    def test_canvas_clipping(self):
        self.k[14, 1] = 45
        self.p[47, [2, 60]] = 1
        self.check_polygon(0, 63, 47, alpha=1.2)

    def test_early_returns_skip_both_updates(self):
        for missing in ([5], [13, 14], [11], []):
            with self.subTest(missing=missing):
                k = self.k.copy()
                k[missing] = -1
                if not missing:
                    k[13:15, 1] = 7  # H = 0.
                p, s = skeleton_guided_smart_occlusion(self.p, self.s, k)
                np.testing.assert_array_equal(p, self.p)
                np.testing.assert_array_equal(s, self.s)


if __name__ == "__main__":
    unittest.main()

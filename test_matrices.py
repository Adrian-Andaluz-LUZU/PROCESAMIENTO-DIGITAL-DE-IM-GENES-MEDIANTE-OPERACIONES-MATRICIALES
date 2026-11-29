import unittest
import numpy as np

from app import _process_rgb, _validate_options


class MatrixProcessingTests(unittest.TestCase):
    def setUp(self):
        r = np.array([[100, 200], [50, 0]], dtype=np.uint8)
        g = np.array([[150, 100], [50, 0]], dtype=np.uint8)
        b = np.array([[200, 50], [50, 0]], dtype=np.uint8)
        self.rgb = np.stack((r, g, b), axis=2)

    def test_grayscale_manual_2x2(self):
        options = _validate_options({"grayscale": True})
        _, result, _ = _process_rgb(self.rgb, options)
        expected = np.array([[141, 124], [50, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_brightness_plus_30(self):
        options = _validate_options({"grayscale": True, "brightness_enabled": True, "brightness": 30})
        _, result, _ = _process_rgb(self.rgb, options)
        expected = np.array([[171, 154], [80, 30]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_brightness_clamps_to_zero(self):
        y = np.array([[0, 10], [50, 255]], dtype=np.uint8)
        rgb = np.stack((y, y, y), axis=2)
        options = _validate_options({"brightness_enabled": True, "brightness": -200})
        _, result, _ = _process_rgb(rgb, options)
        expected = np.array([[0, 0], [0, 55]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_brightness_clamps_to_255(self):
        y = np.array([[240, 255]], dtype=np.uint8)
        rgb = np.stack((y, y, y), axis=2)
        options = _validate_options({"brightness_enabled": True, "brightness": 30})
        _, result, _ = _process_rgb(rgb, options)
        np.testing.assert_array_equal(result, np.array([[255, 255]], dtype=np.uint8))

    def test_negative(self):
        options = _validate_options({"negative": True})
        _, result, _ = _process_rgb(self.rgb, options)
        expected = np.array([[114, 131], [205, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_threshold(self):
        options = _validate_options({"threshold_enabled": True, "threshold": 128})
        _, result, _ = _process_rgb(self.rgb, options)
        expected = np.array([[255, 0], [0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_reject_out_of_range_brightness(self):
        with self.assertRaises(ValueError):
            _validate_options({"brightness": 256})

    def test_reject_out_of_range_threshold(self):
        with self.assertRaises(ValueError):
            _validate_options({"threshold": -1})


if __name__ == "__main__":
    unittest.main()

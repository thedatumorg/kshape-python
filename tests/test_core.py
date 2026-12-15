import unittest

import numpy as np

from kshape.core import kshape


class RandomCentroidTests(unittest.TestCase):
    def test_integer_series_retain_fractional_centroids(self):
        # Both series are identical, so either random starting point gives
        # the same shape. Its sample z-scores are all strictly between -1 and 1.
        series = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
        expected = (series - series.mean(axis=0)) / series.std(axis=0, ddof=1)
        for dtype in (np.int64, np.uint8, np.bool_):
            with self.subTest(dtype=dtype):
                x = np.array([series, series], dtype=dtype)
                centroid, members = kshape(x, 1, centroid_init='random', max_iter=1)[0]

                self.assertEqual(members, [0, 1])
                np.testing.assert_allclose(centroid, expected)

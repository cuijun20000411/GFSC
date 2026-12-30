"""Tests on deterministic synthetic observations, without the study data."""
import sys
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

import numpy as np
from scipy.interpolate import Rbf
from scipy.spatial.distance import cdist

BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH), str(BENCH.parent / "branch")]
import classics


class TestClassics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        p = self.base / "no2"
        p.mkdir()
        rng = np.random.default_rng(12)
        coords = np.moveaxis(np.indices((10, 10)), 0, -1)
        self.pos = coords.reshape(-1, 2)[rng.choice(100, size=55, replace=False)]
        self.src = p / "conc_img_raw.npy"
        self.raw = rng.uniform(0, 10, (720, 10, 10)).astype("f")
        self.raw[612] = 5
        np.save(p / "station_positions.npy", self.pos)
        np.save(self.src, self.raw)
        np.save(p / "coord_img.npy", coords / 9)
        np.save(p / "cov_img_full.npy", rng.normal(size=(720, 3, 10, 10)).astype("f"))
        np.save(p / "valid_time_indices.npy", np.arange(720))
        np.save(p / "time_splits.npy", dict(train=np.arange(504), val=np.arange(504, 612),
                                             test=np.arange(612, 720)))
        self.held = [2, 4, 7]
        self.kept = np.setdiff1d(np.arange(55), self.held)

    def get(self, name, outer=None, quick=True):
        held = self.held if outer is None else outer
        pred, info = classics.predict(name, self.base, "no2", held, seed=51, jobs=1, quick=quick)
        self.assertEqual(pred.shape, (len(held)*108,))
        self.assertEqual(pred.dtype, np.float64)
        self.assertTrue(np.isfinite(pred).all())
        json.dumps(info, allow_nan=False)
        return pred, info

    def test_no_leakage_and_sorted_order(self):
        methods = [k for k in classics.METHODS if k != "XGBoost" or importlib.util.find_spec("xgboost")]
        before = {name: self.get(name) for name in methods}
        # Erase entire outer station history in train, validation and test.
        r, c = self.pos[self.held].T
        self.raw[:, r, c] = np.nan
        np.save(self.src, self.raw)
        for name, (values, settings) in before.items():
            with self.subTest(name=name):
                pred, info = self.get(name, self.held[::-1])
                np.testing.assert_allclose(pred, values, rtol=0, atol=1e-9)
                self.assertEqual(info, settings)

    def test_nearest_single_and_block(self):
        for held in ([14], self.held):
            pred, _ = self.get("Nearest", held)
            ids = np.setdiff1d(np.arange(55), held)
            nearest = cdist(self.pos[held], self.pos[ids]).argmin(axis=1)
            r, c = self.pos[ids[nearest]].T
            np.testing.assert_array_equal(pred, self.raw[612:, r, c].T.ravel())

    def test_knn_validation_excludes_self(self):
        pred, info = self.get("KNN")
        visible = self.pos[self.kept]
        obs = self.raw[504:, visible[:, 0], visible[:, 1]]
        scores = {}
        for k in classics.K_VALUES:
            errors = []
            for i, location in enumerate(visible):
                d = np.linalg.norm(visible-location, axis=1)
                neighbours = np.argsort(d, kind="stable")[1:1+k]
                est = np.average(obs[:108, neighbours], weights=1/d[neighbours], axis=1)
                errors.extend(abs(est - obs[:108, i]))
            scores[k] = np.mean(errors)
            self.assertAlmostEqual(info["validation_mae"][str(k)], scores[k], places=5)
        self.assertEqual(info["k"], min(scores, key=scores.get))
        np.testing.assert_allclose(pred[::108], 5., atol=1e-6)

    def test_rbf_match(self):
        p = self.pos[self.kept]
        q = self.pos[self.held]
        z = self.raw[615:618, p[:, 0], p[:, 1]].T.astype(float)
        got = classics._rbf(p, q, z)
        for t in range(3):
            f = Rbf(*p.T, z[:, t], function="linear", smooth=0.1)
            np.testing.assert_allclose(got[:, t], f(*q.T), atol=1e-8)

    def test_kriging_constant_hour(self):
        p = self.pos[self.kept]
        q = self.pos[self.held]
        got, count = classics._kriging(p, q, np.full((len(p), 1), 3.75))
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(got, 3.75)

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "optional xgboost")
    def test_xgboost_config(self):
        _, meta = self.get("XGBoost")
        self.assertEqual(meta["max_depth"], 6)
        self.assertEqual(meta["learning_rate"], 0.03)

    def test_reject_unknown_or_invalid_held(self):
        for held in ([], [1, 1], [2, -1], [55], [2.3]):
            with self.assertRaises(ValueError):
                self.get("Nearest", held)
        with self.assertRaises(ValueError):
            self.get("Unknown")


if __name__ == "__main__":
    unittest.main()

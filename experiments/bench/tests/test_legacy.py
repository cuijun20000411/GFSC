"""Regression checks for v16 architectures under the new benchmark protocol."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH), str(BENCH.parent / "branch")]
import legacy


class TestLegacy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(7)
        self.cfg = SimpleNamespace(POLLUTANT="no2", EXPECTED_FEATURE_DIMS={"no2":39, "pm25":40},
                                   IMG_SHAPE=(32, 40))
        # 55 known locations. The last two are hidden in this minibatch.
        self.rc = np.array([(i * 5, j * 3) for i in range(5) for j in range(11)])
        rows, cols = self.rc[:-2].T
        self.inputs = torch.randn(2, 46, 32, 40)
        self.valid = torch.zeros(2, 1, 32, 40)
        self.valid[:, :, :27, :37] = 1
        self.obs = torch.zeros_like(self.valid)
        self.obs[:, :, rows, cols] = 1
        self.query = self.valid.bool() & ~self.obs.bool()
        self.known = torch.randn_like(self.valid).masked_fill(self.obs == 0, torch.nan)
        self.target = torch.full_like(self.known, torch.nan)
        self.target[:, :, self.rc[-2:, 0], self.rc[-2:, 1]] = 1.

    def test_parameter_counts(self):
        counts = {"NeighborTransformer": (21185, 21217), "SparseGridCNN": (50785, 51073),
                  "CovUNet": (1940801, 1941089), "PConvUNetCov": (1940801, 1941089)}
        for k, pol in enumerate(("no2", "pm25")):
            self.cfg.POLLUTANT = pol
            for name in legacy.METHODS:
                model = legacy.build(name, self.cfg, [], self.rc)
                self.assertEqual(sum(p.numel() for p in model.parameters()), counts[name][k], name)

    def test_visible_clamp_hidden_exclusion_and_training(self):
        for name in legacy.METHODS:
            model = legacy.build(name, self.cfg, [], self.rc)
            with torch.no_grad():
                model.eval()
                pred = model(self.inputs, self.obs, self.known, self.query)
                self.assertEqual(pred.shape, self.obs.shape)
                self.assertTrue(torch.isfinite(pred).all(), name)
                torch.testing.assert_close(pred[self.obs > 0], self.known[self.obs > 0],
                                           atol=0, rtol=0)
                # Replacing missing concentrations must not affect any estimate.
                known = torch.nan_to_num(self.known, nan=8765.)
                alt = model(self.inputs, self.obs, known, self.query)
                torch.testing.assert_close(pred, alt, rtol=0, atol=0)
            model.train()
            pred = model(self.inputs, self.obs, self.known, self.query)
            obj = legacy.loss(name, pred, self.target, self.inputs, self.valid)
            self.assertTrue(torch.isfinite(obj), name)
            obj.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()), name)

    def test_transformer_features(self):
        model = legacy.build("NeighborTransformer", self.cfg, [], self.rc)
        features, batch, pos = model.features(self.inputs, self.obs, self.known, self.query)
        self.assertEqual(len(features), 4)
        for f, b, k in zip(features, batch, pos):
            row, col = divmod(int(k), 40)
            xy = self.rc[:-2]
            y = self.known[int(b), 0, xy[:, 0], xy[:, 1]].numpy()
            dist = np.linalg.norm(xy - [row, col], axis=1)
            idx = np.argsort(dist, kind="stable")[:8]
            extra = self.inputs[int(b), :, row, col].numpy()
            expected = np.r_[y[idx], dist[idx] / np.hypot(31, 39),
                             np.average(y, weights=1 / dist), y.mean(), y.std(), y.min(), y.max(),
                             extra[4:6], extra[7:]]
            np.testing.assert_allclose(f.numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_grid_statistics_ignore_hidden_sites(self):
        x = legacy._grid_predictors(self.inputs, self.obs, self.known)
        for y, z in ((0, 0), (1, 2), (20, 30), (26, 36)):
            local = self.known[0, 0, max(0, y - 2):y + 3, max(0, z - 2):z + 3]
            values = local[torch.isfinite(local)]
            if not values.numel():
                values = self.known[0][self.obs[0] > 0]
            torch.testing.assert_close(x[0, 1, y, z], values.mean())
            torch.testing.assert_close(x[0, 2, y, z], values.std(unbiased=False))


if __name__ == "__main__":
    unittest.main()

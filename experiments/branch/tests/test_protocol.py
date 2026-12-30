"""CPU tests for the fold geometry, epoch selection and held-out records."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit
import rules
import shared


class ProtocolTests(unittest.TestCase):
    def test_fold_geometry(self):
        ids = np.sort(np.random.default_rng(12).choice(999, 55, replace=False))
        pos = np.column_stack(np.divmod(ids, 37))
        for name, count in (("block", 5), ("loso", 55)):
            coords = pos.astype(np.float32) / 39
            plans = shared.make_plans(pos, coords, name)
            self.assertEqual(len(plans), count)
            self.assertEqual(sorted(s for p in plans for s in p["outer"]), list(range(55)))
            self.assertEqual(plans, shared.make_plans(pos, coords, name))
            for plan in plans:
                self.assertFalse(set(plan["outer"]) & set(plan["inner"]))
                self.assertEqual(len(plan["outer"]), len(plan["inner"]))

    def test_held_out_indices(self):
        hours = np.arange(6, 726)
        indices = np.arange(612, 720)
        station = [3, 7]
        rows = dict(station=np.repeat(station, 108), time_idx=np.tile(hours[indices], 2),
                    array_idx=np.tile(indices, 2), true=np.ones(216), prediction=np.ones(216),
                    background=np.ones(216), effect=np.zeros(216))
        rules.validate(rows, "Background", station, hours, inner=False)
        with self.assertRaises(ValueError):
            rules.validate(rows, "Background", station, hours, inner=True)
        for key in ("time_idx", "array_idx", "station", "prediction", "effect"):
            altered = {k: a.copy() for k, a in rows.items()}
            altered[key][0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                rules.validate(altered, "Background", station, hours, inner=False)

    def test_patience_and_earliest_tie(self):
        selector = fit.Selector(66, 15)
        for epoch in range(1, 81):
            self.assertFalse(selector.update(epoch, None if epoch < 66 else 1.5))
        self.assertTrue(selector.update(81, 1.5))
        self.assertEqual(selector.best, 66)


if __name__ == "__main__":
    unittest.main()

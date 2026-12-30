"""Offline tests for the public results, matching logic and supplementary diagnostics."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_tables
import routing
import summarize


class Reporting(unittest.TestCase):
    def test_public_aggregates(self):
        scores = check_tables.validate(ROOT / "paper", ROOT / "paper")
        view = check_tables.render(scores)
        self.assertEqual(view, (ROOT/"paper/RESULTS.md").read_text(encoding="utf8"))

    def test_reference_partitions(self):
        original = json.loads((ROOT/"paper/protocol.json").read_text(encoding="utf8"))
        self.assertEqual(original["fixed"], routing.DESIGN["fixed"])
        for name, n in (("block", 5), ("loso", 55)):
            plans = original["plans"][name]
            self.assertEqual(len(plans), n)
            self.assertEqual(sorted(i for s in plans for i in s["outer"]), list(range(55)))
            for s in plans:
                self.assertTrue(set(s["inner"]).isdisjoint(s["outer"]))

    def test_matching(self):
        a = dict(fold=np.array([1, 0]), station=np.array([3, 2]),
                 time_idx=np.array([613, 612]), true=np.array([11., 8.]))
        target = summarize.paired(a)
        b = {k: x[::-1] for k, x in a.items()}
        np.testing.assert_array_equal(summarize.paired(b, target)["true"], [8., 11.])
        b["true"][0] += .01
        with self.assertRaisesRegex(ValueError, "Mismatched true"):
            summarize.paired(b, target)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize.paired({k: np.repeat(v[0], 2) for k, v in a.items()})

    def test_pooled_scores_unclipped(self):
        s = summarize.scores([1, 3, 5], [-1, 3, 4])
        self.assertAlmostEqual(s["RMSE"], np.sqrt(5/3))
        self.assertAlmostEqual(s["MAE"], 1)
        self.assertAlmostEqual(s["R2"], 1 - 5/8)

    def test_coverage(self):
        distance, weight = routing.coverage([[0, 1], [0, 2], [0, 4], [0, 9]], [[0, 0]])
        self.assertEqual(distance.item(), 4)
        self.assertEqual(weight.item(), .5)
        pos = np.column_stack(np.divmod(np.arange(55), 37))
        station = np.arange(4)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            routing.route(pos, station, np.zeros(4, int))
        d, w, avg = routing.route(pos, station, np.zeros(4, int), smoke=True)
        self.assertTrue(np.all(d > 0) and np.all(w < 1))
        self.assertTrue(np.all(avg == avg[0]))

    def test_controls(self):
        one = np.ones(3)
        values = dict(Background=10*one, Field=12*one, Field_bg=8*one,
                      Regional=7*one, Regional_bg=6*one)
        for p, expected, adjusted in [("no2", 10, 8), ("o3", 12, 11), ("pm25", 7, 8)]:
            q = routing.predict(p, .5*one, .4*one, **values)
            np.testing.assert_allclose(q["Fixed"], expected*one)
            np.testing.assert_allclose(q["BackgroundOnlyDelta"], adjusted*one)
            np.testing.assert_allclose(q["Coverage"], q["Equal"])

    def test_s2_strict_wins(self):
        y = np.zeros(4)
        d = dict(true=y, fold=np.array([0,0,1,1]), station=np.array([1,1,2,2]),
                 time_idx=np.array([612,613,612,613]), prediction=np.array([0,0,1,1]))
        s = summarize.wins("no2", d, np.array([1,1,1,1]))
        self.assertEqual((s["station_wins"], s["time_idx_wins"]), (1, 2))
        self.assertAlmostEqual(s["median_site_difference"], .5)


if __name__ == "__main__":
    unittest.main()

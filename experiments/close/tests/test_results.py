"""Check that each held-out station-hour carries equal weight in Table 5."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "branch")]
from results import METHODS, decompose, summarize


class TestErrorDecomposition(unittest.TestCase):
    def test_unequal_block_sizes(self):
        # The first two observations share a fold and hour; the others are singletons.
        table = pd.DataFrame({
            "fold": [0, 0, 1, 1], "time_idx": [4, 4, 4, 5],
            "true": [3.0, 7.0, 5.0, 6.0],
        })
        for method in METHODS:
            table[method] = table["true"] + np.array([0., 4., -1., 3.])
        rows = decompose(table, "no2")
        totals, _ = summarize(table, "no2")
        for row, pooled in zip(rows, totals):
            self.assertAlmostEqual(row["total_rmse"], pooled["RMSE"])
            self.assertAlmostEqual(row["total_mse"], 26/4)
            self.assertAlmostEqual(row["fold_hour_mean_mse"], (4 + 4 + 1 + 9)/4)
            self.assertAlmostEqual(row["centered_mse"], 8/4)


if __name__ == "__main__":
    unittest.main()

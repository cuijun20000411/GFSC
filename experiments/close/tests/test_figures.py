"""Exercise all-station figure selection and hourly contrasts on small synthetic examples."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "branch")]
import json
import base64
import tempfile
import unittest

import numpy as np
import pandas as pd

import figures


class FigureTests(unittest.TestCase):
    def setUp(self):
        self.hours = np.arange(612, 720)
        # Two tied maxima, deliberately ordering the interior station first.
        extra = [(i, j) for i in range(8, 26, 3) for j in range(2, 36, 3)]
        self.pos = np.array([(3, 3), (0, 0), (0, 1), *extra[:52]])
        self.idw = np.full((108, 27, 37), 8.)
        self.idw[:, 3, 3] = self.idw[:, 0, 0] = 10.
        self.gfsc = self.idw.copy()

    def hourly(self):
        return figures.hourly("pm25", self.gfsc, self.idw, self.pos, self.hours)

    def test_ties_weight_stations_equally_and_exclude_monitors(self):
        # Only one unmonitored edge-neighbour at the corner, four at (3,3).
        self.gfsc[:2, 1, 0] = [2., 12.]
        self.gfsc[:, 1, 1] = 50.  # diagonal, never a neighbour of (0,0)
        table, info = self.hourly()
        self.assertEqual(table.zoom_station[0], 1)
        self.assertEqual(table.n_max_stations[0], 2)
        self.assertEqual(table.gfsc_neighbor_mean[0], 5.)
        self.assertEqual(table.gfsc_minus_idw[0], -3.)
        self.assertEqual(table.gfsc_minus_idw[1], 2.)
        self.assertEqual(info["gfsc_lower_hours"], 1)
        self.assertEqual(info["gfsc_higher_hours"], 1)
        self.assertEqual(info["equal_hours"], 106)
        self.assertEqual(table.gfsc_drop[0], 5.)
        self.assertEqual(table.idw_drop[0], 2.)
        self.assertEqual(info["radial_valid_hours"], 0)
        self.assertIsNone(info["mean_radial_r2_diff"])
        np.testing.assert_array_equal(figures._window([0, 0]), [0, 0])
        np.testing.assert_array_equal(figures._window([26, 36]), [22, 32])

    def test_median_selection_ignores_single_station_spikes_and_model_values(self):
        for data in (self.gfsc, self.idw):
            data[1, 0, 0] = 206.
            data[3:5, self.pos[:, 0], self.pos[:, 1]] = 11.
        self.gfsc[9, 1, 0] = 500.
        table, info = self.hourly()
        self.assertEqual(info["typical_time_idx"], 612)
        self.assertEqual(info["peak_time_idx"], 615)
        self.assertEqual(table.station_median[1], 8.)
        self.assertEqual(info["vmax"], 11.)

    def test_disallow_inconsistent_inputs(self):
        self.gfsc[0, 0, 0] += 1.
        with self.assertRaises(ValueError):
            self.hourly()
        self.gfsc = self.idw.copy()
        self.hours[0] = self.hours[1]
        with self.assertRaises(ValueError):
            self.hourly()
        self.hours[0] -= 1
        self.gfsc[0, 5, 5] = np.nan
        with self.assertRaises(ValueError):
            self.hourly()

    def test_radial_measure_excludes_boundary_peaks_and_requires_paired_variation(self):
        # The first tied maximum in row-major order sets the crop, but its
        # off-centre 5 x 5 window must never enter either radial score.
        rr, cc = np.indices((5, 5)) - 2
        self.idw[:, 1:6, 1:6] = 10. - (rr**2 + cc**2)
        self.gfsc[:, 1:6, 1:6] = 4. + cc
        self.gfsc[:, 3, 3] = 10.
        self.gfsc[0, 1:6, 1:6] = self.idw[0, 1:6, 1:6]
        self.gfsc[1, 1:6, 1:6] = 6.
        self.gfsc[1, 3, 3] = 10.
        table, info = self.hourly()
        self.assertEqual(info["radial_valid_hours"], 107)
        self.assertEqual(info["radial_pairs"], 107)
        self.assertEqual(info["radial_lower_hours"], 106)
        self.assertEqual(info["radial_equal_hours"], 1)
        self.assertAlmostEqual(info["mean_gfsc_radial_r2"], 1/107)
        self.assertAlmostEqual(info["mean_idw_radial_r2"], 1)
        self.assertEqual(table.radial_stations[2], "0")
        self.assertEqual(table.zoom_station[2], 1)
        self.assertTrue(np.isnan(table.idw_radial_r2[1]))
        self.assertEqual(table.n_max_stations[1], 2)

    def test_radius_fit_pools_nonmonotone_rings_by_cell_count(self):
        rings = figures._ring_cells(self.pos)[0]
        out = np.zeros((27, 37))
        for idx, value in zip(rings, [5., 4., 2., 3., 1.]):
            out.ravel()[idx] = value
        # The third ring has four cells and the fourth has eight.
        values = out.ravel()[np.concatenate(rings)]
        error = 4*(2-8/3)**2 + 8*(3-8/3)**2
        self.assertAlmostEqual(figures._radial_r2(out, rings),
                               1-error/np.sum((values-values.mean())**2))
        for i, idx in enumerate(rings):
            out.ravel()[idx] = i
        self.assertAlmostEqual(figures._radial_r2(out, rings), 0.)
        self.assertIsNone(figures._radial_r2(np.ones_like(out), rings))

    def test_ring_exclusion_for_dense_network(self):
        pos = self.pos.copy()
        pos[1:4] = [[2, 3], [3, 4], [4, 3]]
        self.assertIsNone(figures._ring_cells(pos)[0])

    def test_write_combined_figure_and_table(self):
        with tempfile.TemporaryDirectory() as path:
            out = Path(path)
            result = figures.make_figures(out, "no2", self.gfsc, self.idw,
                                          self.pos, self.hours, smoke=True)
            self.assertTrue(result["smoke"])
            self.assertNotEqual(result["peak_time_idx"], result["typical_time_idx"])
            self.assertEqual(json.loads((out/"summary.json").read_text(encoding="utf8")), result)
            self.assertEqual(len(pd.read_csv(out/"hourly.csv")), 108)
            self.assertTrue((out/"comparison.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((out/"comparison.pdf").read_bytes().startswith(b"%PDF"))
            html = (out/"viewer.html").read_text(encoding="utf8")
            payload = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
            self.assertTrue(payload["smoke"])
            self.assertEqual(len(payload["diagnostic"]), 108)
            self.assertIsNone(payload["diagnostic"][0]["gfsc_radial_r2"])
            fields = np.frombuffer(base64.b64decode(payload["fields"]), dtype="<f8")
            np.testing.assert_array_equal(fields.reshape(2, 108, 27, 37),
                                          np.stack([self.gfsc, self.idw]))


if __name__ == "__main__":
    unittest.main()

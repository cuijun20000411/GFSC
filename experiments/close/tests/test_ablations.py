"""CPU tests for paired initialization, module isolation and observation masks."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "branch")]
import unittest
from unittest.mock import patch

import numpy as np
import torch

import ablations as ab
import fusion_final_strict as fusion
import train as hm
from regional_model import RegionalNet
from train import D3Config
from rules import FIXED


class TestAblations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))

    def setUp(self):
        torch.manual_seed(3)
        self.cfg = D3Config()
        self.cfg.IMG_SHAPE = (32, 40)
        self.groups = [
            fusion.GroupSpec("dynamic", tuple(range(9))),
            fusion.GroupSpec("static", tuple(range(9, 36))),
            fusion.GroupSpec("time", (36, 37, 38), "global"),
        ]
        self.rc = torch.tensor([[i * 2, i] for i in range(12)])
        self.valid = torch.zeros(2, 1, 32, 40, dtype=torch.bool)
        self.valid[:, :, :27, :37] = True
        obs = torch.zeros_like(self.valid)
        obs[0, 0, self.rc[:10, 0], self.rc[:10, 1]] = True
        obs[1, 0, self.rc[3:7, 0], self.rc[3:7, 1]] = True
        self.x = torch.randn(2, 46, 32, 40)
        self.known = torch.randn(2, 1, 32, 40).masked_fill(~obs, torch.nan)
        self.obs, self.query = obs, self.valid & ~obs

    def build(self, name):
        torch.manual_seed(5)
        return ab.build(name, self.cfg, self.groups, self.rc)

    def test_uniform_neighbor_weights(self):
        model = self.build("FixedNeighbors")
        self.assertFalse(list(model.neighbors.parameters()))
        scale = torch.ones(2, 1, 1, 1)
        args = self.obs, self.known, self.x[:, 7:], scale, scale
        values, ids, w = model.neighbors(*args, inspect=True)
        _, support = model.neighbors(*args, return_support=True)
        for i, selected in enumerate((self.rc[:8], self.rc[3:7])):
            take = w[i, 0] > 0
            self.assertEqual(take.sum(), len(selected))
            torch.testing.assert_close(ids[i, 0][take], selected[:, 0] * 40 + selected[:, 1])
            torch.testing.assert_close(w[i, 0][take], torch.full((len(selected),), 1 / len(selected)))
            y = self.known[i, 0, selected[:, 0], selected[:, 1]]
            torch.testing.assert_close(values[i, :, 0, 0], torch.stack([y.mean(), y.std(unbiased=False)]))
            d = selected[0].float().norm().log1p()
            torch.testing.assert_close(support[i, 0, 0, 0], d)
            self.assertEqual(support.shape[1], 4)

    def _choose(self, pol):
        self.cfg.POLLUTANT = pol
        self.cfg.METHOD = FIXED[pol]
        n = self.cfg.EXPECTED_FEATURE_DIMS[pol]
        self.groups[-1] = fusion.GroupSpec("time", tuple(range(36, n)), "global")
        self.x = torch.randn(2, 7+n, 32, 40)

    def test_all_heads_keep_their_own_architecture(self):
        for pol, head in FIXED.items():
            self._choose(pol)
            paired = dict(self.build("Full").named_parameters())
            for name in ab.METHODS:
                with self.subTest(pol=pol, name=name):
                    model = self.build(name)
                    direct, concat = name == "DirectOutput", name == "InputConcat"
                    for key, value in model.named_parameters():
                        if concat and key.startswith(("enc1.conv1.", "enc1.shortcut.")):
                            continue
                        if direct and key.startswith("coarse."):
                            continue
                        torch.testing.assert_close(value, paired[key], rtol=0, atol=0)
                    self.assertEqual(hasattr(model, "local_gate"), not direct and head != "Background")
                    self.assertEqual(hasattr(model, "bg_head"), not direct)
                    self.assertEqual(hasattr(model, "coarse"), direct and head == "Background")
                    self.assertEqual(hasattr(model, "dec1"), head != "Background")
                    self.assertEqual(hasattr(model, "spatial_background"), not direct and head != "Regional")
                    self.assertEqual(hasattr(model.neighbors, "score"), name != "FixedNeighbors")
                    self.assertEqual(model.enc1.conv1.in_channels, self.x.shape[1] if concat else 7)
                    self.assertEqual(model.covariate_encoder is None, concat)
                    self.assertEqual(model.bottleneck_adapter is None, concat)
                    for m in ("decoder1_adapter", "decoder2_adapter"):
                        self.assertEqual(getattr(model, m) is None, concat or head == "Background")

    @torch.no_grad()
    def test_all_heads_use_only_visible_labels(self):
        for pol, head in FIXED.items():
            self._choose(pol)
            inputs = (self.x, self.obs.float(), self.known, self.query)
            for name in ab.ALL:
                with self.subTest(pol=pol, name=name):
                    model = self.build(name).eval()
                    y = model(*inputs)
                    self.assertTrue(torch.isfinite(y).all())
                    torch.testing.assert_close(y[self.obs], self.known[self.obs], rtol=0, atol=0)
                    changed = self.known.masked_fill(~self.obs, 1e4)
                    other = model(self.x, self.obs.float(), changed, self.query)
                    torch.testing.assert_close(y, other, rtol=0, atol=0)
                    if name == "DirectOutput":
                        with self.assertRaises(ValueError):
                            model(*inputs, return_parts=True)
                        self.assertGreater(y[0][self.query[0]].std().item(), 1e-5)
                        continue
                    raw, alpha, bg, local = model(*inputs, return_parts=True)
                    torch.testing.assert_close(y, raw)
                    effect = alpha * local
                    for j, q in enumerate(self.query):
                        self.assertAlmostEqual(float(effect[j][q].mean()), 0., places=5)
                        torch.testing.assert_close(raw[j][q], (bg[j] + effect[j])[q])
                        if head == "Regional":
                            self.assertAlmostEqual(float(bg[j][q].std()), 0., places=5)
                        if head == "Background":
                            self.assertFalse(effect[j][q].any())

    def test_inputs_reach_the_intended_blocks(self):
        self._choose("o3")
        model = self.build("InputConcat").eval()
        seen = {}
        def capture(key, idx):
            def hook(_, args):
                seen[key] = args[idx]
            return hook
        model.neighbors.register_forward_pre_hook(capture("neighbors", 2))
        model.enc1.register_forward_pre_hook(capture("encoder", 0))
        model.bg_head.register_forward_pre_hook(capture("bg", 0))
        model(self.x, self.obs.float(), self.known, self.query)
        torch.testing.assert_close(seen["encoder"][:, 7:], self.x[:, 7:])
        torch.testing.assert_close(seen["neighbors"], self.x[:, 7:])
        self.assertEqual(seen["bg"].shape[-1], 7 + 2*39)

    def test_full_and_ablated_training_paths(self):
        device = torch.device('cpu')
        with patch.object(hm, 'DEVICE', device), patch.object(hm.core, 'DEVICE', device), \
                patch.object(hm, 'USE_AMP', False):
            for pol in FIXED:
                self._choose(pol)
                self._step_all(pol)

    def _step_all(self, pol):
        case = self

        class TinyFold:
            station_positions = case.rc.numpy()
            candidate_stations = np.arange(10)
            base_channels = 7
            F_dim = case.x.shape[1]-7

            def set_epoch(self, e):
                self.epoch = e

            def set_mask_ratio(self, r):
                self.ratio = r

            def __len__(self):
                return 2

            def __getitem__(self, idx):
                target = torch.full_like(case.known[idx], torch.nan)
                target[0, 25, 30:32] = torch.tensor([1., 2.])
                return dict(input=case.x[idx], channel_mask=case.obs[idx].float(),
                            known_values=case.known[idx], target=target,
                            valid_grid_mask=case.valid[idx].float(), query=case.query[idx],
                            mask_type=idx + 1)

        cfg = self.cfg
        cfg.NUM_WORKERS, cfg.BATCH_SIZE = 0, 2
        for name in ab.ALL:
            with self.subTest(pol=pol, name=name):
                cfg.ABLATION = name
                engine = hm._engine(cfg, TinyFold(), self.groups, 42)
                model = engine[0]
                self.assertEqual(model.neighbors.flat.numel(), 10)
                if name == "Full":
                    self.assertIs(type(model), RegionalNet)
                row = hm._step(cfg, pol, 0, *engine)
                self.assertTrue(np.isfinite(row["train"]))
                self.assertEqual((row["random_n"], row["block_n"]), (1, 1))
                for k, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, k)
                    self.assertTrue(torch.isfinite(p.grad).all(), k)
                self.assertGreater(row["background"], 0.)
                self.assertGreater(row["local"], 0.)
                expected = (row["supervised"] + row["tv"]*cfg.TV_WEIGHTS[pol]
                            + row["laplacian"]*cfg.LAPLACIAN_WEIGHTS[pol]
                            + row["background"]*cfg.BG_WEIGHT + row["local"]*cfg.LOCAL_WEIGHT)
                self.assertAlmostEqual(row["train"],expected,places=5)

    def test_unknown_ablation_and_invalid_groups(self):
        with self.assertRaises(ValueError):
            self.build("invalid")
        self.groups.append(self.groups[0])
        with self.assertRaises(ValueError):
            self.build("DirectOutput")


if __name__ == "__main__":
    unittest.main()

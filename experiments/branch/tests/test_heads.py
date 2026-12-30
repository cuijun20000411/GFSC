"""Small CPU checks, independent of the Chengdu files."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import fusion_final_strict as fusion
import train
from regional_model import HEADS, RegionalNet, regional_loss


class HeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(67)
        self.cfg = train.D3Config()
        self.cfg.IMG_SHAPE = (32, 40)
        self.groups = [fusion.GroupSpec("dynamic_spatial", (0, 1)),
                       fusion.GroupSpec("static_spatial", (2,)),
                       fusion.GroupSpec("global_temporal", (3,), "global")]
        self.sites = np.array([[1,2],[2,15],[15,8],[20,28],[26,35],
                               [20,1],[18,15],[13,33],[10,3],[21,19]])
        visible = torch.zeros(2, 1, 32, 40, dtype=torch.bool)
        visible[:, :, self.sites[:,0], self.sites[:,1]] = True
        visible[0, 0, 1, 2] = False
        visible[1, 0, 2, 15] = False
        query = torch.zeros_like(visible)
        query[:, :, :27, :37] = True
        query &= ~visible
        x = torch.randn(2, 11, 32, 40)
        x[:,6] = torch.rand_like(x[:,6])
        self.inputs = x, visible, torch.randn(visible.shape), query

    def make(self, name):
        torch.manual_seed(99)
        self.cfg.METHOD = name
        return RegionalNet(7, 4, self.groups, train.d3_variant(self.cfg),
                           self.cfg, self.sites).eval()

    @torch.no_grad()
    def test_matched_initialization_and_pruning(self):
        field = self.make("Field")
        rng = torch.get_rng_state()
        state = field.state_dict()
        for name in ("Background", "Regional"):
            model = self.make(name)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, state[k]), k)
            keys = list(model.state_dict())
            if name == "Background":
                self.assertFalse(any(k.startswith(("up","dec","out_conv","local_gate")) for k in keys))
                self.assertTrue(any(k.startswith("bottleneck_adapter") for k in keys))
                # Isolate the actual learned B_i, including a nonzero strength
                # weight so a disconnected encoder would make this test fail.
                field.spatial_background.strength.weight.normal_(0., .02)
                model.spatial_background.load_state_dict(field.spatial_background.state_dict())
                q = self.inputs[-1]
                b = field(*self.inputs, return_parts=True)[2]
                torch.testing.assert_close(model(*self.inputs)[q], b[q])
            else:
                self.assertFalse(any(k.startswith("spatial_background") for k in keys))
                self.assertTrue(any(k.startswith("local_gate") for k in keys))

    @torch.no_grad()
    def test_outputs_ignore_hidden_values_and_retain_observations(self):
        x, mask, known, q = self.inputs
        for name in HEADS:
            with self.subTest(head=name):
                net = self.make(name)
                y, gate, bg, local = net(*self.inputs, return_parts=True)
                for part in (y, gate, bg, local):
                    self.assertEqual(part.shape, mask.shape)
                    self.assertTrue(torch.isfinite(part).all())
                torch.testing.assert_close(y[mask], known[mask])
                torch.testing.assert_close(y[q], (bg + gate * local)[q])
                alt = x.clone()
                alt[:, :3] = torch.nan  # rebuilt from visible values
                torch.testing.assert_close(y, net(alt, mask, known.masked_fill(~mask, torch.nan), q))
                self.assertEqual(bool(gate[q].any()), name != "Background")
                if name == "Background":
                    self.assertFalse(local.any())
                for i in range(2):
                    b = bg[i][q[i]]
                    self.assertEqual(bool((b != b[0]).any()), name != "Regional")
                    torch.testing.assert_close(b.mean(), known[i][mask[i]].mean())
                    self.assertAlmostEqual(float((gate * local)[i][q[i]].mean()), 0., places=5)

    def test_each_head_can_learn(self):
        _, mask, _, q = self.inputs
        target = torch.full(mask.shape, torch.nan)
        target[:, 0, 4, 5], target[:, 0, 23, 34] = 1.5, -.25
        for name in HEADS:
            with self.subTest(head=name):
                model = self.make(name).train()
                opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
                # Zero-initialized strength weights delay the first encoder
                # update in the background-only model.
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    y = model(*self.inputs)
                    loss, _ = regional_loss(self.cfg, "no2", y, target, mask | q, mask)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for k, v in model.named_parameters():
                        self.assertIsNotNone(v.grad, k)
                        self.assertTrue(torch.isfinite(v.grad).all(), k)
                    if name != "Regional":
                        self.assertGreater(model.spatial_background.strength.weight.grad.abs().sum().item(), 0.)
                    if name != "Background":
                        self.assertGreater(model.out_conv.weight.grad.abs().sum().item(), 0.)
                    if step == 1:
                        self.assertGreater(model.enc1.conv1.weight.grad.abs().sum().item(), 0.)
                    opt.step()

    def test_unknown_head_rejected(self):
        with self.assertRaises(ValueError):
            self.make("InvalidHead")


if __name__ == "__main__":
    unittest.main()

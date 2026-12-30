"""Data-independent checks of fixed-head fields and train-state recovery."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "branch")]
import json
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import mapping


def sample_maps():
    pos = mapping.GRID[::18][:55].copy()
    q = np.ones(mapping.SHAPE, dtype=bool)
    q[tuple(pos.T)] = False
    obs = np.arange(55)[None, :] + np.arange(108)[:, None] / 108
    d = np.linalg.norm(np.argwhere(q)[:, None] - pos[None], axis=-1)
    w = d ** -2
    idw = np.empty((108, 27, 37))
    idw[:, q] = obs @ (w / w.sum(axis=1, keepdims=True)).T
    idw[:, pos[:, 0], pos[:, 1]] = obs
    bg = np.full_like(idw, 24.5)
    pred = bg.copy()
    pred[:, pos[:, 0], pos[:, 1]] = obs
    # Zero alpha is the model interface convention when the decoder is absent.
    return dict(gfsc=pred, idw=idw, observations=obs, pos=pos, hours=np.arange(615, 723),
                array_idx=np.arange(612, 720), grid_positions=mapping.GRID,
                background=bg, local_effect=np.zeros_like(bg), alpha=np.zeros_like(bg),
                local=np.zeros_like(bg), idw_power=np.asarray(2.0))


class TestMaps(unittest.TestCase):
    def test_fixed_heads_and_unclipped_maps(self):
        a = sample_maps()
        mapping.validate_maps(a, "Background")
        a["alpha"][:, 0, 1:3] = .5
        a["local"][:, 0, 1:3] = [-60., 60.]
        a["local_effect"] = a["alpha"] * a["local"]
        a["gfsc"] += a["local_effect"]
        self.assertLess(a["gfsc"].min(), 0.)
        mapping.validate_maps(a, "Regional")
        with self.assertRaises(ValueError):
            mapping.validate_maps(a, "Background")
        a["background"][:, 0, 4] += 1.
        a["gfsc"][:, 0, 4] += 1.
        mapping.validate_maps(a, "Field")
        with self.assertRaises(ValueError):
            mapping.validate_maps(a, "Regional")

    def test_reject_spatial_or_temporal_mismatches(self):
        a = sample_maps()
        for key, idx in (("idw", (35, 1, 1)), ("gfsc", (2, 0, 0)), ("hours", 3),
                         ("alpha", (30, 0, 2)), ("local_effect", (5, 2, 2))):
            with self.subTest(key=key):
                damaged = dict(a)
                damaged[key] = a[key].copy()
                damaged[key][idx] += 2
                with self.assertRaises(ValueError):
                    mapping.validate_maps(damaged, "Field")

    def test_verify_bundle_with_no_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez_compressed(folder / "fields.npz", **sample_maps())
            log = folder / "train.csv"
            log.write_text("epoch,train\n1,0.8\n2,0.6\n", encoding="utf8")
            meta = dict(pollutant="no2", head="Background", smoke=True, idw_power=2.,
                        schedule=dict(seed=42, epochs=2, best_epochs=[90]*5),
                        sha256=mapping._hash(folder/"fields.npz"), log_sha256=mapping._hash(log))
            (folder / "map.json").write_text(json.dumps(meta), encoding="utf8")
            self.assertEqual(mapping.verify(folder), meta)
            log.write_text("epoch,train\n", encoding="utf8")
            with self.assertRaises(ValueError):
                mapping.verify(folder)

    def test_validation_schedule(self):
        schedule = dict(seed=55, epochs=79, best_epochs=[66, 97, 71, 79, 83])
        mapping._validate_schedule(schedule, False)
        with self.assertRaises(ValueError):
            mapping._validate_schedule(dict(schedule, epochs=97), False)

    def test_checkpoint_recovers_exact_next_step(self):
        def engine():
            model = torch.nn.Linear(3, 1)
            loader = SimpleNamespace(generator=torch.Generator().manual_seed(31))
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=5)
            scaler = (torch.amp.GradScaler("cuda", enabled=False)
                      if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=False))
            return model, loader, opt, sch, scaler

        def step(eng):
            model, loader, opt, sch, _ = eng
            opt.zero_grad()
            # Consume loader, framework, NumPy and Python RNG streams.
            x = torch.randn(3, generator=loader.generator) + torch.rand(3)
            loss = (model(x) - np.random.rand() - random.random()).square().sum()
            loss.backward()
            opt.step()
            sch.step()
            return float(loss.detach())

        with tempfile.TemporaryDirectory() as tmp:
            log, ckpt = Path(tmp)/"train.csv", Path(tmp)/"resume.pt"
            spec = dict(schedule=dict(epochs=5))
            base = engine()
            step(base)
            log.write_bytes(b"epoch,train\n1,0.2\n")
            mapping._checkpoint(ckpt, spec, base, 1, log)
            expected = step(base)
            log.write_bytes(b"partial")
            restored = engine()
            self.assertEqual(mapping._restore(ckpt, spec, restored, log), 1)
            self.assertEqual(log.read_bytes(), b"epoch,train\n1,0.2\n")
            self.assertEqual(step(restored), expected)
            for p, q in zip(restored[0].parameters(), base[0].parameters()):
                self.assertTrue(torch.equal(p, q))


if __name__ == "__main__":
    unittest.main()

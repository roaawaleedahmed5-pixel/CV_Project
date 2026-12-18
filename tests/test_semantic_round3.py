"""Small CPU fixtures for the new heads, optimizer groups and scaling."""
import unittest

import torch

from src.semantic.model import UNet
from src.semantic.round2 import warp, optimizer_for, jitter
from src.semantic.round3 import TRIALS, trial_weights


class AdditionalTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_head_resolution(self):
        for key, size in [("E", 256), ("F", 128), ("G", 128)]:
            cfg = TRIALS[key]
            net = UNet(False, cfg["depth"], cfg.get("full_res", False)).eval()
            observed = []
            net.head.register_forward_hook(lambda _, inputs, z: observed.append(z.shape[-2:]))
            with torch.inference_mode():
                out = net(torch.randn(1, 3, 256, 256))
            self.assertEqual(observed, [(size, size)])
            self.assertEqual(out.shape, (1, 3, 256, 256))
            self.assertTrue(torch.isfinite(out).all())

    def test_learning_rate_groups(self):
        model = UNet(False, 50)
        opt, sched = optimizer_for(model, TRIALS["F"])
        a, b = opt.param_groups
        self.assertEqual(set(a["params"]), set(model.encoder.parameters()))
        self.assertFalse(set(a["params"]) & set(b["params"]))
        self.assertEqual(set(a["params"]+b["params"]), set(model.parameters()))
        for _ in range(12):
            opt.step()
            sched.step()
            self.assertAlmostEqual(b["lr"]/a["lr"], 8.)
        self.assertAlmostEqual(a["lr"], .00005*.05)

    def test_reflect_and_multiscale(self):
        mask = (torch.arange(16).expand(4,16,16) >= 8).byte()*2
        batch = torch.stack([mask*100, mask*100, mask*100, mask], -1)
        theta = torch.tensor([[[1.18,0.,.1],[0.,1.18,-.1]]]).repeat(4,1,1)
        rgb, y = warp(batch, theta, "reflection")
        self.assertTrue(torch.equal(rgb[...,0] > 100, y[...,0] > 0))
        augmented = jitter(batch, torch.Generator().manual_seed(42), True)
        self.assertEqual(set(augmented[...,3].unique().tolist()), {0, 2})
        self.assertEqual(augmented.shape, batch.shape)

    def test_border_weight(self):
        a, b = [trial_weights([50, 100, 10], TRIALS[k]) for k in ["E","G"]]
        self.assertEqual(a[:2], b[:2])
        self.assertGreater(b[2], 1)
        self.assertLess(b[2], a[2])

    def test_paired_resampling(self):
        import numpy as np
        from src.semantic.round3_report import paired_deltas, miou
        perfect = np.eye(3, dtype=np.int64)
        incorrect = np.roll(perfect, 1, axis=0)
        counts = np.stack([perfect*2, incorrect])
        self.assertAlmostEqual(miou(counts.sum(0)), .5)
        result = paired_deltas({"D": counts, "E": counts.copy()}, draws=107)
        self.assertEqual(result["E"], [0., 0.])
        result = paired_deltas({"D": incorrect[None], "F": perfect[None]}, draws=101)
        self.assertEqual(result["F"], [100., 100.])

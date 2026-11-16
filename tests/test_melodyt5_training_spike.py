"""Lightweight likelihood tests: no weights, downloads or GPU required."""
import unittest
from types import SimpleNamespace

import torch
from scripts.check_melodyt5_training import continuation_log_probs


class FakeBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = SimpleNamespace(wte=torch.nn.Embedding(128, 8))
        self.head = torch.nn.Linear(8, 128)

    def forward(self, inputs_embeds, attention_mask):
        return SimpleNamespace(logits=self.head(inputs_embeds))


class TrainingSpikeTests(unittest.TestCase):
    def test_scoring_masks_seed_bos_and_padding_and_has_gradients(self):
        base = FakeBase()
        model = SimpleNamespace(
            char_level_decoder=SimpleNamespace(base=base),
            patch_level_decoder=lambda e, em, d, dm: torch.zeros(1, d.shape[1], 8),
        )
        enc = torch.ones(1, 2, 6, dtype=torch.long)
        dec = torch.tensor([[[1, 1, 1, 1, 1, 2], [1, 65, 66, 2, 0, 0],
                             [1, 67, 2, 0, 0, 0], [1, 68, 69, 2, 0, 0]]])
        lp, count = continuation_log_probs(model, enc, dec, 2)
        self.assertEqual(int(count), 5)  # C/EOS, D/E/EOS, no seed or BOS
        self.assertTrue(torch.isfinite(lp))
        (-lp / count).backward()
        self.assertGreater(float(base.head.weight.grad.abs().sum()), 0)
        # Additional character padding must not affect the likelihood.
        padded = torch.nn.functional.pad(dec, (0, 3))
        lp2, count2 = continuation_log_probs(model, enc, padded, 2)
        torch.testing.assert_close(lp, lp2)
        self.assertEqual(int(count2), 5)

    def test_rejects_bad_boundary(self):
        with self.assertRaises(ValueError):
            continuation_log_probs(None, torch.ones(1, 2, 4), torch.ones(1, 3, 4), 0)


if __name__ == "__main__":
    unittest.main()

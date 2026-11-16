"""CPU-only checks for scoring utilities; no pretrained weights or network.

Written alongside the validation suite. Run explicitly when ready.
"""
from types import SimpleNamespace
import math
import unittest

import torch

from pocs.melodyt5.training_validation import collate, dpo_loss, sequence_logps


class TinyCharacterModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(128, 8)
        self.transformer = SimpleNamespace(wte=self.embedding)
        self.head = torch.nn.Linear(8, 128)

    def forward(self, inputs_embeds, attention_mask=None):
        # A causal toy model: every prediction sees previous characters.
        if attention_mask is not None:
            inputs_embeds = inputs_embeds * attention_mask.unsqueeze(-1)
        return SimpleNamespace(logits=self.head(inputs_embeds.cumsum(1)))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = torch.nn.Embedding(128, 8)
        self.character = TinyCharacterModel()
        self.char_level_decoder = SimpleNamespace(base=self.character)

    def patch_level_decoder(self, encoder, encoder_mask, decoder, decoder_mask):
        hidden = self.patch_embedding(decoder).sum(2)
        if decoder_mask is not None:
            hidden = hidden * decoder_mask.unsqueeze(-1)
        return hidden.cumsum(1)


def patch(text):
    chars = [1] + [ord(c) for c in text] + [2]
    return chars + [0] * (64 - len(chars))


def fixture(seed, targets):
    prefix = [patch("header"), patch(seed)]
    return {"encoder": [patch("task")], "decoder": prefix + [patch(t) for t in targets], "boundary": 2}


class ScoringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.model = TinyModel()
        self.a = fixture("C4|", ["D4|", "E4|"])
        self.b = fixture("G4|", ["A8|"])

    def test_batch_padding_and_token_counts(self):
        lp, count = sequence_logps(self.model, collate([self.a, self.b], "cpu"))
        self.assertEqual(count.tolist(), [8, 4])  # Includes bar EOS, excludes BOS/seed.
        for i, ex in enumerate((self.a, self.b)):
            single, _ = sequence_logps(self.model, collate([ex], "cpu"))
            torch.testing.assert_close(single[0], lp[i])
        padded, _ = sequence_logps(self.model, collate([self.a, self.b], "cpu", 3))
        torch.testing.assert_close(lp, padded)

    def test_future_target_does_not_affect_first_patch_but_seed_does(self):
        _, _, original = sequence_logps(self.model, collate([self.a], "cpu"), details=True)
        _, _, future = sequence_logps(self.model, collate([fixture("C4|", ["D4|", "A4|"])], "cpu"), details=True)
        _, _, other_seed = sequence_logps(self.model, collate([fixture("B4|", ["D4|", "E4|"])], "cpu"), details=True)
        torch.testing.assert_close(original[0], future[0])
        self.assertGreater(float((original[0] - other_seed[0]).abs()), 1e-5)

    def test_token_weighted_gradient_accumulation_matches_batch(self):
        lp, count = sequence_logps(self.model, collate([self.a, self.b], "cpu"))
        (-lp.sum() / count.sum()).backward()
        before = self.model.character.head.weight.grad.clone()
        self.model.zero_grad(set_to_none=True)
        for example in (self.a, self.b):
            lp_single, _ = sequence_logps(self.model, collate([example], "cpu"))
            (-lp_single.sum() / count.sum()).backward()
        torch.testing.assert_close(before, self.model.character.head.weight.grad)

    def test_dpo_sign_and_frozen_reference(self):
        chosen = torch.tensor(-20.0, requires_grad=True)
        rejected = torch.tensor(-18.0, requires_grad=True)
        loss = dpo_loss(chosen, rejected, chosen.detach(), rejected.detach())
        self.assertAlmostEqual(float(loss), math.log(2), places=6)
        loss.backward()
        self.assertLess(float(chosen.grad), 0)
        self.assertGreater(float(rejected.grad), 0)


if __name__ == "__main__":
    unittest.main()

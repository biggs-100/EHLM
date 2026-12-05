import math
import unittest

import torch

from patch_model import PatchByteLM, build_patch_corpus, train_patch_evaluate
from segmenter import entropy_segment


class PatchModelTests(unittest.TestCase):
    def test_patch_corpus_reconstructs_eval_bytes_without_atomic_ids(self):
        corpus = build_patch_corpus()

        self.assertEqual(b"".join(corpus["eval_patches"]), corpus["eval_bytes"])
        self.assertTrue(all(0 < len(patch) <= 24 for patch in corpus["eval_patches"]))

    def test_segmenter_respects_a_shorter_patch_cap(self):
        patches = entropy_segment(b"0123456789" * 10, max_patch_len=8)

        self.assertTrue(all(0 < len(patch) <= 8 for patch in patches))

    def test_segmenter_rejects_a_nonpositive_patch_cap(self):
        with self.assertRaises(ValueError):
            entropy_segment(b"abc", max_patch_len=0)

    def test_short_patch_training_reports_its_cap(self):
        result = train_patch_evaluate(
            steps=2,
            seq_len=8,
            batch_size=2,
            d_model=32,
            d_byte=16,
            d_dec=32,
            n_layer=1,
            n_head=4,
            max_patch_len=8,
            device="cpu",
        )

        self.assertEqual(result["max_patch_len"], 8)
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_forward_returns_byte_logits_for_every_decoder_position(self):
        model = PatchByteLM(d_model=32, d_byte=16, d_dec=32, n_layer=1, n_head=4)
        context = torch.randint(0, 256, (2, 3, 24))
        context_mask = torch.ones((2, 3, 24), dtype=torch.bool)
        decoder_inputs = torch.full((2, 3, 25), 256, dtype=torch.long)

        logits = model(context, context_mask, decoder_inputs)

        self.assertEqual(tuple(logits.shape), (2, 3, 25, 257))

    def test_two_training_steps_return_finite_bits_per_byte(self):
        result = train_patch_evaluate(
            steps=2,
            seq_len=8,
            batch_size=2,
            d_model=32,
            d_byte=16,
            d_dec=32,
            n_layer=1,
            n_head=4,
            device="cpu",
        )

        self.assertTrue(math.isfinite(result["bits_per_byte"]))
        self.assertGreater(result["parameters"], 0)


if __name__ == "__main__":
    unittest.main()

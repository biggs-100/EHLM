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

    def test_transformer_decoder_training_reports_its_kind(self):
        result = train_patch_evaluate(
            steps=2,
            seq_len=8,
            batch_size=2,
            d_model=32,
            d_byte=16,
            d_dec=32,
            n_layer=1,
            n_head=4,
            decoder_type="transformer",
            device="cpu",
        )

        self.assertEqual(result["decoder_type"], "transformer")
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_transformer_decoder_output_depends_on_context_condition(self):
        model = PatchByteLM(
            d_model=32, d_byte=16, d_dec=32, n_layer=1, n_head=4,
            decoder_type="transformer",
        )
        decoder_inputs = torch.full((1, 1, 25), 256, dtype=torch.long)
        context_a = torch.full((1, 1, 24), ord("a"), dtype=torch.long)
        context_b = torch.full((1, 1, 24), ord("z"), dtype=torch.long)
        mask = torch.ones((1, 1, 24), dtype=torch.bool)

        logits_a = model(context_a, mask, decoder_inputs)
        logits_b = model(context_b, mask, decoder_inputs)

        self.assertFalse(torch.allclose(logits_a, logits_b))

    def test_transformer_decoder_is_causal_over_byte_positions(self):
        model = PatchByteLM(
            d_model=32, d_byte=16, d_dec=32, n_layer=1, n_head=4,
            decoder_type="transformer",
        )
        model.eval()
        context = torch.randint(0, 256, (1, 1, 24))
        mask = torch.ones((1, 1, 24), dtype=torch.bool)
        first = torch.full((1, 1, 25), 256, dtype=torch.long)
        second = first.clone()
        second[0, 0, -1] = ord("x")

        with torch.no_grad():
            logits_first = model(context, mask, first)
            logits_second = model(context, mask, second)

        self.assertTrue(torch.allclose(logits_first[:, :, 0], logits_second[:, :, 0]))

    def test_patch_model_rejects_an_unknown_decoder_type(self):
        with self.assertRaises(ValueError):
            PatchByteLM(decoder_type="lstm")

    def test_encode_patches_pools_bytes_into_one_vector_per_patch(self):
        model = PatchByteLM(d_model=32, d_byte=16, d_dec=32, n_layer=1, n_head=4)
        context = torch.randint(0, 256, (2, 3, 24))
        mask = torch.ones((2, 3, 24), dtype=torch.bool)

        vectors = model.encode_patches(context, mask)

        self.assertEqual(tuple(vectors.shape), (2, 3, 32))

    def test_autoencoder_pretraining_is_reported_in_the_result(self):
        result = train_patch_evaluate(
            steps=2,
            pretrain_steps=2,
            seq_len=8,
            batch_size=2,
            d_model=32,
            d_byte=16,
            d_dec=32,
            n_layer=1,
            n_head=4,
            device="cpu",
        )

        self.assertEqual(result["pretrain_steps"], 2)
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_real_patch_corpus_reconstructs_eval_bytes(self):
        corpus = build_patch_corpus(corpus_source="real")

        self.assertEqual(b"".join(corpus["eval_patches"]), corpus["eval_bytes"])
        if len(corpus["eval_bytes"]) <= 10000:
            self.skipTest("real corpus not present in this checkout")
        self.assertGreater(len(corpus["eval_bytes"]), 10000)

    def test_unknown_corpus_source_is_rejected(self):
        with self.assertRaises(ValueError):
            build_patch_corpus(corpus_source="bogus")

    def test_trainer_reports_the_real_corpus_source(self):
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
            corpus_source="real",
        )

        self.assertEqual(result["corpus_source"], "real")
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_cross_pooling_training_reports_its_kind(self):
        result = train_patch_evaluate(
            steps=2,
            seq_len=8,
            batch_size=2,
            d_model=32,
            d_byte=16,
            d_dec=32,
            n_layer=1,
            n_head=4,
            encoder_pooling="cross",
            device="cpu",
        )

        self.assertEqual(result["encoder_pooling"], "cross")
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_patch_model_rejects_an_unknown_pooling_kind(self):
        with self.assertRaises(ValueError):
            PatchByteLM(encoder_pooling="max")

    def test_trainer_reports_a_capped_real_corpus(self):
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
            corpus_source="real",
            corpus_cap=4096,
        )

        self.assertEqual(result["corpus_cap"], 4096)
        self.assertEqual(result["eval_bytes"], 2048)

    def test_delta_trunk_forward_preserves_logit_shape(self):
        model = PatchByteLM(
            d_model=32, d_byte=16, d_dec=32, n_layer=1, n_head=4,
            trunk_type="delta_int8",
        )
        context = torch.randint(0, 256, (2, 3, 24))
        mask = torch.ones((2, 3, 24), dtype=torch.bool)
        decoder_inputs = torch.full((2, 3, 25), 256, dtype=torch.long)

        logits = model(context, mask, decoder_inputs)

        self.assertEqual(tuple(logits.shape), (2, 3, 25, 257))

    def test_delta_trunk_training_reports_its_kind(self):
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
            trunk_type="delta_int8",
        )

        self.assertEqual(result["trunk_type"], "delta_int8")
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_delta_trunk_exact_slots_training_reports_slot_count(self):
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
            trunk_type="delta_int8",
            exact_slots=4,
        )

        self.assertEqual(result["exact_slots"], 4)
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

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

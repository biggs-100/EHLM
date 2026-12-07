import math
import unittest

import torch

from tiny_lm import TinyCausalLM, build_unit_corpus, lr_at_step, train_and_evaluate


class TinyLMTests(unittest.TestCase):
    def test_patch_units_reconstruct_the_eval_bytes_exactly(self):
        corpus = build_unit_corpus("patch")

        rebuilt = b"".join(
            corpus["id_to_unit"][unit_id] for unit_id in corpus["eval_ids"]
        )

        self.assertEqual(rebuilt, corpus["eval_bytes"])

    def test_bpe_units_reconstruct_the_eval_bytes_exactly(self):
        corpus = build_unit_corpus("bpe")

        rebuilt = b"".join(
            corpus["id_to_unit"][unit_id] for unit_id in corpus["eval_ids"]
        )

        self.assertEqual(rebuilt, corpus["eval_bytes"])

    def test_model_forward_returns_one_logit_row_per_input_position(self):
        model = TinyCausalLM(vocab_size=50, d_model=32, n_layer=1, n_head=4)
        inputs = torch.randint(0, 50, (2, 8))

        logits = model(inputs)

        self.assertEqual(tuple(logits.shape), (2, 8, 50))

    def test_learning_rate_warms_up_then_decays_without_reaching_zero(self):
        peak = 1e-3

        self.assertLess(lr_at_step(0, 100, peak, 10), peak)
        self.assertAlmostEqual(lr_at_step(10, 100, peak, 10), peak)
        self.assertGreater(lr_at_step(50, 100, peak, 10), lr_at_step(100, 100, peak, 10))
        self.assertGreater(lr_at_step(100, 100, peak, 10), 0.0)

    def test_eval_cadence_records_trace_points_during_training(self):
        result = train_and_evaluate(
            "patch",
            steps=4,
            eval_every=2,
            seq_len=16,
            batch_size=2,
            d_model=32,
            n_layer=1,
            n_head=4,
            device="cpu",
        )

        self.assertEqual([point["step"] for point in result["eval_trace"]], [0, 2, 4])
        self.assertTrue(
            all(math.isfinite(point["bits_per_byte"]) for point in result["eval_trace"])
        )

    def test_real_patch_units_reconstruct_the_eval_bytes_exactly(self):
        corpus = build_unit_corpus("patch", corpus_source="real")

        rebuilt = b"".join(
            corpus["id_to_unit"][unit_id] for unit_id in corpus["eval_ids"]
        )

        self.assertEqual(rebuilt, corpus["eval_bytes"])
        if len(corpus["eval_bytes"]) <= 10000:
            self.skipTest("real corpus not present in this checkout")
        self.assertGreater(len(corpus["eval_bytes"]), 10000)

    def test_unknown_corpus_source_is_rejected(self):
        with self.assertRaises(ValueError):
            build_unit_corpus("patch", corpus_source="bogus")

    def test_trainer_reports_the_real_corpus_source(self):
        result = train_and_evaluate(
            "patch",
            steps=2,
            seq_len=16,
            batch_size=2,
            d_model=32,
            n_layer=1,
            n_head=4,
            device="cpu",
            corpus_source="real",
        )

        self.assertEqual(result["corpus_source"], "real")
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_trainer_reports_a_capped_real_corpus(self):
        result = train_and_evaluate(
            "patch",
            steps=2,
            seq_len=16,
            batch_size=2,
            d_model=32,
            n_layer=1,
            n_head=4,
            device="cpu",
            corpus_source="real",
            corpus_cap=4096,
        )

        self.assertEqual(result["corpus_cap"], 4096)
        self.assertEqual(result["eval_bytes"], 2048)

    def test_delta_trunk_model_forward_preserves_logit_shape(self):
        model = TinyCausalLM(
            vocab_size=50, d_model=32, n_layer=1, n_head=4, trunk_type="delta_int8"
        )
        inputs = torch.randint(0, 50, (2, 8))

        logits = model(inputs)

        self.assertEqual(tuple(logits.shape), (2, 8, 50))

    def test_delta_trunk_training_reports_its_kind(self):
        result = train_and_evaluate(
            "bpe",
            steps=2,
            seq_len=16,
            batch_size=2,
            d_model=32,
            n_layer=1,
            n_head=4,
            device="cpu",
            trunk_type="delta_int8",
        )

        self.assertEqual(result["trunk_type"], "delta_int8")
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_delta_trunk_is_causal_over_future_tokens(self):
        model = TinyCausalLM(
            vocab_size=50, d_model=32, n_layer=1, n_head=4, trunk_type="delta_int8"
        )
        model.eval()
        first = torch.randint(0, 50, (1, 80))
        second = first.clone()
        second[0, -1] = (second[0, -1] + 1) % 50

        with torch.no_grad():
            logits_first = model(first)
            logits_second = model(second)

        self.assertTrue(
            torch.allclose(logits_first[:, :-1], logits_second[:, :-1], atol=1e-5)
        )

    def test_delta_trunk_forwards_expanded_dim_to_its_mixers(self):
        model = TinyCausalLM(
            vocab_size=50,
            d_model=32,
            n_layer=2,
            n_head=4,
            trunk_type="delta_int8",
            expanded_dim=128,
        )

        self.assertTrue(
            all(mixer.expanded_dim == 128 for mixer in model.delta_mixers)
        )

    def test_delta_trunk_forwards_slot_quantization_to_its_mixers(self):
        model = TinyCausalLM(
            vocab_size=50,
            d_model=32,
            n_layer=2,
            n_head=4,
            trunk_type="delta_int8",
            exact_slots=4,
            slot_quantization="int8",
        )

        self.assertTrue(
            all(
                mixer.slot_quantization == "int8"
                for mixer in model.delta_mixers
            )
        )

    def test_delta_trunk_exact_slots_training_reports_slot_count(self):
        result = train_and_evaluate(
            "bpe",
            steps=2,
            seq_len=16,
            batch_size=2,
            d_model=32,
            n_layer=1,
            n_head=4,
            device="cpu",
            trunk_type="delta_int8",
            exact_slots=4,
        )

        self.assertEqual(result["exact_slots"], 4)
        self.assertTrue(math.isfinite(result["bits_per_byte"]))

    def test_two_training_steps_return_finite_bits_per_byte(self):
        result = train_and_evaluate(
            "patch",
            steps=2,
            seq_len=16,
            batch_size=2,
            d_model=32,
            n_layer=1,
            n_head=4,
            device="cpu",
        )

        self.assertTrue(math.isfinite(result["bits_per_byte"]))
        self.assertTrue(math.isfinite(result["train_seconds"]))
        self.assertGreaterEqual(result["train_seconds"], 0)
        self.assertGreater(result["parameters"], 0)
        self.assertGreater(result["vocab_size"], 0)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from assoc_bench import _delta_int8_outputs, run_bench, state_bytes


class AssocBenchTests(unittest.TestCase):
    def test_full_attention_recovers_every_association_at_small_n(self):
        rows = {row["n"]: row for row in run_bench(ns=(32,), trials=3, seed=1)}

        self.assertEqual(rows[32]["attention_full"], 1.0)

    def test_delta_state_bytes_match_the_attention_budget(self):
        self.assertEqual(state_bytes(delta_dim=64), 64 * 64 * 4)
        self.assertEqual(state_bytes(attention_pairs=32, dim=64), 32 * 128 * 4)

    def test_hybrid_beats_budgeted_attention_at_128_associations(self):
        rows = {row["n"]: row for row in run_bench(ns=(128,), trials=3, seed=1)}

        self.assertGreaterEqual(rows[128]["hybrid"], rows[128]["attention_budget"])
        self.assertGreaterEqual(rows[128]["hybrid"], 0.0)
        self.assertLessEqual(rows[128]["hybrid"], 1.0)

    def test_delta_int8_beats_float_delta_at_256_associations(self):
        rows = {row["n"]: row for row in run_bench(ns=(256,), trials=3, seed=1)}

        self.assertGreater(rows[256]["delta_int8"], rows[256]["delta"])

    def test_topk_int8_beats_float_delta_at_256_associations(self):
        rows = {row["n"]: row for row in run_bench(ns=(256,), trials=3, seed=1)}

        self.assertGreater(rows[256]["delta_int8"], 0.6)
        self.assertGreater(rows[256]["delta_int8"], rows[256]["delta"])

    def test_delta_int8_rejects_unknown_expansion_and_scale(self):
        keys = np.eye(4, dtype=np.float64)
        values = np.eye(4, dtype=np.float64)
        rng = np.random.default_rng(0)

        with self.assertRaises(ValueError):
            _delta_int8_outputs(keys, values, keys, rng, expansion="bogus")
        with self.assertRaises(ValueError):
            _delta_int8_outputs(keys, values, keys, rng, scale_mode="bogus")

    def test_delta_int8_rejects_a_nonpositive_topk(self):
        keys = np.eye(4, dtype=np.float64)

        with self.assertRaises(ValueError):
            _delta_int8_outputs(keys, keys, keys, np.random.default_rng(0), topk=0)

    def test_budgeted_attention_never_beats_full_attention(self):
        rows = {row["n"]: row for row in run_bench(ns=(128,), trials=3, seed=1)}

        self.assertLessEqual(rows[128]["attention_budget"], rows[128]["attention_full"])
        self.assertGreaterEqual(rows[128]["delta"], 0.0)
        self.assertLessEqual(rows[128]["delta"], 1.0)


if __name__ == "__main__":
    unittest.main()

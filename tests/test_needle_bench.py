import unittest

from needle_bench import QUERY_TOKEN, make_sequences, train_needle_model


class NeedleBenchTests(unittest.TestCase):
    def test_sequences_place_the_answer_only_after_the_query(self):
        inputs, targets, query_pos = make_sequences(4, seq_len=64, seed=7)

        self.assertEqual(tuple(inputs.shape), (4, 64))
        self.assertTrue((inputs[:, query_pos] == QUERY_TOKEN).all())
        supervised = targets != -100
        self.assertTrue((supervised.sum(dim=1) == 1).all())
        for row in range(4):
            position = int(supervised[row].nonzero()[0])
            self.assertEqual(position, query_pos)

    def test_short_training_returns_accuracy_in_range(self):
        result = train_needle_model(
            "delta_int8",
            exact_slots=4,
            steps=2,
            batch_size=4,
            seq_len=64,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertEqual(result["trunk_type"], "delta_int8")
        self.assertEqual(result["exact_slots"], 4)
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()

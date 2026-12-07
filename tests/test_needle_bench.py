import unittest

from needle_bench import (
    QUERY_TOKEN,
    make_sequences,
    summarize_curriculum_seeds,
    train_needle_curriculum,
    train_needle_curriculum_across_seeds,
    train_needle_model,
)


class NeedleBenchTests(unittest.TestCase):
    def test_sequences_place_answers_only_after_queries(self):
        inputs, targets, query_positions = make_sequences(4, seq_len=64, seed=7)

        self.assertEqual(tuple(inputs.shape), (4, 64))
        self.assertEqual(len(query_positions), 4)
        supervised = targets != -100
        self.assertTrue((supervised.sum(dim=1) == 4).all())
        for row in range(4):
            for position in supervised[row].nonzero().flatten().tolist():
                self.assertIn(position, query_positions)

    def test_sequences_never_overwrite_a_needle_value(self):
        inputs, _targets, _positions = make_sequences(16, seq_len=64, seed=3)

        for row in inputs[:, :32]:
            key_positions = (row >= 60).nonzero().flatten().tolist()
            self.assertEqual(len(key_positions), 4)
            for position in key_positions:
                self.assertLess(int(row[position + 1]), 50)

    def test_repeated_queries_supervise_each_needle_four_times(self):
        inputs, targets, query_positions = make_sequences(
            4, seq_len=128, seed=5, needles=4, repeats=4
        )

        self.assertEqual(len(query_positions), 16)
        self.assertTrue(((targets != -100).sum(dim=1) == 16).all())

    def test_make_sequences_rejects_invalid_needle_counts(self):
        with self.assertRaises(ValueError):
            make_sequences(1, seq_len=64, needles=0)
        with self.assertRaises(ValueError):
            make_sequences(1, seq_len=64, needles=5)

    def test_curriculum_returns_one_accuracy_per_stage(self):
        result = train_needle_curriculum(
            "delta_int8",
            exact_slots=4,
            seq_lens=(32, 64),
            steps_per_stage=2,
            batch_size=4,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertEqual(
            [stage["seq_len"] for stage in result["stages"]], [32, 64]
        )
        self.assertTrue(
            all(0.0 <= stage["accuracy"] <= 1.0 for stage in result["stages"])
        )

    def test_soft_curriculum_reports_soft_configuration(self):
        result = train_needle_curriculum(
            "delta_int8",
            exact_slots=4,
            soft_slots=True,
            slot_blend=0.5,
            delta_chunk_size=8,
            seq_lens=(32, 64),
            steps_per_stage=2,
            batch_size=4,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertTrue(result["soft_slots"])
        self.assertEqual(result["slot_blend"], 0.5)
        self.assertEqual(result["delta_chunk_size"], 8)
        self.assertTrue(
            all(0.0 <= stage["accuracy"] <= 1.0 for stage in result["stages"])
        )

    def test_curriculum_seed_summary_reports_mean_and_range(self):
        summary = summarize_curriculum_seeds(
            [
                {
                    "stages": [
                        {"seq_len": 32, "accuracy": 0.2},
                        {"seq_len": 64, "accuracy": 0.4},
                    ]
                },
                {
                    "stages": [
                        {"seq_len": 32, "accuracy": 0.4},
                        {"seq_len": 64, "accuracy": 0.6},
                    ]
                },
            ]
        )

        self.assertEqual([stage["seq_len"] for stage in summary], [32, 64])
        self.assertEqual(summary[0]["accuracies"], [0.2, 0.4])
        self.assertEqual(summary[1]["accuracies"], [0.4, 0.6])
        self.assertAlmostEqual(summary[0]["accuracy_mean"], 0.3)
        self.assertAlmostEqual(summary[0]["accuracy_min"], 0.2)
        self.assertAlmostEqual(summary[0]["accuracy_max"], 0.4)
        self.assertAlmostEqual(summary[1]["accuracy_mean"], 0.5)
        self.assertAlmostEqual(summary[1]["accuracy_min"], 0.4)
        self.assertAlmostEqual(summary[1]["accuracy_max"], 0.6)

    def test_curriculum_seed_summary_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            summarize_curriculum_seeds([])
        with self.assertRaises(ValueError):
            summarize_curriculum_seeds(
                [
                    {"stages": [{"seq_len": 32, "accuracy": 0.2}]},
                    {
                        "stages": [
                            {"seq_len": 32, "accuracy": 0.4},
                            {"seq_len": 64, "accuracy": 0.6},
                        ]
                    },
                ]
            )

    def test_across_seeds_returns_one_summary_per_stage(self):
        result = train_needle_curriculum_across_seeds(
            seeds=(1, 2),
            trunk_type="delta_int8",
            exact_slots=4,
            seq_lens=(32, 64),
            steps_per_stage=2,
            batch_size=4,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertEqual(result["seeds"], [1, 2])
        self.assertEqual(
            [stage["seq_len"] for stage in result["stages"]], [32, 64]
        )
        for stage in result["stages"]:
            self.assertEqual(len(stage["accuracies"]), len(result["seeds"]))
            self.assertEqual(
                set(stage["accuracies"]),
                {stage["accuracy_min"], stage["accuracy_max"]},
            )
            self.assertLessEqual(stage["accuracy_min"], stage["accuracy_mean"])
            self.assertLessEqual(stage["accuracy_mean"], stage["accuracy_max"])

    def test_curriculum_reports_expanded_dim(self):
        result = train_needle_curriculum(
            "delta_int8",
            exact_slots=4,
            expanded_dim=64,
            seq_lens=(32,),
            steps_per_stage=2,
            batch_size=4,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertEqual(result["expanded_dim"], 64)

    def test_int8_slot_curriculum_reports_storage(self):
        result = train_needle_curriculum(
            "delta_int8",
            exact_slots=4,
            soft_slots=True,
            slot_quantization="int8",
            seq_lens=(32, 64),
            steps_per_stage=2,
            batch_size=4,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertEqual(result["slot_quantization"], "int8")
        self.assertTrue(
            all(0.0 <= stage["accuracy"] <= 1.0 for stage in result["stages"])
        )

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

    def test_soft_slot_training_reports_soft_configuration(self):
        result = train_needle_model(
            "delta_int8",
            exact_slots=4,
            soft_slots=True,
            slot_blend=0.5,
            delta_chunk_size=8,
            steps=2,
            batch_size=4,
            seq_len=64,
            d_model=32,
            n_layer=1,
            device="cpu",
        )

        self.assertTrue(result["soft_slots"])
        self.assertEqual(result["slot_blend"], 0.5)
        self.assertEqual(result["delta_chunk_size"], 8)
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()

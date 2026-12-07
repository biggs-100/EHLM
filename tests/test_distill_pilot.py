import os
import tempfile
import unittest

import torch

from distill_pilot import build_student, save_checkpoint_atomic, topk_distillation_loss


class DistillPilotTests(unittest.TestCase):
    def test_build_student_scales_embedding_inits_and_ties_head(self):
        student = build_student(vocab_size=1000, d_model=32, n_layer=1)

        self.assertLess(float(student.token_embedding.weight.std()), 0.05)
        self.assertLess(float(student.position_embedding.weight.std()), 0.05)
        self.assertIs(student.lm_head.weight, student.token_embedding.weight)

    def test_build_student_can_build_transformer_control(self):
        student = build_student(
            vocab_size=1000, d_model=32, n_layer=1, trunk_type="transformer"
        )

        self.assertEqual(len(student.delta_mixers), 0)
        self.assertIsNotNone(student.encoder)
        self.assertIs(student.lm_head.weight, student.token_embedding.weight)

    def test_topk_loss_is_zero_for_identical_logits(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 20)

        loss = topk_distillation_loss(logits, logits.clone(), topk=5)

        self.assertAlmostEqual(float(loss.item()), 0.0, places=5)

    def test_checkpoint_save_is_atomic_and_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pt")

            save_checkpoint_atomic(path, {"step": 3})

            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))
            self.assertEqual(
                torch.load(path, weights_only=True)["step"], 3
            )

    def test_topk_loss_rejects_nonpositive_temperature(self):
        logits = torch.randn(1, 2, 10)

        with self.assertRaises(ValueError):
            topk_distillation_loss(logits, logits, temperature=0.0)


if __name__ == "__main__":
    unittest.main()

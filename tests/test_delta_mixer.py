import unittest

import torch

from delta_mixer import TopKInt8DeltaMixer


class DeltaMixerTests(unittest.TestCase):
    def test_forward_preserves_batch_time_and_model_shape(self):
        mixer = TopKInt8DeltaMixer(d_model=32, expanded_dim=255, topk=8)
        inputs = torch.randn(2, 9, 32)

        outputs = mixer(inputs)

        self.assertEqual(tuple(outputs.shape), (2, 9, 32))

    def test_future_inputs_do_not_change_past_outputs(self):
        mixer = TopKInt8DeltaMixer(d_model=32, expanded_dim=255, topk=8)
        mixer.eval()
        first = torch.randn(1, 6, 32)
        second = first.clone()
        second[:, -1] = torch.randn(32) * 10

        with torch.no_grad():
            outputs_first = mixer(first)
            outputs_second = mixer(second)

        self.assertTrue(torch.allclose(outputs_first[:, :-1], outputs_second[:, :-1]))

    def test_gradient_reaches_the_key_projection(self):
        mixer = TopKInt8DeltaMixer(d_model=32, expanded_dim=255, topk=8)
        outputs = mixer(torch.randn(2, 5, 32))

        outputs.sum().backward()

        gradient = mixer.k_proj.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_chunked_matches_sequential_without_state_quantization(self):
        mixer = TopKInt8DeltaMixer(
            d_model=32, expanded_dim=255, topk=8, quantize_state=False
        )
        mixer.eval()
        inputs = torch.randn(2, 37, 32)

        with torch.no_grad():
            sequential = mixer(inputs)
            chunked = mixer.forward_chunked(inputs, chunk_size=16)

        self.assertTrue(torch.allclose(chunked, sequential, atol=1e-4, rtol=1e-4))

    def test_chunked_quantized_forward_preserves_shape(self):
        mixer = TopKInt8DeltaMixer(d_model=32, expanded_dim=255, topk=8)
        inputs = torch.randn(2, 37, 32)

        outputs = mixer.forward_chunked(inputs, chunk_size=16)

        self.assertEqual(tuple(outputs.shape), (2, 37, 32))

    def test_chunked_default_chunk_size_preserves_shape(self):
        mixer = TopKInt8DeltaMixer(d_model=32, expanded_dim=255, topk=8)
        inputs = torch.randn(1, 40, 32)

        outputs = mixer.forward_chunked(inputs)

        self.assertEqual(tuple(outputs.shape), (1, 40, 32))

    def _identity_mixer(
        self, exact_slots: int, **mixer_kwargs
    ) -> TopKInt8DeltaMixer:
        mixer = TopKInt8DeltaMixer(
            d_model=32,
            expanded_dim=255,
            topk=8,
            quantize_state=False,
            exact_slots=exact_slots,
            **mixer_kwargs,
        )
        with torch.no_grad():
            for projection in (
                mixer.q_proj,
                mixer.k_proj,
                mixer.v_proj,
                mixer.o_proj,
            ):
                projection.weight.copy_(torch.eye(32))
        mixer.eval()
        return mixer

    def test_exact_slots_recall_a_needle_after_fillers(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        fillers = torch.randn(16, 32) * 0.01
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), fillers, needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            outputs = mixer(inputs)

        self.assertTrue(torch.allclose(outputs[0, -1], needle_value, atol=1e-4))

    def test_chunked_exact_slots_recall_a_needle_across_chunks(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        fillers = torch.randn(16, 32) * 0.01
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), fillers, needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            outputs = mixer.forward_chunked(inputs, chunk_size=8)

        self.assertTrue(torch.allclose(outputs[0, -1], needle_value, atol=1e-4))

    def test_slot_stats_count_queries_and_hits(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            mixer(inputs)

        self.assertGreater(mixer.slot_queries, 0)
        self.assertGreaterEqual(mixer.slot_hits, 1)
        self.assertGreaterEqual(mixer.slot_admissions, 1)

    def test_slot_stats_track_best_similarity_distribution(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            mixer(inputs)

        self.assertGreater(mixer.slot_sim_count, 0)
        self.assertAlmostEqual(mixer.slot_sim_max, 1.0, places=4)
        self.assertEqual(sum(mixer.slot_sim_histogram), mixer.slot_sim_count)
        self.assertGreaterEqual(mixer.slot_sim_histogram[9], 1)

        mixer.reset_slot_stats()

        self.assertEqual(mixer.slot_sim_count, 0)
        self.assertEqual(mixer.slot_sim_histogram, [0] * 10)

    def test_sequential_slot_positions_remember_admitted_value_positions(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        fillers = torch.randn(2, 32) * 0.01
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), fillers]
        ).unsqueeze(0)

        with torch.no_grad():
            mixer(inputs)

        self.assertIn(1, mixer.last_slot_positions[0].tolist())

    def test_chunked_slot_positions_remember_admitted_value_positions(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        fillers = torch.randn(2, 32) * 0.01
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), fillers]
        ).unsqueeze(0)

        with torch.no_grad():
            mixer.forward_chunked(inputs, chunk_size=2)

        self.assertIn(1, mixer.last_slot_positions[0].tolist())

    def test_sequential_chosen_positions_remember_the_selected_slot(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        filler = torch.randn(32) * 0.01
        inputs = torch.cat(
            [
                needle_key.unsqueeze(0),
                needle_value.unsqueeze(0),
                filler.unsqueeze(0),
                needle_key.unsqueeze(0),
            ]
        ).unsqueeze(0)

        with torch.no_grad():
            mixer(inputs)

        self.assertEqual(int(mixer.last_chosen_positions[0, 3].item()), 1)

    def test_chunked_chosen_positions_remember_the_selected_slot(self):
        mixer = self._identity_mixer(exact_slots=4)
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        filler = torch.randn(32) * 0.01
        inputs = torch.cat(
            [
                needle_key.unsqueeze(0),
                needle_value.unsqueeze(0),
                filler.unsqueeze(0),
                needle_key.unsqueeze(0),
            ]
        ).unsqueeze(0)

        with torch.no_grad():
            mixer.forward_chunked(inputs, chunk_size=2)

        self.assertEqual(int(mixer.last_chosen_positions[0, 3].item()), 1)

    def test_soft_slots_blend_weighted_values_into_sequential_output(self):
        mixer = self._identity_mixer(
            exact_slots=4, soft_slots=True, slot_blend=1.0
        )
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            outputs = mixer(inputs)

        self.assertTrue(torch.allclose(outputs[0, -1], needle_value, atol=1e-4))

    def test_soft_slots_blend_weighted_values_into_chunked_output(self):
        mixer = self._identity_mixer(
            exact_slots=4, soft_slots=True, slot_blend=1.0
        )
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        filler = torch.randn(32) * 0.01
        inputs = torch.cat(
            [
                needle_key.unsqueeze(0),
                needle_value.unsqueeze(0),
                filler.unsqueeze(0),
                needle_key.unsqueeze(0),
            ]
        ).unsqueeze(0)

        with torch.no_grad():
            outputs = mixer.forward_chunked(inputs, chunk_size=2)

        self.assertTrue(torch.allclose(outputs[0, -1], needle_value, atol=1e-4))

    def test_int8_slot_storage_still_recalls_a_needle(self):
        mixer = self._identity_mixer(exact_slots=4, slot_quantization="int8")
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        fillers = torch.randn(16, 32) * 0.01
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), fillers, needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            outputs = mixer(inputs)

        self.assertTrue(torch.allclose(outputs[0, -1], needle_value, atol=0.1))

    def test_chunked_int8_slot_storage_still_recalls_a_needle(self):
        mixer = self._identity_mixer(exact_slots=4, slot_quantization="int8")
        torch.manual_seed(0)
        needle_key = torch.randn(32)
        needle_value = torch.randn(32)
        fillers = torch.randn(16, 32) * 0.01
        inputs = torch.cat(
            [needle_key.unsqueeze(0), needle_value.unsqueeze(0), fillers, needle_key.unsqueeze(0)]
        ).unsqueeze(0)

        with torch.no_grad():
            outputs = mixer.forward_chunked(inputs, chunk_size=8)

        self.assertTrue(torch.allclose(outputs[0, -1], needle_value, atol=0.1))

    def test_invalid_slot_quantization_is_rejected(self):
        with self.assertRaises(ValueError):
            TopKInt8DeltaMixer(d_model=32, slot_quantization="int4")

    def test_invalid_soft_slot_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            TopKInt8DeltaMixer(d_model=32, soft_slots=True, slot_temperature=0.0)
        with self.assertRaises(ValueError):
            TopKInt8DeltaMixer(d_model=32, soft_slots=True, slot_blend=1.5)

    def test_nonpositive_topk_is_rejected(self):
        with self.assertRaises(ValueError):
            TopKInt8DeltaMixer(d_model=32, expanded_dim=255, topk=0)


if __name__ == "__main__":
    unittest.main()

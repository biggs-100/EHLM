import unittest

from segmenter import best_threshold_configuration, entropy_segment, measure_samples


class SegmenterTests(unittest.TestCase):
    def test_reconstruction_preserves_accented_bytes_without_loss(self):
        data = "Acción en español y código 🚀\n".encode("utf-8")

        patches = entropy_segment(data)

        self.assertEqual(b"".join(patches), data)

    def test_empty_input_produces_no_patches(self):
        self.assertEqual(entropy_segment(b""), [])

    def test_patch_never_exceeds_the_physical_length_cap(self):
        data = b'{"clave": "valor", "numero": 123456}\n' * 50

        patches = entropy_segment(data)

        self.assertTrue(patches)
        self.assertTrue(all(0 < len(patch) <= 24 for patch in patches))

    def test_unreachable_thresholds_fall_back_to_max_length_chunks(self):
        data = b"0123456789" * 10

        patches = entropy_segment(
            data, abs_threshold=999.0, rel_threshold=999.0
        )

        self.assertEqual([len(patch) for patch in patches], [24, 24, 24, 24, 4])

    def test_best_threshold_configuration_beats_bpe_on_every_sample(self):
        _abs_threshold, _rel_threshold, report = best_threshold_configuration()

        for metrics in report.values():
            self.assertGreater(
                metrics["bytes_per_patch"], metrics["bytes_per_bpe_token"]
            )

    def test_report_covers_spanish_code_and_json_with_exact_reconstruction(self):
        report = measure_samples()

        self.assertEqual(set(report), {"spanish", "code", "json"})
        for metrics in report.values():
            self.assertTrue(metrics["reconstructed"])
            self.assertGreater(metrics["bytes_per_patch"], 0)
            self.assertGreater(metrics["bytes_per_bpe_token"], 0)


if __name__ == "__main__":
    unittest.main()

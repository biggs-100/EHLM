import unittest

from segmenter import entropy_segment, measure_samples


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

    def test_report_covers_spanish_code_and_json_with_exact_reconstruction(self):
        report = measure_samples()

        self.assertEqual(set(report), {"spanish", "code", "json"})
        for metrics in report.values():
            self.assertTrue(metrics["reconstructed"])
            self.assertGreater(metrics["bytes_per_patch"], 0)
            self.assertGreater(metrics["bytes_per_bpe_token"], 0)


if __name__ == "__main__":
    unittest.main()

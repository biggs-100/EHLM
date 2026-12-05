import tempfile
import unittest
from pathlib import Path

from real_corpus import _read_capped, load_real_samples, measure_real_samples


class RealCorpusTests(unittest.TestCase):
    def test_real_samples_cover_spanish_code_and_json(self):
        samples = load_real_samples(cap_bytes=4096)

        self.assertEqual(set(samples), {"spanish", "code", "json"})
        for data in samples.values():
            self.assertGreater(len(data), 1000)
        self.assertIn(b"def ", samples["code"])

    def test_read_capped_never_reads_more_than_the_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "big.txt"
            path.write_bytes(b"x" * 10000)

            data = _read_capped([path], 4096)

        self.assertEqual(len(data), 4096)

    def test_real_measurement_reconstructs_every_sample(self):
        report = measure_real_samples(cap_bytes=4096)

        for metrics in report.values():
            self.assertTrue(metrics["reconstructed"])
            self.assertGreater(metrics["bytes_per_patch"], 0)
            self.assertGreater(metrics["bytes_per_bpe_token"], 0)


if __name__ == "__main__":
    unittest.main()

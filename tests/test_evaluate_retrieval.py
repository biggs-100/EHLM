import unittest

from evaluate_retrieval import CASES, normalize_text, score_answer


class EvaluateRetrievalTests(unittest.TestCase):
    def test_normalize_text_strips_accents_and_case(self):
        self.assertEqual(normalize_text("Árbol ÚTIL"), "arbol util")

    def test_score_answer_requires_every_expected_term(self):
        self.assertTrue(score_answer("Velar las ARMAS en la venta", ["vela", "armas"]))
        self.assertFalse(score_answer("Velar las armas", ["vela", "venta"]))

    def test_cases_cover_spanish_and_code(self):
        sources = {case["source"] for case in CASES}

        self.assertIn("spanish", sources)
        self.assertIn("code", sources)
        self.assertGreaterEqual(len(CASES), 4)


if __name__ == "__main__":
    unittest.main()

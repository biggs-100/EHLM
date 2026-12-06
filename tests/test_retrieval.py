import unittest
from collections import Counter

from retrieval import BM25Index, build_heading_chunks, group_patches


class RetrievalTests(unittest.TestCase):
    def test_bm25_ranks_the_relevant_spanish_chunk_first(self):
        index = BM25Index(
            [
                "La caché KV crece con el contexto del modelo.",
                "El desayuno incluye café con leche y tostadas.",
                "La memoria del proceso se mide en bytes.",
            ]
        )

        results = index.search("caché KV contexto", top_k=2)

        self.assertEqual(results[0][0], 0)
        self.assertGreater(results[0][1], 0.0)

    def test_bm25_phrase_outranks_scattered_words(self):
        index = BM25Index(
            [
                "Don Quijote decidió velar las armas en la capilla del castillo.",
                "Velar velar armas armas las las don don quijote quijote.",
            ]
        )

        results = index.search("velar las armas", top_k=2)

        self.assertEqual(results[0][0], 0)

    def test_heading_chunks_carry_their_normalized_chapter(self):
        data = (
            "Capítulo I. De la primera salida\n"
            "Don Quijote sale de su tierra con armas viejas.\n"
            "Capítulo III. Donde se cuenta la manera graciosa\n"
            "de don Quijote en ser armado caballero en la venta.\n"
        ).encode("utf-8")

        chunks = build_heading_chunks(data, target_bytes=200)

        self.assertTrue(any("capítulo tercero" in chunk.lower() for chunk in chunks))
        self.assertTrue(any("capítulo primero" in chunk.lower() for chunk in chunks))

    def test_group_patches_preserves_every_byte(self):
        patches = [b"hola ", b"mun", b"do", b" cruel"]
        chunks = group_patches(patches, target_bytes=6)

        self.assertEqual(b"".join(chunks), b"hola mundo cruel")
        self.assertTrue(all(len(chunk) <= 6 or len(chunk) == len(patches[0]) for chunk in chunks))

    def test_bm25_handles_an_empty_query_without_error(self):
        index = BM25Index(["documento único"])

        self.assertEqual(index.search("", top_k=1), [])


if __name__ == "__main__":
    unittest.main()

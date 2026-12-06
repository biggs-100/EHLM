import unittest
from unittest import mock
from collections import Counter

from retrieval import BM25Index, build_code_chunks, build_heading_chunks, group_patches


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

    def test_code_chunks_keep_a_function_with_its_module_constants(self):
        chunks = build_code_chunks(
            {
                "segmenter.py": (
                    "MAX_PATCH_LEN = 24\n\n"
                    "def entropy_segment(data):\n"
                    "    return data[:MAX_PATCH_LEN]\n"
                ),
                "other.py": "def unrelated():\n    pass\n",
            }
        )

        self.assertTrue(
            any(
                "MAX_PATCH_LEN = 24" in chunk and "def entropy_segment" in chunk
                for chunk in chunks
            )
        )

    def test_code_chunks_keep_decorators_and_interleaved_assignments(self):
        chunks = build_code_chunks(
            {
                "modulo.py": (
                    "LIMIT = 24\n\n"
                    "@decorator\n"
                    "def primero():\n"
                    "    return LIMIT\n\n"
                    "AFTER = 1\n\n"
                    "@decorator\n"
                    "def segundo():\n"
                    "    return AFTER\n"
                )
            }
        )

        self.assertTrue(any("@decorator\ndef primero" in chunk for chunk in chunks))
        self.assertTrue(any("AFTER = 1" in chunk for chunk in chunks))
        self.assertTrue(any("@decorator\ndef segundo" in chunk for chunk in chunks))

    def test_code_chunks_fall_back_for_unparseable_and_oversized_definitions(self):
        broken = build_code_chunks({"bad.py": "def roto(:\n"})
        oversized = build_code_chunks(
            {
                "grande.py": "def grande():\n"
                + "".join(f"    x{i} = {i}\n" for i in range(50))
                + "    return x49\n"
            },
            target_bytes=200,
        )

        self.assertTrue(broken)
        self.assertGreater(len(oversized), 1)

    def test_code_chunks_keep_standalone_comments_between_definitions(self):
        chunks = build_code_chunks(
            {
                "modulo.py": (
                    "def uno():\n"
                    "    return 1\n\n"
                    "# termino unico comentario\n\n"
                    "def dos():\n"
                    "    return 2\n"
                )
            }
        )

        self.assertTrue(any("termino unico comentario" in chunk for chunk in chunks))

    def test_code_chunks_bound_an_oversized_header(self):
        header = "".join(f"CONSTANT_{index} = {index}\n" for index in range(50))
        chunks = build_code_chunks(
            {"modulo.py": header + "\ndef pequeña():\n    return CONSTANT_0\n"},
            target_bytes=200,
        )

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk.encode("utf-8")) <= 200 for chunk in chunks))

    def test_code_index_finds_lr_at_step_definition(self):
        from retrieval import build_index

        fixture = {
            "tiny_lm.py": (
                "LIMIT = 24\n\n"
                "def lr_at_step(step, total, peak, warmup):\n"
                "    return peak\n"
            )
        }
        with mock.patch("retrieval.load_code_files", return_value=fixture):
            index, chunks = build_index("code")
        hits = index.search("lr_at_step", top_k=5)

        self.assertTrue(
            any("def lr_at_step" in chunks[position] for position, _ in hits)
        )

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

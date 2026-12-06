"""Fixed question set for the retrieval-plus-donor system.

Each case carries expected answer terms so improvements compare against a
repeatable score instead of a single remembered reply.
"""

import unicodedata

from retrieval import ask_donor, build_index

CASES = [
    {
        "name": "quijote-velar-armas",
        "source": "spanish",
        "question": "Según el capítulo tercero, ¿qué hace don Quijote en la venta antes de partir, en especial al velar las armas?",
        "expected": ["vela", "armas", "venta"],
    },
    {
        "name": "quijote-molinos",
        "source": "spanish",
        "question": "¿Contra qué arremete don Quijote en el capítulo octavo creyendo que son gigantes?",
        "expected": ["gigantes", "molinos"],
    },
    {
        "name": "codigo-lr-at-step",
        "source": "code",
        "question": "¿Qué hace la función lr_at_step y qué curva de tasa sigue?",
        "expected": ["calentamiento", "coseno"],
    },
    {
        "name": "codigo-entropy-segment",
        "source": "code",
        "question": "¿Qué hace entropy_segment y qué límite de bytes impone a cada patch?",
        "expected": ["24", "entropia"],
    },
]


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(
        character
        for character in decomposed
        if unicodedata.category(character) != "Mn"
    )


def score_answer(answer: str, expected: list[str]) -> bool:
    normalized = normalize_text(answer)
    return all(normalize_text(term) in normalized for term in expected)


def run_evaluation() -> list[dict]:
    indexes: dict[str, tuple] = {}
    results: list[dict] = []
    for case in CASES:
        source = case["source"]
        if source not in indexes:
            indexes[source] = build_index(source)
        index, chunks = indexes[source]
        hits = index.search(case["question"], top_k=5)
        retrieved = [chunks[position] for position, _score in hits]
        answer = ask_donor(case["question"], retrieved)
        results.append(
            {
                "name": case["name"],
                "passed": score_answer(answer, case["expected"]),
                "hits": hits,
                "answer": answer,
            }
        )
    return results


def main() -> None:
    results = run_evaluation()
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{status} {result['name']}: {result['answer'][:180]}", flush=True)
    passed = sum(result["passed"] for result in results)
    print(f"score: {passed}/{len(results)}")


if __name__ == "__main__":
    main()

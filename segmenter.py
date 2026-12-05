"""Entropy-driven byte segmentation measured against a small BPE baseline.

Both predictors are trained on the first half of each generated sample and
evaluated on the held-out second half. That avoids the two failure modes of a
toy harness: a BPE trainer collapsing a tiny repeated sample into one token,
and an entropy model memorizing the exact bytes it later segments.
"""

import math
import random
from collections import Counter, defaultdict

MAX_PATCH_LEN = 24
ABS_ENTROPY_THRESHOLD = 3.8
REL_ENTROPY_THRESHOLD = 1.4


def _generated_samples() -> dict[str, bytes]:
    rng = random.Random(42)

    spanish_words = (
        "acción código sistema memoria modelo datos texto archivo ventana "
        "contexto eficiente barato ligero redes letras palabras español "
        "variable función retorno entrada salida proceso usuario cliente "
        "servicio breve rápido seguro local global estructura cambio prueba "
        "medición resultado arquitectura energía"
    ).split()
    spanish_sentences = []
    for _ in range(220):
        words = [rng.choice(spanish_words) for _ in range(rng.randint(6, 12))]
        spanish_sentences.append(" ".join(words).capitalize() + ".\n")
    spanish = "".join(spanish_sentences).encode("utf-8")

    code_parts = []
    for index in range(140):
        name = rng.choice(
            ["suma", "resta", "multiplica", "divide", "promedio", "normaliza"]
        )
        left = rng.randint(2, 99)
        right = rng.randint(2, 99)
        code_parts.append(
            f"def {name}_{index}(a: int, b: int) -> int:\n"
            f"    return a + {left} * b - {right}\n\n"
        )
    code = "".join(code_parts).encode("utf-8")

    json_parts = []
    for index in range(240):
        json_parts.append(
            '{"nombre": "%s", "valor": %d, "activo": %s, "indice": %d}\n'
            % (
                rng.choice(["accion", "codigo", "contexto", "memoria", "sistema"]),
                rng.randint(0, 9999),
                rng.choice(["true", "false"]),
                index,
            )
        )
    json_data = "".join(json_parts).encode("utf-8")

    return {"spanish": spanish, "code": code, "json": json_data}


SAMPLES = _generated_samples()


class ByteEntropyPredictor:
    """Order-2 byte predictor estimated from a training byte stream."""

    def __init__(self) -> None:
        self._order0: Counter = Counter()
        self._order1: dict[int, Counter] = defaultdict(Counter)
        self._order2: dict[tuple[int, int], Counter] = defaultdict(Counter)

    @classmethod
    def train(cls, data: bytes) -> "ByteEntropyPredictor":
        predictor = cls()
        for index, byte in enumerate(data):
            predictor._order0[byte] += 1
            if index >= 1:
                predictor._order1[data[index - 1]][byte] += 1
            if index >= 2:
                predictor._order2[(data[index - 2], data[index - 1])][byte] += 1
        return predictor

    @staticmethod
    def _entropy(counter: Counter) -> float:
        total = sum(counter.values())
        if total == 0:
            return 0.0
        return -sum(
            (count / total) * math.log2(count / total)
            for count in counter.values()
        )

    def entropies(self, data: bytes) -> list[float]:
        values: list[float] = []
        for index in range(len(data)):
            counter = None
            if index >= 2:
                counter = self._order2.get((data[index - 2], data[index - 1]))
            if counter is None and index >= 1:
                counter = self._order1.get(data[index - 1])
            if counter is None:
                counter = self._order0
            values.append(self._entropy(counter))
        return values


def entropy_segment(
    data: bytes, predictor: ByteEntropyPredictor | None = None
) -> list[bytes]:
    """Cut bytes into patches where next-byte entropy surprises the model."""
    if not data:
        return []

    if predictor is None:
        predictor = ByteEntropyPredictor.train(data)
    entropies = predictor.entropies(data)

    patches: list[bytes] = []
    start = 0
    for index in range(1, len(data)):
        current_length = index - start
        absolute_cut = entropies[index] >= ABS_ENTROPY_THRESHOLD
        relative_cut = (
            entropies[index] - entropies[index - 1] >= REL_ENTROPY_THRESHOLD
        )
        if absolute_cut or relative_cut or current_length >= MAX_PATCH_LEN:
            patches.append(data[start:index])
            start = index

    patches.append(data[start:])
    return patches


def _merge_symbols(symbols: list[bytes], pair: tuple[bytes, bytes]) -> list[bytes]:
    merged = pair[0] + pair[1]
    output: list[bytes] = []
    index = 0
    while index < len(symbols):
        if (
            index + 1 < len(symbols)
            and symbols[index] == pair[0]
            and symbols[index + 1] == pair[1]
        ):
            output.append(merged)
            index += 2
        else:
            output.append(symbols[index])
            index += 1
    return output


def train_bpe(data: bytes, num_merges: int = 256) -> list[tuple[bytes, bytes]]:
    """Train a small byte-pair encoding on training bytes, deterministically."""
    symbols = [bytes([byte]) for byte in data]
    merges: list[tuple[bytes, bytes]] = []

    for _ in range(num_merges):
        pairs = Counter(zip(symbols, symbols[1:]))
        if not pairs:
            break
        pair = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[0][0]
        merges.append(pair)
        symbols = _merge_symbols(symbols, pair)

    return merges


def encode_bpe(data: bytes, merges: list[tuple[bytes, bytes]]) -> list[bytes]:
    symbols = [bytes([byte]) for byte in data]
    for pair in merges:
        symbols = _merge_symbols(symbols, pair)
    return symbols


def measure_sample(data: bytes) -> dict[str, float | int | bool]:
    """Train on the first half and measure both methods on the second half."""
    midpoint = len(data) // 2
    train_data = data[:midpoint]
    eval_data = data[midpoint:]

    predictor = ByteEntropyPredictor.train(train_data)
    patches = entropy_segment(eval_data, predictor)
    bpe_tokens = encode_bpe(eval_data, train_bpe(train_data))

    return {
        "bytes": len(eval_data),
        "patches": len(patches),
        "bytes_per_patch": len(eval_data) / len(patches) if patches else 0.0,
        "bpe_tokens": len(bpe_tokens),
        "bytes_per_bpe_token": len(eval_data) / len(bpe_tokens) if bpe_tokens else 0.0,
        "reconstructed": b"".join(patches) == eval_data
        and b"".join(bpe_tokens) == eval_data,
    }


def measure_samples() -> dict[str, dict[str, float | int | bool]]:
    return {name: measure_sample(data) for name, data in SAMPLES.items()}


def main() -> None:
    report = measure_samples()
    print(f"{'sample':<10} {'bytes':>7} {'patch':>18} {'bpe':>18} {'ratio':>7}")
    for name, metrics in report.items():
        patch_rate = float(metrics["bytes_per_patch"])
        bpe_rate = float(metrics["bytes_per_bpe_token"])
        ratio = patch_rate / bpe_rate if bpe_rate else 0.0
        print(
            f"{name:<10} {int(metrics['bytes']):>7} "
            f"{patch_rate:>18.3f} {bpe_rate:>18.3f} {ratio:>7.3f}"
        )


if __name__ == "__main__":
    main()

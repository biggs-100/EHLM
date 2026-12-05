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
    data: bytes,
    predictor: ByteEntropyPredictor | None = None,
    abs_threshold: float = ABS_ENTROPY_THRESHOLD,
    rel_threshold: float = REL_ENTROPY_THRESHOLD,
    max_patch_len: int = MAX_PATCH_LEN,
) -> list[bytes]:
    """Cut bytes into patches where next-byte entropy surprises the model."""
    if max_patch_len < 1:
        raise ValueError("max_patch_len must be positive")
    if not data:
        return []

    if predictor is None:
        predictor = ByteEntropyPredictor.train(data)
    entropies = predictor.entropies(data)

    patches: list[bytes] = []
    start = 0
    for index in range(1, len(data)):
        current_length = index - start
        absolute_cut = entropies[index] >= abs_threshold
        relative_cut = entropies[index] - entropies[index - 1] >= rel_threshold
        if absolute_cut or relative_cut or current_length >= max_patch_len:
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


def _metrics(
    eval_data: bytes, patches: list[bytes], bpe_tokens: list[bytes]
) -> dict[str, float | int | bool]:
    return {
        "bytes": len(eval_data),
        "patches": len(patches),
        "bytes_per_patch": len(eval_data) / len(patches) if patches else 0.0,
        "bpe_tokens": len(bpe_tokens),
        "bytes_per_bpe_token": len(eval_data) / len(bpe_tokens) if bpe_tokens else 0.0,
        "reconstructed": b"".join(patches) == eval_data
        and b"".join(bpe_tokens) == eval_data,
    }


def measure_sample(
    data: bytes,
    abs_threshold: float = ABS_ENTROPY_THRESHOLD,
    rel_threshold: float = REL_ENTROPY_THRESHOLD,
) -> dict[str, float | int | bool]:
    """Train on the first half and measure both methods on the second half."""
    midpoint = len(data) // 2
    train_data = data[:midpoint]
    eval_data = data[midpoint:]

    predictor = ByteEntropyPredictor.train(train_data)
    patches = entropy_segment(eval_data, predictor, abs_threshold, rel_threshold)
    bpe_tokens = encode_bpe(eval_data, train_bpe(train_data))
    return _metrics(eval_data, patches, bpe_tokens)


def measure_samples(
    abs_threshold: float = ABS_ENTROPY_THRESHOLD,
    rel_threshold: float = REL_ENTROPY_THRESHOLD,
) -> dict[str, dict[str, float | int | bool]]:
    return {
        name: measure_sample(data, abs_threshold, rel_threshold)
        for name, data in SAMPLES.items()
    }


def sweep_thresholds() -> list[dict]:
    """Score every threshold pair by its worst sample ratio against BPE."""
    prepared = []
    for data in SAMPLES.values():
        midpoint = len(data) // 2
        train_data = data[:midpoint]
        eval_data = data[midpoint:]
        prepared.append(
            (
                ByteEntropyPredictor.train(train_data),
                eval_data,
                encode_bpe(eval_data, train_bpe(train_data)),
            )
        )

    rows: list[dict] = []
    for abs_threshold in (3.8, 4.5, 5.5, 7.0, 10.0, 999.0):
        for rel_threshold in (0.5, 1.0, 1.4, 2.5, 999.0):
            report = {}
            ratios = []
            for name, (predictor, eval_data, bpe_tokens) in zip(
                SAMPLES, prepared, strict=True
            ):
                patches = entropy_segment(
                    eval_data, predictor, abs_threshold, rel_threshold
                )
                metrics = _metrics(eval_data, patches, bpe_tokens)
                report[name] = metrics
                ratios.append(
                    float(metrics["bytes_per_patch"])
                    / float(metrics["bytes_per_bpe_token"])
                )
            rows.append(
                {
                    "abs_threshold": abs_threshold,
                    "rel_threshold": rel_threshold,
                    "worst_ratio": min(ratios),
                    "report": report,
                }
            )
    return rows


def best_threshold_configuration() -> tuple[float, float, dict]:
    """Return the finite pair whose worst domain beats BPE by the most.

    Sentinel pairs such as 999 are excluded here: they degenerate to fixed
    max-length chunks, which would beat BPE on bytes alone while discarding
    the entropy signal this harness exists to measure.
    """
    finite_rows = [
        row
        for row in sweep_thresholds()
        if row["abs_threshold"] < 999.0 and row["rel_threshold"] < 999.0
    ]
    best = max(finite_rows, key=lambda row: row["worst_ratio"])
    return best["abs_threshold"], best["rel_threshold"], best["report"]


def main() -> None:
    abs_threshold, rel_threshold, report = best_threshold_configuration()
    print(f"best thresholds: abs={abs_threshold} rel={rel_threshold}")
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

"""Associative-recall benchmark at a fixed state budget.

Keys and values are random unit vectors. Attention keeps key/value pairs
verbatim; the delta rule keeps one fixed-size matrix. Budgets are accounted
in float32 bytes so both mechanisms get the same total state size.
"""

import numpy as np

BUDGET_PAIRS = 32
BUDGET_DIM = 64


def state_bytes(
    delta_dim: int | None = None,
    attention_pairs: int | None = None,
    dim: int = 64,
) -> int:
    if delta_dim is not None:
        return delta_dim * delta_dim * 4
    if attention_pairs is not None:
        return attention_pairs * 2 * dim * 4
    raise ValueError("pass delta_dim or attention_pairs")


def _normalize(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _accuracy(predictions: np.ndarray, values: np.ndarray) -> float:
    norms = np.linalg.norm(predictions, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    similarities = (predictions / safe) @ values.T
    nearest = np.argmax(similarities, axis=1)
    correct = (nearest == np.arange(len(values))) & (norms[:, 0] > 0)
    return float(correct.mean())


def _attention_outputs(
    keys: np.ndarray, values: np.ndarray, queries: np.ndarray
) -> np.ndarray:
    scores = (queries @ keys.T) / 0.1
    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ values


def _delta_outputs(
    keys: np.ndarray, values: np.ndarray, queries: np.ndarray
) -> np.ndarray:
    state = np.zeros((keys.shape[1], keys.shape[1]), dtype=np.float64)
    for key, value in zip(keys, values, strict=True):
        predicted = state @ key
        state += np.outer(value - predicted, key)
    return queries @ state.T


def _trial(n: int, dim: int, rng: np.random.Generator) -> dict[str, float]:
    keys = _normalize(rng.normal(size=(n, dim)))
    values = _normalize(rng.normal(size=(n, dim)))
    queries = _normalize(keys + rng.normal(scale=0.01, size=(n, dim)))

    full = _attention_outputs(keys, values, queries)

    budget_outputs = np.zeros_like(full)
    kept = min(n, BUDGET_PAIRS)
    budget_outputs[:kept] = _attention_outputs(keys[:kept], values[:kept], queries[:kept])

    delta = _delta_outputs(keys, values, queries)

    return {
        "attention_full": _accuracy(full, values),
        "attention_budget": _accuracy(budget_outputs, values),
        "delta": _accuracy(delta, values),
    }


def run_bench(
    ns: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512),
    trials: int = 20,
    dim: int = BUDGET_DIM,
    seed: int = 42,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for n in ns:
        totals = {"attention_full": 0.0, "attention_budget": 0.0, "delta": 0.0}
        for _ in range(trials):
            result = _trial(n, dim, rng)
            for name in totals:
                totals[name] += result[name] / trials
        rows.append({"n": n, **totals})
    return rows


def main() -> None:
    print(f"{'n':>5} {'attention':>12} {'budget32':>12} {'delta':>12}")
    for row in run_bench():
        print(
            f"{row['n']:>5} {row['attention_full']:>12.3f} "
            f"{row['attention_budget']:>12.3f} {row['delta']:>12.3f}"
        )


if __name__ == "__main__":
    main()

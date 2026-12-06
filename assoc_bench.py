"""Associative-recall benchmark at a fixed state budget.

Keys and values are random unit vectors. Attention keeps key/value pairs
verbatim; the delta rule keeps one fixed-size matrix. Budgets are accounted
in float32 bytes so both mechanisms get the same total state size.
"""

import numpy as np

BUDGET_PAIRS = 32
BUDGET_DIM = 64
HYBRID_DELTA_DIM = 48
HYBRID_SLOTS = 14
EXACT_MATCH_THRESHOLD = 0.9
INT8_KEY_DIM = 255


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


def _expand_keys(
    vectors: np.ndarray, projection: np.ndarray, expansion: str, topk: int = 16
) -> np.ndarray:
    projected = vectors @ projection.T
    if expansion == "relu":
        expanded = np.maximum(projected, 0.0)
    elif expansion == "topk16":
        expanded = np.maximum(projected, 0.0)
        keep = min(topk, expanded.shape[1])
        indices = np.argpartition(-expanded, keep - 1, axis=1)[:, :keep]
        mask = np.zeros_like(expanded)
        np.put_along_axis(mask, indices, 1.0, axis=1)
        expanded = expanded * mask
    elif expansion == "sign":
        expanded = np.sign(projected)
        expanded[expanded == 0] = 1.0
    else:
        raise ValueError(f"unknown expansion: {expansion}")
    return _normalize(expanded)


def _delta_int8_outputs(
    keys: np.ndarray,
    values: np.ndarray,
    queries: np.ndarray,
    rng: np.random.Generator,
    expansion: str = "topk16",
    scale_mode: str = "dynamic",
    topk: int = 8,
) -> np.ndarray:
    if expansion not in ("relu", "topk16", "sign"):
        raise ValueError(f"unknown expansion: {expansion}")
    if scale_mode not in ("dynamic", "fixed"):
        raise ValueError(f"unknown scale_mode: {scale_mode}")
    if topk < 1:
        raise ValueError("topk must be positive")
    projection = rng.normal(size=(INT8_KEY_DIM, keys.shape[1]))
    projection /= np.linalg.norm(projection, axis=1, keepdims=True)
    keys_q = _expand_keys(keys, projection, expansion, topk)
    queries_q = _expand_keys(queries, projection, expansion, topk)

    state = np.zeros((values.shape[1], INT8_KEY_DIM), dtype=np.float64)
    for key, value in zip(keys_q, values, strict=True):
        predicted = state @ key
        state = state + np.outer(value - predicted, key)
        scale = (np.max(np.abs(state)) / 127.0 or 1.0) if scale_mode == "dynamic" else 0.01
        state = np.clip(np.round(state / scale), -127, 127) * scale
    return queries_q @ state.T


def _hybrid_outputs(
    keys: np.ndarray, values: np.ndarray, queries: np.ndarray
) -> np.ndarray:
    delta_dim = HYBRID_DELTA_DIM
    state = np.zeros((delta_dim, delta_dim), dtype=np.float64)
    slots: list[tuple[float, int]] = []

    for index, (key, value) in enumerate(zip(keys, values, strict=True)):
        key_delta = key[:delta_dim]
        value_delta = value[:delta_dim]
        predicted = state @ key_delta
        error = float(np.linalg.norm(value_delta - predicted))
        state += np.outer(value_delta - predicted, key_delta)
        if len(slots) < HYBRID_SLOTS:
            slots.append((error, index))
        else:
            smallest = min(range(len(slots)), key=lambda slot: slots[slot][0])
            if error > slots[smallest][0]:
                slots[smallest] = (error, index)

    outputs = np.zeros_like(values)
    outputs[:, :delta_dim] = queries[:, :delta_dim] @ state.T
    if slots:
        slot_indices = [index for _error, index in slots]
        similarities = queries @ keys[slot_indices].T
        best_slot = np.argmax(similarities, axis=1)
        best_similarity = similarities[np.arange(len(queries)), best_slot]
        exact_rows = best_similarity > EXACT_MATCH_THRESHOLD
        chosen = [slot_indices[slot] for slot in best_slot[exact_rows]]
        outputs[exact_rows] = values[chosen]
    return outputs


def _trial(n: int, dim: int, rng: np.random.Generator) -> dict[str, float]:
    keys = _normalize(rng.normal(size=(n, dim)))
    values = _normalize(rng.normal(size=(n, dim)))
    queries = _normalize(keys + rng.normal(scale=0.01, size=(n, dim)))

    full = _attention_outputs(keys, values, queries)

    budget_outputs = np.zeros_like(full)
    kept = min(n, BUDGET_PAIRS)
    budget_outputs[:kept] = _attention_outputs(keys[:kept], values[:kept], queries[:kept])

    delta = _delta_outputs(keys, values, queries)
    hybrid = _hybrid_outputs(keys, values, queries)
    delta_int8 = _delta_int8_outputs(keys, values, queries, rng)

    return {
        "attention_full": _accuracy(full, values),
        "attention_budget": _accuracy(budget_outputs, values),
        "delta": _accuracy(delta, values),
        "hybrid": _accuracy(hybrid, values),
        "delta_int8": _accuracy(delta_int8, values),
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
        totals = {
            "attention_full": 0.0,
            "attention_budget": 0.0,
            "delta": 0.0,
            "hybrid": 0.0,
            "delta_int8": 0.0,
        }
        for _ in range(trials):
            result = _trial(n, dim, rng)
            for name in totals:
                totals[name] += result[name] / trials
        rows.append({"n": n, **totals})
    return rows


def main() -> None:
    print(
        f"{'n':>5} {'attention':>12} {'budget32':>12} "
        f"{'delta':>12} {'hybrid':>12} {'delta8':>12}"
    )
    for row in run_bench():
        print(
            f"{row['n']:>5} {row['attention_full']:>12.3f} "
            f"{row['attention_budget']:>12.3f} {row['delta']:>12.3f} "
            f"{row['hybrid']:>12.3f} {row['delta_int8']:>12.3f}"
        )


if __name__ == "__main__":
    main()

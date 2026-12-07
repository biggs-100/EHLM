"""Needle-in-context recall for tiny causal models.

Several key/value pairs appear in the first half of each sequence; query
tokens in the second half ask for one value each, in shuffled order. Loss
applies only at query positions, so the score measures whether the model
carried the associations inside its context.
"""

import time

import torch
import torch.nn.functional as F

from tiny_lm import TinyCausalLM, lr_at_step

VOCAB_SIZE = 64
KEY_TOKEN = 60
QUERY_TOKEN = 61


NEEDLES = 4


def make_sequences(
    count: int,
    seq_len: int = 512,
    seed: int = 1,
    needles: int = NEEDLES,
    repeats: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    if seq_len < 32:
        raise ValueError("seq_len must leave room for needles and queries")
    if not 1 <= needles <= 4:
        raise ValueError("needles must be within [1, 4] for key tokens 60..63")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    generator = torch.Generator().manual_seed(seed)
    half = seq_len // 2
    if needles > half - 1:
        raise ValueError("needles do not fit in the first half of the sequence")
    total_queries = needles * repeats
    if total_queries > half:
        raise ValueError("queries do not fit in the second half of the sequence")
    query_positions = tuple(
        half + index * (half // total_queries) for index in range(total_queries)
    )
    inputs = torch.randint(0, 60, (count, seq_len), generator=generator)
    targets = torch.full((count, seq_len), -100, dtype=torch.long)
    even_starts = torch.arange(0, half - 1, 2)
    for row in range(count):
        chosen = torch.randperm(len(even_starts), generator=generator)[:needles]
        starts = sorted(even_starts[chosen].tolist())
        values = torch.randint(10, 50, (needles,), generator=generator)
        repeated_keys = [slot for slot in range(needles) for _ in range(repeats)]
        order = torch.randperm(total_queries, generator=generator).tolist()
        for slot, start in enumerate(starts):
            inputs[row, start] = KEY_TOKEN + slot
            inputs[row, start + 1] = values[slot]
        for query_index, shuffled_index in enumerate(order):
            key_slot = repeated_keys[shuffled_index]
            query_pos = query_positions[query_index]
            inputs[row, query_pos] = KEY_TOKEN + key_slot
            targets[row, query_pos] = values[key_slot]
    return inputs, targets, query_positions


def _supervised_accuracy(model, inputs, targets, device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(inputs), 32):
            batch_inputs = inputs[start : start + 32].to(device)
            batch_targets = targets[start : start + 32].to(device)
            predictions = model(batch_inputs).argmax(dim=-1)
            supervised = batch_targets != -100
            correct += int(((predictions == batch_targets) & supervised).sum().item())
            total += int(supervised.sum().item())
    return correct / total if total else 0.0


def train_needle_model(
    trunk_type: str = "transformer",
    exact_slots: int = 0,
    steps: int = 300,
    batch_size: int = 16,
    seq_len: int = 512,
    d_model: int = 64,
    n_layer: int = 2,
    n_head: int = 4,
    lr: float = 3e-3,
    seed: int = 42,
    device: str | None = None,
    repeats: int = 1,
    soft_slots: bool = False,
    slot_temperature: float = 0.1,
    slot_blend: float = 0.5,
    delta_chunk_size: int | None = None,
) -> dict:
    torch.manual_seed(seed)
    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_inputs, train_targets, query_pos = make_sequences(
        512, seq_len=seq_len, seed=seed + 1, repeats=repeats
    )
    eval_inputs, eval_targets, _ = make_sequences(
        256, seq_len=seq_len, seed=seed + 2, repeats=repeats
    )

    model = TinyCausalLM(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        max_len=seq_len,
        trunk_type=trunk_type,
        exact_slots=exact_slots,
        soft_slots=soft_slots,
        slot_temperature=slot_temperature,
        slot_blend=slot_blend,
        delta_chunk_size=delta_chunk_size,
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda current: lr_at_step(current, steps, 1.0, warmup),
    )
    train_inputs = train_inputs.to(resolved_device)
    train_targets = train_targets.to(resolved_device)

    model.train()
    started = time.perf_counter()
    for _ in range(steps):
        indices = torch.randint(
            0, len(train_inputs), (batch_size,), device=resolved_device
        )
        logits = model(train_inputs[indices])
        loss = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            train_targets[indices].reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    train_seconds = time.perf_counter() - started

    for mixer in getattr(model, "delta_mixers", []):
        mixer.reset_slot_stats()
    accuracy = _supervised_accuracy(
        model, eval_inputs, eval_targets, resolved_device
    )
    slot_hits = sum(mixer.slot_hits for mixer in getattr(model, "delta_mixers", []))
    slot_queries = sum(
        mixer.slot_queries for mixer in getattr(model, "delta_mixers", [])
    )
    slot_admissions = sum(
        mixer.slot_admissions for mixer in getattr(model, "delta_mixers", [])
    )
    slot_sim_count = sum(
        mixer.slot_sim_count for mixer in getattr(model, "delta_mixers", [])
    )
    slot_sim_sum = sum(
        mixer.slot_sim_sum for mixer in getattr(model, "delta_mixers", [])
    )
    slot_sim_max = max(
        (mixer.slot_sim_max for mixer in getattr(model, "delta_mixers", [])),
        default=0.0,
    )
    slot_sim_histogram = [
        sum(
            mixer.slot_sim_histogram[index]
            for mixer in getattr(model, "delta_mixers", [])
        )
        for index in range(10)
    ]

    return {
        "trunk_type": trunk_type,
        "exact_slots": exact_slots,
        "accuracy": accuracy,
        "slot_hits": slot_hits,
        "slot_queries": slot_queries,
        "slot_admissions": slot_admissions,
        "slot_hit_rate": slot_hits / slot_queries if slot_queries else 0.0,
        "slot_sim_count": slot_sim_count,
        "slot_sim_mean": slot_sim_sum / slot_sim_count if slot_sim_count else 0.0,
        "slot_sim_max": slot_sim_max,
        "slot_sim_histogram": slot_sim_histogram,
        "train_seconds": train_seconds,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "seq_len": seq_len,
        "repeats": repeats,
        "soft_slots": soft_slots,
        "slot_temperature": slot_temperature,
        "slot_blend": slot_blend,
        "delta_chunk_size": delta_chunk_size,
    }


def train_needle_curriculum(
    trunk_type: str = "transformer",
    exact_slots: int = 0,
    seq_lens: tuple[int, ...] = (128, 512),
    steps_per_stage: int = 300,
    batch_size: int = 16,
    d_model: int = 64,
    n_layer: int = 2,
    n_head: int = 4,
    lr: float = 3e-3,
    seed: int = 42,
    device: str | None = None,
    repeats: int = 1,
    soft_slots: bool = False,
    slot_temperature: float = 0.1,
    slot_blend: float = 0.5,
    delta_chunk_size: int | None = None,
    slot_quantization: str = "float32",
    expanded_dim: int = 255,
) -> dict:
    torch.manual_seed(seed)
    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = TinyCausalLM(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        max_len=max(seq_lens),
        trunk_type=trunk_type,
        exact_slots=exact_slots,
        soft_slots=soft_slots,
        slot_temperature=slot_temperature,
        slot_blend=slot_blend,
        delta_chunk_size=delta_chunk_size,
        slot_quantization=slot_quantization,
        expanded_dim=expanded_dim,
    ).to(resolved_device)

    stages: list[dict] = []
    total_started = time.perf_counter()
    for stage_index, seq_len in enumerate(seq_lens):
        train_inputs, train_targets, query_pos = make_sequences(
            512, seq_len=seq_len, seed=seed + 1 + stage_index, repeats=repeats
        )
        eval_inputs, eval_targets, _ = make_sequences(
            256, seq_len=seq_len, seed=seed + 101 + stage_index, repeats=repeats
        )
        train_inputs = train_inputs.to(resolved_device)
        train_targets = train_targets.to(resolved_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        warmup = max(1, steps_per_stage // 10)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda current: lr_at_step(
                current, steps_per_stage, 1.0, warmup
            ),
        )
        model.train()
        stage_started = time.perf_counter()
        for _ in range(steps_per_stage):
            indices = torch.randint(
                0, len(train_inputs), (batch_size,), device=resolved_device
            )
            logits = model(train_inputs[indices])
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                train_targets[indices].reshape(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        stage_seconds = time.perf_counter() - stage_started

        stages.append(
            {
                "seq_len": seq_len,
                "accuracy": _supervised_accuracy(
                    model, eval_inputs, eval_targets, resolved_device
                ),
                "train_seconds": stage_seconds,
            }
        )

    return {
        "trunk_type": trunk_type,
        "exact_slots": exact_slots,
        "soft_slots": soft_slots,
        "slot_temperature": slot_temperature,
        "slot_blend": slot_blend,
        "delta_chunk_size": delta_chunk_size,
        "slot_quantization": slot_quantization,
        "expanded_dim": expanded_dim,
        "stages": stages,
        "train_seconds": time.perf_counter() - total_started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def summarize_curriculum_seeds(results: list[dict]) -> list[dict]:
    if not results:
        raise ValueError("at least one curriculum result is required")
    stage_counts = {len(result["stages"]) for result in results}
    if len(stage_counts) != 1:
        raise ValueError("all curriculum results must have the same stages")
    summaries = []
    for index in range(len(results[0]["stages"])):
        seq_lens = {result["stages"][index]["seq_len"] for result in results}
        if len(seq_lens) != 1:
            raise ValueError("curriculum stages must align by seq_len")
        accuracies = [
            result["stages"][index]["accuracy"] for result in results
        ]
        summaries.append(
            {
                "seq_len": results[0]["stages"][index]["seq_len"],
                "accuracies": accuracies,
                "accuracy_mean": sum(accuracies) / len(accuracies),
                "accuracy_min": min(accuracies),
                "accuracy_max": max(accuracies),
            }
        )
    return summaries


def train_needle_curriculum_across_seeds(
    seeds: tuple[int, ...] = (42, 43, 44), **kwargs
) -> dict:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    runs = [train_needle_curriculum(seed=seed, **kwargs) for seed in seeds]
    return {
        "seeds": list(seeds),
        "stages": summarize_curriculum_seeds(runs),
        "train_seconds": sum(run["train_seconds"] for run in runs),
    }


def main() -> None:
    for trunk_type, exact_slots in (
        ("transformer", 0),
        ("delta_int8", 0),
        ("delta_int8", 16),
    ):
        result = train_needle_model(
            trunk_type=trunk_type, exact_slots=exact_slots, steps=300
        )
        print(
            f"{trunk_type} slots={exact_slots}: accuracy={result['accuracy']:.3f} "
            f"train={result['train_seconds']:.1f}s params={result['parameters']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

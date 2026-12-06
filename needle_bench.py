"""Needle-in-context recall for tiny causal models.

A key token and its value appear early in each sequence; a query token near
the end asks for the value. Loss applies only at the query position, so the
score measures whether the model carried the association inside its context.
"""

import time

import torch
import torch.nn.functional as F

from tiny_lm import TinyCausalLM, lr_at_step

VOCAB_SIZE = 64
KEY_TOKEN = 60
QUERY_TOKEN = 61


def make_sequences(
    count: int, seq_len: int = 512, seed: int = 1
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if seq_len < 16:
        raise ValueError("seq_len must leave room for a needle and a query")
    generator = torch.Generator().manual_seed(seed)
    query_pos = seq_len - 11
    inputs = torch.randint(0, 60, (count, seq_len), generator=generator)
    values = torch.randint(10, 50, (count,), generator=generator)
    needle_positions = torch.randint(
        0, query_pos - 1, (count,), generator=generator
    )
    rows = torch.arange(count)
    inputs[rows, needle_positions] = KEY_TOKEN
    inputs[rows, needle_positions + 1] = values
    inputs[:, query_pos] = QUERY_TOKEN

    targets = torch.full((count, seq_len), -100, dtype=torch.long)
    targets[:, query_pos] = values
    return inputs, targets, query_pos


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
) -> dict:
    torch.manual_seed(seed)
    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_inputs, train_targets, query_pos = make_sequences(
        512, seq_len=seq_len, seed=seed + 1
    )
    eval_inputs, eval_targets, _ = make_sequences(
        256, seq_len=seq_len, seed=seed + 2
    )

    model = TinyCausalLM(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        max_len=seq_len,
        trunk_type=trunk_type,
        exact_slots=exact_slots,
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
            logits[:, query_pos], train_targets[indices, query_pos]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    train_seconds = time.perf_counter() - started

    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(eval_inputs), 32):
            batch = eval_inputs[start : start + 32].to(resolved_device)
            predictions = model(batch)[:, query_pos].argmax(dim=-1)
            correct += int(
                (predictions == eval_targets[start : start + 32, query_pos].to(resolved_device))
                .sum()
                .item()
            )

    return {
        "trunk_type": trunk_type,
        "exact_slots": exact_slots,
        "accuracy": correct / len(eval_inputs),
        "train_seconds": train_seconds,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "seq_len": seq_len,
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
    ).to(resolved_device)

    stages: list[dict] = []
    total_started = time.perf_counter()
    for stage_index, seq_len in enumerate(seq_lens):
        train_inputs, train_targets, query_pos = make_sequences(
            512, seq_len=seq_len, seed=seed + 1 + stage_index
        )
        eval_inputs, eval_targets, _ = make_sequences(
            256, seq_len=seq_len, seed=seed + 101 + stage_index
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
                logits[:, query_pos], train_targets[indices, query_pos]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        stage_seconds = time.perf_counter() - stage_started

        model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, len(eval_inputs), 32):
                batch = eval_inputs[start : start + 32].to(resolved_device)
                predictions = model(batch)[:, query_pos].argmax(dim=-1)
                correct += int(
                    (
                        predictions
                        == eval_targets[start : start + 32, query_pos].to(
                            resolved_device
                        )
                    )
                    .sum()
                    .item()
                )
        stages.append(
            {
                "seq_len": seq_len,
                "accuracy": correct / len(eval_inputs),
                "train_seconds": stage_seconds,
            }
        )

    return {
        "trunk_type": trunk_type,
        "exact_slots": exact_slots,
        "stages": stages,
        "train_seconds": time.perf_counter() - total_started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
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

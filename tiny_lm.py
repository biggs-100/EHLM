"""Tiny causal LM comparison: entropy patches versus a BPE twin.

Both systems share the same small transformer shape and training budget in
units. The reported metric is held-out bits per byte, which keeps the two
tokenizations comparable even though their unit counts differ.
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_mixer import TopKInt8DeltaMixer
from real_corpus import load_real_samples
from segmenter import (
    SAMPLES,
    ByteEntropyPredictor,
    encode_bpe,
    entropy_segment,
    train_bpe,
)

PATCH_ABS_THRESHOLD = 3.8
PATCH_REL_THRESHOLD = 2.5


def lr_at_step(step: int, total_steps: int, peak: float, warmup_steps: int) -> float:
    """Linear warmup to the peak, then cosine decay to 10% of the peak."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    step = min(max(step, 0), total_steps)
    if warmup_steps > 0 and step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    factor = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * factor


def build_unit_corpus(
    mode: str,
    sample_name: str = "spanish",
    corpus_source: str = "synthetic",
    corpus_cap: int = 32768,
) -> dict:
    """Split one sample in half and encode both halves as integer units."""
    if corpus_source == "synthetic":
        data = SAMPLES[sample_name]
    elif corpus_source == "real":
        data = load_real_samples(cap_bytes=corpus_cap)[sample_name]
    else:
        raise ValueError(f"unknown corpus_source: {corpus_source}")
    midpoint = len(data) // 2
    train_bytes = data[:midpoint]
    eval_bytes = data[midpoint:]

    if mode == "patch":
        predictor = ByteEntropyPredictor.train(train_bytes)
        train_units = entropy_segment(
            train_bytes, predictor, PATCH_ABS_THRESHOLD, PATCH_REL_THRESHOLD
        )
        eval_units = entropy_segment(
            eval_bytes, predictor, PATCH_ABS_THRESHOLD, PATCH_REL_THRESHOLD
        )
    elif mode == "bpe":
        merges = train_bpe(train_bytes)
        train_units = encode_bpe(train_bytes, merges)
        eval_units = encode_bpe(eval_bytes, merges)
    else:
        raise ValueError(f"unknown mode: {mode}")

    id_to_unit: list[bytes] = []
    unit_to_id: dict[bytes, int] = {}
    for unit in train_units + eval_units:
        if unit not in unit_to_id:
            unit_to_id[unit] = len(id_to_unit)
            id_to_unit.append(unit)

    return {
        "mode": mode,
        "train_bytes": train_bytes,
        "eval_bytes": eval_bytes,
        "train_ids": [unit_to_id[unit] for unit in train_units],
        "eval_ids": [unit_to_id[unit] for unit in eval_units],
        "id_to_unit": id_to_unit,
        "vocab_size": len(id_to_unit),
    }


class TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layer: int = 4,
        n_head: int = 4,
        max_len: int = 512,
        trunk_type: str = "transformer",
        exact_slots: int = 0,
        soft_slots: bool = False,
        slot_temperature: float = 0.1,
        slot_blend: float = 0.5,
        delta_chunk_size: int | None = None,
        slot_quantization: str = "float32",
        expanded_dim: int = 255,
    ) -> None:
        super().__init__()
        if trunk_type not in ("transformer", "delta_int8"):
            raise ValueError(f"unknown trunk_type: {trunk_type}")
        self.trunk_type = trunk_type
        self.delta_chunk_size = delta_chunk_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        if trunk_type == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_head,
                dim_feedforward=4 * d_model,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
            self.delta_mixers = nn.ModuleList()
            self.delta_norms1 = nn.ModuleList()
            self.delta_ffns = nn.ModuleList()
            self.delta_norms2 = nn.ModuleList()
        else:
            self.encoder = None
            self.delta_mixers = nn.ModuleList(
                [
                    TopKInt8DeltaMixer(
                        d_model=d_model,
                        expanded_dim=expanded_dim,
                        exact_slots=exact_slots,
                        soft_slots=soft_slots,
                        slot_temperature=slot_temperature,
                        slot_blend=slot_blend,
                        slot_quantization=slot_quantization,
                    )
                    for _ in range(n_layer)
                ]
            )
            self.delta_norms1 = nn.ModuleList(
                [nn.LayerNorm(d_model) for _ in range(n_layer)]
            )
            self.delta_ffns = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_model, 4 * d_model),
                        nn.GELU(),
                        nn.Linear(4 * d_model, d_model),
                    )
                    for _ in range(n_layer)
                ]
            )
            self.delta_norms2 = nn.ModuleList(
                [nn.LayerNorm(d_model) for _ in range(n_layer)]
            )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        seq_len = inputs.shape[1]
        positions = torch.arange(seq_len, device=inputs.device).unsqueeze(0)
        hidden = self.token_embedding(inputs) + self.position_embedding(positions)
        if self.trunk_type == "delta_int8":
            for mixer, norm1, ffn, norm2 in zip(
                self.delta_mixers,
                self.delta_norms1,
                self.delta_ffns,
                self.delta_norms2,
                strict=True,
            ):
                hidden = hidden + mixer.forward_chunked(
                    norm1(hidden), chunk_size=self.delta_chunk_size
                )
                hidden = hidden + ffn(norm2(hidden))
        else:
            mask = torch.triu(
                torch.full(
                    (seq_len, seq_len), float("-inf"), device=inputs.device
                ),
                diagonal=1,
            )
            hidden = self.encoder(hidden, mask=mask)
        return self.lm_head(self.final_norm(hidden))


def _windows(ids: torch.Tensor, starts: torch.Tensor, seq_len: int):
    inputs = torch.stack([ids[start : start + seq_len] for start in starts.tolist()])
    targets = torch.stack(
        [ids[start + 1 : start + seq_len + 1] for start in starts.tolist()]
    )
    return inputs, targets


def _evaluate_bits_per_byte(
    model: TinyCausalLM,
    eval_ids: list[int],
    eval_bytes_len: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[float, float]:
    if len(eval_ids) < 2:
        raise ValueError("evaluation split has no predictable units")

    model.eval()
    loss_by_position: list[float | None] = [None] * (len(eval_ids) - 1)
    if len(eval_ids) <= seq_len + 1:
        starts = [0]
    else:
        starts = list(range(0, len(eval_ids) - seq_len, seq_len))
        final_start = len(eval_ids) - seq_len - 1
        if starts[-1] != final_start:
            starts.append(final_start)
    with torch.no_grad():
        for start in starts:
            end = min(start + seq_len + 1, len(eval_ids))
            chunk = torch.tensor(
                eval_ids[start:end], dtype=torch.long, device=device
            ).unsqueeze(0)
            logits = model(chunk[:, :-1])
            losses = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                chunk[:, 1:].reshape(-1),
                reduction="none",
            )
            for offset, loss in enumerate(losses.tolist()):
                target_index = start + offset
                if loss_by_position[target_index] is None:
                    loss_by_position[target_index] = float(loss)

    if any(loss is None for loss in loss_by_position):
        raise RuntimeError("evaluation windows did not cover every eval unit")
    total_nats = sum(loss for loss in loss_by_position if loss is not None)
    total_predictions = len(loss_by_position)
    loss_per_unit = total_nats / total_predictions
    bits_per_byte = (
        loss_per_unit * len(eval_ids) / eval_bytes_len
    ) / math.log(2.0)
    return bits_per_byte, loss_per_unit


def train_and_evaluate(
    mode: str,
    steps: int = 100,
    eval_every: int = 0,
    seq_len: int = 64,
    batch_size: int = 8,
    d_model: int = 128,
    n_layer: int = 4,
    n_head: int = 4,
    lr: float = 3e-3,
    warmup_steps: int | None = None,
    device: str | None = None,
    sample_name: str = "spanish",
    seed: int = 42,
    corpus_source: str = "synthetic",
    corpus_cap: int = 32768,
    trunk_type: str = "transformer",
    exact_slots: int = 0,
) -> dict:
    torch.manual_seed(seed)
    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    corpus = build_unit_corpus(
        mode, sample_name, corpus_source=corpus_source, corpus_cap=corpus_cap
    )
    train_ids = torch.tensor(corpus["train_ids"], dtype=torch.long)
    eval_ids = corpus["eval_ids"]

    model = TinyCausalLM(
        vocab_size=corpus["vocab_size"],
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        trunk_type=trunk_type,
        exact_slots=exact_slots,
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    resolved_warmup = (
        max(1, steps // 10) if warmup_steps is None else warmup_steps
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda current: lr_at_step(
            current, steps, 1.0, resolved_warmup
        ),
    )
    train_ids_device = train_ids.to(resolved_device)

    max_start = len(train_ids_device) - seq_len - 1
    if max_start <= 0:
        raise ValueError("training split is shorter than the requested sequence")

    eval_trace: list[dict] = []
    if eval_every > 0:
        initial_bits, _ = _evaluate_bits_per_byte(
            model,
            eval_ids,
            len(corpus["eval_bytes"]),
            seq_len,
            corpus["vocab_size"],
            resolved_device,
        )
        eval_trace.append({"step": 0, "bits_per_byte": initial_bits})

    model.train()
    train_seconds = 0.0
    last_loss = 0.0
    for step in range(1, steps + 1):
        step_started = time.perf_counter()
        starts = torch.randint(
            0, max_start + 1, (batch_size,), device=resolved_device
        )
        inputs, targets = _windows(train_ids_device, starts, seq_len)
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, corpus["vocab_size"]), targets.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_seconds += time.perf_counter() - step_started
        last_loss = float(loss.item())
        if eval_every > 0 and step % eval_every == 0:
            traced_bits, _ = _evaluate_bits_per_byte(
                model,
                eval_ids,
                len(corpus["eval_bytes"]),
                seq_len,
                corpus["vocab_size"],
                resolved_device,
            )
            eval_trace.append({"step": step, "bits_per_byte": traced_bits})
            model.train()

    bits_per_byte, loss_per_unit = _evaluate_bits_per_byte(
        model,
        eval_ids,
        len(corpus["eval_bytes"]),
        seq_len,
        corpus["vocab_size"],
        resolved_device,
    )
    if eval_every > 0 and (
        not eval_trace or eval_trace[-1]["step"] != steps
    ):
        eval_trace.append({"step": steps, "bits_per_byte": bits_per_byte})

    return {
        "mode": mode,
        "sample": sample_name,
        "corpus_source": corpus_source,
        "corpus_cap": corpus_cap,
        "trunk_type": trunk_type,
        "exact_slots": exact_slots,
        "device": str(resolved_device),
        "steps": steps,
        "train_seconds": train_seconds,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "vocab_size": corpus["vocab_size"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_units": len(corpus["train_ids"]),
        "eval_units": len(eval_ids),
        "eval_bytes": len(corpus["eval_bytes"]),
        "last_train_loss": last_loss,
        "eval_loss_per_unit": loss_per_unit,
        "bits_per_byte": bits_per_byte,
        "eval_trace": eval_trace,
    }


def main() -> None:
    for sample_name in SAMPLES:
        for mode in ("patch", "bpe"):
            result = train_and_evaluate(
                mode,
                steps=800,
                seq_len=64,
                batch_size=8,
                d_model=64,
                n_layer=2,
                sample_name=sample_name,
            )
            print(
                f"{result['sample']:<8} {result['mode']:<6} "
                f"bits/byte={result['bits_per_byte']:.4f} "
                f"vocab={result['vocab_size']} params={result['parameters']} "
                f"train={result['train_seconds']:.1f}s device={result['device']}",
                flush=True,
            )


if __name__ == "__main__":
    main()

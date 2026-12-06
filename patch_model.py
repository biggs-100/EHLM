"""Compositional byte-patch LM used to correct the atomic-patch harness.

A patch has no embedding of its own here: a shared byte encoder pools the
bytes inside the patch, the trunk reasons over patch vectors, and a small
local decoder expands the next patch back into bytes plus an EOP marker.
Bytes compose, so patches never seen in training still get a representation.
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_mixer import TopKInt8DeltaMixer
from real_corpus import load_real_samples
from segmenter import MAX_PATCH_LEN, SAMPLES, ByteEntropyPredictor, entropy_segment
from tiny_lm import lr_at_step

PATCH_ABS_THRESHOLD = 3.8
PATCH_REL_THRESHOLD = 2.5
BYTE_BOS_EOP = 256
DECODER_VOCAB = 257
DECODER_LEN = MAX_PATCH_LEN + 1


def build_patch_corpus(
    sample_name: str = "spanish",
    max_patch_len: int = MAX_PATCH_LEN,
    corpus_source: str = "synthetic",
    corpus_cap: int = 32768,
) -> dict:
    """Split one sample in half and segment both halves into byte patches."""
    if corpus_source == "synthetic":
        data = SAMPLES[sample_name]
    elif corpus_source == "real":
        data = load_real_samples(cap_bytes=corpus_cap)[sample_name]
    else:
        raise ValueError(f"unknown corpus_source: {corpus_source}")
    midpoint = len(data) // 2
    train_bytes = data[:midpoint]
    eval_bytes = data[midpoint:]
    predictor = ByteEntropyPredictor.train(train_bytes)
    return {
        "train_bytes": train_bytes,
        "eval_bytes": eval_bytes,
        "train_patches": entropy_segment(
            train_bytes,
            predictor,
            PATCH_ABS_THRESHOLD,
            PATCH_REL_THRESHOLD,
            max_patch_len=max_patch_len,
        ),
        "eval_patches": entropy_segment(
            eval_bytes,
            predictor,
            PATCH_ABS_THRESHOLD,
            PATCH_REL_THRESHOLD,
            max_patch_len=max_patch_len,
        ),
    }


def _batch_patches(
    patches: list[bytes], max_patch_len: int = MAX_PATCH_LEN
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.zeros((len(patches), max_patch_len), dtype=torch.long)
    mask = torch.zeros((len(patches), max_patch_len), dtype=torch.bool)
    for row, patch in enumerate(patches):
        length = min(len(patch), max_patch_len)
        if length:
            ids[row, :length] = torch.tensor(list(patch[:length]), dtype=torch.long)
            mask[row, :length] = True
    return ids, mask


def _decoder_batch(
    patches: list[bytes], max_patch_len: int = MAX_PATCH_LEN
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    decoder_len = max_patch_len + 1
    inputs = torch.zeros((len(patches), decoder_len), dtype=torch.long)
    targets = torch.zeros((len(patches), decoder_len), dtype=torch.long)
    mask = torch.zeros((len(patches), decoder_len), dtype=torch.bool)
    for row, patch in enumerate(patches):
        body = list(patch[:max_patch_len])
        inputs[row, 0] = BYTE_BOS_EOP
        if body:
            inputs[row, 1 : len(body) + 1] = torch.tensor(body, dtype=torch.long)
            targets[row, : len(body)] = torch.tensor(body, dtype=torch.long)
        targets[row, len(body)] = BYTE_BOS_EOP
        mask[row, : len(body) + 1] = True
    return inputs, targets, mask


class PatchByteLM(nn.Module):
    """Byte-compositional patch encoder, causal trunk, and local byte decoder."""

    def __init__(
        self,
        d_model: int = 64,
        d_byte: int = 32,
        d_dec: int = 64,
        n_layer: int = 2,
        n_head: int = 4,
        max_len: int = 512,
        max_patch_len: int = MAX_PATCH_LEN,
        decoder_type: str = "gru",
        encoder_pooling: str = "mean",
        trunk_type: str = "transformer",
        exact_slots: int = 0,
    ) -> None:
        super().__init__()
        if decoder_type not in ("gru", "transformer"):
            raise ValueError(f"unknown decoder_type: {decoder_type}")
        if encoder_pooling not in ("mean", "cross"):
            raise ValueError(f"unknown encoder_pooling: {encoder_pooling}")
        if trunk_type not in ("transformer", "delta_int8"):
            raise ValueError(f"unknown trunk_type: {trunk_type}")
        self.decoder_type = decoder_type
        self.encoder_pooling = encoder_pooling
        self.trunk_type = trunk_type
        self.n_head = n_head
        self.max_patch_len = max_patch_len
        self.byte_embedding = nn.Embedding(DECODER_VOCAB, d_byte)
        self.intra_position = nn.Embedding(max_patch_len, d_byte)
        self.patch_projection = nn.Linear(d_byte, d_model)
        if encoder_pooling == "cross":
            self.pool_query = nn.Parameter(torch.randn(d_model) * 0.02)
            self.pool_key = nn.Linear(d_byte, d_model)
            self.pool_value = nn.Linear(d_byte, d_model)
            self.pool_out = nn.Linear(d_model, d_model)
        self.patch_position = nn.Embedding(max_len, d_model)
        if trunk_type == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_head,
                dim_feedforward=4 * d_model,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.trunk = nn.TransformerEncoder(layer, num_layers=n_layer)
            self.delta_mixers = nn.ModuleList()
            self.delta_norms1 = nn.ModuleList()
            self.delta_ffns = nn.ModuleList()
            self.delta_norms2 = nn.ModuleList()
        else:
            self.trunk = None
            self.delta_mixers = nn.ModuleList(
                [
                    TopKInt8DeltaMixer(d_model=d_model, exact_slots=exact_slots)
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
        self.hidden_to_decoder = nn.Linear(d_model, d_dec)
        self.decoder_embedding = nn.Embedding(DECODER_VOCAB, d_dec)
        self.decoder_position = nn.Embedding(max_patch_len + 1, d_dec)
        if decoder_type == "gru":
            self.decoder = nn.GRU(
                input_size=d_dec, hidden_size=d_dec, num_layers=1, batch_first=True
            )
        else:
            decoder_layer = nn.TransformerEncoderLayer(
                d_model=d_dec,
                nhead=n_head,
                dim_feedforward=4 * d_dec,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=1)
        self.decoder_head = nn.Linear(d_dec, DECODER_VOCAB)

    def encode_patches(
        self, context_patches: torch.Tensor, context_mask: torch.Tensor
    ) -> torch.Tensor:
        patch_len = context_patches.shape[2]
        byte_positions = torch.arange(patch_len, device=context_patches.device)
        encoded = self.byte_embedding(context_patches) + self.intra_position(
            byte_positions
        )
        encoded = encoded * context_mask.unsqueeze(-1)
        if self.encoder_pooling == "mean":
            lengths = context_mask.sum(dim=2, keepdim=True).clamp(min=1)
            return self.patch_projection(encoded.sum(dim=2) / lengths)

        batch, seq_len, patch_len = context_patches.shape
        d_model = self.patch_projection.out_features
        head_dim = d_model // self.n_head
        keys = self.pool_key(encoded).view(
            batch, seq_len, patch_len, self.n_head, head_dim
        )
        values = self.pool_value(encoded).view(
            batch, seq_len, patch_len, self.n_head, head_dim
        )
        query = self.pool_query.view(1, 1, 1, self.n_head, head_dim).expand(
            batch, seq_len, 1, self.n_head, head_dim
        )
        scores = torch.einsum(
            "bshd,bshld->bshl", query.squeeze(2), keys.permute(0, 1, 3, 2, 4)
        ) / math.sqrt(head_dim)
        scores = scores.masked_fill(
            ~context_mask.view(batch, seq_len, 1, patch_len), -1e9
        )
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum(
            "bshl,bshld->bshd", weights, values.permute(0, 1, 3, 2, 4)
        )
        pooled = pooled.reshape(batch, seq_len, d_model)
        return self.pool_out(pooled)

    def decode_patches(
        self, condition: torch.Tensor, decoder_inputs: torch.Tensor
    ) -> torch.Tensor:
        batch, seq_len = condition.shape[0], condition.shape[1]
        decoder_positions = torch.arange(
            decoder_inputs.shape[2], device=decoder_inputs.device
        )
        decoder_hidden = (
            self.decoder_embedding(decoder_inputs)
            + self.decoder_position(decoder_positions)
            + condition.unsqueeze(2)
        )
        flat_hidden = decoder_hidden.view(
            batch * seq_len, decoder_inputs.shape[2], -1
        )
        if self.decoder_type == "gru":
            initial = torch.tanh(condition.reshape(batch * seq_len, -1)).unsqueeze(0)
            decoded, _ = self.decoder(flat_hidden, initial)
        else:
            # flat_hidden already carries condition broadcast over byte positions.
            byte_len = decoder_inputs.shape[2]
            byte_mask = torch.triu(
                torch.full(
                    (byte_len, byte_len), float("-inf"), device=flat_hidden.device
                ),
                diagonal=1,
            )
            decoded = self.decoder(flat_hidden, mask=byte_mask)
        logits = self.decoder_head(decoded)
        return logits.view(
            batch, seq_len, decoder_inputs.shape[2], DECODER_VOCAB
        )

    def forward(
        self,
        context_patches: torch.Tensor,
        context_mask: torch.Tensor,
        decoder_inputs: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = context_patches.shape[1]
        patch_vectors = self.encode_patches(context_patches, context_mask)

        positions = torch.arange(seq_len, device=context_patches.device).unsqueeze(0)
        hidden = patch_vectors + self.patch_position(positions)
        if self.trunk_type == "delta_int8":
            for mixer, norm1, ffn, norm2 in zip(
                self.delta_mixers,
                self.delta_norms1,
                self.delta_ffns,
                self.delta_norms2,
                strict=True,
            ):
                hidden = hidden + mixer.forward_chunked(norm1(hidden))
                hidden = hidden + ffn(norm2(hidden))
        else:
            mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=hidden.device),
                diagonal=1,
            )
            hidden = self.trunk(hidden, mask=mask)
        hidden = self.final_norm(hidden)

        condition = self.hidden_to_decoder(hidden)
        return self.decode_patches(condition, decoder_inputs)


def _window_batch(
    patches: list[bytes],
    starts: list[int],
    seq_len: int,
    device: torch.device,
    max_patch_len: int = MAX_PATCH_LEN,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    contexts: list[bytes] = []
    targets: list[bytes] = []
    for start in starts:
        contexts.extend(patches[start : start + seq_len])
        targets.extend(patches[start + 1 : start + seq_len + 1])
    context_ids, context_mask = _batch_patches(contexts, max_patch_len)
    decoder_inputs, decoder_targets, decoder_mask = _decoder_batch(
        targets, max_patch_len
    )
    shape = (len(starts), seq_len)
    return (
        context_ids.view(*shape, max_patch_len).to(device),
        context_mask.view(*shape, max_patch_len).to(device),
        decoder_inputs.view(*shape, max_patch_len + 1).to(device),
        decoder_targets.view(*shape, max_patch_len + 1).to(device),
        decoder_mask.view(*shape, max_patch_len + 1).to(device),
    )


def _masked_loss(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    losses = F.cross_entropy(
        logits.reshape(-1, DECODER_VOCAB), targets.reshape(-1), reduction="none"
    ).view_as(mask)
    return (losses * mask).sum() / mask.sum().clamp(min=1)


def _evaluate(
    model: PatchByteLM,
    patches: list[bytes],
    seq_len: int,
    device,
    max_patch_len: int = MAX_PATCH_LEN,
) -> float:
    if len(patches) < 2:
        raise ValueError("evaluation split has no predictable patches")
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    with torch.no_grad():
        for start in range(1, len(patches), 32):
            ends = list(range(start, min(start + 32, len(patches))))
            contexts: list[bytes] = []
            targets: list[bytes] = []
            for target_index in ends:
                history = patches[max(0, target_index - seq_len) : target_index]
                contexts.extend([b""] * (seq_len - len(history)) + history)
                targets.append(patches[target_index])
            context_ids, context_mask = _batch_patches(contexts, max_patch_len)
            _decoder_inputs, decoder_targets, decoder_mask = _decoder_batch(
                targets, max_patch_len
            )
            shape = (len(ends), seq_len)
            decoder_inputs = torch.full(
                (*shape, max_patch_len + 1), BYTE_BOS_EOP, dtype=torch.long
            )
            decoder_inputs[:, -1, :] = _decoder_inputs
            logits = model(
                context_ids.view(*shape, max_patch_len).to(device),
                context_mask.view(*shape, max_patch_len).to(device),
                decoder_inputs.to(device),
            )[:, -1, :, :]
            losses = F.cross_entropy(
                logits.reshape(-1, DECODER_VOCAB),
                decoder_targets.reshape(-1).to(device),
                reduction="none",
            ).view_as(decoder_mask)
            total_nats += float((losses * decoder_mask.to(device)).sum().item())
            total_bytes += sum(len(patches[index]) for index in ends)
    return (total_nats / total_bytes) / math.log(2.0)


def train_patch_evaluate(
    steps: int = 100,
    seq_len: int = 64,
    batch_size: int = 8,
    d_model: int = 64,
    d_byte: int = 32,
    d_dec: int = 64,
    n_layer: int = 2,
    n_head: int = 4,
    lr: float = 3e-3,
    warmup_steps: int | None = None,
    device: str | None = None,
    sample_name: str = "spanish",
    seed: int = 42,
    max_patch_len: int = MAX_PATCH_LEN,
    decoder_type: str = "gru",
    pretrain_steps: int = 0,
    corpus_source: str = "synthetic",
    encoder_pooling: str = "mean",
    corpus_cap: int = 32768,
    trunk_type: str = "transformer",
    exact_slots: int = 0,
) -> dict:
    torch.manual_seed(seed)
    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    corpus = build_patch_corpus(
        sample_name,
        max_patch_len=max_patch_len,
        corpus_source=corpus_source,
        corpus_cap=corpus_cap,
    )
    train_patches = corpus["train_patches"]

    model = PatchByteLM(
        d_model=d_model,
        d_byte=d_byte,
        d_dec=d_dec,
        n_layer=n_layer,
        n_head=n_head,
        max_patch_len=max_patch_len,
        decoder_type=decoder_type,
        encoder_pooling=encoder_pooling,
        trunk_type=trunk_type,
        exact_slots=exact_slots,
    ).to(resolved_device)

    pretrain_seconds = 0.0
    if pretrain_steps > 0:
        pretrain_params = (
            list(model.byte_embedding.parameters())
            + list(model.intra_position.parameters())
            + list(model.patch_projection.parameters())
            + list(model.hidden_to_decoder.parameters())
            + list(model.decoder_embedding.parameters())
            + list(model.decoder_position.parameters())
            + list(model.decoder.parameters())
            + list(model.decoder_head.parameters())
        )
        pretrain_optimizer = torch.optim.AdamW(
            pretrain_params, lr=lr, weight_decay=0.01
        )
        pretrain_warmup = max(1, pretrain_steps // 10)
        pretrain_scheduler = torch.optim.lr_scheduler.LambdaLR(
            pretrain_optimizer,
            lr_lambda=lambda current: lr_at_step(
                current, pretrain_steps, 1.0, pretrain_warmup
            ),
        )
        pretrain_started = time.perf_counter()
        model.train()
        for _ in range(pretrain_steps):
            indices = torch.randint(
                0, len(train_patches), (batch_size * seq_len,)
            ).tolist()
            batch_patches = [train_patches[index] for index in indices]
            batch_ids, batch_mask = _batch_patches(batch_patches, max_patch_len)
            dec_in, dec_targets, dec_mask = _decoder_batch(
                batch_patches, max_patch_len
            )
            batch_shape = (len(batch_patches), 1)
            vectors = model.encode_patches(
                batch_ids.view(*batch_shape, max_patch_len).to(resolved_device),
                batch_mask.view(*batch_shape, max_patch_len).to(resolved_device),
            )
            condition = model.hidden_to_decoder(vectors)
            logits = model.decode_patches(
                condition,
                dec_in.view(*batch_shape, max_patch_len + 1).to(resolved_device),
            )
            loss = _masked_loss(
                logits,
                dec_targets.view(*batch_shape, max_patch_len + 1).to(resolved_device),
                dec_mask.view(*batch_shape, max_patch_len + 1).to(resolved_device),
            )
            pretrain_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pretrain_params, 1.0)
            pretrain_optimizer.step()
            pretrain_scheduler.step()
        pretrain_seconds = time.perf_counter() - pretrain_started

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    resolved_warmup = max(1, steps // 10) if warmup_steps is None else warmup_steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda current: lr_at_step(current, steps, 1.0, resolved_warmup),
    )

    max_start = len(train_patches) - seq_len - 1
    if max_start <= 0:
        raise ValueError("training split is shorter than the requested sequence")

    model.train()
    train_seconds = 0.0
    last_loss = 0.0
    for _ in range(steps):
        step_started = time.perf_counter()
        starts = torch.randint(0, max_start + 1, (batch_size,)).tolist()
        context, context_mask, dec_in, dec_targets, dec_mask = _window_batch(
            train_patches, starts, seq_len, resolved_device, max_patch_len
        )
        logits = model(context, context_mask, dec_in)
        loss = _masked_loss(logits, dec_targets, dec_mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_seconds += time.perf_counter() - step_started
        last_loss = float(loss.item())

    bits_per_byte = _evaluate(
        model, corpus["eval_patches"], seq_len, resolved_device, max_patch_len
    )
    return {
        "mode": "patch-compositional",
        "sample": sample_name,
        "corpus_source": corpus_source,
        "corpus_cap": corpus_cap,
        "device": str(resolved_device),
        "steps": steps,
        "max_patch_len": max_patch_len,
        "decoder_type": decoder_type,
        "encoder_pooling": encoder_pooling,
        "trunk_type": trunk_type,
        "exact_slots": exact_slots,
        "pretrain_steps": pretrain_steps,
        "pretrain_seconds": pretrain_seconds,
        "train_seconds": train_seconds,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_patches": len(train_patches),
        "eval_patches": len(corpus["eval_patches"]),
        "eval_bytes": len(corpus["eval_bytes"]),
        "last_train_loss": last_loss,
        "bits_per_byte": bits_per_byte,
    }


def main() -> None:
    result = train_patch_evaluate(
        steps=150, seq_len=64, batch_size=8, d_model=64, d_byte=32, d_dec=64, n_layer=2
    )
    print(
        f"patch-compositional bits/byte={result['bits_per_byte']:.4f} "
        f"params={result['parameters']} train={result['train_seconds']:.1f}s "
        f"device={result['device']}"
    )


if __name__ == "__main__":
    main()

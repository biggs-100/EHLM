"""Top-k expanded int8 delta-rule sequence mixer.

Keys and queries are expanded through a fixed random projection, kept to the
largest ``topk`` ReLU activations, and normalized. The recurrent state is a
value-by-expanded-key matrix that is quantized to int8 range after every
write (with a straight-through estimator so gradients still flow). This is
the reference sequential form; a chunkwise kernel is future work.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKInt8DeltaMixer(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        expanded_dim: int = 255,
        topk: int = 8,
        seed: int = 1234,
        quantize_state: bool = True,
        exact_slots: int = 0,
        exact_threshold: float = 0.9,
        soft_slots: bool = False,
        slot_temperature: float = 0.1,
        slot_blend: float = 0.5,
        slot_quantization: str = "float32",
    ) -> None:
        super().__init__()
        if topk < 1 or topk > expanded_dim:
            raise ValueError("topk must be within [1, expanded_dim]")
        if exact_slots < 0:
            raise ValueError("exact_slots must be non-negative")
        if not -1.0 <= exact_threshold <= 1.0:
            raise ValueError("exact_threshold must be within [-1, 1]")
        if slot_temperature <= 0:
            raise ValueError("slot_temperature must be positive")
        if not 0.0 <= slot_blend <= 1.0:
            raise ValueError("slot_blend must be within [0, 1]")
        if slot_quantization not in ("float32", "int8"):
            raise ValueError("slot_quantization must be float32 or int8")
        self.d_model = d_model
        self.expanded_dim = expanded_dim
        self.topk = topk
        self.quantize_state = quantize_state
        self.exact_slots = exact_slots
        self.exact_threshold = exact_threshold
        self.soft_slots = soft_slots
        self.slot_temperature = slot_temperature
        self.slot_blend = slot_blend
        self.slot_quantization = slot_quantization
        self.slot_hits = 0
        self.slot_queries = 0
        self.slot_admissions = 0
        self.slot_sim_count = 0
        self.slot_sim_sum = 0.0
        self.slot_sim_max = 0.0
        self.slot_sim_histogram = [0] * 10
        self.last_slot_positions: torch.Tensor | None = None
        self.last_chosen_positions: torch.Tensor | None = None

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        generator = torch.Generator().manual_seed(seed)
        projection = torch.randn(expanded_dim, d_model, generator=generator)
        projection /= torch.linalg.norm(projection, dim=1, keepdim=True)
        self.register_buffer("expansion", projection, persistent=False)

    def reset_slot_stats(self) -> None:
        self.slot_hits = 0
        self.slot_queries = 0
        self.slot_admissions = 0
        self.slot_sim_count = 0
        self.slot_sim_sum = 0.0
        self.slot_sim_max = 0.0
        self.slot_sim_histogram = [0] * 10

    def _quantize_slot_storage(
        self, tensor: torch.Tensor, dim: int
    ) -> torch.Tensor:
        if self.slot_quantization != "int8":
            return tensor
        scale = (tensor.abs().amax(dim=dim, keepdim=True) / 127.0).clamp(
            min=1e-8
        )
        quantized = torch.clamp(torch.round(tensor / scale), -127, 127) * scale
        return tensor + (quantized - tensor).detach()

    def _expand(self, vectors: torch.Tensor) -> torch.Tensor:
        projected = F.relu(vectors @ self.expansion.T)
        values, indices = torch.topk(projected, k=self.topk, dim=-1)
        expanded = torch.zeros_like(projected)
        expanded.scatter_(-1, indices, values)
        return F.normalize(expanded, dim=-1)

    def _apply_exact_slots(
        self,
        outputs: torch.Tensor,
        queries: torch.Tensor,
        slot_keys: torch.Tensor,
        slot_values: torch.Tensor,
        slot_mask: torch.Tensor,
        slot_positions: torch.Tensor | None = None,
        chosen_positions: torch.Tensor | None = None,
        output_positions: slice | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.exact_slots == 0:
            return outputs
        similarities = torch.einsum("bce,bse->bcs", queries, slot_keys)
        similarities = similarities.masked_fill(
            ~slot_mask.unsqueeze(1), -2.0
        )
        best, chosen = similarities.max(dim=2)
        self.slot_queries += outputs.shape[0] * outputs.shape[1]
        self.slot_hits += int((best > self.exact_threshold).sum().item())
        valid_best = best[slot_mask.any(dim=1)].detach().reshape(-1)
        if valid_best.numel():
            self.slot_sim_count += int(valid_best.numel())
            self.slot_sim_sum += float(valid_best.sum().item())
            self.slot_sim_max = max(
                self.slot_sim_max, float(valid_best.max().item())
            )
            buckets = (valid_best * 10).floor().long().clamp(0, 9)
            counts = torch.bincount(buckets, minlength=10).tolist()
            for index, count in enumerate(counts):
                self.slot_sim_histogram[index] += int(count)
        if (
            slot_positions is not None
            and chosen_positions is not None
            and output_positions is not None
        ):
            gathered_positions = slot_positions.gather(1, chosen)
            valid = slot_mask.any(dim=1).unsqueeze(1).expand_as(gathered_positions)
            chosen_positions[:, output_positions] = torch.where(
                valid,
                gathered_positions,
                torch.full_like(gathered_positions, -1),
            )
        if self.soft_slots:
            weights = torch.softmax(
                similarities / self.slot_temperature, dim=2
            )
            weights = weights * slot_mask.unsqueeze(1).to(dtype=weights.dtype)
            weights = weights / weights.sum(dim=2, keepdim=True).clamp(min=1e-8)
            soft_read = torch.einsum("bcs,bsv->bcv", weights, slot_values)
            blended = (1.0 - self.slot_blend) * outputs + self.slot_blend * soft_read
            valid_any = slot_mask.any(dim=1).view(-1, 1, 1)
            return torch.where(valid_any, blended, outputs)
        gathered = slot_values.gather(
            1, chosen.unsqueeze(-1).expand(-1, -1, slot_values.shape[2])
        )
        return torch.where(
            (best > self.exact_threshold).unsqueeze(-1), gathered, outputs
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = inputs.shape
        queries = self._expand(self.q_proj(inputs))
        keys = self._expand(self.k_proj(inputs))
        values = self.v_proj(inputs)

        state = torch.zeros(
            batch,
            self.d_model,
            self.expanded_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )
        outputs = []
        slot_data: list[list[tuple[float, torch.Tensor, torch.Tensor, int]]] = [
            [] for _ in range(batch)
        ]
        chosen_positions = torch.full(
            (batch, seq_len), -1, dtype=torch.long, device=inputs.device
        )
        for step in range(seq_len):
            key = keys[:, step]
            predicted = torch.einsum("bve,be->bv", state, key)
            residual = values[:, step] - predicted
            bigram_error = None
            if self.exact_slots and step > 0:
                bigram_predicted = torch.einsum(
                    "bve,be->bv", state, keys[:, step - 1]
                )
                bigram_error = (values[:, step] - bigram_predicted).norm(dim=1)
            state = state + torch.einsum("bv,be->bve", residual, key)

            if self.quantize_state:
                scale = (state.abs().amax(dim=(1, 2), keepdim=True) / 127.0).clamp(
                    min=1e-8
                )
                quantized = (
                    torch.clamp(torch.round(state / scale), -127, 127) * scale
                )
                state = state + (quantized - state).detach()

            output = torch.einsum("bve,be->bv", state, queries[:, step])
            if self.exact_slots and any(slot_data):
                zero_key = torch.zeros(
                    self.expanded_dim, dtype=inputs.dtype, device=inputs.device
                )
                zero_value = torch.zeros(
                    self.d_model, dtype=inputs.dtype, device=inputs.device
                )
                slot_keys = torch.stack(
                    [
                        torch.stack(
                            [entry[1] for entry in entries]
                            + [zero_key] * (self.exact_slots - len(entries))
                        )
                        for entries in slot_data
                    ]
                )
                slot_values = torch.stack(
                    [
                        torch.stack(
                            [entry[2] for entry in entries]
                            + [zero_value] * (self.exact_slots - len(entries))
                        )
                        for entries in slot_data
                    ]
                )
                slot_mask = torch.tensor(
                    [
                        [position < len(entries) for position in range(self.exact_slots)]
                        for entries in slot_data
                    ],
                    dtype=torch.bool,
                    device=inputs.device,
                )
                slot_positions = torch.tensor(
                    [
                        [entry[3] for entry in entries]
                        + [-1] * (self.exact_slots - len(entries))
                        for entries in slot_data
                    ],
                    dtype=torch.long,
                    device=inputs.device,
                )
                output = self._apply_exact_slots(
                    output.unsqueeze(1),
                    queries[:, step].unsqueeze(1),
                    slot_keys,
                    slot_values,
                    slot_mask,
                    slot_positions=slot_positions,
                    chosen_positions=chosen_positions,
                    output_positions=slice(step, step + 1),
                ).squeeze(1)
            outputs.append(output)

            if self.exact_slots and bigram_error is not None:
                with torch.no_grad():
                    errors = bigram_error.detach()
                for batch_index in range(batch):
                    entries = slot_data[batch_index]
                    error = float(errors[batch_index].item())
                    stored_key = self._quantize_slot_storage(
                        keys[batch_index, step - 1], dim=0
                    )
                    stored_value = self._quantize_slot_storage(
                        values[batch_index, step], dim=0
                    )
                    if len(entries) < self.exact_slots:
                        entries.append((error, stored_key, stored_value, step))
                        self.slot_admissions += 1
                    else:
                        smallest = min(
                            range(len(entries)), key=lambda slot: entries[slot][0]
                        )
                        if error > entries[smallest][0]:
                            entries[smallest] = (
                                error,
                                stored_key,
                                stored_value,
                                step,
                            )
                            self.slot_admissions += 1

        if self.exact_slots:
            positions = torch.full(
                (batch, self.exact_slots),
                -1,
                dtype=torch.long,
                device=inputs.device,
            )
            for batch_index, entries in enumerate(slot_data):
                for slot, entry in enumerate(entries):
                    positions[batch_index, slot] = entry[3]
            self.last_slot_positions = positions.detach()
            self.last_chosen_positions = chosen_positions.detach()
        else:
            self.last_slot_positions = None
            self.last_chosen_positions = None

        return self.o_proj(torch.stack(outputs, dim=1))

    def forward_chunked(
        self, inputs: torch.Tensor, chunk_size: int | None = None
    ) -> torch.Tensor:
        """Chunkwise delta scan; int8 quantization happens at chunk boundaries."""
        if chunk_size is None:
            chunk_size = 1024 if inputs.shape[0] == 1 else 128
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        batch, seq_len, _ = inputs.shape
        queries = self._expand(self.q_proj(inputs))
        keys = self._expand(self.k_proj(inputs))
        values = self.v_proj(inputs)

        state = torch.zeros(
            batch,
            self.d_model,
            self.expanded_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )
        outputs = []
        slot_keys = torch.zeros(
            batch, self.exact_slots, self.expanded_dim, dtype=inputs.dtype, device=inputs.device
        )
        slot_values = torch.zeros(
            batch, self.exact_slots, self.d_model, dtype=inputs.dtype, device=inputs.device
        )
        slot_errors = torch.full(
            (batch, self.exact_slots), -1.0, dtype=inputs.dtype, device=inputs.device
        )
        slot_mask = torch.zeros(
            batch, self.exact_slots, dtype=torch.bool, device=inputs.device
        )
        previous_key = torch.zeros(
            batch, self.expanded_dim, dtype=inputs.dtype, device=inputs.device
        )
        slot_positions = torch.full(
            (batch, self.exact_slots),
            -1,
            dtype=torch.long,
            device=inputs.device,
        )
        chosen_positions = torch.full(
            (batch, seq_len), -1, dtype=torch.long, device=inputs.device
        )
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            chunk_keys = keys[:, start:end]
            chunk_queries = queries[:, start:end]
            chunk_values = values[:, start:end]

            residuals = chunk_values - torch.einsum(
                "bve,bce->bcv", state, chunk_keys
            )
            gram = torch.einsum("bce,bde->bcd", chunk_keys, chunk_keys)
            lower = torch.tril(gram, diagonal=-1)
            system = torch.eye(
                end - start, dtype=inputs.dtype, device=inputs.device
            ) + lower
            updates = torch.linalg.solve_triangular(
                system, residuals, upper=False
            )
            previous_keys = torch.cat(
                [previous_key.unsqueeze(1), chunk_keys[:, :-1]], dim=1
            )
            bigram_base = torch.einsum("bve,bce->bcv", state, previous_keys)
            shifted = torch.zeros_like(gram)
            shifted[:, :, 1:] = gram[:, :, :-1]
            bigram_pred = bigram_base + torch.einsum(
                "bsv,bst->btv", updates, torch.triu(shifted, diagonal=1)
            )
            bigram_errors = torch.linalg.norm(chunk_values - bigram_pred, dim=2)
            candidate_mask = torch.ones(
                batch, chunk_keys.shape[1], dtype=torch.bool, device=inputs.device
            )
            if start == 0:
                candidate_mask[:, 0] = False

            affinity = torch.einsum("bse,bte->bst", chunk_keys, chunk_queries)
            chunk_outputs = torch.einsum(
                "bve,bce->bcv", state, chunk_queries
            ) + torch.einsum("bsv,bst->btv", updates, torch.triu(affinity))
            if self.exact_slots:
                chunk_outputs = self._apply_exact_slots(
                    chunk_outputs,
                    chunk_queries,
                    slot_keys,
                    slot_values,
                    slot_mask,
                    slot_positions=slot_positions,
                    chosen_positions=chosen_positions,
                    output_positions=slice(start, end),
                )
            outputs.append(chunk_outputs)

            state = state + torch.einsum("bcv,bce->bve", updates, chunk_keys)
            if self.quantize_state:
                scale = (state.abs().amax(dim=(1, 2), keepdim=True) / 127.0).clamp(
                    min=1e-8
                )
                quantized = (
                    torch.clamp(torch.round(state / scale), -127, 127) * scale
                )
                state = state + (quantized - state).detach()

            if self.exact_slots:
                stored_keys = self._quantize_slot_storage(previous_keys, dim=2)
                stored_values = self._quantize_slot_storage(chunk_values, dim=2)
                all_keys = torch.cat([slot_keys, stored_keys], dim=1)
                all_values = torch.cat([slot_values, stored_values], dim=1)
                all_errors = torch.cat(
                    [
                        slot_errors,
                        torch.where(candidate_mask, bigram_errors, -1.0),
                    ],
                    dim=1,
                )
                all_mask = torch.cat([slot_mask, candidate_mask], dim=1)
                candidate_positions = torch.arange(
                    start, end, device=inputs.device
                ).unsqueeze(0).expand(batch, -1)
                all_positions = torch.cat(
                    [slot_positions, candidate_positions], dim=1
                )
                keep = min(self.exact_slots, all_errors.shape[1])
                top_errors, top_indices = torch.topk(all_errors, k=keep, dim=1)
                self.slot_admissions += int(
                    (top_indices >= self.exact_slots).sum().item()
                )
                slot_keys = all_keys.gather(
                    1,
                    top_indices.unsqueeze(-1).expand(
                        -1, -1, self.expanded_dim
                    ),
                )
                slot_values = all_values.gather(
                    1, top_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
                )
                slot_mask = all_mask.gather(1, top_indices)
                slot_positions = all_positions.gather(1, top_indices)
                slot_errors = top_errors
                if keep < self.exact_slots:
                    pad = self.exact_slots - keep
                    slot_keys = torch.cat(
                        [
                            slot_keys,
                            torch.zeros(
                                batch,
                                pad,
                                self.expanded_dim,
                                dtype=inputs.dtype,
                                device=inputs.device,
                            ),
                        ],
                        dim=1,
                    )
                    slot_values = torch.cat(
                        [
                            slot_values,
                            torch.zeros(
                                batch,
                                pad,
                                self.d_model,
                                dtype=inputs.dtype,
                                device=inputs.device,
                            ),
                        ],
                        dim=1,
                    )
                    slot_errors = torch.cat(
                        [
                            slot_errors,
                            torch.full(
                                (batch, pad),
                                -1.0,
                                dtype=inputs.dtype,
                                device=inputs.device,
                            ),
                        ],
                        dim=1,
                    )
                    slot_mask = torch.cat(
                        [
                            slot_mask,
                            torch.zeros(
                                batch, pad, dtype=torch.bool, device=inputs.device
                            ),
                        ],
                        dim=1,
                    )
                    slot_positions = torch.cat(
                        [
                            slot_positions,
                            torch.full(
                                (batch, pad),
                                -1,
                                dtype=torch.long,
                                device=inputs.device,
                            ),
                        ],
                        dim=1,
                    )
            previous_key = chunk_keys[:, -1]

        if self.exact_slots:
            self.last_slot_positions = slot_positions.detach()
            self.last_chosen_positions = chosen_positions.detach()
        else:
            self.last_slot_positions = None
            self.last_chosen_positions = None

        return self.o_proj(torch.cat(outputs, dim=1))

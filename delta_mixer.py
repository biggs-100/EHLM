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
    ) -> None:
        super().__init__()
        if topk < 1 or topk > expanded_dim:
            raise ValueError("topk must be within [1, expanded_dim]")
        self.d_model = d_model
        self.expanded_dim = expanded_dim
        self.topk = topk
        self.quantize_state = quantize_state

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        generator = torch.Generator().manual_seed(seed)
        projection = torch.randn(expanded_dim, d_model, generator=generator)
        projection /= torch.linalg.norm(projection, dim=1, keepdim=True)
        self.register_buffer("expansion", projection, persistent=False)

    def _expand(self, vectors: torch.Tensor) -> torch.Tensor:
        projected = F.relu(vectors @ self.expansion.T)
        values, indices = torch.topk(projected, k=self.topk, dim=-1)
        expanded = torch.zeros_like(projected)
        expanded.scatter_(-1, indices, values)
        return F.normalize(expanded, dim=-1)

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
        for step in range(seq_len):
            key = keys[:, step]
            predicted = torch.einsum("bve,be->bv", state, key)
            residual = values[:, step] - predicted
            state = state + torch.einsum("bv,be->bve", residual, key)

            if self.quantize_state:
                scale = (state.abs().amax(dim=(1, 2), keepdim=True) / 127.0).clamp(
                    min=1e-8
                )
                quantized = (
                    torch.clamp(torch.round(state / scale), -127, 127) * scale
                )
                state = state + (quantized - state).detach()

            outputs.append(torch.einsum("bve,be->bv", state, queries[:, step]))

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

            affinity = torch.einsum("bse,bte->bst", chunk_keys, chunk_queries)
            chunk_outputs = torch.einsum(
                "bve,bce->bcv", state, chunk_queries
            ) + torch.einsum("bsv,bst->btv", updates, torch.triu(affinity))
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

        return self.o_proj(torch.cat(outputs, dim=1))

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
    ) -> None:
        super().__init__()
        if topk < 1 or topk > expanded_dim:
            raise ValueError("topk must be within [1, expanded_dim]")
        self.d_model = d_model
        self.expanded_dim = expanded_dim
        self.topk = topk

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

            scale = (state.abs().amax(dim=(1, 2), keepdim=True) / 127.0).clamp(
                min=1e-8
            )
            quantized = torch.clamp(torch.round(state / scale), -127, 127) * scale
            state = state + (quantized - state).detach()

            outputs.append(torch.einsum("bve,be->bv", state, queries[:, step]))

        return self.o_proj(torch.stack(outputs, dim=1))

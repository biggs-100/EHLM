# Roadmap: a small, cheap model that understands huge contexts

## Outcome

Build our own model that ingests enormous contexts internally — raw bytes in,
patches through a fixed-size recurrent state plus sparse exact memory — and
runs efficiently on this machine (GTX 1650, 4 GB VRAM, 25 GB RAM). The local
donor-plus-retrieval system is a frozen auxiliary branch, not the goal.

Brief (verbatim): "Crear un modelo propio que reinvente el paradigma y sea
eficiente, barato y no pesado".

## Quick path

1. Make the candidate cell trainable at speed (sparse-aware chunkwise scan).
2. Add internal exact memory and measure needle recall inside the context.
3. Learn the patch boundary and local encoder instead of fixed thresholds.
4. Train on real data at increasing scale with donor distillation by stages.
5. Quantize and serve, measuring long-context cost against the transformer.

## Non-goals

- Cloning a 9B model from another 9B.
- Treating retrieval over an external database as the model itself.
- Claiming general parity with frontier models at this scale.
- Training a large model from scratch on this machine.
- Writing custom kernels before the algorithm earns them in PyTorch.

## Evidence so far

| Area | Result | Status |
|---|---|---|
| Entropy segmentation | Beats a toy BPE on synthetic and real samples; tuned relative threshold 2.5 gives 12–17 bytes/patch | Keep as measurement harness; replace fixed thresholds later |
| Compositional patch LM | Ties or loses to BPE twins at equal steps on real corpora; slower decoder | Not yet a quality win |
| Atomic patch LM | Wins bits/byte on small corpora by growing vocabulary to 10,848 patches at 256 KB | Discarded: vocabulary explosion |
| Candidate cell (int8 delta, top-k expansion) | Beats float32 delta in associative recall at equal bytes: 0.840 vs 0.262 at 256 associations | Keep as the mixer candidate |
| Chunkwise scan | Matches sequential without quantization; 36.5 ms vs 1260.8 ms for one mixer at 2048 positions | Keep; needs sparse/fused speed |
| Delta trunk in tiny LM | Ties transformer at 800 steps on real Spanish (2.5830 vs 2.5800 bits/byte), trains slower | Usable but not yet better |
| Donor + retrieval (frozen) | Local qwen2.5:3b answers 4/4 fixed questions with chapter-anchored BM25 | Auxiliary product branch only |

## Target architecture

```text
raw UTF-8 bytes
  -> learned boundary predictor (Phase 3)
  -> local byte encoder per patch (Phase 3)
  -> hybrid trunk (Phase 1-2)
       recurrent int8 delta state, fixed size
       sparse exact slots inside the model (Phase 2)
       n-gram lookup inside the model (later)
  -> local byte decoder per patch
```

The context lives inside the model state and its exact slots. External
retrieval is an auxiliary branch and does not count as model understanding.

## Phases and gates

### Phase 1 — Make the candidate cell trainable at speed

- Implement a sparse-aware chunkwise delta scan that exploits top-k keys.
- Gate: equivalence with the sequential form without quantization, and a
  measured forward at 2048 positions that stops being launch-bound.
- Kill rule: if sparse PyTorch still loses to the transformer trunk by a
  wide margin, write the fused kernel or stop this branch with its numbers.

### Phase 2 — Internal exact memory for needles

- Add admission-controlled exact slots inside the mixer under a fixed byte
  budget, scored by write-time prediction error.
- Gate: needle recall inside a 512/1024-patch context beats delta-only at
  the same total state bytes, with no external index involved.

### Phase 3 — Learned boundary and local encoder

- Replace fixed entropy thresholds with a boundary predictor trained by the
  task loss, targeting roughly 6–8 bytes per patch.
- Replace mean pooling with a local causal encoder per patch.
- Gate: bits/byte at equal steps on real 256 KB corpora beats the current
  compositional model.

### Phase 4 — Data and staged distillation

- Grow real corpora beyond 256 KB per domain with licenses recorded.
- Distill by stages from a donor: frontend first with trunk frozen, then
  joint fine-tuning, following the context curriculum 8K to 256K.
- Gate: bits/byte and downstream checks versus a BPE twin at equal steps
  and declared parameters.

### Phase 5 — Quantize and serve

- Weights at 4 bits, recurrent state int8, exact slots bounded.
- Gate: measured long-context latency and memory on the GTX 1650 against
  the transformer trunk at the same sequence lengths.

## Frozen auxiliary branch

Steps T36–T41 built a local retrieval system around qwen2.5:3b: BM25 with
bigrams, chapter-anchored Spanish chunks, and definition-level code chunks.
It scores 4/4 on its fixed questions. Don Quijote under `data/raw/` is a
benchmark corpus only (gitignored), never a product database. This branch
resumes only if the main path explicitly needs a retrieval baseline.

## Decision rules

- Every phase ends at a gate with a number, not an opinion.
- A failed gate twice in a row stops that branch; results stay in git history.
- New variants enter only to answer the current gate.
- Published baselines stand in for anything this machine cannot run.

## Checklist

- [x] Segmentation measured against BPE on synthetic and real samples
- [x] Candidate cell beats float delta in associative recall at equal bytes
- [x] Chunkwise equivalence pinned by test
- [ ] Sparse-aware scan measured against dense chunkwise at 2048 positions
- [ ] Internal exact slots beat delta-only on in-context needles
- [ ] Learned boundary beats fixed thresholds at equal steps
- [ ] Real-data training beats the BPE twin at equal budget
- [ ] Long-context serving measured on the GTX 1650

## Next step

Phase 1: add a sparse-aware sequential/chunked path to the mixer that uses
only the top-k active key dimensions, prove equivalence without
quantization, and time it at 2048 positions in batch 1 and batch 8.

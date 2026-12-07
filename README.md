# EHLM

Small, cheap, light sequence model research: a fixed-size recurrent state
(int8 delta-rule mixer over sparse top-8 expanded keys) plus exact bigram
slots with a differentiable soft read, so long context lives inside the
architecture instead of an external retrieval store.

Status and evidence live in `odd/tasks/0001-crear-un-modelo.md` and
`docs/roadmap.md`: at an equal int8 state budget of 16,320 bytes per layer,
exact slots beat delta-only on trained in-context needle recall, and a
curriculum reaches 0.9993 accuracy at 1024 positions when coverage is
complete. Open fronts are admission selectivity for long contexts and a
real sparse/fused kernel.

## Run

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Colab smoke test

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/biggs-100/EHLM/blob/master/colab_smoke.ipynb)

The notebook clones this repo, installs dependencies only if torch or numpy
are missing, runs the mixer and needle-bench tests, and replicates the
seed-44 stage-128 diagnostic from the task log.

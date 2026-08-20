# ContextRNN: an educational NumPy reproduction

This repository records my attempt to understand and reimplement selected ideas from:

> Haozhe Shan, Sun Minni, and Lea Duncker. **Separating the what and how of compositional computation to enable reuse and continual learning.** NeurIPS 2025. [Paper](https://arxiv.org/abs/2510.20709) · [Official code](https://github.com/dunckerlab/contextrnn)

The project is a learning reproduction, not a verified reproduction of the paper's results. I wrote a simplified NumPy pipeline for the six cognitive tasks, then used the experiment to study how contextual inference and a context-modulated recurrent network fit together. The current version also documents mistakes found during a later code audit.

## What is implemented

- A synthetic generator for DelayPro/Anti, MemoryPro/Anti, and DMPro/Anti.
- A simplified "what" system: Gaussian-mixture HMM inference with forward-backward messages and online EM-style updates.
- A simplified "how" system: a leaky RNN with context-specific low-rank recurrent components, manual BPTT, and Adam updates in NumPy.
- Sequential task training, simple/strict evaluation, checkpointing, and small equation-level tests.

The main idea I wanted to understand is the separation between:

1. **what computation is needed** - infer a time-varying task epoch from the observed sequence; and
2. **how to perform it** - compose the corresponding low-rank recurrent components.

For a context posterior \(p_t(z)\), the recurrent contribution used here is

\[
W_t^{\mathrm{rec}}\phi(h) = \sum_z p_t(z) U_z V_z^\top \phi(h).
\]

## Scope and limitations

The paper's dynamic incremental initialization in Appendix B.2 is **not fully reproduced**. The default `oracle` mode initializes HMM emission means from the known synthetic task generator so that the inference and RNN paths can be checked separately. This uses information unavailable to the paper's unsupervised learner and therefore cannot support claims about unsupervised context discovery.

Also not reproduced:

- the authors' exact PyTorch training pipeline;
- the full-scale five-seed experiments;
- EWC, OWP, neuromodulated-RNN, and hypernetwork baselines;
- transfer-learning and few-shot compositional-generalization experiments.

The official implementation is linked above and is not vendored into this repository.

## Historical experiment and later audit

An early run used 6 tasks, 100 batches per task, batch size 32, 256 hidden units, rank 3, and seed 42. It took 82.1 minutes on CPU. The recorded simple final accuracies were:

| Task | Recorded accuracy |
|---|---:|
| DelayPro | 0.0% |
| DelayAnti | 23.5% |
| MemoryPro | 9.5% |
| MemoryAnti | 13.0% |
| DMPro | 0.0% |
| DMAnti | 92.5% |

These numbers are retained as a debugging record, **not** as a valid comparison with the paper. A later audit found that the context emission means were never initialized, all 12 contexts were consequently treated as used, and the strict fixation test had its threshold reversed. The old author-code log available to me also stopped during the first task, so it could not establish whether the official model retained earlier tasks.

![Historical training curves](results/historical_run/training_curves.png)

![Historical task timeline](results/historical_run/task_timeline_heatmap.png)

See [the Chinese reproduction report](docs/reproduction_report_zh.md) and [the historical-run note](results/historical_run/README.md) for the full interpretation.

## Code-audit corrections in this version

- Corrected the recurrent mixture to compute \(\sum_z p_t(z)U_zV_z^\top\) without cross-context terms.
- Corrected the strict evaluation rule for the third output dimension.
- Prevented repeated counting of one trial across inner EM iterations.
- Updated only emission components with posterior mass on the current trial.
- Made task generation reproducible through one NumPy random generator.
- Corrected the hidden-size inference when loading checkpoints.
- Replaced the earlier "forward transfer" label with the more accurate "first-to-last accuracy change" because no from-scratch baseline was run.

These corrections have equation-level and smoke-test coverage. I have not rerun the original 82-minute configuration after the audit.

## Setup and quick checks

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Small two-task smoke run:

```powershell
.venv\Scripts\python.exe src\main.py `
  --task_order DelayPro DelayAnti `
  --n_batches 2 --batch_size 2 `
  --eval_every 1 --n_test_trials 4 `
  --n_hid 16 --rank 2 --Nz 12 `
  --context_init oracle --no_checkpoint
```

The default full-scale values mirror several Appendix C settings, but the pure NumPy loop is slow. More importantly, matching hyperparameters does not make this simplified implementation equivalent to the official model.

## AI assistance

AI coding assistants were used substantially for the initial NumPy scaffold, debugging suggestions, refactoring, tests, and documentation. My work in this project was to read the paper, map its main variables and equations into modules, run the code, inspect logs and visualizations, compare behavior with the stated method, and revise my interpretation when the implementation did not support the original claims.

I include this disclosure because the value of the project is the learning and verification process, not a claim that every line was written without assistance. See [AI_ASSISTANCE.md](docs/AI_ASSISTANCE.md) for more detail.

## License and attribution

The code in this repository is an independent educational implementation released under the MIT License. The paper and official repository remain the work of their respective authors; please cite them when using the method.

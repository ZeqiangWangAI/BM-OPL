# BM-OPL: Bregman-Martingale Ontology-Projected Learning

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)

Reference implementation of **BM-OPL** (**Bregman-Martingale Ontology-Projected Learning**), a zero-imputation, strictly proper mathematical framework for training and calibrating discriminative **System One** decision models (`Choice` / `Noul` / `Score` native probability readouts, zero generated tokens) under multi-source block-missing-not-at-random (**Block-MNAR**) labels, ontology-induced positive-unlabeled (**PU**) mappings, unlabeled multi-turn dialogues, and hierarchical/mutual-exclusion constraints.

---

## Core Modules

- **Exact Totally Unimodular (TU) Bregman Projection** (`bm_opl/ontology/polytope.py`, `bm_opl/ontology/projection.py`)
  - Decomposes operational ontology constraints (DAG entailment + mutual exclusion) into independent connected subgraphs and mechanically verifies total unimodularity and exact integer vertex integrality ($\mathcal{L} = \operatorname{conv}(\Omega)$).
  - Computes exact first-argument Bregman projection $\Pi_{\mathcal{M}}^{\Phi_\eta}(\tilde{\mathbf{p}}) = \arg\min_{\mathbf{m}\in\mathcal{M}} D_{\Phi_\eta}(\mathbf{m}\|\tilde{\mathbf{p}})$ for $\Phi_\eta(\mathbf{u}) = \frac{1}{2}\|\mathbf{u}\|_2^2 + \eta\sum_i (u_i\log u_i - u_i)$ via float64 damped dual Newton, with exact analytic backward gradients via the KKT implicit function theorem.

- **Stopping-Time / Doob Martingale Self-Calibration & Composite Local Bregman-PU** (`bm_opl/training/bmopl_loss.py`, `bm_opl/data/propensity.py`)
  - Decomposes 3-state `Choice` probabilities $(p^+_t, p^-_t, p^{\text{insuff}}_t) = (\kappa_t\mu_t, \kappa_t(1-\mu_t), 1-\kappa_t)$ into disclosure completeness $\kappa_t$ (monotone non-decreasing / supermartingale $1-\kappa_t$) and latent polarity $\mu_t = \sigma(z^+_t - z^-_t)$ (Doob martingale $\mathbb{E}[\mu_T \mid \mathcal{F}_t] = \mu_t$).
  - Unifies `exactMatch`, `broadMatch` disjunctions, and `narrowerMatch` single-positive mappings via truncated Hajek inverse-propensity weighting and dataset-local Elkan–Noto capture rates under strictly proper composite Bregman scoring.
  - Supports zero-generation turn/sentence attribution directly via martingale differences $\Delta\mu_t = \mu_t - \mu_{t-1}$.

- **System One Adapters & Competing Methods** (`bm_opl/models/`, `bm_opl/training/oss_methods.py`, `bm_opl/training/trainer.py`)
  - Native differentiable adapters for `GS1` (`gs1_adapter.py`) and `Clef` (`clef_adapter.py`), plus same-backbone autoregressive and fixed-head encoder baselines (`baselines.py`).
  - Controlled single-backbone implementations of competing learning methods (`oss_methods.py`): **ASL**, **Focal Loss**, **FixMatch**, **FreeMatch**, **IGNORE**, **Semantic Loss**, **C-HMCNN**, and **GS1 RLCD/CRPO**.

- **Calibration, Decision Curve Analysis & Conformal Risk Control** (`bm_opl/eval/`)
  - Smooth reliability & class-wise ECE/ACE/Brier/RPS metrics, Vickers–Elkin Decision Curve Analysis (DCA), cluster bootstrap confidence intervals, Split Conformal Risk Control, and robustness probes (`option_flip_rate`, companion-query drift, martingale turn attribution).

---

## Installation & Verification

```bash
git clone https://github.com/ZeqiangWangAI/BM-OPL.git
cd BM-OPL
pip install -e ".[dev]"
python3 -m unittest discover -s tests -v
```

---

## Minimal API Example

### Differentiable Exact TU Bregman Projection

```python
import torch
from bm_opl import build_swdo_polytope, SWDOBregmanProjector

poly = build_swdo_polytope(granularity="session")
projector = SWDOBregmanProjector(poly, eta=0.20)

raw_probs = {
    "swdo:F5_OARS_Question": torch.tensor(0.30, requires_grad=True),
    "swdo:F5_OARS_Question_Open": torch.tensor(0.75, requires_grad=True),
    "swdo:F5_OARS_Question_Closed": torch.tensor(0.45, requires_grad=True),
}
projected = projector.project_query_dict(raw_probs)

# Exact ontology feasibility & KKT implicit backward gradient
loss = projected["swdo:F5_OARS_Question_Open"].pow(2)
loss.backward()
```

### Training & Evaluation Entrypoints

```bash
# Single-stage BM-OPL training (supports modes: r3_martingale, r2_onto_proj, r1_scoped_breg_pu,
# asl, focal, fixmatch, freematch, ignore_spml, semantic_loss, c_hmcnn, rlcd_crpo)
python -m bm_opl.training.trainer \
  --model bigai/GS1-4B \
  --mode r3_martingale \
  --compiled-dir /path/to/compiled \
  --static-dir /path/to/static \
  --out-dir /path/to/runs/bmopl_gs1_4b

# Split Conformal Risk Control calibration & cascade latency benchmark
python -m bm_opl.eval.conformal_cascade --help

# External sealed evaluation runner
python -m bm_opl.eval.run_sealed_eval --help
```

SLURM job templates for multi-GPU HPC clusters are provided under `scripts/isambard/`.

---

## Repository Layout

```text
BM-OPL/
├── bm_opl/
│   ├── config.py                  # Core constants and hyperparameter defaults
│   ├── ontology/                  # Polytope decomposition, TU verifier, dual Newton + KKT backward
│   ├── training/                  # BM-OPL losses, unified trainer, competing methods
│   ├── models/                    # GS1 / Clef adapters and controlled baselines
│   ├── data/                      # OOF covariate propensity, Hajek IPW, Elkan-Noto capture rates
│   └── eval/                      # Calibration, DCA, Conformal Risk Control, probes, sealed runner
├── ontology_schema/               # Public clinical ontology definitions and relation metadata
├── scripts/isambard/              # Parameterized SLURM templates
├── tests/test_axioms.py           # Mathematical axiom & finite-difference Jacobian unit tests
├── pyproject.toml
└── LICENSE                        # Apache-2.0
```

---

## Open-Source Pretrained Weights (Hugging Face)

All five sub-10B BM-OPL models are released under Apache-2.0 with sanitized LoRA adapters, FP32 decision heads, and bilingual (English + Chinese) 150-label documentation:

| Model | Base Architecture | Parameters | Inference Memory |
|---|---|---:|---|
| [JohnWang10086/BM-OPL-GS1-9B](https://huggingface.co/JohnWang10086/BM-OPL-GS1-9B) | `bigai/GS1-9B` | 8.8B | ~34.5 GB (BF16) / ~18 GB (8-bit) |
| [JohnWang10086/BM-OPL-Clef-Flash-9.4B](https://huggingface.co/JohnWang10086/BM-OPL-Clef-Flash-9.4B) | `Cloudflare/clef-flash` | 9.4B | ~22 GB (BF16) |
| [JohnWang10086/BM-OPL-GS1-4B](https://huggingface.co/JohnWang10086/BM-OPL-GS1-4B) | `bigai/GS1-4B` | 4.7B | ~18.5 GB (BF16) / ~9.5 GB (8-bit) |
| [JohnWang10086/BM-OPL-GS1-2B](https://huggingface.co/JohnWang10086/BM-OPL-GS1-2B) | `bigai/GS1-2B` | 2.2B | ~9.0 GB (BF16) / ~4.8 GB (8-bit) |
| [JohnWang10086/BM-OPL-GS1-0.8B](https://huggingface.co/JohnWang10086/BM-OPL-GS1-0.8B) | `bigai/GS1-0.8B` | 0.8B | ~3.6 GB (BF16) |

---

## License

Released under the [Apache License 2.0](LICENSE).

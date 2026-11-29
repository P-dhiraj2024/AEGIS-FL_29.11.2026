# AEGIS-FL

**AEGIS-FL: Conformally Calibrated Multi-Test Edge Filtering for Byzantine-Robust Federated Learning**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

AEGIS-FL is a conformally calibrated multi-test update-filtering framework
that defends **Federated Learning (FL)** against Byzantine poisoning and
backdoor attacks. Edge servers fingerprint each received model update with
layer-wise Johnson-Lindenstrauss sketches and evaluate **four complementary
nonconformity tests**:

| # | Score | Catches |
|---|-------|---------|
| (i) | **VAE anomaly** (hardened by GAN red team) | unusual reconstruction / latent distance |
| (ii) | **Norm excess** (per local-step budget) | scaled or amplified updates |
| (iii) | **Misalignment** with trusted reference | sign-flip, noise, gradient inversion |
| (iv) | **Collusion** (max pairwise cosine) | identical colluding updates (LIE, Min-Max) |

The tests are combined via **Bonferroni-corrected conformal p-values** with
an adaptive significance threshold (ACI), providing a **formal bound** on the
benign false-rejection rate under exchangeability (**Theorem 1**).

Accepted updates are clipped, masked (pairwise SecAgg), and aggregated with
optional **Renyi Differential Privacy** noise. A decaying reputation
mechanism keeps repeatedly flagged clients off the schedule.

---

## Key Results

| Metric | Value |
|--------|-------|
| Mean accuracy under attack (6 datasets, 9 attacks, 30% compromised) | **78.4%** |
| Mean accuracy without attack | 78.9% |
| Significantly better than every baseline (Wilcoxon, p < 0.05) | **79/80** pairs |
| Neurotoxin backdoor success (FedAvg -> AEGIS-FL) | 92.8% -> **46.9%** |
| Clients / rounds / seeds | 500 / 300 / 5 |

---

## Datasets

| Dataset | Domain | Classes |
|---------|--------|---------|
| CICIoT2023 | IoT intrusion detection | 8 |
| Edge-IIoTset | Industrial IoT | 15 |
| SensIT | Sensor / vehicle | 3 |
| Fashion-MNIST | Image classification | 10 |
| FEMNIST | Handwriting recognition | 62 |
| CIFAR-10 | Image classification | 10 |

Place each dataset under `data/raw/<name>/` before running experiments.

---

## Repository Structure

```
AEGIS-FL_29.11.2026/
|-- code/                   # Source code
|   |-- configs/            # YAML experiment configs
|   |-- src/                # Core implementation
|   |   |-- aggregators.py  # FedAvg, robust aggregators
|   |   |-- attacks.py      # Poisoning & backdoor attacks
|   |   |-- detector.py     # VAE + GAN + conformal filter
|   |   |-- models.py       # Neural network architectures
|   |   |-- trainer.py      # FL training loop
|   |   +-- utils.py        # Helpers (sketching, metrics)
|   +-- scripts/            # Run & evaluation scripts
|-- figures/                # Paper figures (PDF)
|-- tables/                 # Paper tables
|-- main.tex                # Main paper (LaTeX)
|-- supplementary.tex       # Supplementary material
|-- references.bib          # BibTeX references
|-- cover.tex               # Cover letter
+-- README.md               # This file
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/P-dhiraj2024/AEGIS-FL_29.11.2026.git
cd AEGIS-FL_29.11.2026

# 2. Set up environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt

# 3. Smoke test (2 rounds, 20 clients, 1 seed)
cd code
python -m src.trainer --config configs/default.yaml --smoke --seed 0

# 4. Full run (300 rounds, 500 clients, seeds 0-4)
for s in 0 1 2 3 4; do
    python -m src.trainer --config configs/default.yaml --seed $s
done
```

---

## Attacks Evaluated

| Attack | Type | Reference |
|--------|------|-----------|
| Sign Flip | Untargeted | -- |
| Gaussian Noise | Untargeted | -- |
| Label Flip | Data poisoning | Tolpegin et al. 2020 |
| LIE | Colluding, optimised | Baruch et al. 2019 |
| Min-Max | Colluding, optimised | Shejwalkar & Jia 2021 |
| Min-Sum | Colluding, optimised | Shejwalkar & Jia 2021 |
| DBA | Distributed backdoor | Xie et al. 2020 |
| Neurotoxin | Durable backdoor | Zhang et al. 2022 |
| Adaptive | Defence-aware | Ours |

## Baselines

Krum, Bulyan, Trimmed Mean, Coordinate-wise Median, FLTrust, FLAME,
FLDetector, FreqFed.

---

## Citation

```bibtex
@article{pandey2026aegisfl,
  title   = {{AEGIS-FL}: Conformally Calibrated Multi-Test Edge Filtering
             for {Byzantine}-Robust Federated Learning},
  author  = {Pandey, Dhiraj and Shukla, Mahendra K. and Pandey, Om Jee},
  journal = {IEEE Transactions on Dependable and Secure Computing},
  year    = {2026},
  note    = {Under review}
}
```

---

## Authors

- **Dhiraj Pandey** -- Department of Electronics Engineering, IIT (BHU) Varanasi
- **Mahendra K. Shukla**, *Senior Member, IEEE* -- ABV-IIITM Gwalior
- **Om Jee Pandey**, *Senior Member, IEEE* -- Department of Electronics Engineering, IIT (BHU) Varanasi

---

## License

This code is released for **academic research purposes only**.
Commercial use requires written permission from the authors.

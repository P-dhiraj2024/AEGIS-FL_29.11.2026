#!/usr/bin/env python3
"""
Upload AEGIS-FL to GitHub.
Repository: https://github.com/P-dhiraj2024/AEGIS-FL_29.11.2026.git

Usage:
    python upload_to_github.py              # full upload
    python upload_to_github.py --dry-run    # preview only (no changes)

No extra dependencies needed — uses only the standard library.
Requires: git installed and GitHub credentials configured
(HTTPS will prompt for username/token, or use SSH if configured).
"""

import subprocess
import sys
import argparse
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
#  Configuration — edit these if needed
# ═══════════════════════════════════════════════════════════════
REPO_URL   = "https://github.com/P-dhiraj2024/AEGIS-FL_29.11.2026.git"
BRANCH     = "main"
COMMIT_MSG = "AEGIS-FL: complete paper, code, figures, and supplementary material"


# ═══════════════════════════════════════════════════════════════
#  .gitignore
# ═══════════════════════════════════════════════════════════════
GITIGNORE = """\
# Python
__pycache__/
*.py[cod]
*.egg-info/
.ipynb_checkpoints/
.pytest_cache/

# Virtual environments
.venv/
venv/
env/

# Data (too large for GitHub — download separately)
data/raw/
data/processed/
data/partitions/

# Experiment results (regenerate locally)
results/
mlruns/

# LaTeX build artefacts
*.aux
*.bbl
*.blg
*.log
*.out
*.toc
*.synctex.gz
*.fls
*.fdb_latexmk
*.nav
*.snm
*.vrb

# OS / IDE
.DS_Store
Thumbs.db
*.swp
.idea/
.vscode/

# Backups
*.bak
*.v?bak

# Secrets
.env
*.pem
*.key
"""


# ═══════════════════════════════════════════════════════════════
#  README.md
# ═══════════════════════════════════════════════════════════════
README = """\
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
"""


# ═══════════════════════════════════════════════════════════════
#  Helper
# ═══════════════════════════════════════════════════════════════
def run(cmd, *, check=True, dry=False):
    """Execute a shell command; print it; return CompletedProcess."""
    print(f"  $ {cmd}")
    if dry:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if stdout:
        print(stdout)
    if stderr:
        print(stderr, file=sys.stderr if result.returncode != 0 else sys.stdout)
    if check and result.returncode != 0:
        print(f"\n  [ERROR] Command failed (exit {result.returncode}). Aborting.")
        sys.exit(1)
    return result


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Upload AEGIS-FL to GitHub"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print every command without executing"
    )
    args = parser.parse_args()
    dry = args.dry_run

    print("=" * 60)
    print("  AEGIS-FL -- GitHub Upload Script")
    print(f"  Repo  : {REPO_URL}")
    print(f"  Branch: {BRANCH}")
    if dry:
        print("  Mode  : DRY RUN (no changes will be made)")
    print("=" * 60)

    # ── Step 1: Write .gitignore ──────────────────────────────
    print("\n[1/7] Writing .gitignore ...")
    if not dry:
        Path(".gitignore").write_text(GITIGNORE, encoding="utf-8")
    print("  -> .gitignore created")

    # ── Step 2: Write README.md ───────────────────────────────
    print("\n[2/7] Writing README.md ...")
    if not dry:
        Path("README.md").write_text(README, encoding="utf-8")
    print("  -> README.md created")

    # ── Step 3: git init (skip if already initialised) ────────
    print("\n[3/7] Initialising git repository ...")
    if Path(".git").exists():
        print("  (already initialised, skipping)")
    else:
        run("git init", dry=dry)

    # ── Step 4: Set branch to main ────────────────────────────
    print("\n[4/7] Setting branch to main ...")
    run(f"git branch -M {BRANCH}", check=False, dry=dry)

    # ── Step 5: Stage all files ───────────────────────────────
    print("\n[5/7] Staging files ...")
    run("git add -A", dry=dry)
    if not dry:
        print("\n  Staged files:")
        run("git status --short", check=False)

    # ── Step 6: Commit ────────────────────────────────────────
    print("\n[6/7] Committing ...")
    if not dry:
        check_result = subprocess.run(
            "git diff --cached --quiet",
            shell=True, capture_output=True
        )
        if check_result.returncode != 0:
            run(f'git commit -m "{COMMIT_MSG}"')
        else:
            print("  (nothing new to commit, tree is clean)")
    else:
        run(f'git commit -m "{COMMIT_MSG}"', dry=True)

    # ── Step 7: Add remote origin & push ──────────────────────
    print("\n[7/7] Setting remote and pushing ...")
    run("git remote remove origin", check=False, dry=dry)
    run(f"git remote add origin {REPO_URL}", dry=dry)
    print()
    run(f"git push -u origin {BRANCH}", dry=dry)

    # ── Done ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if dry:
        print("  DRY RUN complete -- no changes were made.")
        print("  Run without --dry-run to execute for real.")
    else:
        print("  Upload complete!")
        print("  -> https://github.com/P-dhiraj2024/AEGIS-FL_29.11.2026")
    print("=" * 60)


if __name__ == "__main__":
    main()

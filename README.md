# Uncertainty-Aware, Risk-Controlled Spatial Sampling (`rcst`)

Implementation and manuscript repository for:
**"Uncertainty-Aware, Risk-Controlled Submodular Selection under Geometric Constraints for Spatial Transcriptomics."**

## Overview

`rcst` selects physically realizable, non-overlapping circular tissue cores directly from routine H&E whole-slide images (WSIs) to minimize required cores while statistically certifying missed molecular-archetype risk and providing dual spatial--molecular explainability:

1. **Candidate Core Geometry & Softmax Ensemble** ([noisy_or.py](src/rcst/noisy_or.py), [archetype_ensemble.py](src/rcst/archetype_ensemble.py)) — places an overlapping fine grid of circular candidate cores (radius $r$, $d = 2r$) filtered by H&E coverage & tumor purity, scores enclosed patches with an $M$-head patient-bootstrapped categorical softmax ensemble over $A$ intratumoral molecular archetypes, and fits an out-of-fold logistic slide-level presence calibrator $P^+_{i,a}$.
2. **Spatial Coverage & Weighted-Fusion Noisy-OR Objective** ([noisy_or.py](src/rcst/noisy_or.py)) — pairs tumor-weighted spatial coverage $F_i^{\mathrm{spatial}}(S)$ with a weighted fusion of ensemble-averaged noisy-OR capture $\overline{C}_{i,a}(S)$, predicted presence $P^+_{i,a}$, and archetype weights $\omega_a$ to form $F_i(S) = \lambda F_i^{\mathrm{spatial}}(S) + (1 - \lambda) F_i^{\mathrm{molecular}}(S)$.
3. **Constrained Lazy Greedy & Patient-Adaptive Stopping** ([noisy_or.py](src/rcst/noisy_or.py), [optimization.py](src/rcst/optimization.py)) — builds strictly non-overlapping nested core sets ($\|\mathbf{c}_s - \mathbf{c}_{s'}\|_2 \ge d + \delta_{\mathrm{margin}}$) via CELF lazy greedy (with exact binary ILP verification on tractable instances) and halts each patient adaptively once $\widehat{C}_i(S_{i,k}) \ge \theta$ (defaulting to $S_{i,K_i}$ under the H&E-only abstention floor $Z_i < \epsilon$).
4. **Offline Patient-Level Risk Calibration** ([rcps.py](src/rcst/rcps.py), [crc.py](src/rcst/crc.py)) — locks a single certified threshold $\widehat{\theta}_\delta$ once offline on $N_{\mathrm{cal}}$ eligible calibration patients with ST ground truth using:
   - **High-Probability Fixed-Sequence RCPS (Hoeffding--Bentkus bound):** $\Pr_{\mathcal{D}_{\mathrm{cal}}}[R(\widehat{\theta}_\delta) \le \alpha] \ge 1 - \delta$ (zero-loss floor $N_{\mathrm{cal}} \ge \lceil \log(\delta) / \log(1-\alpha) \rceil$).
   - **Small-Cohort Marginal Conformal Risk Control (Angelopoulos et al., 2024):** $\mathbb{E}[L_{\mathrm{test}}(\widehat{\theta})] \le \alpha$ (practical even on smaller single cohorts with $N_{\mathrm{cal}} > \alpha^{-1} - 1$).
5. **Dual Contrastive & Molecular Explainability** ([explainability.py](src/rcst/explainability.py)) — explains every selected core $x$ from H&E alone via:
   - *Attention-like contrastive spatial attribution:* patch coverage attention $\alpha_{x \to u}$ plus exact greedy advantage decomposition against nearby rejected cores ($z, a$) across novel molecular gain, ensemble agreement, and uncovered tumor tissue.
   - *Molecular & genetic pathway explainability:* archetype-projected gene signatures $\hat{\mathbf{g}}_x = \sum_a \bar{p}_{x,a}\boldsymbol{\mu}_a$, differential markers $\hat{\mathbf{g}}_x - \hat{\mathbf{g}}_z$, inter-core genetic complementarity, and quantitative ST-grounded faithfulness/grounding audits.

## Repository Layout

```text
risk-controlled-st-sampling/
├── configs/phase0_protocol.yaml     # Frozen protocol constants
├── docs/                            # Phase 0 Go/No-Go protocol & HEST-1k dataset guide
├── manifests/                       # Frozen HEST v1.3.0 Kidney ccRCC (24 pts) & Breast IDC (31+5 pts) manifests
├── notebooks/
│   └── kaggle_hest1k_experiments.ipynb  # Ready-to-import Kaggle GPU notebook (Tracks 1 & 2 + Stage 5 audit)
├── paper/                           # LaTeX journal draft, vector Figure 1 PDF, Appendix proofs & verified BibTeX
├── src/rcst/
│   ├── archetype_ensemble.py        # M-head softmax ensemble + OOF logistic presence calibrator P^+_{i,a}
│   ├── noisy_or.py                  # Spatial + noisy-OR molecular capture, CELF greedy, adaptive stopping, ST-oracle
│   ├── rcps.py                      # Fixed-sequence Hoeffding-Bentkus RCPS & adaptive Marginal CRC
│   ├── explainability.py            # Stage 5 dual contrastive attribution, gene projection & ST-grounded audit
│   ├── adaptive_pipeline.py         # End-to-end adaptive vs fixed-budget multi-baseline benchmark + explainability
│   ├── geometry.py / prediction.py  # Overlap-corrected quadrature geometry & regression ensemble
│   ├── similarity.py / rarity.py    # Similarity kernels, reference archetypes, rarity weights
│   ├── optimization.py              # Constrained Lazy Greedy, Exact ILP (HiGHS / branch-and-bound)
│   ├── crc.py / splits.py           # Fixed-budget CRC, patient-disjoint Train/Cal/Test & LOCO splits
│   └── data/                        # Synthetic multi-cohort generator & HEST-1k metadata/AnnData adapter
├── scripts/
│   ├── run_hest_real_experiments.py # Real HEST-1k streaming GPU encoder + Tracks 1/2 + LOCO + LaTeX tables
│   ├── run_adaptive_benchmark.py    # Run finalized 5-stage Adaptive Sampling + RCPS/CRC + Explainability audit
│   ├── generate_method_figure.py    # Regenerate aligned 5-stage vector PDF figure (paper/figures/fig1_method.pdf)
│   ├── run_phase0_pilot.py          # Run Phase 0 geometry, ILP gap, and baseline feasibility pilot
│   ├── audit_hest_cohorts.py        # Audit HEST-1k metadata CSV for patient counts & CRC/RCPS feasibility
│   ├── build_phase0_manifests.py    # Regenerate frozen Kidney ccRCC & Breast IDC manifests from HEST CSV
│   └── download_hest_manifest.py    # Selective Hugging Face downloader (st_only / patches / full)
└── tests/                           # Unit, statistical-guarantee, and explainability faithfulness tests
```

## Quickstart (Local CPU or Kaggle GPU)

### 1. Clone and install (NumPy-only core runs anywhere)
```bash
git clone https://github.com/aazzaabidi/risk-controlled-st-sampling.git
cd risk-controlled-st-sampling
pip install -e .
```
For real HEST-1k `.h5ad` / `.h5` files, PyTorch foundation models, and HiGHS ILP on Kaggle / 64-bit GPU environments:
```bash
pip install -e ".[ilp,ml,hest,dev]"
```

### 2. Run unit tests
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

### 3. Run the 5-Stage Adaptive Risk-Controlled & Explainability Benchmark
```bash
PYTHONPATH=src python scripts/run_adaptive_benchmark.py --n-patients 60 --alpha 0.20 --delta 0.10
```

### 4. Selectively download curated HEST-1k cohorts directly on Kaggle
> **Note on data redistribution:** Raw HEST-1k slides are gated clinical datasets hosted on Hugging Face (`MahmoodLab/HEST`) and exceed GitHub file-size limits, so raw files are intentionally excluded from git (`/data/`). Instead, frozen cohort manifests (`manifests/*.csv`) and the selective downloader reproduce the exact dataset directly on Kaggle or local storage:

```bash
# On Kaggle: store your Hugging Face token as a Kaggle Secret named HF_TOKEN
export HF_TOKEN="hf_..."
python scripts/download_hest_manifest.py --manifest manifests/kidney_ccrcc_visium.csv --components st_only --local-dir data/hest_ccrcc
python scripts/download_hest_manifest.py --manifest manifests/breast_idc_multicohort.csv --components st_only --local-dir data/hest_idc
```

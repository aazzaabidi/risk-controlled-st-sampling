# Uncertainty-Aware, Risk-Controlled Spatial Sampling (`rcst`)

Implementation and manuscript repository for:
**"Uncertainty-Aware, Risk-Controlled Submodular Selection under Geometric Constraints for Spatial Transcriptomics."**

## Overview

`rcst` selects physically realizable, non-overlapping circular tissue cores directly from routine H&E whole-slide images (WSIs) to minimize required cores while controlling the missed molecular-archetype risk:

1. **Physical Candidate Core Geometry** ([noisy_or.py](src/rcst/noisy_or.py), [geometry.py](src/rcst/geometry.py)) — enforces circular core radius $r$ ($d = 2r$), separation margin $\|\mathbf{c}_s - \mathbf{c}_{s'}\|_2 \ge d + \delta_{\mathrm{margin}}$, H&E-derived coverage & tumor purity eligibility, and center-based ST spot assignment.
2. **Categorical Softmax Ensemble & OOF Presence Calibration** ([archetype_ensemble.py](src/rcst/archetype_ensemble.py)) — trains an $M$-head patient-bootstrapped softmax archetype classifier and an out-of-fold L2-regularized logistic presence calibrator $P^+_{i,a}$.
3. **Combined Spatial + Noisy-OR Molecular Objective & Constrained Lazy Greedy** ([noisy_or.py](src/rcst/noisy_or.py), [optimization.py](src/rcst/optimization.py)) — maximizes $F_i(S) = \lambda F_i^{\mathrm{spatial}}(S) + (1 - \lambda) F_i^{\mathrm{molecular}}(S)$ with CELF lazy evaluation producing nested core sequences $S_{i,0} \subseteq S_{i,1} \subseteq \dots \subseteq S_{i,K_i}$ (plus exact binary ILP verification on tractable instances).
4. **Patient-Adaptive Stopping & Statistical Risk Calibration** ([rcps.py](src/rcst/rcps.py), [crc.py](src/rcst/crc.py)) — stops each patient adaptively when predicted molecular capture $\widehat{C}_i(S_{i,k}) \ge \theta$ (with H&E-only abstention floor when $Z_i < \epsilon$), and calibrates $\theta$ using:
   - **High-Probability Fixed-Sequence RCPS (Hoeffding--Bentkus bound):** $\Pr_{\mathcal{D}_{\mathrm{cal}}}[R(\widehat{\theta}_\delta) \le \alpha] \ge 1 - \delta$ (exact zero-loss minimum $N_{\mathrm{cal}} = \lceil \log(\delta) / \log(1-\alpha) \rceil$).
   - **Marginal Conformal Risk Control (Angelopoulos et al., 2024):** $\mathbb{E}[L_{\mathrm{test}}(\widehat{\theta})] \le \alpha$ (practical even on smaller single cohorts of $N_{\mathrm{cal}} \approx 8\text{–}15$).

## Repository Layout

```text
risk-controlled-st-sampling/
├── configs/phase0_protocol.yaml     # Frozen protocol constants
├── docs/                            # Phase 0 Go/No-Go protocol & HEST-1k dataset guide
├── manifests/                       # Frozen HEST v1.3.0 Kidney ccRCC (24 pts) & Breast IDC (31+5 pts) manifests
├── paper/                           # LaTeX journal draft, Figure 1, Appendix proofs & verified BibTeX
├── src/rcst/
│   ├── archetype_ensemble.py        # M-head softmax ensemble + OOF logistic presence calibrator P^+_{i,a}
│   ├── noisy_or.py                  # Spatial + noisy-OR molecular capture, CELF greedy, adaptive stopping, ST-oracle
│   ├── rcps.py                      # Fixed-sequence Hoeffding-Bentkus RCPS & adaptive Marginal CRC
│   ├── adaptive_pipeline.py         # End-to-end adaptive vs fixed-budget multi-baseline benchmark
│   ├── geometry.py                  # Overlap-corrected quadrature geometry & ST spot mapping
│   ├── prediction.py                # Ensemble regression & disc-level epistemic disagreement
│   ├── similarity.py / rarity.py    # Similarity kernels, reference archetypes, rarity weights
│   ├── optimization.py              # Constrained Lazy Greedy, Exact ILP (HiGHS / branch-and-bound)
│   ├── crc.py / splits.py           # Fixed-budget CRC, patient-disjoint Train/Cal/Test & LOCO splits
│   └── data/                        # Synthetic multi-cohort generator & HEST-1k metadata/AnnData adapter
├── scripts/
│   ├── run_adaptive_benchmark.py    # Run finalized Adaptive Sampling + Marginal CRC + Hoeffding-Bentkus RCPS
│   ├── run_phase0_pilot.py          # Run Phase 0 geometry, ILP gap, and baseline feasibility pilot
│   ├── audit_hest_cohorts.py        # Audit HEST-1k metadata CSV for patient counts & CRC/RCPS feasibility
│   ├── build_phase0_manifests.py    # Regenerate frozen Kidney ccRCC & Breast IDC manifests from HEST CSV
│   └── download_hest_manifest.py    # Selective Hugging Face downloader (st_only / patches / full)
└── tests/                           # 18 unit & Monte Carlo statistical-guarantee tests
```

## Quickstart (Local CPU or Kaggle)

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

### 2. Run unit tests (18 tests)
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

### 3. Run the Adaptive Risk-Controlled Benchmark (Marginal CRC + Hoeffding--Bentkus RCPS)
```bash
PYTHONPATH=src python scripts/run_adaptive_benchmark.py --n-patients 60 --alpha 0.20 --delta 0.10
```

### 4. Selectively download curated HEST-1k cohorts on Kaggle
```bash
huggingface-cli login
python scripts/download_hest_manifest.py --manifest manifests/kidney_ccrcc_visium.csv --components st_only --local-dir data/hest_ccrcc
```

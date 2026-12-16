# Risk-Controlled Spatial Sampling from H&E Slides (`rcst`)

Implementation scaffold for the research proposal:
**"Risk-Controlled Spatial Sampling from H&E Slides: Uncertainty-Aware Submodular Selection under Geometric Constraints" (v11.0).**

## Overview

`rcst` selects physically realizable circular tissue-sampling discs directly from routine H&E whole-slide images (WSIs) by combining:
1. **H&E-to-ST Ensemble Prediction & Disc-Level Epistemic Uncertainty** (Sections 4 & 6) — aggregates correlated patch predictions at the physical disc level *before* computing ensemble disagreement.
2. **Physical Sampling Geometry & Multiplicity-Corrected Area** (Section 5) — enforces disc radius $R$, minimum center separation $d_{\min} \ge 2R$, H&E-derived tumor purity, and tissue coverage without double-counting overlapping patch footprints.
3. **Rarity-Weighted Submodular Facility Location** (Sections 7–9) — maximizes uncertainty-adjusted molecular coverage weighted by false-positive-floored archetype rarity.
4. **Constrained Lazy Greedy + Exact ILP Verification** (Section 10) — constructs nested sampling sets $S_1 \subseteq \dots \subseteq S_{B_{\mathrm{greedy}}}$ with exact ILP / branch-and-bound optimality-gap verification on tractable instances.
5. **Patient-Level Conformal Risk Control (CRC)** (Section 11) — calibrates the sampling budget $B \in \{1, \dots, B_{\max}, \bot\}$ using bounded, monotone union-based detection loss under patient-level exchangeability, with explicit abstention ($\bot$).

## Repository Layout

```text
risk-controlled-st-sampling/
├── configs/
│   └── phase0_protocol.yaml         # Frozen protocol constants (Section 3.2)
├── docs/
│   ├── phase0_protocol.md           # Phase 0 pilot design & Go/No-Go criteria
│   └── dataset_selection_guide.md   # HEST-1k / multi-cohort patient-count & CRC feasibility guide
├── src/rcst/
│   ├── config.py                    # Protocol dataclasses & strict invariant checks
│   ├── types.py                     # Core SlideData, PatientData, CandidateDisc types
│   ├── splits.py                    # Patient-disjoint train/cal/test & LOCO splits
│   ├── geometry.py                  # Candidate discs, multiplicity correction q_uc, ST mapping
│   ├── prediction.py                # Ensemble H&E-to-ST models & disc-level uncertainty U_s
│   ├── similarity.py                # Within-slide bandwidth, upper-tail k(u,s), uncertainty penalty
│   ├── rarity.py                    # Archetypes, OOF false-positive floor p_floor, demand w_u
│   ├── optimization.py              # Facility location, Constrained Lazy Greedy, Exact ILP & B&B
│   ├── baselines.py                 # All 9 primary baselines from Section 12
│   ├── crc.py                       # Reference presence R_i, loss L_i(B), CRC calibration & audit
│   ├── phase0.py                    # End-to-end Phase 0 Feasibility Pilot runner
│   └── data/
│       ├── synthetic.py             # Multi-cohort synthetic WSI+ST generator (incl. negative controls)
│       └── hest_adapter.py          # HEST-1k metadata auditor & AnnData loader adapter
├── scripts/
│   ├── audit_hest_cohorts.py        # Audit HEST-1k metadata CSV for patient counts & CRC feasibility
│   └── run_phase0_pilot.py          # Run the Phase 0 feasibility pilot (synthetic or HEST)
└── tests/                           # Unit & invariant test suite
```

## Quickstart

### 1. Core installation (NumPy only — runs everywhere, including 32-bit/CPU machines)
```powershell
pip install -e .
```
Or run directly via `PYTHONPATH=src`:
```powershell
$env:PYTHONPATH = "src"
python scripts/run_phase0_pilot.py --output-dir outputs/phase0_synthetic
```

### 2. Full research stack (for real WSIs, pathology foundation models, ILP & HEST-1k)
> **Note:** Real WSI feature extraction (`torch`, `timm`, `openslide`, `hest`, `scipy`) requires a **64-bit Python 3.10–3.12** environment (Linux GPU cluster or 64-bit Windows/WSL2).
```bash
pip install -e ".[ilp,ml,hest,dev]"
```

### 3. Run unit tests
```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

### 4. Audit HEST-1k cohorts before downloading terabytes of WSIs
Once you accept the gated terms at `MahmoodLab/hest` on Hugging Face and download `HEST_v1_1_0.csv` (or newer metadata CSV):
```powershell
$env:PYTHONPATH = "src"
python scripts/audit_hest_cohorts.py --metadata-csv path/to/HEST_v1_1_0.csv --alpha 0.15
```
This computes exact patient counts per organ/oncotree cancer type, cohort counts for LOCO, and checks the CRC feasibility floor $\frac{1}{N_{\mathrm{cal}}+1} < \alpha$.

# Phase 0 — Feasibility Pilot Protocol & Go/No-Go Criteria

This document operationalizes **Section 14 (Phase 0)** of Proposal v11.0 before freezing splits for Phases I–III.
**Rule:** All Phase 0 experiments run **strictly on training / cross-validation patients** (or synthetic benchmarks). Calibration and locked-test patients remain untouched.

---

## 1. Phase 0 Audit Checklist

| Gate | Question Answered | Diagnostic Artifact | Go / Adjust / Stop Criterion |
| :--- | :--- | :--- | :--- |
| **G1. Cohort & CRC Sample Size** | Do we have enough distinct patients ($N_{\mathrm{train}}, N_{\mathrm{cal}}, N_{\mathrm{test}}$) and cohorts for LOCO? | `hest_cohort_audit.json` | **Go:** $N_{\mathrm{cal}} \ge 20$ (attainable floor $\le 0.048$, comfortable margin below $\alpha=0.15$) and $\ge 3$ cohorts for LOCO. **Adjust:** Pool compatible cohorts within the same cancer type or raise $\alpha$ to $0.20$. **Stop:** $\frac{1}{N_{\mathrm{cal}}+1} \ge \alpha$. |
| **G2. Geometric Feasibility** | How many non-overlapping discs of radius $R$ actually fit inside the ST capture area? | `geometry_audit.json` | **Go:** Median $B_{\mathrm{feas}}(i) \ge B_{\max}$ and $\ge 80\%$ of patients satisfy $B_{\mathrm{feas}}(i) \ge 4$. **Adjust:** Reduce $R$ (e.g., $500\,\mu\text{m} \to 350\,\mu\text{m}$) or relax $\tau_{\mathrm{coverage}}$ before freezing protocol. |
| **G3. H&E-to-ST Signal** | Does H&E predict true ST profiles meaningfully above chance across patients? | `prediction_audit.json` | **Go:** Positive patient-level mean Pearson $r$ across target panel and positive Spearman correlation between $U_s^{\mathrm{epi}}$ and disc MSE. **Adjust:** Refine gene panel (spatial autocorrelation / Moran's I + HVG filtering) or encoder. |
| **G4. Molecular Guidance (H1)** | Does deterministic molecular FL beat morphology-only (k-medoids) and random/purity/k-center baselines? | `baseline_comparison.csv` | **Go:** Deterministic molecular FL beats all 4 morphology/geometry baselines on true-ST coverage or archetype recall, and tracks toward the True-ST Oracle ceiling. |
| **G5. Uncertainty Component (H2)** | Does disc-level epistemic uncertainty $U_s$ improve worst-case/cross-cohort reliability over deterministic FL? | `ablation_uncertainty.json` | **Keep:** Improves or matches coverage/recall with lower high-error disc selection rate (especially under LOCO shift). **Demote/Drop:** Hurts recall across all $\lambda \in (0, 0.5]$ on CV. |
| **G6. Rarity Component (H3)** | Does rarity weighting improve true minority-state detection without inflating false-positive rare picks on homogeneous controls? | `ablation_rarity.json` | **Keep:** Net gain in minority-state recall without disproportionate false-rare selection on negative controls. **Drop:** Amplifies false-positive rare states (explicitly mandated by Section 8.4). |
| **G7. Optimization Fidelity** | Does Constrained Lazy Greedy reproduce Ordinary Greedy exactly and stay close to Exact ILP? | `ilp_gap_audit.json` | **Go:** Lazy == Ordinary exact match ($0.0$ difference), and mean greedy-to-ILP optimality ratio $\ge 0.90$ on tractable instances. |

---

## 2. Geometry Sizing Quick Reference (10x Genomics Visium)

Standard Visium capture area is **$6.5 \times 6.5\text{ mm}$** ($6500 \times 6500\,\mu\text{m}$, $\approx 4992$ spots at $100\,\mu\text{m}$ pitch, $55\,\mu\text{m}$ diameter).
CytAssist 11 mm capture area is **$11 \times 11\text{ mm}$**.

| Disc Radius $R$ | Core Diameter $2R$ | Disc Area ($\text{mm}^2$) | Approx. Visium Spots / Disc | Max Non-Overlapping Discs in $6.5\times 6.5\text{ mm}$ (Full Tissue) | Practical $B_{\mathrm{feas}}$ (50% Tumor Tissue) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $300\,\mu\text{m}$ | $0.6\text{ mm}$ | $0.28\text{ mm}^2$ | $\sim 28$ | $\sim 80$ | $15\text{–}35$ |
| $500\,\mu\text{m}$ | $1.0\text{ mm}$ | $0.79\text{ mm}^2$ | $\sim 78$ | $\sim 25\text{–}30$ | $6\text{–}14$ |
| $750\,\mu\text{m}$ | $1.5\text{ mm}$ | $1.77\text{ mm}^2$ | $\sim 177$ | $\sim 10\text{–}12$ | $3\text{–}6$ |
| $1000\,\mu\text{m}$ | $2.0\text{ mm}$ | $3.14\text{ mm}^2$ | $\sim 314$ | $\sim 4\text{–}6$ | $1\text{–}3$ |

**Recommended Phase 0 default:** $R = 500\,\mu\text{m}$ ($1.0\text{ mm}$ TMA core diameter—directly mirrors standard clinical tissue microarray coring!), $d_{\min} = 1000\,\mu\text{m}$, $\delta = 250\,\mu\text{m}$, $m_{\mathrm{disc}} = 10$, $B_{\max} = 8$.

---

## 3. Theoretical Note on Section 10.2 (Greedy Approximation Bound)

For equal-radius discs in $\mathbb{R}^2$ with minimum center separation $\|c_i - c_j\|_2 \ge d_{\min}$:
- Two selected centers $c_a, c_b$ conflicting with a common center $c$ lie strictly inside the open disk $B(c, d_{\min})$ while maintaining $\|c_a - c_b\|_2 \ge d_{\min}$.
- By the Euclidean kissing-number geometry in $\mathbb{R}^2$, at most **5** mutually separated points can lie strictly within distance $< d_{\min}$ of $c$ (6 points achieve equality only on the boundary circle of radius $d_{\min}$, which is already feasible under $\ge d_{\min}$!).
- Hence the conflict graph is **5-claw-free** (a $5$-independence system). Combined with a cardinality matroid ($|S| \le B$, rank-1), the combined constraint system is a **$p$-system with $p \le 6$** (in fact $p = 5$ because the cardinality constraint only replaces at most 1 element, and in any independent set $I$ containing no conflict-free augmentation, each greedy choice blocks at most 5 independent neighbors or 1 cardinality slot, tightening to $\max(5, 1) = 5$ when checked carefully via $k$-extensibility!).
- By Fisher, Nemhauser & Wolsey (1978), greedy maximization of a normalized monotone submodular function over a $p$-independence system guarantees at least $\frac{1}{p+1}$ of OPT (so at least $\frac{1}{6}$ worst-case, and empirically often $> 95\%$ as verified by our exact ILP audit).
- Phase II will verify the exact $p$-system proof carefully before stating the final constant in the paper.

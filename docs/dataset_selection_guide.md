# Public H&E + Spatial Transcriptomics Dataset Selection Guide

## 1. The Statistical Bottleneck: Patient Count ($N_{\mathrm{cal}}$)

Your proposal treats the **patient** (not spot or patch) as the independent statistical unit.
For Conformal Risk Control (Section 11.4), certification at target risk $\alpha$ requires:

$$\frac{N_{\mathrm{cal}}}{N_{\mathrm{cal}}+1} \widehat{R}_{\mathrm{cal}}(B) + \frac{1}{N_{\mathrm{cal}}+1} \le \alpha$$

| Target Risk $\alpha$ | Absolute Mathematical Minimum $N_{\mathrm{cal}}$ (requires $\widehat{R}_{\mathrm{cal}} = 0$) | Practical Minimum $N_{\mathrm{cal}}$ (allows $\widehat{R}_{\mathrm{cal}} \approx \alpha / 2$) | Recommended Total Patients ($N_{\mathrm{train}} + N_{\mathrm{cal}} + N_{\mathrm{test}}$) |
| :---: | :---: | :---: | :---: |
| $0.25$ | $4$ | $10\text{–}15$ | $\ge 35$ |
| $0.20$ | $5$ | $15\text{–}20$ | $\ge 50$ |
| $0.15$ | $7$ | $20\text{–}30$ | $\ge 70$ |
| $0.10$ | $10$ | $30\text{–}45$ | $\ge 100$ |

> **Critical Warning from HEST-Benchmark:** Individual single-cohort HEST-Benchmark tasks (e.g., IDC-Xenium = 4 patients, PRAD-Visium = 2 patients / 23 slides, COAD-Visium = 2 patients) are **far too small** on their own for patient-level CRC! You **must** pool multiple compatible cohorts of the same cancer type from **HEST-1k** and/or **STimage-1K4M**.

---

## 2. Recommended Primary Data Sources

### Option A (Recommended Primary): **HEST-1k** (`MahmoodLab/hest` on Hugging Face)
- **Scale:** 1,276+ paired H&E WSI + ST profiles across 150+ public & internal cohorts, 26 organs, ~370–400 human cancer samples, standardized `AnnData` + aligned WSI pixel spacing ($< 1.15\,\mu\text{m/px}$).
- **Why it fits your proposal best:**
  - Standardized coordinate registration between WSI and Visium spots (critical for Section 5.1 & 5.3).
  - Cohort provenance metadata enables genuine **Leave-One-Cohort-Out (LOCO)** evaluation (Section 3.4).
  - Official `hest` Python library supports downloading **only** the metadata CSV first, auditing patient counts, and then pulling only the selected sample IDs (avoiding the >2 TB full download).
- **Access:** Gated on Hugging Face (`https://huggingface.co/datasets/MahmoodLab/hest`). Request access, create a HF token, and run `huggingface-cli login`.

### Option B (Complementary / Cross-Validation Pool): **STimage-1K4M** (`jiawennnn/STimage-1K4M`)
- **Scale:** 1,149 ST slides (~4M spot-image pairs), heavy Visium coverage across human cancers.
- **Note:** Check for sample overlap with HEST-1k before pooling so the same patient is never placed across train and cal/test!

---

## 3. Top Candidate Cancer Types to Audit First

Run `scripts/audit_hest_cohorts.py` on the HEST metadata table and prioritize the cancer type that maximizes **(1) unique human patients on 10x Visium**, **(2) number of distinct source cohorts ($\ge 3$ for LOCO)**, and **(3) strong biological spatial heterogeneity (clear minority states)**:

1. **Breast Cancer (IDC / Invasive Breast Carcinoma / HER2+):**
   - Historically the largest multi-cohort Visium/ST pool across HEST-1k + STNet (23 patients) + HER2ST (8 patients) + 10x public + Wu et al.
   - Well-characterized spatial states (invasive tumor, DCIS, TLS/immune-rich niches, myofibroblastic/inflammatory CAF stroma) with strong H&E-to-ST predictability.
   - *Watch-out:* STNet uses legacy ST ($100\,\mu\text{m}$ spots, $200\,\mu\text{m}$ pitch) rather than Visium ($55\,\mu\text{m}$ spots, $100\,\mu\text{m}$ pitch) — treat platform as an explicit cohort/domain factor in LOCO.
2. **Colorectal Cancer (CRC / COAD):**
   - Large multi-patient Visium cohorts (primary tumor + liver metastasis cohorts).
   - High intra-tumor heterogeneity (CMS-like epithelial states, mucinous, hypoxic/necrotic, invasive margin).
3. **Clear Cell Renal Cell Carcinoma (ccRCC) / Glioblastoma (GBM):**
   - Strong multi-patient Visium studies (e.g., Meylan et al. ccRCC ~24 patients; Ravi et al. GBM ~20 patients) with prominent hypoxic/immune/TLS minority states.
   - May have fewer distinct cohorts for LOCO unless combined with HEST-1k studies.

---

## 4. Exact Workflow to Lock Your Cohort in Phase 0

1. Request access to `MahmoodLab/hest` on Hugging Face.
2. Download **only** the metadata table (`HEST_v1_1_0.csv` or latest `HEST_v*.csv`, ~1 MB).
3. Run:
   ```bash
   python scripts/audit_hest_cohorts.py --metadata-csv HEST_v1_1_0.csv --alpha 0.15 --species "Homo sapiens"
   ```
4. Inspect the ranked organ / cancer-type table:
   - Verify **patient ID** deduplication (some cohorts store multiple tissue sections per patient — `audit_hest_cohorts.py` groups by patient ID, not slide ID!).
   - Verify whether any slides have missing patient IDs (if a study omits patient IDs, either verify from the original paper/GEO metadata or exclude from patient-level CRC).
5. Select **one primary cancer type** (and optionally one secondary cancer type for external validation), freeze the patient-disjoint split with `rcst.splits`, and download only those sample IDs.

"""Build frozen Phase 0 cohort manifests from HEST_v1_3_0.csv.

Generates:
  1. manifests/kidney_ccrcc_visium.csv    — Track 1: 24 confirmed Visium ccRCC patients (Meylan et al.)
  2. manifests/breast_idc_multicohort.csv — Track 2: 31 confirmed ST IDC patients (STNet + HER2ST)
                                            + 6 IDC whole-transcriptome Visium external validation slides
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "data" / "HEST_v1_3_0.csv"
MANIFEST_DIR = ROOT / "manifests"

MANIFEST_COLUMNS = [
    "id",
    "canonical_patient_id",
    "cohort_id",
    "role",
    "organ",
    "oncotree_code",
    "st_technology",
    "spots_under_tissue",
    "nb_genes",
    "inter_spot_dist",
    "spot_diameter",
    "pixel_size_um_estimated",
    "preservation_method",
    "image_filename",
    "subseries",
    "dataset_title",
]


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in MANIFEST_COLUMNS})


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Expected HEST metadata CSV at {INPUT_CSV}")

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))

    # --- Track 1: Kidney ccRCC Visium (Meylan et al., 24 slides = 24 unique patients) ---
    kidney_rows: list[dict[str, str]] = []
    for r in all_rows:
        if (
            r["species"] == "Homo sapiens"
            and r["organ"] == "Kidney"
            and r["oncotree_code"] == "SCCRCC"
            and r["st_technology"] == "Visium"
            and r["patient"].strip()
        ):
            out = dict(r)
            out["cohort_id"] = "Meylan_ccRCC_Visium"
            out["canonical_patient_id"] = f"ccRCC::{r['patient'].strip()}"
            out["role"] = "primary_visium_cohort"
            kidney_rows.append(out)

    kidney_rows.sort(key=lambda x: x["id"])
    kidney_path = MANIFEST_DIR / "kidney_ccrcc_visium.csv"
    _write_manifest(kidney_path, kidney_rows)

    # --- Track 2: Breast IDC Multi-Cohort (STNet + HER2ST + External Visium IDC) ---
    breast_rows: list[dict[str, str]] = []
    # Explicit deduplication of 10x Visium IDC serial sections (Block A Section 1 & 2 = same patient)
    visium_idc_patient_map = {
        "TENX13": "Visium_IDC::BlockA",
        "TENX14": "Visium_IDC::BlockA",
        "TENX39": "Visium_IDC::TENX39",
        "TENX53": "Visium_IDC::TENX53",
        "TENX68": "Visium_IDC::TENX68",
        "NCBI776": "Visium_IDC::NCBI776",
    }

    for r in all_rows:
        if r["species"] != "Homo sapiens" or r["organ"] != "Breast":
            continue
        if "cancer" not in r["disease_state"].lower():
            continue

        tech = r["st_technology"]
        title = r["dataset_title"]

        if tech == "Spatial Transcriptomics" and r["patient"].strip():
            out = dict(r)
            if "HER2-positive" in title:
                cohort_id = "HER2ST_Andersson"
            else:
                cohort_id = "STNet_He"
            out["cohort_id"] = cohort_id
            out["canonical_patient_id"] = f"{cohort_id}::{r['patient'].strip()}"
            out["role"] = "primary_multicohort_st"
            breast_rows.append(out)

        elif tech == "Visium" and r["id"] in visium_idc_patient_map:
            out = dict(r)
            out["cohort_id"] = "External_IDC_Visium"
            out["canonical_patient_id"] = visium_idc_patient_map[r["id"]]
            out["role"] = "external_visium_validation"
            breast_rows.append(out)

    breast_rows.sort(key=lambda x: (x["cohort_id"], x["canonical_patient_id"], x["id"]))
    breast_path = MANIFEST_DIR / "breast_idc_multicohort.csv"
    _write_manifest(breast_path, breast_rows)

    # Summary print
    k_pats = len({r["canonical_patient_id"] for r in kidney_rows})
    b_st = [r for r in breast_rows if r["role"] == "primary_multicohort_st"]
    b_vis = [r for r in breast_rows if r["role"] == "external_visium_validation"]
    print(f"Wrote {kidney_path}")
    print(f"  -> {len(kidney_rows)} slides | {k_pats} unique patients | 1 Visium cohort")
    print(f"Wrote {breast_path}")
    print(
        f"  -> {len(b_st)} ST slides ({len({r['canonical_patient_id'] for r in b_st})} unique patients across 2 cohorts: STNet + HER2ST)"
    )
    print(
        f"  -> {len(b_vis)} External Visium IDC slides ({len({r['canonical_patient_id'] for r in b_vis})} unique patients)"
    )


if __name__ == "__main__":
    main()

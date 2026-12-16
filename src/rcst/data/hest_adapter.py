"""HEST-1k metadata auditor and AnnData/WSI slide loader adapter (Section 3.1)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import numpy as np

from ..types import SlideData


def _first_present(row: dict[str, str], keys: tuple[str, ...], default: str = "") -> str:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip() != "" and str(val).strip().lower() != "nan":
            return str(val).strip()
    return default


def audit_hest_metadata_csv(
    metadata_csv_path: str | Path,
    alpha: float = 0.15,
    species_filter: str = "Homo sapiens",
    disease_filter: str = "Cancer",
    cal_fraction: float = 0.25,
) -> list[dict[str, Any]]:
    """Audit a HEST-1k metadata CSV for patient counts, cohorts, and CRC feasibility.

    Crucially counts UNIQUE PATIENTS (not slide counts!) and flags cohorts missing
    explicit patient IDs so patient-level exchangeability is never compromised.
    """
    path = Path(metadata_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"HEST metadata CSV not found: {path}")

    # Group by (organ, oncotree_code, st_technology)
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            species = _first_present(row, ("species", "Species"), default="")
            if species_filter and species.lower() != species_filter.lower():
                continue

            disease = _first_present(row, ("disease_state", "Disease_state", "disease"), default="")
            if disease_filter and disease_filter.lower() not in disease.lower():
                continue

            organ = _first_present(row, ("organ", "Organ"), default="UNKNOWN")
            oncotree = _first_present(row, ("oncotree_code", "Oncotree_code", "cancer_type"), default="UNKNOWN")
            tech = _first_present(row, ("st_technology", "ST_technology", "technology"), default="UNKNOWN")
            cohort = _first_present(row, ("study_title", "cohort", "dataset_title", "publication_doi", "id"), default="UNKNOWN")
            sample_id = _first_present(row, ("id", "sample_id", "slide_id"), default="")
            patient_raw = _first_present(row, ("patient", "patient_id", "donor_id", "subject_id"), default="")

            key = (organ, oncotree, tech)
            if key not in groups:
                groups[key] = {
                    "organ": organ,
                    "oncotree_code": oncotree,
                    "st_technology": tech,
                    "n_slides": 0,
                    "explicit_patients": set(),
                    "slides_missing_patient_id": 0,
                    "cohorts": set(),
                    "sample_ids": [],
                }

            g = groups[key]
            g["n_slides"] += 1
            g["cohorts"].add(cohort)
            if sample_id:
                g["sample_ids"].append(sample_id)
            if patient_raw:
                # Scope patient ID by cohort to prevent cross-study ID collisions like "P1"
                g["explicit_patients"].add(f"{cohort}::{patient_raw}")
            else:
                g["slides_missing_patient_id"] += 1

    rows_out: list[dict[str, Any]] = []
    for g in groups.values():
        n_pat = len(g["explicit_patients"])
        est_n_cal = int(round(n_pat * cal_fraction))
        min_floor = 1.0 / (est_n_cal + 1.0) if est_n_cal > 0 else 1.0
        crc_feasible = (est_n_cal > 0) and (alpha > min_floor)
        loco_feasible = len(g["cohorts"]) >= 3

        rows_out.append(
            {
                "organ": g["organ"],
                "oncotree_code": g["oncotree_code"],
                "st_technology": g["st_technology"],
                "n_slides": g["n_slides"],
                "n_unique_patients_explicit": n_pat,
                "slides_missing_patient_id": g["slides_missing_patient_id"],
                "n_cohorts": len(g["cohorts"]),
                "est_n_cal": est_n_cal,
                "est_crc_floor": round(min_floor, 4),
                "crc_feasible_at_alpha": crc_feasible,
                "loco_feasible_3plus_cohorts": loco_feasible,
                "sample_ids_preview": g["sample_ids"][:10],
            }
        )

    rows_out.sort(key=lambda r: (r["n_unique_patients_explicit"], r["n_cohorts"], r["n_slides"]), reverse=True)
    return rows_out


def load_hest_slide(
    st_h5ad_path: str | Path,
    patch_embeddings_npz_path: str | Path,
    slide_id: str,
    patient_id: str,
    cohort_id: str,
    gene_panel: list[str] | None = None,
    pixel_size_um: float = 0.5,
    patch_size_um: float = 112.0,
) -> SlideData:
    """Load a preprocessed HEST-1k AnnData (.h5ad) + pre-extracted patch embeddings (.npz) into SlideData.

    Expected `.npz` keys (from your Phase I foundation-model feature extraction step):
        - `patch_coords_um`: (U, 2) float array in um
        - `patch_embeddings`: (U, D) float array (e.g., UNI2-h / Virchow2)
        - `patch_tumor_purity`: (U,) float array in [0, 1] from an H&E tumor classifier
        - optional `patch_st_targets`: (U, G) aligned spot-to-patch supervision targets
        - optional `patch_has_st`: (U,) bool mask
    """
    try:
        import anndata as ad  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Loading HEST-1k .h5ad files requires `anndata`. Install with: pip install -e '.[hest]'"
        ) from exc

    adata = ad.read_h5ad(str(st_h5ad_path))
    if gene_panel is not None:
        missing = [g for g in gene_panel if g not in adata.var_names]
        if missing:
            raise ValueError(f"Slide {slide_id} is missing {len(missing)} panel genes (e.g. {missing[:5]}).")
        adata = adata[:, gene_panel]

    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    spot_expr = np.asarray(X, dtype=np.float64)

    # Spatial coordinates in HEST AnnData are typically in obsm['spatial'] (pixels)
    if "spatial" not in adata.obsm:
        raise ValueError(f"Slide {slide_id} AnnData missing `obsm['spatial']`.")
    spot_coords_um = np.asarray(adata.obsm["spatial"], dtype=np.float64) * pixel_size_um

    # QC weights and mask
    if "in_tissue" in adata.obs:
        qc_pass = np.asarray(adata.obs["in_tissue"], dtype=bool)
    else:
        qc_pass = np.ones(spot_expr.shape[0], dtype=bool)

    if "total_counts" in adata.obs:
        qc_weight = np.maximum(np.asarray(adata.obs["total_counts"], dtype=np.float64), 1.0)
    else:
        qc_weight = np.ones(spot_expr.shape[0], dtype=np.float64)

    feats = np.load(str(patch_embeddings_npz_path))
    return SlideData(
        slide_id=slide_id,
        patient_id=patient_id,
        cohort_id=cohort_id,
        patch_coords_um=np.asarray(feats["patch_coords_um"], dtype=np.float64),
        patch_size_um=patch_size_um,
        patch_embeddings=np.asarray(feats["patch_embeddings"], dtype=np.float64),
        patch_tumor_purity=np.asarray(feats["patch_tumor_purity"], dtype=np.float64),
        spot_coords_um=spot_coords_um,
        spot_expression=spot_expr,
        spot_qc_pass=qc_pass,
        spot_qc_weight=qc_weight,
        patch_st_targets=np.asarray(feats["patch_st_targets"], dtype=np.float64) if "patch_st_targets" in feats else None,
        patch_has_st=np.asarray(feats["patch_has_st"], dtype=bool) if "patch_has_st" in feats else None,
    )

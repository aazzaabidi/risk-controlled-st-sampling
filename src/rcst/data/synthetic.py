"""Realistic synthetic multi-cohort WSI + ST generator for Phase 0 validation & negative controls."""

from __future__ import annotations

import numpy as np

from ..types import PatientData, SlideData


def generate_synthetic_multicohort_dataset(
    n_patients: int = 48,
    n_cohorts: int = 3,
    n_genes: int = 40,
    embed_dim: int = 24,
    n_true_archetypes: int = 6,
    tissue_size_um: float = 5500.0,
    patch_grid_step_um: float = 220.0,
    patch_size_um: float = 280.0,      # Intentionally overlapping (> grid_step) to test multiplicity correction!
    spot_grid_step_um: float = 180.0,
    rare_archetype_prob: float = 0.55,
    homogeneous_control_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[list[PatientData], dict[str, object]]:
    """Generate a synthetic multi-cohort paired H&E + Visium-like dataset.

    Design properties:
    - Overlapping square H&E patch footprints (patch_size_um > patch_grid_step_um).
    - Spatially structured molecular archetypes:
        * Archetypes 0..K-3 are common/dominant tumor/stroma programs.
        * Archetypes K-2, K-1 are biologically rare localized minority niches present in
          only a subset of patients (and absent in homogeneous negative controls).
    - Occasional OOD morphological artifact pockets where H&E embeddings are shifted
      and poorly predictive of true ST, allowing tests of epistemic uncertainty U_s.
    - Mild cohort-specific embedding shift across cohorts for LOCO testing.
    """
    rng = np.random.default_rng(seed)
    K = n_true_archetypes

    # Ground-truth archetype gene signatures (K, G) well-separated in gene space
    archetype_gene_centers = rng.normal(0.0, 2.2, size=(K, n_genes))
    # Shared H&E -> gene linear generative map (true biological morphology-expression coupling)
    # Invertible-ish latent coupling: embedding = archetype_emb_center + noise
    archetype_emb_centers = rng.normal(0.0, 1.8, size=(K, embed_dim))

    # Cohort domain shifts in H&E embedding space (staining/scanner shift)
    cohort_shifts = [rng.normal(0.0, 0.35, size=(embed_dim,)) for _ in range(n_cohorts)]
    cohort_names = [f"COHORT_{c+1}" for c in range(n_cohorts)]

    # Build patch and spot coordinate grids once
    p_xs = np.arange(300.0, tissue_size_um - 200.0, patch_grid_step_um)
    p_ys = np.arange(300.0, tissue_size_um - 200.0, patch_grid_step_um)
    pgx, pgy = np.meshgrid(p_xs, p_ys, indexing="ij")
    base_patch_coords = np.column_stack([pgx.ravel(), pgy.ravel()])

    s_xs = np.arange(350.0, tissue_size_um - 250.0, spot_grid_step_um)
    s_ys = np.arange(350.0, tissue_size_um - 250.0, spot_grid_step_um)
    sgx, sgy = np.meshgrid(s_xs, s_ys, indexing="ij")
    base_spot_coords = np.column_stack([sgx.ravel(), sgy.ravel()])

    patients: list[PatientData] = []
    n_homo = int(round(n_patients * homogeneous_control_fraction))

    for i in range(n_patients):
        cohort_idx = i % n_cohorts
        cohort_id = cohort_names[cohort_idx]
        patient_id = f"PAT_{i:03d}"
        slide_id = f"SLD_{i:03d}"
        is_homogeneous = i < n_homo

        # Elliptical valid tissue mask with slight patient-specific shape variation
        center_xy = np.array([tissue_size_um * 0.5, tissue_size_um * 0.5])
        rx = tissue_size_um * rng.uniform(0.40, 0.47)
        ry = tissue_size_um * rng.uniform(0.38, 0.46)

        p_rel = (base_patch_coords - center_xy) / np.array([rx, ry])
        p_in = (p_rel[:, 0] ** 2 + p_rel[:, 1] ** 2) <= 1.0
        patch_coords = base_patch_coords[p_in]

        s_rel = (base_spot_coords - center_xy) / np.array([rx, ry])
        s_in = (s_rel[:, 0] ** 2 + s_rel[:, 1] ** 2) <= 1.0
        spot_coords = base_spot_coords[s_in]

        # Define spatial niches on the slide
        # Common states occupy broad spatial zones; rare states occupy localized pockets (radius ~650 um)
        n_common = max(2, K - 2)
        if is_homogeneous:
            dominant_state = int(rng.integers(0, n_common))
            active_common = [dominant_state]
            active_rare: list[int] = []
        else:
            k_pick = min(n_common, int(rng.integers(2, n_common + 1)))
            active_common = sorted(rng.choice(n_common, size=k_pick, replace=False).tolist())
            active_rare = []
            for rare_k in range(n_common, K):
                if rng.random() < rare_archetype_prob:
                    active_rare.append(rare_k)

        # Anchor points for Voronoi zones of common states
        common_anchors = np.column_stack([
            rng.uniform(tissue_size_um * 0.2, tissue_size_um * 0.8, size=len(active_common)),
            rng.uniform(tissue_size_um * 0.2, tissue_size_um * 0.8, size=len(active_common)),
        ])

        # Localized pockets for rare minority niches (placed near distinct corners/margins)
        rare_pockets: list[tuple[int, np.ndarray, float]] = []
        for rare_k in active_rare:
            angle = rng.uniform(0.0, 2.0 * np.pi)
            rad_frac = rng.uniform(0.35, 0.62)
            pocket_xy = center_xy + np.array([rx * rad_frac * np.cos(angle), ry * rad_frac * np.sin(angle)])
            pocket_r = rng.uniform(550.0, 750.0)
            rare_pockets.append((rare_k, pocket_xy, pocket_r))

        # Optional artifact/OOD pocket (e.g., folding/staining artifact) where H&E is corrupted
        has_artifact = rng.random() < 0.45
        artifact_xy = center_xy + rng.uniform(-0.4, 0.4, size=2) * np.array([rx, ry])
        artifact_r = 550.0

        def assign_states(coords: np.ndarray) -> np.ndarray:
            d_common = np.linalg.norm(coords[:, None, :] - common_anchors[None, :, :], axis=-1)
            nearest = np.argmin(d_common, axis=1)
            states = np.array([active_common[idx] for idx in nearest], dtype=np.int32)
            for rk, pxy, pr in rare_pockets:
                in_pocket = np.linalg.norm(coords - pxy, axis=1) <= pr
                states[in_pocket] = rk
            return states

        patch_states = assign_states(patch_coords)
        spot_states = assign_states(spot_coords)

        # Generate H&E patch embeddings + ST targets
        shift = cohort_shifts[cohort_idx]
        patch_embeddings = (
            archetype_emb_centers[patch_states]
            + shift[None, :]
            + rng.normal(0.0, 0.55, size=(patch_coords.shape[0], embed_dim))
        )
        patch_st_targets = archetype_gene_centers[patch_states] + rng.normal(
            0.0, 0.45, size=(patch_coords.shape[0], n_genes)
        )

        # Inject OOD embedding artifact on a small pocket (high epistemic disagreement + bad H&E->ST)
        if has_artifact:
            in_art = np.linalg.norm(patch_coords - artifact_xy, axis=1) <= artifact_r
            if np.any(in_art):
                patch_embeddings[in_art] += rng.normal(3.5, 2.0, size=(int(np.sum(in_art)), embed_dim))

        # Patch tumor purity: high in tumor states, lower near outer stroma rim
        radial_norm = np.sqrt(
            ((patch_coords[:, 0] - center_xy[0]) / rx) ** 2
            + ((patch_coords[:, 1] - center_xy[1]) / ry) ** 2
        )
        patch_purity = np.clip(0.85 - 0.55 * (radial_norm**2) + rng.normal(0.0, 0.08, size=patch_coords.shape[0]), 0.05, 0.99)

        # Generate ST spot expression + QC
        spot_expr = archetype_gene_centers[spot_states] + rng.normal(
            0.0, 0.50, size=(spot_coords.shape[0], n_genes)
        )
        spot_qc_pass = rng.random(spot_coords.shape[0]) > 0.05
        spot_qc_weight = rng.uniform(0.7, 1.3, size=spot_coords.shape[0])

        slide = SlideData(
            slide_id=slide_id,
            patient_id=patient_id,
            cohort_id=cohort_id,
            patch_coords_um=patch_coords,
            patch_size_um=patch_size_um,
            patch_embeddings=patch_embeddings,
            patch_tumor_purity=patch_purity,
            spot_coords_um=spot_coords,
            spot_expression=spot_expr,
            spot_qc_pass=spot_qc_pass,
            spot_qc_weight=spot_qc_weight,
            patch_st_targets=patch_st_targets,
            patch_has_st=np.ones(patch_coords.shape[0], dtype=bool),
            metadata={
                "is_homogeneous_control": is_homogeneous,
                "true_active_common": active_common,
                "true_active_rare": active_rare,
                "has_ood_artifact": has_artifact,
            },
        )
        patients.append(
            PatientData(
                patient_id=patient_id,
                cohort_id=cohort_id,
                slides=[slide],
                metadata=dict(slide.metadata),
            )
        )

    info = {
        "n_patients": n_patients,
        "n_cohorts": n_cohorts,
        "n_genes": n_genes,
        "embed_dim": embed_dim,
        "n_true_archetypes": K,
        "n_homogeneous_controls": n_homo,
    }
    return patients, info

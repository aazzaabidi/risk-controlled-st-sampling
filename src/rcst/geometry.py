"""Physical sampling disc geometry, multiplicity-corrected area, and ST mapping (Section 5)."""

from __future__ import annotations

import math
from typing import Literal
import numpy as np

from .config import GeometryConfig
from .types import CandidateDiscSet, SlideData


def circle_circle_intersection_area(r1: float, r2: float, d: np.ndarray) -> np.ndarray:
    """Exact area of intersection between two circles of radii r1, r2 at center distance d."""
    d = np.asarray(d, dtype=np.float64)
    area = np.zeros_like(d, dtype=np.float64)

    # Disjoint
    disjoint = d >= (r1 + r2)
    # One strictly inside the other
    contained = d <= abs(r1 - r2)
    area[contained] = math.pi * (min(r1, r2) ** 2)

    partial = (~disjoint) & (~contained)
    if np.any(partial):
        dp = d[partial]
        cos_a = np.clip((dp**2 + r1**2 - r2**2) / (2.0 * dp * r1), -1.0, 1.0)
        cos_b = np.clip((dp**2 + r2**2 - r1**2) / (2.0 * dp * r2), -1.0, 1.0)
        part1 = (r1**2) * np.arccos(cos_a)
        part2 = (r2**2) * np.arccos(cos_b)
        rad = np.maximum(
            0.0,
            (-dp + r1 + r2) * (dp + r1 - r2) * (dp - r1 + r2) * (dp + r1 + r2),
        )
        part3 = 0.5 * np.sqrt(rad)
        area[partial] = part1 + part2 - part3
    return area


def _build_quadrature_patch_incidence(
    patch_coords_um: np.ndarray,
    patch_size_um: float,
    step_um: float,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], float]:
    """Build a 2D quadrature grid over valid tissue covered by patches.

    Computes local multiplicity m(x) = sum_u 1{x in P_u} on grid cells so that
    integrals int (1 / m(x)) dx preserve exact non-double-counted physical area
    even when patch footprints overlap arbitrarily (Section 5.1).

    Returns:
        valid_cell_coords: (N_cells, 2) coordinates of cells with m(x) > 0
        cell_multiplicity: (N_cells,) integer multiplicity m(x) >= 1
        patch_to_valid_cells: list of length U, arrays of indices into valid_cell_coords
        cell_area: step_um ** 2
    """
    half = 0.5 * patch_size_um
    min_xy = np.min(patch_coords_um, axis=0) - half
    max_xy = np.max(patch_coords_um, axis=0) + half

    nx = max(1, int(math.ceil((max_xy[0] - min_xy[0]) / step_um)))
    ny = max(1, int(math.ceil((max_xy[1] - min_xy[1]) / step_um)))

    # Cell centers
    x0 = min_xy[0] + 0.5 * step_um
    y0 = min_xy[1] + 0.5 * step_um

    multiplicity_grid = np.zeros((nx, ny), dtype=np.int32)
    raw_patch_cells: list[tuple[int, int, int, int]] = []

    for u in range(patch_coords_um.shape[0]):
        px, py = patch_coords_um[u]
        ix0 = max(0, int(math.ceil((px - half - x0) / step_um)))
        ix1 = min(nx - 1, int(math.floor((px + half - x0) / step_um)))
        iy0 = max(0, int(math.ceil((py - half - y0) / step_um)))
        iy1 = min(ny - 1, int(math.floor((py + half - y0) / step_um)))
        if ix0 <= ix1 and iy0 <= iy1:
            multiplicity_grid[ix0 : ix1 + 1, iy0 : iy1 + 1] += 1
            raw_patch_cells.append((ix0, ix1, iy0, iy1))
        else:
            # Ensure even tiny patches compared to step map to nearest cell
            ix = int(np.clip(round((px - x0) / step_um), 0, nx - 1))
            iy = int(np.clip(round((py - y0) / step_um), 0, ny - 1))
            multiplicity_grid[ix, iy] += 1
            raw_patch_cells.append((ix, ix, iy, iy))

    valid_ix, valid_iy = np.nonzero(multiplicity_grid > 0)
    n_valid = valid_ix.shape[0]
    cell_id_grid = np.full((nx, ny), -1, dtype=np.int32)
    cell_id_grid[valid_ix, valid_iy] = np.arange(n_valid, dtype=np.int32)

    valid_cell_coords = np.column_stack([x0 + valid_ix * step_um, y0 + valid_iy * step_um])
    cell_multiplicity = multiplicity_grid[valid_ix, valid_iy]

    patch_to_valid_cells: list[np.ndarray] = []
    for ix0, ix1, iy0, iy1 in raw_patch_cells:
        ids = cell_id_grid[ix0 : ix1 + 1, iy0 : iy1 + 1].ravel()
        patch_to_valid_cells.append(ids[ids >= 0])

    return valid_cell_coords, cell_multiplicity, patch_to_valid_cells, float(step_um**2)


def construct_candidate_discs(
    slide: SlideData,
    cfg: GeometryConfig,
    restrict_to_st_capture_region: bool = True,
) -> CandidateDiscSet:
    """Construct candidate physical sampling discs and ground-truth ST mappings (Section 5).

    Args:
        slide: Registered H&E + ST slide.
        cfg: Frozen GeometryConfig (Section 3.2).
        restrict_to_st_capture_region: Retrospective benchmarking condition (Section 5.3)
            restricting eligible candidates to ST-evaluable discs so selected regions can
            be scored against molecular ground truth. Note: all_st_evaluable is ALWAYS
            computed across all grid centers independent of H&E purity for Section 11.1.
    """
    R = cfg.disc_radius_um
    delta = cfg.grid_spacing_um
    disc_area = math.pi * (R**2)

    valid_cells, cell_mult, patch_to_cells, cell_area = _build_quadrature_patch_incidence(
        slide.patch_coords_um, slide.patch_size_um, cfg.quadrature_step_um
    )
    cell_inv_mult_area = cell_area / cell_mult.astype(np.float64)

    # Pre-aggregate per-cell purity contribution: average bar{p}_u over patches covering cell g
    cell_purity_sum = np.zeros(valid_cells.shape[0], dtype=np.float64)
    for u, cids in enumerate(patch_to_cells):
        cell_purity_sum[cids] += slide.patch_tumor_purity[u]
    cell_mean_purity = cell_purity_sum / cell_mult.astype(np.float64)

    # Candidate center grid spanning valid tissue bounding box
    min_xy = np.min(valid_cells, axis=0)
    max_xy = np.max(valid_cells, axis=0)
    xs = np.arange(min_xy[0], max_xy[0] + 1e-6, delta)
    ys = np.arange(min_xy[1], max_xy[1] + 1e-6, delta)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    all_centers = np.column_stack([gx.ravel(), gy.ravel()])

    # Keep only grid centers that overlap at least one valid tissue cell
    m_all_raw = all_centers.shape[0]
    r_sq = R**2

    # Compute exact area, coverage, and purity for each candidate center
    all_area = np.zeros(m_all_raw, dtype=np.float64)
    all_purity = np.zeros(m_all_raw, dtype=np.float64)
    for idx in range(m_all_raw):
        diff = valid_cells - all_centers[idx]
        in_disc = (diff[:, 0] ** 2 + diff[:, 1] ** 2) <= r_sq
        if not np.any(in_disc):
            continue
        # Total multiplicity-corrected tissue area in D_c equals cell_area * count(valid cells in D_c)
        n_in = int(np.sum(in_disc))
        all_area[idx] = n_in * cell_area
        all_purity[idx] = float(np.mean(cell_mean_purity[in_disc]))

    non_empty = all_area > 0.0
    all_centers = all_centers[non_empty]
    all_area = all_area[non_empty]
    all_purity = all_purity[non_empty]
    all_coverage = np.clip(all_area / disc_area, 0.0, 1.0)
    m_all = all_centers.shape[0]

    # Retrospective ST ground-truth mapping (Section 5.3) on ALL grid centers
    qc_spot_idx = np.nonzero(slide.spot_qc_pass)[0]
    qc_coords = slide.spot_coords_um[qc_spot_idx]
    qc_expr = slide.spot_expression[qc_spot_idx]
    qc_weights = np.maximum(slide.spot_qc_weight[qc_spot_idx], 1e-12)
    r_spot = 0.5 * cfg.spot_diameter_um
    spot_area = math.pi * (r_spot**2)

    all_st_evaluable = np.zeros(m_all, dtype=bool)
    all_st_spot_counts = np.zeros(m_all, dtype=np.int32)
    all_st_expression = np.full((m_all, slide.gene_dim), np.nan, dtype=np.float64)
    all_disc_spot_indices: list[np.ndarray] = []

    for idx in range(m_all):
        dists = np.linalg.norm(qc_coords - all_centers[idx], axis=1)
        if cfg.spot_assignment_rule == "centroid":
            assigned_local = np.nonzero(dists <= R)[0]
        elif cfg.spot_assignment_rule == "overlap_50pct":
            inter = circle_circle_intersection_area(R, r_spot, dists)
            assigned_local = np.nonzero((inter / spot_area) >= 0.5)[0]
        else:
            raise ValueError(f"Unknown spot_assignment_rule: {cfg.spot_assignment_rule}")

        assigned_global = qc_spot_idx[assigned_local]
        all_disc_spot_indices.append(assigned_global)
        cnt = int(assigned_local.shape[0])
        all_st_spot_counts[idx] = cnt
        if cnt >= cfg.m_disc:
            all_st_evaluable[idx] = True
            w = qc_weights[assigned_local]
            all_st_expression[idx] = np.average(qc_expr[assigned_local], axis=0, weights=w)

    # H&E-derived eligibility (Section 5.1)
    he_eligible = (all_purity >= cfg.tau_purity) & (all_coverage >= cfg.tau_coverage)
    if restrict_to_st_capture_region:
        eligible_mask = he_eligible & all_st_evaluable
    else:
        eligible_mask = he_eligible

    eligible_indices = np.nonzero(eligible_mask)[0]
    eligible_centers = all_centers[eligible_indices]
    n_elig = eligible_indices.shape[0]
    n_patches = slide.n_patches

    # Compute q_uc (U x C) and b_u (U,) using the multiplicity-corrected quadrature grid
    q_uc = np.zeros((n_patches, n_elig), dtype=np.float64)
    cell_in_omega_elig = np.zeros(valid_cells.shape[0], dtype=bool)

    if n_elig > 0:
        # Map cell -> eligible disc membership
        # For each eligible disc c, identify valid cells inside D_c
        cell_to_discs_mask = np.zeros((valid_cells.shape[0], n_elig), dtype=bool)
        for c in range(n_elig):
            diff = valid_cells - eligible_centers[c]
            in_disc = (diff[:, 0] ** 2 + diff[:, 1] ** 2) <= r_sq
            cell_to_discs_mask[:, c] = in_disc
            cell_in_omega_elig |= in_disc

        for u, cids in enumerate(patch_to_cells):
            if cids.size == 0:
                continue
            weights_u = cell_inv_mult_area[cids]  # (n_cids,)
            # q_uc[u, c] = sum_{g in P_u cap D_c} cell_area / m(g)
            q_uc[u, :] = weights_u @ cell_to_discs_mask[cids, :].astype(np.float64)

    b_u = np.zeros(n_patches, dtype=np.float64)
    if np.any(cell_in_omega_elig):
        for u, cids in enumerate(patch_to_cells):
            if cids.size == 0:
                continue
            mask_u = cell_in_omega_elig[cids]
            if np.any(mask_u):
                b_u[u] = float(np.sum(cell_inv_mult_area[cids[mask_u]]))

    # Pairwise conflict graph: ||c_i - c_j|| < d_min for i != j (Section 5.2)
    if n_elig > 0:
        diff_c = eligible_centers[:, None, :] - eligible_centers[None, :, :]
        dist_mat = np.linalg.norm(diff_c, axis=-1)
        conflict_mask = (dist_mat < cfg.d_min_um - 1e-9) & (~np.eye(n_elig, dtype=bool))
    else:
        conflict_mask = np.zeros((0, 0), dtype=bool)

    return CandidateDiscSet(
        slide_id=slide.slide_id,
        patient_id=slide.patient_id,
        all_centers_um=all_centers,
        all_purity=all_purity,
        all_coverage=all_coverage,
        all_st_evaluable=all_st_evaluable,
        all_st_spot_counts=all_st_spot_counts,
        all_st_expression=all_st_expression,
        all_disc_spot_indices=all_disc_spot_indices,
        eligible_indices=eligible_indices,
        eligible_centers_um=eligible_centers,
        q_uc=q_uc,
        b_u=b_u,
        conflict_mask=conflict_mask,
        disc_radius_um=R,
        d_min_um=cfg.d_min_um,
    )


def verify_separation_constraint(
    centers_um: np.ndarray,
    selected_indices: list[int],
    d_min_um: float,
) -> bool:
    """Verify ||c_i - c_j||_2 >= d_min for all distinct selected discs."""
    k = len(selected_indices)
    for a in range(k):
        for b in range(a + 1, k):
            dist = float(np.linalg.norm(centers_um[selected_indices[a]] - centers_um[selected_indices[b]]))
            if dist < d_min_um - 1e-7:
                return False
    return True

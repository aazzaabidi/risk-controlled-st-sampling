"""Uncertainty-aware molecular similarity matrices (Section 7)."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from .config import SimilarityConfig
from .types import CandidateDiscSet


def estimate_global_bandwidth(
    standardized_patch_profiles_list: Sequence[np.ndarray],
    max_pairs_per_slide: int = 5000,
    seed: int = 42,
) -> float:
    """Estimate training-derived global pairwise distance scale sigma_global (Section 7)."""
    rng = np.random.default_rng(seed)
    dists_all = []
    for Z in standardized_patch_profiles_list:
        n = Z.shape[0]
        if n < 2:
            continue
        if n * (n - 1) // 2 <= max_pairs_per_slide:
            i_idx, j_idx = np.triu_indices(n, k=1)
        else:
            i_idx = rng.integers(0, n, size=max_pairs_per_slide)
            j_idx = rng.integers(0, n, size=max_pairs_per_slide)
            diff_mask = i_idx != j_idx
            i_idx, j_idx = i_idx[diff_mask], j_idx[diff_mask]
        if i_idx.size > 0:
            dists_all.append(np.linalg.norm(Z[i_idx] - Z[j_idx], axis=1))
    if not dists_all:
        return 1.0
    med = float(np.median(np.concatenate(dists_all)))
    return max(med, 1e-6)


def compute_within_slide_bandwidth(
    z_u: np.ndarray,
    sigma_global: float,
    beta: float = 0.5,
    max_pairs: int = 20000,
    seed: int = 42,
) -> float:
    """Compute within-slide bandwidth sigma_i = max(median_{u<v} ||z_u - z_v||_2, beta * sigma_global)."""
    n = z_u.shape[0]
    floor_val = max(beta * sigma_global, 1e-6)
    if n < 2:
        return floor_val

    if n * (n - 1) // 2 <= max_pairs:
        i_idx, j_idx = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(seed)
        i_idx = rng.integers(0, n, size=max_pairs)
        j_idx = rng.integers(0, n, size=max_pairs)
        keep = i_idx != j_idx
        i_idx, j_idx = i_idx[keep], j_idx[keep]

    if i_idx.size == 0:
        return floor_val

    med = float(np.median(np.linalg.norm(z_u[i_idx] - z_u[j_idx], axis=1)))
    return max(med, floor_val)


def _upper_tail_weighted_mean(
    sim_row: np.ndarray,
    areas: np.ndarray,
    q: float,
) -> float:
    """Area-weighted mean similarity over the top fraction q of valid disc area."""
    total_area = float(np.sum(areas))
    if total_area <= 0.0:
        return 0.0
    target_area = q * total_area
    if q >= 1.0 - 1e-12:
        return float(np.dot(sim_row, areas) / total_area)

    order = np.argsort(sim_row)[::-1]
    accum_area = 0.0
    accum_sim = 0.0
    for idx in order:
        a = float(areas[idx])
        if a <= 0.0:
            continue
        rem = target_area - accum_area
        if a < rem:
            accum_sim += float(sim_row[idx]) * a
            accum_area += a
        else:
            accum_sim += float(sim_row[idx]) * rem
            accum_area += rem
            break
    return accum_sim / max(accum_area, 1e-12)


def compute_patch_disc_similarity(
    z_patches: np.ndarray,
    disc_set: CandidateDiscSet,
    sigma_global: float,
    cfg: SimilarityConfig,
    z_discs: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute patch-to-disc similarity matrix k(u, s) of shape (U, C) (Section 7).

    Supports:
        - "upper_tail": area-weighted mean over top fraction q of valid tissue area in disc s
        - "max": max_{v in disc s} k(u, v)
        - "mean": area-weighted mean over all patches in disc s
        - "centroid": RBF similarity between z_u and disc-aggregated centroid z_s
    """
    U = z_patches.shape[0]
    C = disc_set.n_eligible
    sigma_i = compute_within_slide_bandwidth(z_patches, sigma_global, beta=cfg.beta_global_floor)

    if C == 0:
        return np.zeros((U, 0), dtype=np.float64), sigma_i

    denom = 2.0 * (sigma_i**2)

    if cfg.aggregation_mode == "centroid":
        if z_discs is None:
            col_sums = np.maximum(np.sum(disc_set.q_uc, axis=0, keepdims=True), 1e-12)
            W_uc = disc_set.q_uc / col_sums
            z_discs = W_uc.T @ z_patches  # (C, G)
        sq_dists = (
            np.sum(z_patches**2, axis=1, keepdims=True)
            + np.sum(z_discs**2, axis=1)[None, :]
            - 2.0 * (z_patches @ z_discs.T)
        )
        sq_dists = np.maximum(sq_dists, 0.0)
        return np.exp(-sq_dists / denom), sigma_i

    # Patch-to-patch RBF similarity K_uv (U, U)
    sq_dists = (
        np.sum(z_patches**2, axis=1, keepdims=True)
        + np.sum(z_patches**2, axis=1)[None, :]
        - 2.0 * (z_patches @ z_patches.T)
    )
    sq_dists = np.maximum(sq_dists, 0.0)
    K_uv = np.exp(-sq_dists / denom)

    K_us = np.zeros((U, C), dtype=np.float64)
    for s in range(C):
        q_col = disc_set.q_uc[:, s]
        support = np.nonzero(q_col > 0.0)[0]
        if support.size == 0:
            continue
        areas = q_col[support]
        K_sub = K_uv[:, support]  # (U, |support|)

        if cfg.aggregation_mode == "max":
            K_us[:, s] = np.max(K_sub, axis=1)
        elif cfg.aggregation_mode == "mean":
            w = areas / np.sum(areas)
            K_us[:, s] = K_sub @ w
        elif cfg.aggregation_mode == "upper_tail":
            total_area = float(np.sum(areas))
            if cfg.upper_tail_q >= 1.0 - 1e-12:
                K_us[:, s] = K_sub @ (areas / total_area)
            else:
                target_area = cfg.upper_tail_q * total_area
                order = np.argsort(K_sub, axis=1)[:, ::-1]
                k_sorted = np.take_along_axis(K_sub, order, axis=1)
                a_sorted = areas[order]
                cum_after = np.cumsum(a_sorted, axis=1)
                cum_before = cum_after - a_sorted
                take = np.clip(target_area - cum_before, 0.0, a_sorted)
                K_us[:, s] = np.sum(k_sorted * take, axis=1) / max(target_area, 1e-12)
        else:
            raise ValueError(f"Unknown aggregation_mode: {cfg.aggregation_mode}")

    return K_us, sigma_i


def apply_uncertainty_penalty(
    k_us: np.ndarray,
    disc_uncertainty: np.ndarray,
    lambda_uncertainty: float,
    penalty_mode: str = "additive",
) -> np.ndarray:
    """Compute uncertainty-adjusted molecular similarity a(u, s) (Section 7).

    Primary (additive):       a(u, s) = max(0, k(u, s) - lambda * U_s)
    Secondary (multiplicative): a_mult(u, s) = k(u, s) * (1 - lambda * U_s)
    """
    if k_us.shape[1] == 0:
        return k_us.copy()
    if lambda_uncertainty == 0.0:
        return np.maximum(k_us, 0.0)

    pen = lambda_uncertainty * disc_uncertainty[None, :]
    if penalty_mode == "additive":
        return np.maximum(0.0, k_us - pen)
    if penalty_mode == "multiplicative":
        return np.maximum(0.0, k_us * (1.0 - pen))
    raise ValueError(f"Unknown penalty_mode: {penalty_mode}")

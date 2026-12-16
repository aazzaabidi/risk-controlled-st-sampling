"""All 9 primary sampling baselines under identical geometric constraints (Section 12)."""

from __future__ import annotations

import time
import numpy as np

from .config import ProtocolConfig
from .optimization import constrained_lazy_greedy, facility_location_value
from .similarity import apply_uncertainty_penalty, compute_patch_disc_similarity
from .types import CandidateDiscSet, SelectionResult, SlideData


def _greedy_by_score_order(
    scores: np.ndarray,
    conflict_mask: np.ndarray,
    budget: int,
    method_name: str,
) -> SelectionResult:
    """Select highest-scoring mutually non-conflicting candidates up to budget."""
    t0 = time.perf_counter()
    C = scores.shape[0]
    feasible = np.ones(C, dtype=bool)
    selected: list[int] = []
    gains: list[float] = []
    trace: list[float] = []
    total = 0.0

    for c in np.argsort(scores)[::-1]:
        if len(selected) >= budget:
            break
        ci = int(c)
        if not feasible[ci]:
            continue
        selected.append(ci)
        val = float(scores[ci])
        gains.append(val)
        total += val
        trace.append(total)
        feasible[ci] = False
        feasible[conflict_mask[ci]] = False

    return SelectionResult(method_name, selected, trace, gains, time.perf_counter() - t0)


def select_random_feasible(
    disc_set: CandidateDiscSet,
    budget: int,
    seed: int = 42,
) -> SelectionResult:
    """Baseline 1: Random feasible sampling."""
    rng = np.random.default_rng(seed)
    scores = rng.random(disc_set.n_eligible)
    return _greedy_by_score_order(scores, disc_set.conflict_mask, budget, "random_feasible")


def select_purity_ranked(
    disc_set: CandidateDiscSet,
    budget: int,
) -> SelectionResult:
    """Baseline 2: Tumor-purity-ranked feasible sampling."""
    elig_purity = disc_set.all_purity[disc_set.eligible_indices]
    return _greedy_by_score_order(elig_purity, disc_set.conflict_mask, budget, "purity_ranked")


def select_geometric_dispersion(
    disc_set: CandidateDiscSet,
    budget: int,
) -> SelectionResult:
    """Baseline 3: Geometric dispersion via farthest-point (k-center) selection."""
    t0 = time.perf_counter()
    C = disc_set.n_eligible
    if C == 0 or budget <= 0:
        return SelectionResult("geometric_dispersion", [], [], [], time.perf_counter() - t0)

    centers = disc_set.eligible_centers_um
    feasible = np.ones(C, dtype=bool)
    # Deterministic start: candidate closest to geometric centroid of eligible candidates
    centroid = np.mean(centers, axis=0)
    first = int(np.argmin(np.linalg.norm(centers - centroid, axis=1)))

    selected = [first]
    feasible[first] = False
    feasible[disc_set.conflict_mask[first]] = False
    min_dists = np.linalg.norm(centers - centers[first], axis=1)
    trace = [0.0]
    gains = [0.0]

    while len(selected) < budget and np.any(feasible):
        rem = np.nonzero(feasible)[0]
        pick = int(rem[int(np.argmax(min_dists[rem]))])
        gain = float(min_dists[pick])
        selected.append(pick)
        gains.append(gain)
        trace.append(trace[-1] + gain)
        feasible[pick] = False
        feasible[disc_set.conflict_mask[pick]] = False
        min_dists = np.minimum(min_dists, np.linalg.norm(centers - centers[pick], axis=1))

    return SelectionResult("geometric_dispersion", selected, trace, gains, time.perf_counter() - t0)


def select_morphology_kmedoids(
    slide: SlideData,
    disc_set: CandidateDiscSet,
    budget: int,
) -> SelectionResult:
    """Baseline 4: Constrained greedy k-medoids / facility location on disc H&E foundation embeddings."""
    t0 = time.perf_counter()
    C = disc_set.n_eligible
    if C == 0 or budget <= 0:
        return SelectionResult("morphology_kmedoids", [], [], [], time.perf_counter() - t0)

    # Disc-level area-weighted foundation embeddings
    col_sums = np.maximum(np.sum(disc_set.q_uc, axis=0, keepdims=True), 1e-12)
    W_uc = disc_set.q_uc / col_sums
    disc_emb = W_uc.T @ slide.patch_embeddings  # (C, D)

    # Pairwise Euclidean distance among eligible discs converted to monotone similarity
    diff = disc_emb[:, None, :] - disc_emb[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    max_d = max(float(np.max(dists)), 1e-6)
    sim = np.maximum(0.0, 1.0 - dists / max_d)
    w_disc = np.ones(C, dtype=np.float64)

    res = constrained_lazy_greedy(
        w_u=w_disc,
        a_us=sim,
        conflict_mask=disc_set.conflict_mask,
        budget=budget,
        method_name="morphology_kmedoids",
    )
    res.runtime_sec = time.perf_counter() - t0
    return res


def select_facility_location_variant(
    w_u: np.ndarray,
    k_us: np.ndarray,
    disc_uncertainty: np.ndarray,
    disc_set: CandidateDiscSet,
    budget: int,
    lambda_uncertainty: float,
    penalty_mode: str,
    method_name: str,
) -> SelectionResult:
    """Baselines 5-8: Deterministic, Uncertainty-only, Rarity-only, and Full FL."""
    a_us = apply_uncertainty_penalty(
        k_us=k_us,
        disc_uncertainty=disc_uncertainty,
        lambda_uncertainty=lambda_uncertainty,
        penalty_mode=penalty_mode,
    )
    return constrained_lazy_greedy(
        w_u=w_u,
        a_us=a_us,
        conflict_mask=disc_set.conflict_mask,
        budget=budget,
        method_name=method_name,
    )


def select_true_st_oracle(
    slide: SlideData,
    disc_set: CandidateDiscSet,
    w_u_oracle: np.ndarray,
    sigma_global_true: float,
    cfg: ProtocolConfig,
    budget: int,
    k_us_true: np.ndarray | None = None,
) -> SelectionResult:
    """Baseline 9: True-ST oracle facility location using ground-truth molecular profiles."""
    if k_us_true is None:
        if slide.patch_st_targets is None:
            raise ValueError("True-ST oracle requires patch_st_targets on slide.")
        k_us_true, _ = compute_patch_disc_similarity(
            z_patches=slide.patch_st_targets,
            disc_set=disc_set,
            sigma_global=sigma_global_true,
            cfg=cfg.similarity,
            z_discs=disc_set.eligible_st_expression,
        )
    return constrained_lazy_greedy(
        w_u=w_u_oracle,
        a_us=k_us_true,
        conflict_mask=disc_set.conflict_mask,
        budget=budget,
        method_name="true_st_oracle_fl",
    )


def evaluate_true_st_coverage(
    slide: SlideData,
    disc_set: CandidateDiscSet,
    selected_indices: list[int],
    sigma_global_true: float,
    cfg: ProtocolConfig,
    w_u_eval: np.ndarray | None = None,
    k_us_true: np.ndarray | None = None,
) -> float:
    """Evaluate normalized true-ST molecular coverage [0, 1] for any selected disc set."""
    if disc_set.n_eligible == 0:
        return 0.0
    w = disc_set.b_u if w_u_eval is None else w_u_eval
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        return 0.0
    if k_us_true is None:
        if slide.patch_st_targets is None:
            return 0.0
        k_us_true, _ = compute_patch_disc_similarity(
            z_patches=slide.patch_st_targets,
            disc_set=disc_set,
            sigma_global=sigma_global_true,
            cfg=cfg.similarity,
            z_discs=disc_set.eligible_st_expression,
        )
    return facility_location_value(w, k_us_true, selected_indices) / total_w

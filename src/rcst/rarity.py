"""Molecular reference archetypes, false-positive rarity floor, and demand weights (Section 8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .config import ModelConfig, RarityConfig
from .types import CandidateDiscSet, PatientData, SlideData


@dataclass
class ArchetypeModel:
    """Reference molecular archetypes mu_1, ..., mu_K discovered on training-patient ST only."""

    centroids: np.ndarray       # (K, G) in standardized expression space
    expr_mean: np.ndarray       # (G,) training ST mean
    expr_std: np.ndarray        # (G,) training ST std
    temperature: float = 1.0

    @property
    def n_archetypes(self) -> int:
        return int(self.centroids.shape[0])

    def standardize(self, expr: np.ndarray) -> np.ndarray:
        return (expr - self.expr_mean) / self.expr_std

    def predict_hard_labels(self, expr: np.ndarray) -> np.ndarray:
        """Assign each spot/patch expression vector to nearest archetype centroid."""
        z = self.standardize(expr)
        sq_dists = (
            np.sum(z**2, axis=1, keepdims=True)
            + np.sum(self.centroids**2, axis=1)[None, :]
            - 2.0 * (z @ self.centroids.T)
        )
        return np.argmin(sq_dists, axis=1)

    def predict_soft_memberships(
        self,
        expr: np.ndarray,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Compute soft archetype memberships pi_ur in [0, 1], sum_r pi_ur = 1 (Section 8.1)."""
        temp = self.temperature if temperature is None else temperature
        z = self.standardize(expr)
        sq_dists = (
            np.sum(z**2, axis=1, keepdims=True)
            + np.sum(self.centroids**2, axis=1)[None, :]
            - 2.0 * (z @ self.centroids.T)
        )
        sq_dists = np.maximum(sq_dists, 0.0)
        # Scale by dimension G for temperature stability across gene-panel sizes
        logits = -sq_dists / (max(temp, 1e-6) * max(z.shape[1], 1))
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)


def fit_reference_archetypes(
    train_patients: Sequence[PatientData],
    n_archetypes: int,
    temperature: float = 1.0,
    max_iter: int = 100,
    n_init: int = 5,
    seed: int = 42,
) -> ArchetypeModel:
    """Discover K molecular reference archetypes from training-patient ST spots via k-means++ (Section 8.1)."""
    spot_blocks = []
    for p in train_patients:
        for s in p.slides:
            qc_expr = s.spot_expression[s.spot_qc_pass]
            if qc_expr.shape[0] > 0:
                spot_blocks.append(qc_expr)
    if not spot_blocks:
        raise ValueError("No QC-passing ST spots in train_patients for archetype discovery.")

    X = np.vstack(spot_blocks)
    expr_mean = np.mean(X, axis=0)
    expr_std = np.maximum(np.std(X, axis=0), 1e-6)
    Z = (X - expr_mean) / expr_std
    N, G = Z.shape
    K = min(n_archetypes, N)

    rng = np.random.default_rng(seed)
    best_inertia = float("inf")
    best_centroids = None

    for _ in range(n_init):
        # k-means++ initialization
        centroids = np.empty((K, G), dtype=np.float64)
        first = int(rng.integers(0, N))
        centroids[0] = Z[first]
        min_sq = np.sum((Z - centroids[0]) ** 2, axis=1)
        for k in range(1, K):
            probs = min_sq / max(float(np.sum(min_sq)), 1e-12)
            if not np.all(np.isfinite(probs)) or np.sum(probs) <= 0:
                idx = int(rng.integers(0, N))
            else:
                idx = int(rng.choice(N, p=probs))
            centroids[k] = Z[idx]
            d_sq = np.sum((Z - centroids[k]) ** 2, axis=1)
            min_sq = np.minimum(min_sq, d_sq)

        for _it in range(max_iter):
            sq_dists = (
                np.sum(Z**2, axis=1, keepdims=True)
                + np.sum(centroids**2, axis=1)[None, :]
                - 2.0 * (Z @ centroids.T)
            )
            labels = np.argmin(sq_dists, axis=1)
            new_centroids = centroids.copy()
            for k in range(K):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = np.mean(Z[mask], axis=0)
            shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
            centroids = new_centroids
            if shift < 1e-5:
                break

        sq_dists = (
            np.sum(Z**2, axis=1, keepdims=True)
            + np.sum(centroids**2, axis=1)[None, :]
            - 2.0 * (Z @ centroids.T)
        )
        inertia = float(np.sum(np.min(np.maximum(sq_dists, 0.0), axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.copy()

    assert best_centroids is not None
    # Deterministic ordering of archetypes by first PC / norm for reproducibility
    order = np.argsort(np.linalg.norm(best_centroids, axis=1))
    best_centroids = best_centroids[order]

    return ArchetypeModel(
        centroids=best_centroids,
        expr_mean=expr_mean,
        expr_std=expr_std,
        temperature=temperature,
    )


def disc_detected_archetypes(
    spot_archetype_labels: np.ndarray,
    disc_spot_indices: np.ndarray,
    n_archetypes: int,
    model_cfg: ModelConfig,
) -> set[int]:
    """Check prespecified ST detectability rule for a single ST-evaluable disc (Section 11.1)."""
    n_spots = disc_spot_indices.size
    if n_spots == 0:
        return set()
    counts = np.bincount(spot_archetype_labels[disc_spot_indices], minlength=n_archetypes)
    detected: set[int] = set()
    for r in range(n_archetypes):
        by_spots = counts[r] >= model_cfg.detectability_min_spots
        by_frac = (counts[r] / n_spots) >= model_cfg.detectability_min_fraction
        if model_cfg.detectability_mode == "spots" and by_spots:
            detected.add(r)
        elif model_cfg.detectability_mode == "fraction" and by_frac:
            detected.add(r)
        elif model_cfg.detectability_mode == "both" and (by_spots and by_frac):
            detected.add(r)
    return detected


def compute_reference_presence_r_i(
    slide: SlideData,
    disc_set: CandidateDiscSet,
    archetype_model: ArchetypeModel,
    model_cfg: ModelConfig,
) -> set[int]:
    """Compute true reference archetype presence R_i across ALL ST-evaluable discs (Section 11.1).

    Crucially, R_i is defined INDEPENDENTLY of H&E purity predictions so incorrect H&E
    eligibility estimates cannot hide genuinely present molecular states.
    """
    spot_labels = archetype_model.predict_hard_labels(slide.spot_expression)
    present: set[int] = set()
    for idx in range(disc_set.all_centers_um.shape[0]):
        if not disc_set.all_st_evaluable[idx]:
            continue
        present.update(
            disc_detected_archetypes(
                spot_labels,
                disc_set.all_disc_spot_indices[idx],
                archetype_model.n_archetypes,
                model_cfg,
            )
        )
    return present


def compute_predicted_archetype_prevalence(
    pi_ur: np.ndarray,
    b_u: np.ndarray,
) -> np.ndarray:
    """Compute multiplicity-corrected predicted archetype prevalence p_r (Section 8.2)."""
    total_b = float(np.sum(b_u))
    if total_b <= 0.0:
        return np.zeros(pi_ur.shape[1], dtype=np.float64)
    return (b_u @ pi_ur) / total_b


def estimate_false_positive_rarity_floor(
    oof_predicted_prevalences: Sequence[np.ndarray],
    true_present_sets: Sequence[set[int]],
    cfg: RarityConfig,
) -> tuple[float, int]:
    """Estimate p_floor as the 95th percentile of OOF p_r for truly absent archetypes (Section 8.3).

    Explicitly handles insufficient absent-archetype observations or a zero percentile
    by falling back to cfg.min_floor_epsilon > 0.
    """
    absent_vals: list[float] = []
    for p_vec, present in zip(oof_predicted_prevalences, true_present_sets):
        for r in range(p_vec.shape[0]):
            if r not in present:
                absent_vals.append(float(p_vec[r]))

    n_absent = len(absent_vals)
    if n_absent < 5:
        return cfg.min_floor_epsilon, n_absent

    p_floor = float(np.percentile(absent_vals, cfg.false_positive_percentile))
    if p_floor <= 0.0 or not np.isfinite(p_floor):
        return cfg.min_floor_epsilon, n_absent
    return max(p_floor, cfg.min_floor_epsilon), n_absent


def compute_normalized_rarity_weights(
    p_r: np.ndarray,
    p_floor: float,
    gamma: float = 0.5,
) -> np.ndarray:
    """Compute normalized rarity weights tilde{rho}_r in [0, 1] (Section 8.3).

    Equation:
        rho_r = (p_r / (p_r + p_floor)) * max(p_r, p_floor)^(-gamma)
    For gamma >= 0.5 (including default gamma = 0.5), the global maximum over p_r >= 0
    is attained at p_r = p_floor with rho_max = 0.5 * p_floor^(-gamma).
    For 0 < gamma < 0.5, the exact analytical maximum at p* = ((1-gamma)/gamma)*p_floor
    is used so tilde{rho}_r remains strictly within [0, 1].
    """
    if p_floor <= 0.0:
        raise ValueError(f"p_floor must be strictly positive, got {p_floor}.")
    p = np.maximum(np.asarray(p_r, dtype=np.float64), 0.0)
    rho = (p / (p + p_floor)) * (np.maximum(p, p_floor) ** (-gamma))

    if gamma >= 0.5:
        rho_max = 0.5 * (p_floor ** (-gamma))
    else:
        rho_max = ((1.0 - gamma) ** (1.0 - gamma)) * (gamma**gamma) * (p_floor ** (-gamma))

    return np.clip(rho / max(rho_max, 1e-12), 0.0, 1.0)


def compute_rarity_weighted_patch_demand(
    b_u: np.ndarray,
    pi_ur: np.ndarray,
    rho_tilde: np.ndarray,
    lambda_rare: float,
) -> np.ndarray:
    """Compute rarity-weighted patch demand w_u = b_u * [1 + lambda_rare * sum_r pi_ur * tilde{rho}_r] (Section 8.4)."""
    if lambda_rare == 0.0:
        return b_u.copy()
    rarity_boost = pi_ur @ rho_tilde
    return b_u * (1.0 + lambda_rare * rarity_boost)

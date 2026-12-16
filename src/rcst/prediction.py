"""H&E-to-ST ensemble prediction and disc-level epistemic uncertainty (Sections 4 & 6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .types import CandidateDiscSet, PatientData, SlideData


@dataclass
class DiscPredictionBundle:
    """Patch- and disc-level ensemble predictions and normalized uncertainty."""

    patch_member_preds: np.ndarray     # (M, U, G)
    patch_mean_pred: np.ndarray        # (U, G)
    disc_member_preds: np.ndarray      # (M, C, G) aggregated BEFORE variance (Section 6)
    disc_mean_pred: np.ndarray         # (C, G)
    disc_epistemic_var: np.ndarray     # (C,) U_s^epi
    disc_uncertainty: np.ndarray       # (C,) normalized U_s in [0, 1)


class EnsembleRidgePredictor:
    """Bootstrap-regularized linear ensemble predictor f_1, ..., f_M on frozen embeddings.

    Lightweight NumPy implementation ideal for Phase 0 fast iteration and CPU testing.
    Uses patient-level bootstrap resampling + feature subsampling per ensemble member
    to capture genuine epistemic disagreement under low-density or shifted embeddings.
    For nonlinear Phase I+ heads, swap in PyTorch MLP / attention heads adhering to
    the same `.fit(patients)` and `.predict_members(embeddings)` interface.
    """

    def __init__(
        self,
        ensemble_size: int = 10,
        alpha_ridge: float = 10.0,
        feature_subsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.ensemble_size = ensemble_size
        self.alpha_ridge = alpha_ridge
        self.feature_subsample = feature_subsample
        self.seed = seed
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.y_mean_: np.ndarray | None = None
        self.y_std_: np.ndarray | None = None
        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        self.feat_masks_: list[np.ndarray] = []

    @staticmethod
    def _collect_patient_arrays(
        patients: Sequence[PatientData],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for p in patients:
            xs, ys = [], []
            for s in p.slides:
                if s.patch_st_targets is None:
                    raise ValueError(f"Slide {s.slide_id} is missing patch_st_targets for training.")
                mask = (
                    s.patch_has_st
                    if s.patch_has_st is not None
                    else np.ones(s.n_patches, dtype=bool)
                )
                if np.any(mask):
                    xs.append(s.patch_embeddings[mask])
                    ys.append(s.patch_st_targets[mask])
            if xs:
                pairs.append((np.vstack(xs), np.vstack(ys)))
        return pairs

    def fit(self, train_patients: Sequence[PatientData]) -> "EnsembleRidgePredictor":
        pairs = self._collect_patient_arrays(train_patients)
        if not pairs:
            raise ValueError("No supervised patches found in train_patients.")

        X_all = np.vstack([p[0] for p in pairs])
        Y_all = np.vstack([p[1] for p in pairs])

        self.x_mean_ = np.mean(X_all, axis=0)
        self.x_std_ = np.maximum(np.std(X_all, axis=0), 1e-6)
        self.y_mean_ = np.mean(Y_all, axis=0)
        self.y_std_ = np.maximum(np.std(Y_all, axis=0), 1e-6)

        rng = np.random.default_rng(self.seed)
        n_patients = len(pairs)
        d = X_all.shape[1]
        n_sub = max(1, int(round(d * self.feature_subsample)))

        self.weights_ = []
        self.biases_ = []
        self.feat_masks_ = []

        for _ in range(self.ensemble_size):
            # Patient-level bootstrap resampling (respects patient as independent unit)
            boot_idx = rng.integers(0, n_patients, size=n_patients)
            X_b = np.vstack([pairs[i][0] for i in boot_idx])
            Y_b = np.vstack([pairs[i][1] for i in boot_idx])

            Xn = (X_b - self.x_mean_) / self.x_std_
            Yn = (Y_b - self.y_mean_) / self.y_std_

            feat_idx = np.sort(rng.choice(d, size=n_sub, replace=False))
            Xs = Xn[:, feat_idx]

            # Add bias column (unpenalized)
            ones = np.ones((Xs.shape[0], 1), dtype=np.float64)
            Z = np.hstack([Xs, ones])
            reg = np.eye(n_sub + 1, dtype=np.float64) * self.alpha_ridge
            reg[-1, -1] = 1e-6

            A = Z.T @ Z + reg
            B = Z.T @ Yn
            sol = np.linalg.solve(A, B)

            self.weights_.append(sol[:-1, :])
            self.biases_.append(sol[-1, :])
            self.feat_masks_.append(feat_idx)

        return self

    def predict_members(self, patch_embeddings: np.ndarray) -> np.ndarray:
        """Predict standardized-to-original targets for all M ensemble members: shape (M, U, G)."""
        if self.x_mean_ is None or self.x_std_ is None or self.y_mean_ is None or self.y_std_ is None:
            raise RuntimeError("Predictor must be fitted before calling predict_members.")

        Xn = (patch_embeddings - self.x_mean_) / self.x_std_
        preds = []
        for W, b, fidx in zip(self.weights_, self.biases_, self.feat_masks_):
            yn = Xn[:, fidx] @ W + b
            preds.append(yn * self.y_std_ + self.y_mean_)
        return np.stack(preds, axis=0)


def aggregate_disc_predictions_and_uncertainty(
    patch_member_preds: np.ndarray,
    disc_set: CandidateDiscSet,
    uncertainty_scale_q: float = 1.0,
) -> DiscPredictionBundle:
    """Aggregate patch predictions to physical discs BEFORE computing epistemic variance (Section 6).

    Equations:
        hat{y}_s^(m) = sum_u q_us * f_m(x_u) / sum_u q_us
        hat{y}_s     = (1/M) * sum_m hat{y}_s^(m)
        U_s^epi      = (1/M) * sum_m || hat{y}_s^(m) - hat{y}_s ||_2^2
        U_s          = U_s^epi / (U_s^epi + Q)  in [0, 1)
    """
    if uncertainty_scale_q <= 0:
        raise ValueError(f"Reference scale Q must be strictly positive, got {uncertainty_scale_q}.")

    M, U, G = patch_member_preds.shape
    C = disc_set.n_eligible
    patch_mean = np.mean(patch_member_preds, axis=0)

    if C == 0:
        empty_m = np.zeros((M, 0, G), dtype=np.float64)
        empty_c = np.zeros((0, G), dtype=np.float64)
        empty_1 = np.zeros((0,), dtype=np.float64)
        return DiscPredictionBundle(
            patch_member_preds=patch_member_preds,
            patch_mean_pred=patch_mean,
            disc_member_preds=empty_m,
            disc_mean_pred=empty_c,
            disc_epistemic_var=empty_1,
            disc_uncertainty=empty_1,
        )

    # Normalized patch weights per disc: W_us = q_us / sum_u q_us
    col_sums = np.maximum(np.sum(disc_set.q_uc, axis=0, keepdims=True), 1e-12)
    W_uc = disc_set.q_uc / col_sums  # (U, C)

    # (M, U, G) x (U, C) -> (M, C, G)
    disc_member_preds = np.einsum("mug,uc->mcg", patch_member_preds, W_uc)
    disc_mean = np.mean(disc_member_preds, axis=0)  # (C, G)

    diffs = disc_member_preds - disc_mean[None, :, :]
    disc_epi_var = np.mean(np.sum(diffs**2, axis=-1), axis=0)  # (C,)
    disc_uncertainty = disc_epi_var / (disc_epi_var + uncertainty_scale_q)

    return DiscPredictionBundle(
        patch_member_preds=patch_member_preds,
        patch_mean_pred=patch_mean,
        disc_member_preds=disc_member_preds,
        disc_mean_pred=disc_mean,
        disc_epistemic_var=disc_epi_var,
        disc_uncertainty=disc_uncertainty,
    )


def fit_oof_uncertainty_scale_q(
    oof_disc_epi_vars: Sequence[np.ndarray],
    min_scale: float = 1e-6,
) -> float:
    """Estimate positive out-of-fold reference scale Q from training patients (Section 6)."""
    vals = [v for v in oof_disc_epi_vars if v.size > 0]
    if not vals:
        return 1.0
    all_v = np.concatenate(vals)
    med = float(np.median(all_v))
    return max(med, min_scale)


def compute_embedding_density_uncertainty(
    train_disc_embeddings: np.ndarray,
    eval_disc_embeddings: np.ndarray,
    method: str = "knn",
    k: int = 10,
    reg_cov: float = 1e-4,
) -> np.ndarray:
    """Secondary baseline uncertainty using k-NN or Mahalanobis distance (Sections 4 & 12)."""
    if eval_disc_embeddings.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)

    if method == "knn":
        k_eff = min(k, train_disc_embeddings.shape[0])
        dists = np.linalg.norm(
            eval_disc_embeddings[:, None, :] - train_disc_embeddings[None, :, :],
            axis=-1,
        )
        part = np.partition(dists, k_eff - 1, axis=1)[:, :k_eff]
        return np.mean(part, axis=1)

    if method == "mahalanobis":
        mu = np.mean(train_disc_embeddings, axis=0)
        centered = train_disc_embeddings - mu
        cov = (centered.T @ centered) / max(train_disc_embeddings.shape[0] - 1, 1)
        cov += np.eye(cov.shape[0]) * reg_cov
        inv_cov = np.linalg.pinv(cov)
        diff = eval_disc_embeddings - mu
        return np.sqrt(np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=1)))

    raise ValueError(f"Unknown embedding density uncertainty method: {method}")

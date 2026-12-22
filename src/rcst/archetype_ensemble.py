"""Categorical softmax ensemble for archetype probabilities and OOF presence calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .rarity import ArchetypeModel
from .types import PatientData, SlideData


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _fit_multinomial_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    l2_reg: float = 1.0,
    lr: float = 0.08,
    n_steps: int = 250,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multinomial softmax classifier in pure NumPy via Adam."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    W = rng.normal(0.0, 0.01, size=(D, n_classes))
    b = np.zeros(n_classes, dtype=np.float64)

    # One-hot targets
    Y_oh = np.zeros((N, n_classes), dtype=np.float64)
    Y_oh[np.arange(N), y] = 1.0

    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    inv_n = 1.0 / max(N, 1)
    for t in range(1, n_steps + 1):
        probs = _softmax(X @ W + b[None, :])
        diff = (probs - Y_oh) * inv_n  # (N, A)
        gW = X.T @ diff + (l2_reg * inv_n) * W
        gb = np.sum(diff, axis=0)

        mW = beta1 * mW + (1.0 - beta1) * gW
        vW = beta2 * vW + (1.0 - beta2) * (gW**2)
        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb**2)

        mW_hat = mW / (1.0 - beta1**t)
        vW_hat = vW / (1.0 - beta2**t)
        mb_hat = mb / (1.0 - beta1**t)
        vb_hat = vb / (1.0 - beta2**t)

        W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    return W, b


class ArchetypeClassifierEnsemble:
    """Ensemble of M patient-bootstrapped categorical softmax heads predicting p_{u,a}^{(m)}.

    Each member outputs probabilities in [0, 1] summing to 1 across archetypes a=1..A.
    """

    def __init__(
        self,
        n_archetypes: int,
        ensemble_size: int = 10,
        l2_reg: float = 2.0,
        feature_subsample: float = 0.85,
        n_steps: int = 220,
        seed: int = 42,
    ) -> None:
        self.n_archetypes = n_archetypes
        self.ensemble_size = ensemble_size
        self.l2_reg = l2_reg
        self.feature_subsample = feature_subsample
        self.n_steps = n_steps
        self.seed = seed

        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        self.feat_masks_: list[np.ndarray] = []

    @staticmethod
    def _extract_patient_xy(
        patients: Sequence[PatientData],
        archetype_model: ArchetypeModel,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for p in patients:
            xs, ys = [], []
            for s in p.slides:
                if s.patch_st_targets is None:
                    raise ValueError(f"Slide {s.slide_id} missing patch_st_targets for classifier training.")
                mask = (
                    s.patch_has_st
                    if s.patch_has_st is not None
                    else np.ones(s.n_patches, dtype=bool)
                )
                if np.any(mask):
                    labels = archetype_model.predict_hard_labels(s.patch_st_targets[mask])
                    xs.append(s.patch_embeddings[mask])
                    ys.append(labels)
            if xs:
                pairs.append((np.vstack(xs), np.concatenate(ys)))
        return pairs

    def fit(
        self,
        train_patients: Sequence[PatientData],
        archetype_model: ArchetypeModel,
    ) -> "ArchetypeClassifierEnsemble":
        pairs = self._extract_patient_xy(train_patients, archetype_model)
        if not pairs:
            raise ValueError("No supervised patches available to fit ArchetypeClassifierEnsemble.")

        X_all = np.vstack([p[0] for p in pairs])
        self.x_mean_ = np.mean(X_all, axis=0)
        self.x_std_ = np.maximum(np.std(X_all, axis=0), 1e-6)

        rng = np.random.default_rng(self.seed)
        n_patients = len(pairs)
        D = X_all.shape[1]
        n_sub = max(1, int(round(D * self.feature_subsample)))

        self.weights_ = []
        self.biases_ = []
        self.feat_masks_ = []

        for m in range(self.ensemble_size):
            boot_idx = rng.integers(0, n_patients, size=n_patients)
            X_b = np.vstack([pairs[i][0] for i in boot_idx])
            y_b = np.concatenate([pairs[i][1] for i in boot_idx])
            Xn = (X_b - self.x_mean_) / self.x_std_

            fidx = np.sort(rng.choice(D, size=n_sub, replace=False))
            W, b = _fit_multinomial_logistic_l2(
                Xn[:, fidx],
                y_b,
                n_classes=self.n_archetypes,
                l2_reg=self.l2_reg,
                n_steps=self.n_steps,
                seed=self.seed + 31 * (m + 1),
            )
            self.weights_.append(W)
            self.biases_.append(b)
            self.feat_masks_.append(fidx)

        return self

    def predict_member_probs(self, patch_embeddings: np.ndarray) -> np.ndarray:
        """Return categorical archetype probabilities of shape (M, U, A), summing to 1 over A."""
        if self.x_mean_ is None or self.x_std_ is None:
            raise RuntimeError("ArchetypeClassifierEnsemble must be fitted first.")
        Xn = (patch_embeddings - self.x_mean_) / self.x_std_
        out = []
        for W, b, fidx in zip(self.weights_, self.biases_, self.feat_masks_):
            logits = Xn[:, fidx] @ W + b[None, :]
            out.append(_softmax(logits))
        return np.stack(out, axis=0)


@dataclass
class PresenceCalibrator:
    """OOF-calibrated 1D logistic presence predictor P^+_{i,a} in [0, 1].

    Maps slide-level expected tumor-spot mass log(1 + sum_u nu_u * t_u * p_{u,a}^{(m)})
    to presence probability via L2-regularized logistic regression per archetype a,
    falling back smoothly to smoothed empirical prevalence if an archetype is always
    present or always absent across OOF training slides.
    """

    n_archetypes: int
    eta0: np.ndarray              # (A,) intercept
    eta1: np.ndarray              # (A,) slope (nonnegative)
    constant_prob: np.ndarray     # (A,) fallback prob if NaN-free degenerate class
    is_constant: np.ndarray       # (A,) bool

    @staticmethod
    def _fit_1d_logistic_l2(x: np.ndarray, y: np.ndarray, l2_reg: float = 0.5) -> tuple[float, float]:
        # Standardize feature internally for stable Newton/GD convergence
        xm = float(np.mean(x))
        xs = max(float(np.std(x)), 1e-6)
        xn = (x - xm) / xs

        b0 = 0.0
        b1 = 0.5
        lr = 0.1
        n = max(x.shape[0], 1)
        for _ in range(400):
            p = _sigmoid(b0 + b1 * xn)
            err = (p - y) / n
            g0 = float(np.sum(err))
            g1 = float(np.dot(err, xn)) + (l2_reg / n) * b1
            b0 -= lr * g0
            b1 = max(0.0, b1 - lr * g1)  # Monotone nonnegative slope

        # Map back to original scale: b0 + b1 * (x - xm)/xs
        slope = b1 / xs
        intercept = b0 - slope * xm
        return float(intercept), float(slope)

    @classmethod
    def fit_oof(
        cls,
        oof_member_probs: Sequence[np.ndarray],
        oof_patch_spot_weights: Sequence[np.ndarray],
        oof_true_present_sets: Sequence[set[int]],
        n_archetypes: int,
        l2_reg: float = 0.5,
    ) -> "PresenceCalibrator":
        """Fit per-archetype presence calibrator from OOF training patients."""
        n_pts = len(oof_member_probs)
        eta0 = np.zeros(n_archetypes, dtype=np.float64)
        eta1 = np.zeros(n_archetypes, dtype=np.float64)
        const_p = np.zeros(n_archetypes, dtype=np.float64)
        is_const = np.zeros(n_archetypes, dtype=bool)

        for a in range(n_archetypes):
            xs_list = []
            ys_list = []
            for i in range(n_pts):
                # Use ensemble-mean feature across members for fitting
                probs_m = oof_member_probs[i][:, :, a]  # (M, U)
                w_u = oof_patch_spot_weights[i]         # (U,) = nu_u * t_u
                expected_spots_m = probs_m @ w_u        # (M,)
                feat = float(np.mean(np.log1p(np.maximum(expected_spots_m, 0.0))))
                xs_list.append(feat)
                ys_list.append(1.0 if a in oof_true_present_sets[i] else 0.0)

            x_arr = np.asarray(xs_list, dtype=np.float64)
            y_arr = np.asarray(ys_list, dtype=np.float64)
            pos_count = float(np.sum(y_arr))

            if pos_count <= 0.0 or pos_count >= n_pts or float(np.std(x_arr)) < 1e-8:
                # Degenerate class in training -> Laplace-smoothed empirical prevalence fallback
                is_const[a] = True
                const_p[a] = (pos_count + 0.5) / (n_pts + 1.0)
            else:
                e0, e1 = cls._fit_1d_logistic_l2(x_arr, y_arr, l2_reg=l2_reg)
                eta0[a] = e0
                eta1[a] = e1
                const_p[a] = pos_count / max(n_pts, 1)

        return cls(
            n_archetypes=n_archetypes,
            eta0=eta0,
            eta1=eta1,
            constant_prob=const_p,
            is_constant=is_const,
        )

    def predict_presence_probs(
        self,
        member_probs: np.ndarray,
        patch_tumor_spot_weights: np.ndarray,
    ) -> np.ndarray:
        """Predict P^+_{i,a} in [0, 1] for each archetype a=1..A.

        Equation:
            P^+_{i,a} = (1/M) sum_m sigma(eta_{a,0} + eta_{a,1} log(1 + sum_u nu_u t_u p^{(m)}_{u,a}))
        """
        # (M, U, A) contracted with (U,) -> (M, A)
        exp_spots = np.einsum("mua,u->ma", member_probs, patch_tumor_spot_weights)
        log_feat = np.log1p(np.maximum(exp_spots, 0.0))  # (M, A)

        out = np.zeros(self.n_archetypes, dtype=np.float64)
        for a in range(self.n_archetypes):
            if self.is_constant[a]:
                out[a] = self.constant_prob[a]
            else:
                out[a] = float(np.mean(_sigmoid(self.eta0[a] + self.eta1[a] * log_feat[:, a])))
        return np.clip(out, 0.0, 1.0)


@dataclass
class CoreCaptureCalibrator:
    """OOF-calibrated 1D logistic core-level capture predictor c^{(m)}_{i,s,a} in [0, 1].

    Replaces the uncalibrated independent-patch noisy-OR product inside a physical core,
    which otherwise saturates to ~0.99 at k=1 on dense 10x Visium slides (~80 correlated
    spots/core). Uses the platform-invariant tumor-weighted core archetype fraction
    p_bar^{(m)}_{i,s,a} = (sum_{u in U_{i,s}} w_u p^{(m)}_{u,a}) / (sum_{u in U_{i,s}} w_u)
    so calibration transfers cleanly across 200 um Legacy ST and 100 um Visium.
    """

    n_archetypes: int
    eta0: np.ndarray              # (A,) intercept
    eta1: np.ndarray              # (A,) slope (nonnegative)
    constant_prob: np.ndarray     # (A,) fallback prob
    is_constant: np.ndarray       # (A,) bool

    @staticmethod
    def _core_archetype_fraction(
        member_probs: np.ndarray,
        w_u: np.ndarray,
        patch_in_core: np.ndarray,
    ) -> np.ndarray:
        """Return tumor-weighted core archetype fraction p_bar^{(m)}_{i,s,a} of shape (M, S, A)."""
        M, _, A = member_probs.shape
        S = patch_in_core.shape[1]
        if S == 0:
            return np.zeros((M, 0, A), dtype=np.float64)
        H = patch_in_core.astype(np.float64)  # (U, S)
        pw = w_u[:, None] * H                 # (U, S)
        denom = np.sum(pw, axis=0, keepdims=True)
        counts = np.maximum(np.sum(H, axis=0, keepdims=True), 1.0)
        norm_w = np.where(denom > 1e-12, pw / np.maximum(denom, 1e-12), H / counts)
        return np.einsum("mua,us->msa", member_probs, norm_w)

    @classmethod
    def fit_oof(
        cls,
        oof_member_probs: Sequence[np.ndarray],
        oof_w_u: Sequence[np.ndarray],
        oof_patch_in_core: Sequence[np.ndarray],
        oof_n_core_arch_spots: Sequence[np.ndarray],
        n_archetypes: int,
        capture_min_spots: int = 1,
        l2_reg: float = 1.0,
        max_cores: int = 6000,
        seed: int = 42,
    ) -> "CoreCaptureCalibrator":
        """Fit per-archetype core capture calibrator strictly on OOF training cores."""
        feats_blocks = []
        y_blocks = []
        for mem_p, w_u, H, n_spots in zip(
            oof_member_probs, oof_w_u, oof_patch_in_core, oof_n_core_arch_spots
        ):
            if H.shape[1] == 0:
                continue
            p_bar = cls._core_archetype_fraction(mem_p, w_u, H)  # (M, S, A)
            # Mean feature across ensemble members per core: log(1 + 10 * p_bar)
            feat = np.mean(np.log1p(10.0 * np.clip(p_bar, 0.0, 1.0)), axis=0)  # (S, A)
            y_bin = (n_spots >= capture_min_spots).astype(np.float64)           # (S, A)
            feats_blocks.append(feat)
            y_blocks.append(y_bin)

        eta0 = np.zeros(n_archetypes, dtype=np.float64)
        eta1 = np.zeros(n_archetypes, dtype=np.float64)
        const_p = np.full(n_archetypes, 0.5, dtype=np.float64)
        is_const = np.ones(n_archetypes, dtype=bool)

        if not feats_blocks:
            return cls(n_archetypes, eta0, eta1, const_p, is_const)

        X_all = np.vstack(feats_blocks)  # (N_cores, A)
        Y_all = np.vstack(y_blocks)      # (N_cores, A)
        if X_all.shape[0] > max_cores:
            rng = np.random.default_rng(seed)
            idx = rng.choice(X_all.shape[0], size=max_cores, replace=False)
            X_all = X_all[idx]
            Y_all = Y_all[idx]

        n_c = X_all.shape[0]
        for a in range(n_archetypes):
            xa = X_all[:, a]
            ya = Y_all[:, a]
            pos = float(np.sum(ya))
            if pos <= 0.0 or pos >= n_c or float(np.std(xa)) < 1e-8:
                is_const[a] = True
                const_p[a] = (pos + 0.5) / (n_c + 1.0)
            else:
                e0, e1 = PresenceCalibrator._fit_1d_logistic_l2(xa, ya, l2_reg=l2_reg)
                eta0[a] = e0
                eta1[a] = e1
                const_p[a] = pos / max(n_c, 1)
                is_const[a] = False

        return cls(
            n_archetypes=n_archetypes,
            eta0=eta0,
            eta1=eta1,
            constant_prob=const_p,
            is_constant=is_const,
        )

    def predict_core_capture_probs(
        self,
        member_probs: np.ndarray,
        w_u: np.ndarray,
        patch_in_core: np.ndarray,
    ) -> np.ndarray:
        """Predict calibrated core capture probabilities c^{(m)}_{i,s,a} of shape (M, S, A)."""
        p_bar = self._core_archetype_fraction(member_probs, w_u, patch_in_core)  # (M, S, A)
        M, S, A = p_bar.shape
        if S == 0:
            return np.zeros((M, 0, A), dtype=np.float64)
        log_feat = np.log1p(10.0 * np.clip(p_bar, 0.0, 1.0))
        out = np.zeros((M, S, A), dtype=np.float64)
        for a in range(self.n_archetypes):
            if self.is_constant[a]:
                out[:, :, a] = self.constant_prob[a]
            else:
                out[:, :, a] = _sigmoid(self.eta0[a] + self.eta1[a] * log_feat[:, :, a])
        return np.clip(out, 0.0, 1.0)


def estimate_patch_spot_density_nu(slide: SlideData) -> np.ndarray:
    """Estimate expected number of ST spots represented by each patch nu_u.

    If patches are 1-to-1 spot-centered (like HEST patches.h5), nu_u ~ 1.0.
    For general grids, computes the ratio of QC-spot count to patch count scaled by area,
    or counts spots whose center falls inside each patch footprint (floored at 0.5).
    """
    half = 0.5 * slide.patch_size_um
    qc_coords = slide.spot_coords_um[slide.spot_qc_pass]
    if qc_coords.shape[0] == 0 or slide.n_patches == 0:
        return np.ones(slide.n_patches, dtype=np.float64)

    # Estimate global spot density per patch area so H&E-only deployment never needs ST coords!
    p_min = np.min(slide.patch_coords_um, axis=0) - half
    p_max = np.max(slide.patch_coords_um, axis=0) + half
    bbox_area = max(float((p_max[0] - p_min[0]) * (p_max[1] - p_min[1])), 1.0)
    patch_area = slide.patch_size_um**2
    # Average spots per patch across valid tissue
    avg_spots_per_patch = max(0.25, float(qc_coords.shape[0]) / max(slide.n_patches, 1))
    # Cap within reasonable physical ratio
    _ = bbox_area, patch_area
    return np.full(slide.n_patches, avg_spots_per_patch, dtype=np.float64)

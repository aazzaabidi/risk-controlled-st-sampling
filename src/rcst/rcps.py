"""High-probability Hoeffding-Bentkus RCPS and Marginal Conformal Risk Control."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

from .noisy_or import AdaptiveSelectionTrace


def binary_kl_h1(x: float, y: float) -> float:
    """Binary relative entropy h_1(x, y) = x*log(x/y) + (1-x)*log((1-x)/(1-y)) with continuous boundaries."""
    x = float(np.clip(x, 0.0, 1.0))
    y = float(np.clip(y, 0.0, 1.0))
    if abs(x - y) < 1e-15:
        return 0.0
    if y <= 0.0 or y >= 1.0:
        return float("inf")
    t1 = 0.0 if x <= 0.0 else x * math.log(x / y)
    t2 = 0.0 if x >= 1.0 else (1.0 - x) * math.log((1.0 - x) / (1.0 - y))
    return max(0.0, t1 + t2)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact Pr[Bin(n, p) <= k] computed stably in log-space without external dependencies."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0

    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)

    log_terms = [
        log_n_fact - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return float(min(1.0, max(0.0, total)))


def hoeffding_bentkus_pvalue(emp_loss: float, n_cal: int, alpha: float) -> float:
    """Conservative one-sided Hoeffding-Bentkus p-value for H_0: R(theta) > alpha.

    Equation:
        p(theta) = min(
            exp(-N_cal * h_1(L_hat ^ alpha, alpha)),
            e * Pr[Bin(N_cal, alpha) <= ceil(N_cal * L_hat)]
        )
    Under zero observed calibration loss (L_hat = 0), reduces exactly to (1 - alpha)^N_cal.
    """
    if n_cal < 1:
        return 1.0
    if alpha <= 0.0:
        return 1.0
    if alpha >= 1.0:
        return 0.0

    l_hat = float(np.clip(emp_loss, 0.0, 1.0))
    # Term 1: KL-Hoeffding bound
    x = min(l_hat, alpha)
    p_hoeffding = math.exp(-n_cal * binary_kl_h1(x, alpha))

    # Term 2: Bentkus bound with conservative ceiling for real-valued losses in [0, 1]
    k_ceil = int(math.ceil(n_cal * l_hat - 1e-12))
    p_bentkus = min(1.0, math.e * binomial_cdf(k_ceil, n_cal, alpha))

    return float(min(1.0, p_hoeffding, p_bentkus))


def min_n_cal_hoeffding_bentkus(alpha: float, delta: float) -> int:
    """Minimum calibration cohort size required at zero loss: (1 - alpha)^N_cal <= delta."""
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("alpha and delta must lie in (0, 1).")
    return int(math.ceil(math.log(delta) / math.log1p(-alpha)))


@dataclass
class AdaptiveCalibrationResult:
    """Output of either Hoeffding-Bentkus RCPS or Marginal CRC over threshold grid Theta."""

    calibrator: str                         # "hoeffding_bentkus_rcps" or "marginal_crc"
    alpha: float
    delta: float | None
    n_cal_eligible: int
    n_cal_total: int
    empirical_max_budget_risk: float        # L_hat_max = mean L_i(theta=1)
    min_n_cal_zero_loss: int
    calibrated_theta: float | None          # None => abstained from certification
    abstained: bool
    theta_grid_desc: list[float]
    emp_risk_by_theta: dict[float, float]
    stat_by_theta: dict[float, float]       # p(theta) for RCPS; CRC upper bound for marginal CRC


def calibrate_rcps_hoeffding_bentkus(
    cal_traces: Sequence[AdaptiveSelectionTrace],
    theta_grid_desc: np.ndarray,
    alpha: float,
    delta: float = 0.10,
) -> AdaptiveCalibrationResult:
    """Fixed-sequence testing with Hoeffding-Bentkus bound on eligible calibration patients (E_i = 1).

    Tests theta_0 = 1, 1 - Delta_theta, ..., 0 in descending order; stops at the first
    threshold with p(theta) > delta and returns the smallest certified threshold before failure.
    Abstains (calibrated_theta=None) if p(1) > delta.
    """
    eligible = [t for t in cal_traces if t.is_eligible]
    n_elig = len(eligible)
    min_n = min_n_cal_hoeffding_bentkus(alpha, delta)

    if n_elig == 0:
        return AdaptiveCalibrationResult(
            calibrator="hoeffding_bentkus_rcps",
            alpha=alpha,
            delta=delta,
            n_cal_eligible=0,
            n_cal_total=len(cal_traces),
            empirical_max_budget_risk=float("nan"),
            min_n_cal_zero_loss=min_n,
            calibrated_theta=None,
            abstained=True,
            theta_grid_desc=[float(th) for th in theta_grid_desc],
            emp_risk_by_theta={},
            stat_by_theta={},
        )

    # Verify descending order starting at 1.0
    thetas = sorted([float(th) for th in theta_grid_desc], reverse=True)
    emp_risks: dict[float, float] = {}
    pvals: dict[float, float] = {}

    certified_theta: float | None = None
    stopped = False
    for th in thetas:
        losses = [t.loss_at_theta(th) for t in eligible]
        l_hat = float(np.mean(losses))
        pv = hoeffding_bentkus_pvalue(l_hat, n_elig, alpha)
        emp_risks[th] = l_hat
        pvals[th] = pv
        if not stopped:
            if pv <= delta + 1e-12:
                certified_theta = th
            else:
                stopped = True

    l_max = emp_risks[thetas[0]]
    return AdaptiveCalibrationResult(
        calibrator="hoeffding_bentkus_rcps",
        alpha=alpha,
        delta=delta,
        n_cal_eligible=n_elig,
        n_cal_total=len(cal_traces),
        empirical_max_budget_risk=l_max,
        min_n_cal_zero_loss=min_n,
        calibrated_theta=certified_theta,
        abstained=(certified_theta is None),
        theta_grid_desc=thetas,
        emp_risk_by_theta=emp_risks,
        stat_by_theta=pvals,
    )


def calibrate_crc_marginal_adaptive(
    cal_traces: Sequence[AdaptiveSelectionTrace],
    theta_grid_desc: np.ndarray,
    alpha: float,
) -> AdaptiveCalibrationResult:
    """Marginal Conformal Risk Control (Angelopoulos et al., 2024) over adaptive thresholds Theta.

    Selects smallest theta in Theta satisfying:
        (1 + sum_{i=1}^{N_cal} L_i(theta)) / (N_cal + 1) <= alpha.
    Abstains (calibrated_theta=None) if no threshold satisfies the bound.
    """
    eligible = [t for t in cal_traces if t.is_eligible]
    n_elig = len(eligible)
    min_n = int(math.floor(1.0 / alpha)) + 1 if alpha > 0 else 10**9

    if n_elig == 0:
        return AdaptiveCalibrationResult(
            calibrator="marginal_crc",
            alpha=alpha,
            delta=None,
            n_cal_eligible=0,
            n_cal_total=len(cal_traces),
            empirical_max_budget_risk=float("nan"),
            min_n_cal_zero_loss=min_n,
            calibrated_theta=None,
            abstained=True,
            theta_grid_desc=[float(th) for th in theta_grid_desc],
            emp_risk_by_theta={},
            stat_by_theta={},
        )

    thetas_desc = sorted([float(th) for th in theta_grid_desc], reverse=True)
    emp_risks: dict[float, float] = {}
    ubs: dict[float, float] = {}

    for th in thetas_desc:
        losses = [t.loss_at_theta(th) for t in eligible]
        l_hat = float(np.mean(losses))
        ub = (1.0 + float(np.sum(losses))) / float(n_elig + 1)
        emp_risks[th] = l_hat
        ubs[th] = ub

    # Smallest theta in ascending order whose CRC upper bound <= alpha
    certified_theta: float | None = None
    for th in reversed(thetas_desc):
        if ubs[th] <= alpha + 1e-12:
            certified_theta = th
            break

    return AdaptiveCalibrationResult(
        calibrator="marginal_crc",
        alpha=alpha,
        delta=None,
        n_cal_eligible=n_elig,
        n_cal_total=len(cal_traces),
        empirical_max_budget_risk=emp_risks[thetas_desc[0]],
        min_n_cal_zero_loss=min_n,
        calibrated_theta=certified_theta,
        abstained=(certified_theta is None),
        theta_grid_desc=thetas_desc,
        emp_risk_by_theta=emp_risks,
        stat_by_theta=ubs,
    )


def evaluate_adaptive_calibration_on_test(
    cal_res: AdaptiveCalibrationResult,
    test_traces: Sequence[AdaptiveSelectionTrace],
) -> dict[str, float | int | bool | None]:
    """Evaluate a calibrated adaptive stopping threshold on eligible held-out test patients."""
    eligible = [t for t in test_traces if t.is_eligible]
    n_elig = len(eligible)
    if n_elig == 0:
        return {
            "calibrator": cal_res.calibrator,
            "n_test_eligible": 0,
            "abstained": cal_res.abstained,
            "calibrated_theta": cal_res.calibrated_theta,
            "realized_test_risk": None,
            "mean_cores_selected": None,
        }

    if cal_res.abstained or cal_res.calibrated_theta is None:
        return {
            "calibrator": cal_res.calibrator,
            "alpha": cal_res.alpha,
            "delta": cal_res.delta,
            "n_cal_eligible": cal_res.n_cal_eligible,
            "n_test_eligible": n_elig,
            "certified": False,
            "abstained": True,
            "calibrated_theta": None,
            "realized_test_risk": None,
            "mean_cores_selected": None,
            "empirical_max_budget_risk_cal": cal_res.empirical_max_budget_risk,
            "empirical_max_budget_risk_test": float(np.mean([t.loss_at_theta(1.0) for t in eligible])),
        }

    th = cal_res.calibrated_theta
    losses = np.array([t.loss_at_theta(th) for t in eligible], dtype=np.float64)
    cores = np.array([t.cores_at_theta(th) for t in eligible], dtype=np.float64)
    return {
        "calibrator": cal_res.calibrator,
        "alpha": cal_res.alpha,
        "delta": cal_res.delta,
        "n_cal_eligible": cal_res.n_cal_eligible,
        "n_test_eligible": n_elig,
        "certified": True,
        "abstained": False,
        "calibrated_theta": th,
        "realized_test_risk": float(np.mean(losses)),
        "mean_cores_selected": float(np.mean(cores)),
        "median_cores_selected": float(np.median(cores)),
        "min_cores_selected": int(np.min(cores)),
        "max_cores_selected": int(np.max(cores)),
        "empirical_max_budget_risk_cal": cal_res.empirical_max_budget_risk,
        "empirical_max_budget_risk_test": float(np.mean([t.loss_at_theta(1.0) for t in eligible])),
    }

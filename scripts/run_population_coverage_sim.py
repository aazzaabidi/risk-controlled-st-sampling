"""10,000-trial Monte Carlo verification of TRUE population risk coverage R(theta_hat)
for Marginal CRC and Fixed-Sequence Hoeffding-Bentkus RCPS across N_cal in {8, 11, 20, 30, 50, 100}.

Directly addresses the distinction between noisy small-test-batch empirical risk (e.g. 6 test patients)
and the true population risk R(theta_hat) = E[L(S(theta_hat)) | E=1] governed by the theorems,
including zero-residual, modest-residual, and budget-exhausted (infeasible) regimes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcst.rcps import hoeffding_bentkus_pvalue, min_n_cal_hoeffding_bentkus


def _build_superpopulation(
    n_pop: int,
    theta_grid_desc: np.ndarray,
    regime: str,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a large exact finite superpopulation (n_pop=20,000) of monotone patient loss & core curves.

    Returns:
        loss_mat: (n_pop, T) monotone non-increasing in theta (columns ordered descending theta=1..0)
        core_mat: (n_pop, T) integer core count in {1..8} non-decreasing in theta
    """
    rng = np.random.default_rng(seed)
    T = theta_grid_desc.shape[0]
    B_max = 8

    # Patient-specific archetype counts A_i^+ in {2, 3, 4, 5}
    n_pres = rng.choice([2, 3, 4, 5], size=n_pop, p=[0.20, 0.40, 0.25, 0.15])
    # Patient heterogeneity factor h_i (higher -> needs more cores to reach capture)
    het = rng.beta(2.0, 2.5, size=n_pop)

    # Simulate per-step k=1..B_max predicted capture gauge C_hat(k) and realized missed-archetype loss L(k)
    c_hat = np.zeros((n_pop, B_max + 1), dtype=np.float64)
    loss_k = np.ones((n_pop, B_max + 1), dtype=np.float64)

    for k in range(1, B_max + 1):
        # Monotone increasing noisy-OR-like surrogate capture
        inc = rng.beta(2.2, 2.5, size=n_pop) * (1.0 - 0.5 * het)
        c_hat[:, k] = np.clip(1.0 - (1.0 - c_hat[:, k - 1]) * (1.0 - inc), 0.0, 0.999)

    # Capture probabilities per core calibrated to empirical ccRCC/IDC regimes
    if regime == "A_zero_residual":
        # Achievable regime: every present archetype is captured by k <= B_max (R(1)=0.000)
        base_p = 0.52
        residual_unreach_prob = 0.0
    elif regime == "B_modest_residual":
        # Demanding tau_cap=3 regime: ~6% residual population risk at B_max (R(1) ~ 0.06 < alpha=0.20)
        base_p = 0.38
        residual_unreach_prob = 0.065
    elif regime == "C_exhausted_infeasible":
        # Severe budget exhaustion: population residual risk at B_max exceeds alpha=0.20 (R(1) ~ 0.26 > 0.20)
        base_p = 0.22
        residual_unreach_prob = 0.26
    else:
        raise ValueError(f"Unknown regime: {regime}")

    for i in range(n_pop):
        a_cnt = int(n_pres[i])
        unreach = rng.random(a_cnt) < residual_unreach_prob
        # First step k in {1..B_max} at which each reachable archetype is captured
        p_cap = np.clip(base_p * (1.15 - 0.55 * het[i]), 0.12, 0.85)
        cap_step = np.full(a_cnt, B_max + 1, dtype=np.int32)
        for a in range(a_cnt):
            if unreach[a]:
                continue
            if regime == "A_zero_residual":
                # Guarantee capture by B_max
                step = min(B_max, int(rng.geometric(p_cap)))
            else:
                step = int(rng.geometric(p_cap))
                if step > B_max:
                    step = B_max + 1
            cap_step[a] = step
        for k in range(1, B_max + 1):
            loss_k[i, k] = float(np.mean(cap_step > k))

    # Map descending theta_grid -> realized k_i(theta) and L_i(S_i(theta))
    loss_mat = np.empty((n_pop, T), dtype=np.float64)
    core_mat = np.empty((n_pop, T), dtype=np.int32)
    for t_idx, th in enumerate(theta_grid_desc):
        if th >= 1.0 - 1e-12:
            k_sel = np.full(n_pop, B_max, dtype=np.int32)
        elif th <= 1e-12:
            k_sel = np.ones(n_pop, dtype=np.int32)
        else:
            reached = c_hat[:, 1:] >= th  # (n_pop, B_max)
            any_reached = np.any(reached, axis=1)
            first_k = np.argmax(reached, axis=1) + 1
            k_sel = np.where(any_reached, first_k, B_max)
        core_mat[:, t_idx] = k_sel
        loss_mat[:, t_idx] = loss_k[np.arange(n_pop), k_sel]

    return loss_mat, core_mat


def run_mc_coverage_study(
    n_trials: int = 10000,
    alpha: float = 0.20,
    delta: float = 0.10,
    n_cal_list: tuple[int, ...] = (8, 11, 20, 30, 50, 100),
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Run exact n_trials Monte Carlo verification against true superpopulation R(theta)."""
    theta_desc = np.round(np.linspace(1.0, 0.0, 51), 6)  # 1.00, 0.98, ..., 0.00
    T = theta_desc.shape[0]
    n_hb_min = min_n_cal_hoeffding_bentkus(alpha, delta)

    rows: list[dict[str, Any]] = []
    regimes = [
        ("A_zero_residual", "Achievable ($R(1)=0$)"),
        ("B_modest_residual", "Modest residual ($R(1)<\\alpha$)"),
        ("C_exhausted_infeasible", "Exhausted ($R(1)>\\alpha$)"),
    ]

    for reg_key, reg_label in regimes:
        loss_mat, core_mat = _build_superpopulation(20000, theta_desc, reg_key, seed=seed)
        true_R = np.mean(loss_mat, axis=0)   # exact true population risk R(theta)
        true_K = np.mean(core_mat, axis=0)   # exact true population mean cores K(theta)
        n_pop = loss_mat.shape[0]

        for n_cal in n_cal_list:
            rng = np.random.default_rng(seed + n_cal * 13 + len(rows))

            crc_abstain = 0
            crc_pop_risks: list[float] = []
            crc_joint_ok = 0
            crc_cores: list[float] = []

            hb_abstain = 0
            hb_pop_risks: list[float] = []
            hb_joint_ok = 0
            hb_cert_ok = 0
            hb_cores: list[float] = []

            # Precompute HB p-value lookup? Means are continuous, compute fast vectorized or loop
            # Vectorize batch of 10,000 draws of size n_cal for speed
            batch = 1000
            for b0 in range(0, n_trials, batch):
                bsz = min(batch, n_trials - b0)
                idx = rng.integers(0, n_pop, size=(bsz, n_cal))
                # Sum of losses across calibration patients: (bsz, T)
                cal_sums = np.sum(loss_mat[idx], axis=1)
                cal_means = cal_sums / float(n_cal)

                # Marginal CRC: smallest theta (largest t_idx) with (1 + sum)/(n_cal + 1) <= alpha
                crc_ubs = (1.0 + cal_sums) / float(n_cal + 1)
                crc_ok_mask = crc_ubs <= alpha + 1e-12

                for j in range(bsz):
                    # CRC
                    if not crc_ok_mask[j, 0]:
                        crc_abstain += 1
                        crc_joint_ok += 1
                    else:
                        # Smallest theta -> last index in descending grid where condition holds
                        # Because loss is monotone non-decreasing as t_idx grows (theta decreases),
                        # crc_ok_mask is contiguous True prefix!
                        valid_idx = np.nonzero(crc_ok_mask[j])[0]
                        t_star = int(valid_idx[-1])
                        r_pop = float(true_R[t_star])
                        crc_pop_risks.append(r_pop)
                        crc_cores.append(float(true_K[t_star]))
                        if r_pop <= alpha + 1e-12:
                            crc_joint_ok += 1

                    # HB RCPS fixed-sequence descending
                    if n_cal < n_hb_min:
                        hb_abstain += 1
                        hb_joint_ok += 1
                    else:
                        t_hb = -1
                        for t_idx in range(T):
                            pv = hoeffding_bentkus_pvalue(float(cal_means[j, t_idx]), n_cal, alpha)
                            if pv <= delta + 1e-12:
                                t_hb = t_idx
                            else:
                                break
                        if t_hb < 0:
                            hb_abstain += 1
                            hb_joint_ok += 1
                        else:
                            r_pop = float(true_R[t_hb])
                            hb_pop_risks.append(r_pop)
                            hb_cores.append(float(true_K[t_hb]))
                            if r_pop <= alpha + 1e-12:
                                hb_joint_ok += 1
                                hb_cert_ok += 1

            n_crc_cert = len(crc_pop_risks)
            n_hb_cert = len(hb_pop_risks)
            # Unconditional CRC expected risk when abstaining defaults to theta=1 (B_max)
            crc_uncond_mean = (
                (sum(crc_pop_risks) + crc_abstain * float(true_R[0])) / float(n_trials)
            )
            rows.append(
                {
                    "regime_key": reg_key,
                    "regime_label": reg_label,
                    "true_R_theta1": round(float(true_R[0]), 3),
                    "n_cal": n_cal,
                    "n_trials": n_trials,
                    "crc_abstain_rate": round(crc_abstain / n_trials, 4),
                    "crc_cert_mean_R": round(float(np.mean(crc_pop_risks)), 4) if n_crc_cert else None,
                    "crc_uncond_mean_R": round(float(crc_uncond_mean), 4),
                    "crc_cert_mean_cores": round(float(np.mean(crc_cores)), 2) if n_crc_cert else None,
                    "hb_abstain_rate": round(hb_abstain / n_trials, 4),
                    "hb_joint_coverage": round(hb_joint_ok / n_trials, 4),
                    "hb_cond_coverage": round(hb_cert_ok / n_hb_cert, 4) if n_hb_cert else None,
                    "hb_cert_mean_R": round(float(np.mean(hb_pop_risks)), 4) if n_hb_cert else None,
                    "hb_cert_mean_cores": round(float(np.mean(hb_cores)), 2) if n_hb_cert else None,
                }
            )
    return rows


def main() -> None:
    out_dir = ROOT / "outputs" / "mc_coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = run_mc_coverage_study(n_trials=10000, alpha=0.20, delta=0.10)
    (out_dir / "mc_population_coverage.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n================ 10,000-TRIAL TRUE POPULATION COVERAGE (alpha=0.20, delta=0.10) ================")
    for r in rows:
        print(
            f"{r['regime_key']:22s} | R(1)={r['true_R_theta1']:.3f} | Ncal={r['n_cal']:3d} | "
            f"CRC: abs={r['crc_abstain_rate']:.3f} E[R|cert]={r['crc_cert_mean_R']} K={r['crc_cert_mean_cores']} | "
            f"HB: abs={r['hb_abstain_rate']:.3f} P(jointOK)={r['hb_joint_coverage']:.4f} "
            f"P(R<=a|cert)={r['hb_cond_coverage']} K={r['hb_cert_mean_cores']}"
        )


if __name__ == "__main__":
    main()

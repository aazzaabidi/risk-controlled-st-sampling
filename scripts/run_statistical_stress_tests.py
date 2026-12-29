"""Option B Statistical Stress Tests for Risk-Controlled Adaptive Spatial Sampling.

Directly addresses four advanced statistical referee questions using cached HEST-1k
features (zero GPU re-extraction required; ~30-60s on CPU):
  1. Patient-cluster bootstrap 95% CIs (resampling unique canonical patient IDs
     rather than pooled split evaluations).
  2. Randomized fixed-budget CRC baseline (exact convex mixture of B-1 and B
     achieving target bound alpha without inspecting the test slide) to separate
     true patient-level adaptation from integer budget discretization.
  3. Stopping-gauge ablation on the exact same greedy core sequence:
     Molecular Ensemble gauge vs. Deterministic M=1 gauge vs. Naive Spatial-Coverage
     gauge (zero molecular model), plus gauge discrimination (AUROC & Spearman).
  4. 500 random calibration/test re-splits on frozen held-out patient traces to
     audit the empirical distribution of Marginal CRC E[L] <= alpha and HB RCPS
     coverage across hundreds of finite-sample calibration draws.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rcst.adaptive_pipeline import (  # noqa: E402
    _select_farthest_point_spatial,
    _select_morphology_diversity,
    estimate_patch_spot_density_nu,
    fit_frozen_adaptive_artifacts,
    run_ordered_baseline_trace,
)
from rcst.explainability import _safe_spearman  # noqa: E402
from rcst.noisy_or import (  # noqa: E402
    AdaptiveCoreConfig,
    AdaptiveSelectionTrace,
    build_cores_and_ground_truth,
    run_constrained_greedy_combined,
)
from rcst.rcps import (  # noqa: E402
    calibrate_crc_marginal_adaptive,
    calibrate_rcps_hoeffding_bentkus,
    evaluate_adaptive_calibration_on_test,
)
from run_hest_real_experiments import (  # noqa: E402
    load_track_patients_from_cache,
    read_manifest,
)


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact rank-based AUROC in pure NumPy (no SciPy/sklearn dependency)."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    pos = labels == 1
    neg = labels == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    while i < scores.size:
        j = i + 1
        while j < scores.size and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    rank_sum_pos = float(np.sum(ranks[pos]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _trace_with_custom_gauge(
    base: AdaptiveSelectionTrace,
    custom_gauge_trace: list[float],
    method_name: str,
    use_abstention_floor: bool = False,
) -> AdaptiveSelectionTrace:
    """Clone an AdaptiveSelectionTrace keeping the exact same core sequence but replacing the stopping gauge."""
    return AdaptiveSelectionTrace(
        patient_id=base.patient_id,
        method=method_name,
        selected_cores=list(base.selected_cores),
        spatial_trace=list(base.spatial_trace),
        molecular_trace=list(custom_gauge_trace),
        combined_trace=list(base.combined_trace),
        z_i=base.z_i,
        used_abstention_floor=use_abstention_floor,
        is_eligible=base.is_eligible,
        present_archetypes=set(base.present_archetypes),
        loss_by_k=list(base.loss_by_k),
        runtime_sec=base.runtime_sec,
        metadata=dict(base.metadata),
    )


def calibrate_randomized_fixed_budget_crc(
    cal_traces: Sequence[AdaptiveSelectionTrace],
    b_max: int,
    alpha: float,
) -> dict[str, Any]:
    """Calibrate BOTH integer fixed-budget CRC (B*) and exact randomized mixture (B*-1, B*).

    Under Marginal CRC, the conformal upper bound for integer budget b is
        U(b) = (N_cal / (N_cal + 1)) * mean_i L_i(b) + 1 / (N_cal + 1).
    Let B* = min{b : U(b) <= alpha}. When B* >= 1 and U(B* - 1) > alpha >= U(B*),
    a randomized fixed budget selects B* with probability p and B* - 1 with probability 1 - p,
    where p = (U(B* - 1) - alpha) / (U(B* - 1) - U(B*)) achieves U_mix = alpha exactly
    without inspecting the test slide's image.
    """
    elig = [t for t in cal_traces if t.is_eligible]
    n = len(elig)
    if n == 0 or alpha <= 1.0 / (n + 1):
        return {"abstained": True, "b_int": None, "b_low": None, "p_high": None, "expected_b": None}

    bounds: list[float] = []
    for b in range(b_max + 1):
        emp = float(np.mean([t.loss_by_k[min(b, t.k_max)] for t in elig]))
        bounds.append((n / (n + 1.0)) * emp + (1.0 / (n + 1.0)))

    b_int: int | None = None
    for b in range(b_max + 1):
        if bounds[b] <= alpha + 1e-12:
            b_int = b
            break

    if b_int is None:
        return {"abstained": True, "b_int": None, "b_low": None, "p_high": None, "expected_b": None}

    if b_int == 0:
        return {"abstained": False, "b_int": 0, "b_low": 0, "p_high": 1.0, "expected_b": 0.0}

    u_hi = bounds[b_int]
    u_lo = bounds[b_int - 1]
    if u_lo > alpha + 1e-12 and (u_lo - u_hi) > 1e-12:
        p_high = float(np.clip((u_lo - alpha) / (u_lo - u_hi), 0.0, 1.0))
    else:
        p_high = 1.0

    return {
        "abstained": False,
        "b_int": int(b_int),
        "b_low": int(b_int - 1),
        "p_high": p_high,
        "expected_b": float((b_int - 1) + p_high),
    }


def eval_randomized_fixed_on_test(
    cal_dict: dict[str, Any],
    test_traces: Sequence[AdaptiveSelectionTrace],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Return per-patient (int_cores, int_losses, rand_expected_cores, rand_expected_losses)."""
    elig = [t for t in test_traces if t.is_eligible]
    if cal_dict.get("abstained") or not elig:
        return [], [], [], []
    b_int = int(cal_dict["b_int"])
    b_low = int(cal_dict["b_low"])
    p_hi = float(cal_dict["p_high"])

    int_cores = [float(min(b_int, t.k_max)) for t in elig]
    int_losses = [float(t.loss_by_k[min(b_int, t.k_max)]) for t in elig]
    rand_cores = [
        p_hi * float(min(b_int, t.k_max)) + (1.0 - p_hi) * float(min(b_low, t.k_max))
        for t in elig
    ]
    rand_losses = [
        p_hi * float(t.loss_by_k[min(b_int, t.k_max)]) + (1.0 - p_hi) * float(t.loss_by_k[min(b_low, t.k_max)])
        for t in elig
    ]
    return int_cores, int_losses, rand_cores, rand_losses


def compute_patient_cluster_bootstrap(
    patient_records: Sequence[tuple[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Cluster bootstrap resampling unique canonical patient_ids with replacement."""
    if not patient_records:
        return None
    by_pid: dict[str, list[float]] = {}
    for pid, val in patient_records:
        by_pid.setdefault(pid, []).append(float(val))
    pids = sorted(by_pid.keys())
    n_clusters = len(pids)
    cluster_vals = [np.asarray(by_pid[p], dtype=np.float64) for p in pids]

    all_vals = np.concatenate(cluster_vals)
    point_mean = float(np.mean(all_vals))

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        sample = np.concatenate([cluster_vals[int(idx)] for idx in chosen])
        boot_means[b] = float(np.mean(sample))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_unique_patients": int(n_clusters),
        "n_evals": int(all_vals.size),
        "mean": point_mean,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def compute_gauge_discrimination(
    traces: Sequence[AdaptiveSelectionTrace],
    k_values: Sequence[int] = (1, 2, 3, 4),
) -> dict[str, Any]:
    """Compute BOTH pooled (k in 1..4) AND fixed-k (deconfounded) AUROC and Spearman correlation."""
    gauges: list[float] = []
    zero_loss: list[int] = []
    realized_cap: list[float] = []
    by_k: dict[str, dict[str, float | int | None]] = {}

    for k in k_values:
        gk: list[float] = []
        zk: list[int] = []
        rk: list[float] = []
        for t in traces:
            if not t.is_eligible:
                continue
            if k <= t.k_max:
                val = float(t.molecular_trace[k])
                zl = 1 if t.loss_by_k[k] <= 1e-12 else 0
                rc = 1.0 - float(t.loss_by_k[k])
                gk.append(val)
                zk.append(zl)
                rk.append(rc)
                gauges.append(val)
                zero_loss.append(zl)
                realized_cap.append(rc)
        by_k[f"k{k}"] = {
            "n_patients": int(len(gk)),
            "n_pos_zero_loss": int(sum(zk)),
            "auroc_zero_loss": _binary_auroc(np.asarray(gk), np.asarray(zk)) if gk else None,
            "spearman_capture": float(_safe_spearman(np.asarray(gk), np.asarray(rk))) if gk else 0.0,
        }

    if not gauges:
        return {"n_steps": 0, "auroc_zero_loss": None, "spearman_capture": 0.0, "by_k": by_k}
    return {
        "n_steps": int(len(gauges)),
        "auroc_zero_loss": _binary_auroc(np.asarray(gauges), np.asarray(zero_loss)),
        "spearman_capture": float(_safe_spearman(np.asarray(gauges), np.asarray(realized_cap))),
        "by_k": by_k,
    }


def compute_calibration_propagated_bootstrap(
    fold_bundles: Sequence[dict[str, Sequence[AdaptiveSelectionTrace]]],
    theta_grid: np.ndarray,
    b_max: int,
    alpha: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Nested bootstrap propagating calibration threshold variability (re-estimates theta_hat & B* per draw).

    On each bootstrap replicate b = 1..n_boot, for every fold we resample calibration patients with
    replacement (re-calibrating theta_hat_prop, theta_hat_sp, theta_hat_fp, B*, and B_rand from scratch)
    AND resample test patients with replacement, then pool fold means.
    """
    rng = np.random.default_rng(seed)
    keys = (
        "int_fixed_minus_adap_cores",
        "rand_fixed_minus_adap_cores",
        "adap_minus_int_fixed_risk",
        "adap_minus_rand_fixed_risk",
        "spatial_gauge_minus_mol_gauge_cores",
        "mol_gauge_minus_spatial_gauge_risk",
        "prop_minus_fp_ens_risk",
        "prop_minus_fp_ens_cores",
    )
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        fold_vals: dict[str, list[float]] = {k: [] for k in keys}
        for fb in fold_bundles:
            n_cal = len(fb["prop_cal"])
            n_te = len(fb["prop_te"])
            if n_cal == 0 or n_te == 0:
                continue
            ci = rng.integers(0, n_cal, size=n_cal)
            ti = rng.integers(0, n_te, size=n_te)

            p_cal = [fb["prop_cal"][int(i)] for i in ci]
            p_te = [fb["prop_te"][int(i)] for i in ti]
            sp_cal = [fb["sp_cal"][int(i)] for i in ci]
            sp_te = [fb["sp_te"][int(i)] for i in ti]
            fp_cal = [fb["fp_cal"][int(i)] for i in ci]
            fp_te = [fb["fp_te"][int(i)] for i in ti]

            c_prop = calibrate_crc_marginal_adaptive(p_cal, theta_grid, alpha=alpha)
            rf_cal = calibrate_randomized_fixed_budget_crc(p_cal, b_max, alpha=alpha)
            if c_prop.abstained or rf_cal["abstained"]:
                continue
            th_p = float(c_prop.calibrated_theta)
            elig_p = [t for t in p_te if t.is_eligible]
            if not elig_p:
                continue
            ic, il, rc, rl = eval_randomized_fixed_on_test(rf_cal, p_te)
            ac = [float(t.cores_at_theta(th_p)) for t in elig_p]
            al = [float(t.loss_at_theta(th_p)) for t in elig_p]
            fold_vals["int_fixed_minus_adap_cores"].append(float(np.mean(ic) - np.mean(ac)))
            fold_vals["rand_fixed_minus_adap_cores"].append(float(np.mean(rc) - np.mean(ac)))
            fold_vals["adap_minus_int_fixed_risk"].append(float(np.mean(al) - np.mean(il)))
            fold_vals["adap_minus_rand_fixed_risk"].append(float(np.mean(al) - np.mean(rl)))

            c_sp = calibrate_crc_marginal_adaptive(sp_cal, theta_grid, alpha=alpha)
            if not c_sp.abstained:
                th_sp = float(c_sp.calibrated_theta)
                elig_sp = [t for t in sp_te if t.is_eligible]
                if elig_sp:
                    sc = [float(t.cores_at_theta(th_sp)) for t in elig_sp]
                    sl = [float(t.loss_at_theta(th_sp)) for t in elig_sp]
                    fold_vals["spatial_gauge_minus_mol_gauge_cores"].append(float(np.mean(sc) - np.mean(ac)))
                    fold_vals["mol_gauge_minus_spatial_gauge_risk"].append(float(np.mean(al) - np.mean(sl)))

            c_fp = calibrate_crc_marginal_adaptive(fp_cal, theta_grid, alpha=alpha)
            if not c_fp.abstained:
                th_fp = float(c_fp.calibrated_theta)
                elig_fp = [t for t in fp_te if t.is_eligible]
                if elig_fp:
                    fc = [float(t.cores_at_theta(th_fp)) for t in elig_fp]
                    fl = [float(t.loss_at_theta(th_fp)) for t in elig_fp]
                    fold_vals["prop_minus_fp_ens_risk"].append(float(np.mean(al) - np.mean(fl)))
                    fold_vals["prop_minus_fp_ens_cores"].append(float(np.mean(ac) - np.mean(fc)))

        for k in keys:
            if fold_vals[k]:
                samples[k].append(float(np.mean(fold_vals[k])))

    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        arr = np.asarray(samples[k], dtype=np.float64)
        if arr.size == 0:
            out[k] = {"n_valid_boot": 0, "mean": None, "ci95_low": None, "ci95_high": None}
        else:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            out[k] = {
                "n_valid_boot": int(arr.size),
                "mean": float(np.mean(arr)),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            }
    return out


def run_stress_tests_for_track(
    patients: Sequence[Any],
    cfg: AdaptiveCoreConfig,
    seeds: Sequence[int],
    n_resplits_per_fold: int = 100,
    train_frac: float = 0.42,
    cal_frac: float = 0.33,
    ensemble_size: int = 10,
    track_label: str = "Track",
) -> dict[str, Any]:
    """Run all 4 Option-B statistical stress tests across the 5 patient-disjoint training folds."""
    theta_grid = cfg.theta_grid_descending()

    # Cluster-bootstrap accumulators: list of (patient_id, paired_diff)
    cb_records: dict[str, list[tuple[str, float]]] = {
        "int_fixed_minus_adap_cores": [],
        "rand_fixed_minus_adap_cores": [],
        "adap_minus_int_fixed_risk": [],
        "adap_minus_rand_fixed_risk": [],
        "spatial_gauge_minus_mol_gauge_cores": [],
        "mol_gauge_minus_spatial_gauge_risk": [],
        "prop_minus_fp_ens_risk": [],
        "prop_minus_fp_ens_cores": [],
        "prop_minus_s2_risk": [],
        "prop_minus_s2_cores": [],
    }

    # Gauge ablation accumulators across the 5 canonical splits
    gauge_names = ("mol_ensemble_gauge", "mol_det_m1_gauge", "spatial_cov_gauge")
    gauge_split_metrics: dict[str, list[dict[str, Any]]] = {g: [] for g in gauge_names}
    all_test_traces_by_gauge: dict[str, list[AdaptiveSelectionTrace]] = {g: [] for g in gauge_names}
    fold_bundles: list[dict[str, Sequence[AdaptiveSelectionTrace]]] = []

    # 500 random cal/test re-splits accumulators
    resplit_crc_risks: list[float] = []
    resplit_adap_cores: list[float] = []
    resplit_int_fixed_cores: list[float] = []
    resplit_rand_fixed_cores: list[float] = []
    resplit_int_fixed_risks: list[float] = []
    resplit_rand_fixed_risks: list[float] = []
    resplit_spatial_gauge_cores: list[float] = []
    resplit_spatial_gauge_risks: list[float] = []
    resplit_hb_certified: int = 0
    resplit_hb_risks: list[float] = []
    resplit_hb_cores: list[float] = []
    resplit_total: int = 0

    for sd in seeds:
        rng = np.random.default_rng(sd)
        perm = [patients[int(i)] for i in rng.permutation(len(patients))]
        n_tr = max(2, int(round(train_frac * len(perm))))
        n_cal = max(2, int(round(cal_frac * len(perm))))
        tr_p = perm[:n_tr]
        heldout_p = perm[n_tr:]  # cal + test (strictly disjoint from training)

        # Fit frozen policy ONCE per training fold
        artifacts, _ = fit_frozen_adaptive_artifacts(
            train_patients=tr_p,
            cfg=cfg,
            ensemble_size=ensemble_size,
            seed=sd,
        )

        # Precompute frozen traces for every held-out patient
        held_prop: list[AdaptiveSelectionTrace] = []
        held_m1_gauge: list[AdaptiveSelectionTrace] = []
        held_spat_gauge: list[AdaptiveSelectionTrace] = []
        held_fp: list[AdaptiveSelectionTrace] = []
        held_s2: list[AdaptiveSelectionTrace] = []

        for p in heldout_p:
            s = p.primary_slide
            nu_u = estimate_patch_spot_density_nu(s)
            geom = build_cores_and_ground_truth(s, artifacts.archetype_model, nu_u, cfg)
            mem_probs = artifacts.ensemble.predict_member_probs(s.patch_embeddings)
            core_cap = artifacts.core_capture_calibrator.predict_core_capture_probs(
                mem_probs, geom.w_u, geom.patch_in_core
            )
            pres_probs = artifacts.presence_calibrator.predict_presence_probs(mem_probs, geom.w_u)

            tr_prop = run_constrained_greedy_combined(
                geom, core_cap, pres_probs, artifacts.archetype_weights, cfg, "combined_adaptive"
            )
            held_prop.append(tr_prop)

            # Gauge ablation (b): M=1 deterministic molecular gauge on the EXACT same selected sequence
            core_cap_m1 = core_cap[:1]
            pres_probs_m1 = artifacts.presence_calibrator.predict_presence_probs(mem_probs[:1], geom.w_u)
            tr_m1 = run_ordered_baseline_trace(
                geom, tr_prop.selected_cores, core_cap_m1, pres_probs_m1, artifacts.archetype_weights, cfg, "mol_det_m1_gauge"
            )
            held_m1_gauge.append(tr_m1)

            # Gauge ablation (c): Naive spatial-coverage gauge F_spatial on the EXACT same selected sequence
            # Normalize to [0, 1] relative to max achievable spatial coverage on the slide for fair thresholding
            max_sp = max(tr_prop.spatial_trace[-1], 1e-9) if tr_prop.spatial_trace else 1.0
            norm_sp = [min(1.0, v / max_sp) for v in tr_prop.spatial_trace]
            held_spat_gauge.append(_trace_with_custom_gauge(tr_prop, norm_sp, "spatial_cov_gauge", use_abstention_floor=False))

            fp_sel = _select_farthest_point_spatial(geom, cfg.b_max)
            held_fp.append(run_ordered_baseline_trace(geom, fp_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "fp"))
            s2_sel = _select_morphology_diversity(s.patch_embeddings, geom, cfg.b_max)
            held_s2.append(run_ordered_baseline_trace(geom, s2_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "s2"))

        # --- Canonical split (first n_cal = cal, rest = test) ---
        cal_idx = list(range(n_cal))
        te_idx = list(range(n_cal, len(heldout_p)))

        def _slice(lst: Sequence[Any], idxs: Sequence[int]) -> list[Any]:
            return [lst[i] for i in idxs]

        prop_cal, prop_te = _slice(held_prop, cal_idx), _slice(held_prop, te_idx)
        m1_cal, m1_te = _slice(held_m1_gauge, cal_idx), _slice(held_m1_gauge, te_idx)
        sp_cal, sp_te = _slice(held_spat_gauge, cal_idx), _slice(held_spat_gauge, te_idx)
        fp_cal, fp_te = _slice(held_fp, cal_idx), _slice(held_fp, te_idx)
        s2_cal, s2_te = _slice(held_s2, cal_idx), _slice(held_s2, te_idx)

        fold_bundles.append(
            {
                "prop_cal": prop_cal,
                "prop_te": prop_te,
                "sp_cal": sp_cal,
                "sp_te": sp_te,
                "fp_cal": fp_cal,
                "fp_te": fp_te,
            }
        )

        all_test_traces_by_gauge["mol_ensemble_gauge"].extend(prop_te)
        all_test_traces_by_gauge["mol_det_m1_gauge"].extend(m1_te)
        all_test_traces_by_gauge["spatial_cov_gauge"].extend(sp_te)

        # Evaluate the 3 stopping gauges on the canonical split
        for g_name, c_tr, t_tr in (
            ("mol_ensemble_gauge", prop_cal, prop_te),
            ("mol_det_m1_gauge", m1_cal, m1_te),
            ("spatial_cov_gauge", sp_cal, sp_te),
        ):
            crc_c = calibrate_crc_marginal_adaptive(c_tr, theta_grid, alpha=cfg.alpha)
            crc_t = evaluate_adaptive_calibration_on_test(crc_c, t_tr)
            gauge_split_metrics[g_name].append(crc_t)

        # Paired per-patient records for Cluster Bootstrap
        crc_prop_c = calibrate_crc_marginal_adaptive(prop_cal, theta_grid, alpha=cfg.alpha)
        crc_sp_c = calibrate_crc_marginal_adaptive(sp_cal, theta_grid, alpha=cfg.alpha)
        crc_fp_c = calibrate_crc_marginal_adaptive(fp_cal, theta_grid, alpha=cfg.alpha)
        crc_s2_c = calibrate_crc_marginal_adaptive(s2_cal, theta_grid, alpha=cfg.alpha)
        rf_cal = calibrate_randomized_fixed_budget_crc(prop_cal, cfg.b_max, alpha=cfg.alpha)

        if not crc_prop_c.abstained and not rf_cal["abstained"]:
            th_p = float(crc_prop_c.calibrated_theta)
            elig_p = [t for t in prop_te if t.is_eligible]
            int_c, int_l, rand_c, rand_l = eval_randomized_fixed_on_test(rf_cal, prop_te)
            for idx_e, t in enumerate(elig_p):
                pid = t.patient_id
                ac = float(t.cores_at_theta(th_p))
                al = float(t.loss_at_theta(th_p))
                cb_records["int_fixed_minus_adap_cores"].append((pid, int_c[idx_e] - ac))
                cb_records["rand_fixed_minus_adap_cores"].append((pid, rand_c[idx_e] - ac))
                cb_records["adap_minus_int_fixed_risk"].append((pid, al - int_l[idx_e]))
                cb_records["adap_minus_rand_fixed_risk"].append((pid, al - rand_l[idx_e]))

            if not crc_sp_c.abstained:
                th_sp = float(crc_sp_c.calibrated_theta)
                elig_sp = [t for t in sp_te if t.is_eligible]
                for tp, ts in zip(elig_p, elig_sp):
                    cb_records["spatial_gauge_minus_mol_gauge_cores"].append(
                        (tp.patient_id, float(ts.cores_at_theta(th_sp) - tp.cores_at_theta(th_p)))
                    )
                    cb_records["mol_gauge_minus_spatial_gauge_risk"].append(
                        (tp.patient_id, float(tp.loss_at_theta(th_p) - ts.loss_at_theta(th_sp)))
                    )

            if not crc_fp_c.abstained:
                th_fp = float(crc_fp_c.calibrated_theta)
                elig_fp = [t for t in fp_te if t.is_eligible]
                for tp, tf in zip(elig_p, elig_fp):
                    cb_records["prop_minus_fp_ens_risk"].append((tp.patient_id, float(tp.loss_at_theta(th_p) - tf.loss_at_theta(th_fp))))
                    cb_records["prop_minus_fp_ens_cores"].append((tp.patient_id, float(tp.cores_at_theta(th_p) - tf.cores_at_theta(th_fp))))

            if not crc_s2_c.abstained:
                th_s2 = float(crc_s2_c.calibrated_theta)
                elig_s2 = [t for t in s2_te if t.is_eligible]
                for tp, ts2 in zip(elig_p, elig_s2):
                    cb_records["prop_minus_s2_risk"].append((tp.patient_id, float(tp.loss_at_theta(th_p) - ts2.loss_at_theta(th_s2))))
                    cb_records["prop_minus_s2_cores"].append((tp.patient_id, float(tp.cores_at_theta(th_p) - ts2.cores_at_theta(th_s2))))

        # --- 100 random cal/test re-splits on frozen heldout_p (500 total across 5 folds) ---
        rrng = np.random.default_rng(1000 + sd)
        n_held = len(heldout_p)
        for _ in range(n_resplits_per_fold):
            rperm = rrng.permutation(n_held)
            rc_idx = rperm[:n_cal]
            rt_idx = rperm[n_cal:]
            if len(rt_idx) == 0:
                continue
            rc_prop = _slice(held_prop, rc_idx)
            rt_prop = _slice(held_prop, rt_idx)
            rc_sp = _slice(held_spat_gauge, rc_idx)
            rt_sp = _slice(held_spat_gauge, rt_idx)

            resplit_total += 1
            c_crc = calibrate_crc_marginal_adaptive(rc_prop, theta_grid, alpha=cfg.alpha)
            t_crc = evaluate_adaptive_calibration_on_test(c_crc, rt_prop)
            rf_r = calibrate_randomized_fixed_budget_crc(rc_prop, cfg.b_max, alpha=cfg.alpha)
            c_sp_r = calibrate_crc_marginal_adaptive(rc_sp, theta_grid, alpha=cfg.alpha)
            t_sp_r = evaluate_adaptive_calibration_on_test(c_sp_r, rt_sp)

            if not t_crc["abstained"] and not rf_r["abstained"]:
                ic, il, rc, rl = eval_randomized_fixed_on_test(rf_r, rt_prop)
                resplit_crc_risks.append(float(t_crc["realized_test_risk"]))
                resplit_adap_cores.append(float(t_crc["mean_cores_selected"]))
                resplit_int_fixed_cores.append(float(np.mean(ic)))
                resplit_int_fixed_risks.append(float(np.mean(il)))
                resplit_rand_fixed_cores.append(float(np.mean(rc)))
                resplit_rand_fixed_risks.append(float(np.mean(rl)))

            if not t_sp_r["abstained"]:
                resplit_spatial_gauge_cores.append(float(t_sp_r["mean_cores_selected"]))
                resplit_spatial_gauge_risks.append(float(t_sp_r["realized_test_risk"]))

            c_hb = calibrate_rcps_hoeffding_bentkus(rc_prop, theta_grid, alpha=cfg.alpha, delta=cfg.delta)
            t_hb = evaluate_adaptive_calibration_on_test(c_hb, rt_prop)
            if not t_hb["abstained"]:
                resplit_hb_certified += 1
                resplit_hb_risks.append(float(t_hb["realized_test_risk"]))
                resplit_hb_cores.append(float(t_hb["mean_cores_selected"]))

    # Aggregate cluster bootstrap & calibration-propagated nested bootstrap
    cluster_boot_summary = {
        k: compute_patient_cluster_bootstrap(v, n_boot=2000, seed=42)
        for k, v in cb_records.items()
    }
    propagated_boot_summary = compute_calibration_propagated_bootstrap(
        fold_bundles=fold_bundles,
        theta_grid=theta_grid,
        b_max=cfg.b_max,
        alpha=cfg.alpha,
        n_boot=1000,
        seed=42,
    )

    # Aggregate gauge ablation
    gauge_summary: dict[str, Any] = {}
    for g_name in gauge_names:
        ms = [m for m in gauge_split_metrics[g_name] if not m["abstained"]]
        disc = compute_gauge_discrimination(all_test_traces_by_gauge[g_name])
        gauge_summary[g_name] = {
            "certified_splits": len(ms),
            "crc_risk_mean": float(np.mean([m["realized_test_risk"] for m in ms])) if ms else None,
            "crc_risk_std": float(np.std([m["realized_test_risk"] for m in ms])) if ms else None,
            "crc_cores_mean": float(np.mean([m["mean_cores_selected"] for m in ms])) if ms else None,
            "crc_cores_std": float(np.std([m["mean_cores_selected"] for m in ms])) if ms else None,
            **disc,
        }

    # Aggregate 500 re-splits
    resplit_summary = {
        "n_resplits_total": resplit_total,
        "n_crc_certified": len(resplit_crc_risks),
        "crc_mean_test_risk": float(np.mean(resplit_crc_risks)) if resplit_crc_risks else None,
        "crc_std_test_risk": float(np.std(resplit_crc_risks)) if resplit_crc_risks else None,
        "crc_p05_p95_risk": [float(x) for x in np.percentile(resplit_crc_risks, [5, 95])] if resplit_crc_risks else None,
        "crc_frac_splits_risk_le_alpha": float(np.mean(np.asarray(resplit_crc_risks) <= cfg.alpha + 1e-12)) if resplit_crc_risks else None,
        "adap_mean_cores": float(np.mean(resplit_adap_cores)) if resplit_adap_cores else None,
        "int_fixed_mean_cores": float(np.mean(resplit_int_fixed_cores)) if resplit_int_fixed_cores else None,
        "int_fixed_mean_risk": float(np.mean(resplit_int_fixed_risks)) if resplit_int_fixed_risks else None,
        "rand_fixed_mean_cores": float(np.mean(resplit_rand_fixed_cores)) if resplit_rand_fixed_cores else None,
        "rand_fixed_mean_risk": float(np.mean(resplit_rand_fixed_risks)) if resplit_rand_fixed_risks else None,
        "frac_adap_saves_vs_rand_fixed": float(
            np.mean(np.asarray(resplit_adap_cores) < np.asarray(resplit_rand_fixed_cores) - 1e-9)
        ) if resplit_adap_cores else None,
        "spatial_gauge_mean_cores": float(np.mean(resplit_spatial_gauge_cores)) if resplit_spatial_gauge_cores else None,
        "spatial_gauge_mean_risk": float(np.mean(resplit_spatial_gauge_risks)) if resplit_spatial_gauge_risks else None,
        "hb_cert_rate": float(resplit_hb_certified / max(resplit_total, 1)),
        "hb_mean_test_risk": float(np.mean(resplit_hb_risks)) if resplit_hb_risks else None,
        "hb_frac_certified_risk_le_alpha": float(np.mean(np.asarray(resplit_hb_risks) <= cfg.alpha + 1e-12)) if resplit_hb_risks else None,
        "hb_mean_cores": float(np.mean(resplit_hb_cores)) if resplit_hb_cores else None,
    }

    return {
        "track": track_label,
        "cluster_bootstrap": cluster_boot_summary,
        "propagated_bootstrap": propagated_boot_summary,
        "gauge_ablation": gauge_summary,
        "resplits_500": resplit_summary,
    }


def export_stress_test_latex(res: dict[str, Any], tag: str) -> str:
    """Format compact, ready-to-paste LaTeX tables for Option B stress tests."""
    blocks: list[str] = []
    cb = res["cluster_bootstrap"]
    labels = {
        "int_fixed_minus_adap_cores": r"Integer Fixed $B$ $-$ Adaptive cores ($>0$ saves)",
        "rand_fixed_minus_adap_cores": r"Randomized Fixed $B_{\mathrm{rand}}$ $-$ Adaptive cores ($>0$ saves)",
        "adap_minus_int_fixed_risk": r"Risk $\Delta$: Adaptive $-$ Integer Fixed $B$",
        "adap_minus_rand_fixed_risk": r"Risk $\Delta$: Adaptive $-$ Randomized Fixed $B_{\mathrm{rand}}$",
        "spatial_gauge_minus_mol_gauge_cores": r"Spatial Gauge $-$ Molecular Gauge cores ($>0$ mol.\ saves)",
        "mol_gauge_minus_spatial_gauge_risk": r"Risk $\Delta$: Molecular Gauge $-$ Spatial Gauge",
        "prop_minus_fp_ens_risk": r"Risk $\Delta$: Proposed $-$ Farthest-point (ens.\ stop)",
        "prop_minus_fp_ens_cores": r"Cores $\Delta$: Proposed $-$ Farthest-point (ens.\ stop)",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Patient-cluster bootstrap 95\\% CIs (2{{,}}000 resamples by unique patient ID) on {res['track']}.}}",
        f"\\label{{tab:cluster_boot_{tag}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Paired Comparison} & \textbf{Unique Pts} & \textbf{Mean $\Delta$} & \textbf{95\% Cluster CI} \\",
        r"\midrule",
    ]
    for k, lbl in labels.items():
        v = cb.get(k)
        if v is None:
            lines.append(f"{lbl} & -- & -- & -- \\\\")
        else:
            lines.append(
                f"{lbl} & {v['n_unique_patients']} & ${v['mean']:+.3f}$ & $[{v['ci95_low']:+.3f},\\; {v['ci95_high']:+.3f}]$ \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    blocks.append("\n".join(lines))

    # Gauge ablation table
    ga = res["gauge_ablation"]
    g_lbls = {
        "mol_ensemble_gauge": r"\textbf{Molecular ensemble gauge ($\widehat{C}_i$, Proposed)}",
        "mol_det_m1_gauge": r"Molecular deterministic gauge ($M=1$)",
        "spatial_cov_gauge": r"Naive spatial-coverage gauge ($F_i^{\mathrm{spatial}}$, no molecular model)",
    }
    glines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Stopping-gauge ablation on identical greedy core sequences ({res['track']}, 5 splits).}}",
        f"\\label{{tab:gauge_ablation_{tag}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Stopping Gauge (Same Core Order)} & \textbf{CRC Risk} & \textbf{CRC Cores} & \textbf{AUROC ($L{=}0$)} & \textbf{Spearman $\rho$} \\",
        r"\midrule",
    ]
    for gk, gl in g_lbls.items():
        gd = ga[gk]
        r_s = f"${gd['crc_risk_mean']:.3f} \\pm {gd['crc_risk_std']:.3f}$" if gd["crc_risk_mean"] is not None else r"\text{Abstain}"
        c_s = f"${gd['crc_cores_mean']:.2f} \\pm {gd['crc_cores_std']:.2f}$" if gd["crc_cores_mean"] is not None else r"\text{Abstain}"
        auc_s = f"{gd['auroc_zero_loss']:.3f}" if gd["auroc_zero_loss"] is not None else "--"
        sp_s = f"{gd['spearman_capture']:+.3f}"
        glines.append(f"{gl} & {r_s} & {c_s} & {auc_s} & {sp_s} \\\\")
    glines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    blocks.append("\n".join(glines))

    # Fixed-k deconfounded gauge discrimination table
    fk_lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Fixed-$k$ (deconfounded) stopping-gauge AUROC ($L{{=}}0$) and Spearman $\\rho$ ({res['track']}, 5 splits).}}",
        f"\\label{{tab:gauge_fixedk_{tag}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Stopping Gauge} & \textbf{$k{=}1$ (AUROC / $\rho$)} & \textbf{$k{=}2$ (AUROC / $\rho$)} & \textbf{$k{=}3$ (AUROC / $\rho$)} & \textbf{Pooled $k{\in}\{1..4\}$} \\",
        r"\midrule",
    ]
    for gk, gl in g_lbls.items():
        gd = ga[gk]
        bk = gd.get("by_k", {})
        cells = []
        for kk in ("k1", "k2", "k3"):
            d = bk.get(kk, {})
            au = f"{d['auroc_zero_loss']:.3f}" if d.get("auroc_zero_loss") is not None else "--"
            sp = f"{d.get('spearman_capture', 0.0):+.3f}"
            cells.append(f"{au} / {sp}")
        p_au = f"{gd['auroc_zero_loss']:.3f}" if gd.get("auroc_zero_loss") is not None else "--"
        p_sp = f"{gd.get('spearman_capture', 0.0):+.3f}"
        fk_lines.append(f"{gl} & {cells[0]} & {cells[1]} & {cells[2]} & {p_au} / {p_sp} \\\\")
    fk_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    blocks.append("\n".join(fk_lines))

    # Calibration-propagated nested bootstrap summary
    pb = res.get("propagated_bootstrap", {})
    if pb:
        plines = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\caption{{Calibration-propagated nested bootstrap 95\\% CIs (1{{,}}000 draws re-estimating $\\widehat{{\\theta}}$ and $B^*$ per draw) on {res['track']}.}}",
            f"\\label{{tab:prop_boot_{tag}}}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcc}",
            r"\toprule",
            r"\textbf{Paired Comparison (Propagating $\widehat{\theta}$ Variability)} & \textbf{Mean $\Delta$} & \textbf{95\% Propagated CI} \\",
            r"\midrule",
        ]
        for k, lbl in labels.items():
            v = pb.get(k)
            if not v or v.get("mean") is None:
                plines.append(f"{lbl} & -- & -- \\\\")
            else:
                plines.append(
                    f"{lbl} & ${v['mean']:+.3f}$ & $[{v['ci95_low']:+.3f},\\; {v['ci95_high']:+.3f}]$ \\\\"
                )
        plines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
        blocks.append("\n".join(plines))

    # 500 re-splits summary table
    rs = res["resplits_500"]
    def _f(v, d=3):
        return "--" if v is None else f"{v:.{d}f}"
    p_str = f"[{rs['crc_p05_p95_risk'][0]:.3f}, {rs['crc_p05_p95_risk'][1]:.3f}]" if rs["crc_p05_p95_risk"] else "--"
    rlines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{500 random calibration/test re-splits on frozen held-out patient traces ({res['track']}, $\\alpha = 0.20$, $\\delta = 0.10$).}}",
        f"\\label{{tab:resplits500_{tag}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Policy / Calibration Rule} & \textbf{Mean Risk ($\le 0.20$)} & \textbf{Mean Cores} & \textbf{5th--95th Risk} & \textbf{Splits $\le \alpha$ / Cert.} \\",
        r"\midrule",
        f"Adaptive Molecular CRC (Proposed) & {_f(rs['crc_mean_test_risk'])} & {_f(rs['adap_mean_cores'], 2)} & {p_str} & {_f(rs['crc_frac_splits_risk_le_alpha'], 3)} \\\\",
        f"Integer Fixed-Budget CRC ($B^*$) & {_f(rs['int_fixed_mean_risk'])} & {_f(rs['int_fixed_mean_cores'], 2)} & -- & -- \\\\",
        f"Randomized Fixed-Budget CRC ($B_{{\\mathrm{{rand}}}}$) & {_f(rs['rand_fixed_mean_risk'])} & {_f(rs['rand_fixed_mean_cores'], 2)} & -- & Adap.\\ $<$ Rand: {_f(rs['frac_adap_saves_vs_rand_fixed'], 3)} \\\\",
        f"Adaptive Spatial-Gauge CRC & {_f(rs['spatial_gauge_mean_risk'])} & {_f(rs['spatial_gauge_mean_cores'], 2)} & -- & -- \\\\",
        f"Hoeffding--Bentkus RCPS & {_f(rs['hb_mean_test_risk'])} & {_f(rs['hb_mean_cores'], 2)} & -- & Cert: {_f(rs['hb_cert_rate'], 3)} / $\\le \\alpha$: {_f(rs['hb_frac_certified_risk_le_alpha'], 3)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]
    blocks.append("\n".join(rlines))
    return "\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Option B statistical stress tests on cached HEST-1k features.")
    parser.add_argument("--track", choices=("ccrcc", "idc"), required=True)
    parser.add_argument("--encoder", choices=("uni", "uni2", "phikon", "resnet50"), default="uni")
    parser.add_argument("--data-dir", default="/kaggle/working/hest_cache")
    parser.add_argument("--feat-dir", default="/kaggle/working/hest_features")
    parser.add_argument("--output-dir", default="/kaggle/working/outputs_hest_v3")
    parser.add_argument("--n-resplits-per-fold", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    manifest_path = (
        ROOT / "manifests" / "kidney_ccrcc_visium.csv"
        if args.track == "ccrcc"
        else ROOT / "manifests" / "breast_idc_multicohort.csv"
    )
    rows = read_manifest(manifest_path)
    data_dir = Path(args.data_dir) / args.track
    feat_dir = Path(args.feat_dir) / f"{args.track}_{args.encoder}"
    out_dir = Path(args.output_dir) / f"{args.track}_{args.encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = AdaptiveCoreConfig(
        core_radius_um=500.0,
        grid_stride_um=250.0,
        separation_margin_um=0.0,
        tau_purity=0.30,
        tau_coverage=0.50,
        b_max=8,
        n_archetypes=6,
        capture_min_spots=1,
        lambda_spatial=0.25,
        alpha=0.20,
        delta=0.10,
    )

    all_pids = sorted({r["canonical_patient_id"].strip() for r in rows})
    rng0 = np.random.default_rng(args.seeds[0])
    perm0 = list(rng0.permutation(all_pids))
    n_tr0 = max(2, int(round(0.45 * len(perm0))))
    train_ids_init = set(perm0[:n_tr0])

    patients, _, role_by_patient = load_track_patients_from_cache(
        manifest_rows=rows,
        data_dir=data_dir,
        feat_dir=feat_dir,
        n_top_genes=250,
        train_patient_ids_for_gene_selection=train_ids_init,
    )

    if args.track == "ccrcc":
        res = run_stress_tests_for_track(
            patients=patients,
            cfg=cfg,
            seeds=args.seeds,
            n_resplits_per_fold=args.n_resplits_per_fold,
            train_frac=0.42,
            cal_frac=0.33,
            track_label="Track 1 (Kidney ccRCC)",
        )
    else:
        internal_pts = [p for p in patients if role_by_patient.get(p.patient_id) != "external_visium_validation"]
        res = run_stress_tests_for_track(
            patients=internal_pts,
            cfg=cfg,
            seeds=args.seeds,
            n_resplits_per_fold=args.n_resplits_per_fold,
            train_frac=0.40,
            cal_frac=0.35,
            track_label="Track 2 (Breast IDC Internal)",
        )

    tex = export_stress_test_latex(res, tag=args.track)
    (out_dir / "stress_tests_optionB.tex").write_text(tex, encoding="utf-8")
    (out_dir / "stress_tests_optionB.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(tex)
    print(f"[DONE] Option B stress tests written to: {out_dir / 'stress_tests_optionB.tex'}")


if __name__ == "__main__":
    main()

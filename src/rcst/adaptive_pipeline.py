"""End-to-end runner for the finalized Risk-Aligned Adaptive Spatial Sampling & RCPS/CRC framework."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Sequence
import json
import numpy as np

from .archetype_ensemble import (
    ArchetypeClassifierEnsemble,
    CoreCaptureCalibrator,
    PresenceCalibrator,
    estimate_patch_spot_density_nu,
)
from .explainability import audit_cohort_explainability_against_st
from .noisy_or import (
    AdaptiveCoreConfig,
    AdaptiveSelectionTrace,
    CoreGeometryAndTruth,
    build_cores_and_ground_truth,
    compute_core_capture_probs_noisy_or,
    run_constrained_greedy_combined,
    run_ordered_baseline_trace,
    run_st_oracle_greedy,
)
from .rarity import ArchetypeModel, fit_reference_archetypes
from .rcps import (
    AdaptiveCalibrationResult,
    calibrate_crc_marginal_adaptive,
    calibrate_rcps_hoeffding_bentkus,
    evaluate_adaptive_calibration_on_test,
    min_n_cal_hoeffding_bentkus,
)
from .splits import make_patient_disjoint_split, make_patient_kfold_splits
from .types import PatientData


def _select_random_spacing_feasible(geom: CoreGeometryAndTruth, budget: int, seed: int) -> list[int]:
    S = geom.eligible_centers_um.shape[0]
    if S == 0 or budget <= 0:
        return []
    rng = np.random.default_rng(seed)
    order = rng.permutation(S)
    feasible = np.ones(S, dtype=bool)
    chosen: list[int] = []
    for s in order:
        if len(chosen) >= budget:
            break
        si = int(s)
        if not feasible[si]:
            continue
        chosen.append(si)
        feasible[si] = False
        feasible[geom.conflict_mask[si]] = False
    return chosen


def _select_top_purity(geom: CoreGeometryAndTruth, budget: int) -> list[int]:
    S = geom.eligible_centers_um.shape[0]
    if S == 0 or budget <= 0:
        return []
    feasible = np.ones(S, dtype=bool)
    chosen: list[int] = []
    for s in np.argsort(geom.eligible_purity)[::-1]:
        if len(chosen) >= budget:
            break
        si = int(s)
        if not feasible[si]:
            continue
        chosen.append(si)
        feasible[si] = False
        feasible[geom.conflict_mask[si]] = False
    return chosen


def _select_farthest_point_spatial(geom: CoreGeometryAndTruth, budget: int) -> list[int]:
    S = geom.eligible_centers_um.shape[0]
    if S == 0 or budget <= 0:
        return []
    centers = geom.eligible_centers_um
    centroid = np.mean(centers, axis=0)
    first = int(np.argmin(np.linalg.norm(centers - centroid, axis=1)))
    feasible = np.ones(S, dtype=bool)
    chosen = [first]
    feasible[first] = False
    feasible[geom.conflict_mask[first]] = False
    min_d = np.linalg.norm(centers - centers[first], axis=1)
    while len(chosen) < budget and np.any(feasible):
        rem = np.nonzero(feasible)[0]
        pick = int(rem[int(np.argmax(min_d[rem]))])
        chosen.append(pick)
        feasible[pick] = False
        feasible[geom.conflict_mask[pick]] = False
        min_d = np.minimum(min_d, np.linalg.norm(centers - centers[pick], axis=1))
    return chosen


def _select_morphology_diversity(
    patch_embeddings: np.ndarray,
    geom: CoreGeometryAndTruth,
    budget: int,
) -> list[int]:
    """Farthest-point / greedy diversity on core-averaged H&E foundation embeddings."""
    S = geom.eligible_centers_um.shape[0]
    if S == 0 or budget <= 0:
        return []
    counts = np.maximum(np.sum(geom.patch_in_core, axis=0, keepdims=True), 1.0)
    core_emb = (geom.patch_in_core.astype(np.float64) / counts).T @ patch_embeddings  # (S, D)
    centroid = np.mean(core_emb, axis=0)
    first = int(np.argmin(np.linalg.norm(core_emb - centroid, axis=1)))
    feasible = np.ones(S, dtype=bool)
    chosen = [first]
    feasible[first] = False
    feasible[geom.conflict_mask[first]] = False
    min_d = np.linalg.norm(core_emb - core_emb[first], axis=1)
    while len(chosen) < budget and np.any(feasible):
        rem = np.nonzero(feasible)[0]
        pick = int(rem[int(np.argmax(min_d[rem]))])
        chosen.append(pick)
        feasible[pick] = False
        feasible[geom.conflict_mask[pick]] = False
        min_d = np.minimum(min_d, np.linalg.norm(core_emb - core_emb[pick], axis=1))
    return chosen


def _calibrate_fixed_budget_crc(
    cal_traces: Sequence[AdaptiveSelectionTrace],
    b_max: int,
    alpha: float,
) -> tuple[int | None, dict[int, float]]:
    """Fixed-budget marginal CRC special case for direct efficiency comparison against adaptive stopping."""
    eligible = [t for t in cal_traces if t.is_eligible]
    n_elig = len(eligible)
    if n_elig == 0:
        return None, {}
    ubs: dict[int, float] = {}
    chosen_b: int | None = None
    for B in range(1, b_max + 1):
        losses = [t.loss_by_k[min(B, t.k_max)] for t in eligible]
        ub = (1.0 + float(np.sum(losses))) / float(n_elig + 1)
        ubs[B] = ub
        if chosen_b is None and ub <= alpha + 1e-12:
            chosen_b = B
    return chosen_b, ubs


@dataclass
class FrozenAdaptiveArtifacts:
    """All artifacts fitted exclusively on training patients and frozen prior to calibration."""

    archetype_model: ArchetypeModel
    ensemble: ArchetypeClassifierEnsemble
    presence_calibrator: PresenceCalibrator
    core_capture_calibrator: CoreCaptureCalibrator
    archetype_weights: np.ndarray


def fit_frozen_adaptive_artifacts(
    train_patients: Sequence[PatientData],
    cfg: AdaptiveCoreConfig,
    ensemble_size: int = 10,
    seed: int = 42,
) -> tuple[FrozenAdaptiveArtifacts, dict[str, Any]]:
    """Fit archetypes, M-head softmax ensemble, and OOF presence/core calibrators strictly on train_patients."""
    archetype_model = fit_reference_archetypes(
        train_patients=train_patients,
        n_archetypes=cfg.n_archetypes,
        seed=seed,
    )

    # Patient-level K-fold OOF for calibrated P^+_{i,a} and core-level c^{(m)}_{i,s,a}
    folds = make_patient_kfold_splits(train_patients, n_folds=min(5, len(train_patients)), seed=seed)
    oof_probs: list[np.ndarray] = []
    oof_weights: list[np.ndarray] = []
    oof_present: list[set[int]] = []
    oof_patch_in_core: list[np.ndarray] = []
    oof_n_core_arch_spots: list[np.ndarray] = []
    oof_accs: list[float] = []

    for f_idx, (tr_fold, val_fold) in enumerate(folds):
        fold_ens = ArchetypeClassifierEnsemble(
            n_archetypes=cfg.n_archetypes,
            ensemble_size=ensemble_size,
            seed=seed + 100 * (f_idx + 1),
        ).fit(tr_fold, archetype_model)

        for p in val_fold:
            s = p.primary_slide
            nu_u = estimate_patch_spot_density_nu(s)
            geom = build_cores_and_ground_truth(s, archetype_model, nu_u, cfg)
            mem_probs = fold_ens.predict_member_probs(s.patch_embeddings)
            oof_probs.append(mem_probs)
            oof_weights.append(geom.w_u)
            oof_present.append(geom.present_archetypes)
            oof_patch_in_core.append(geom.patch_in_core)
            oof_n_core_arch_spots.append(geom.n_core_arch_spots)

            if s.patch_st_targets is not None:
                y_true = archetype_model.predict_hard_labels(s.patch_st_targets)
                y_pred = np.argmax(np.mean(mem_probs, axis=0), axis=1)
                oof_accs.append(float(np.mean(y_true == y_pred)))

    presence_cal = PresenceCalibrator.fit_oof(
        oof_member_probs=oof_probs,
        oof_patch_spot_weights=oof_weights,
        oof_true_present_sets=oof_present,
        n_archetypes=cfg.n_archetypes,
    )
    core_cap_cal = CoreCaptureCalibrator.fit_oof(
        oof_member_probs=oof_probs,
        oof_w_u=oof_weights,
        oof_patch_in_core=oof_patch_in_core,
        oof_n_core_arch_spots=oof_n_core_arch_spots,
        n_archetypes=cfg.n_archetypes,
        capture_min_spots=cfg.capture_min_spots,
        seed=seed,
    )

    final_ens = ArchetypeClassifierEnsemble(
        n_archetypes=cfg.n_archetypes,
        ensemble_size=ensemble_size,
        seed=seed,
    ).fit(train_patients, archetype_model)

    # Uniform archetype weights omega_a = 1 (aligned with uniform missed-archetype loss)
    omega = np.ones(cfg.n_archetypes, dtype=np.float64)

    artifacts = FrozenAdaptiveArtifacts(
        archetype_model=archetype_model,
        ensemble=final_ens,
        presence_calibrator=presence_cal,
        core_capture_calibrator=core_cap_cal,
        archetype_weights=omega,
    )
    oof_summary = {
        "oof_patch_archetype_accuracy": float(np.mean(oof_accs)) if oof_accs else 0.0,
        "n_oof_train_patients": len(oof_probs),
    }
    return artifacts, oof_summary


def run_adaptive_benchmark(
    patients: Sequence[PatientData],
    cfg: AdaptiveCoreConfig,
    ensemble_size: int = 10,
    train_fraction: float = 0.40,
    cal_fraction: float = 0.35,
    test_fraction: float = 0.25,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full patient-disjoint Train / Cal / Test benchmark with Marginal CRC & Hoeffding-Bentkus RCPS."""
    split = make_patient_disjoint_split(
        patients,
        train_fraction=train_fraction,
        cal_fraction=cal_fraction,
        test_fraction=test_fraction,
        stratify_by_cohort=True,
        seed=seed,
    )

    artifacts, oof_summary = fit_frozen_adaptive_artifacts(
        train_patients=split.train_patients,
        cfg=cfg,
        ensemble_size=ensemble_size,
        seed=seed,
    )

    theta_grid = cfg.theta_grid_descending()

    def build_traces_for_cohort(
        cohort: Sequence[PatientData],
    ) -> tuple[dict[str, list[AdaptiveSelectionTrace]], list[tuple[Any, CoreGeometryAndTruth, np.ndarray, np.ndarray, np.ndarray]]]:
        methods = [
            "1_random_feasible",
            "2_top_purity",
            "3_farthest_point_spatial",
            "4_morphology_diversity",
            "5_spatial_only_lam1",
            "6_molecular_only_lam0",
            "7_combined_adaptive",
            "8_st_oracle",
        ]
        by_method: dict[str, list[AdaptiveSelectionTrace]] = {m: [] for m in methods}
        patient_cache: list[tuple[Any, CoreGeometryAndTruth, np.ndarray, np.ndarray, np.ndarray]] = []

        cfg_spat_only = AdaptiveCoreConfig(**{**asdict(cfg), "lambda_spatial": 1.0})
        cfg_mol_only = AdaptiveCoreConfig(**{**asdict(cfg), "lambda_spatial": 0.0})

        for idx, p in enumerate(cohort):
            s = p.primary_slide
            nu_u = estimate_patch_spot_density_nu(s)
            geom = build_cores_and_ground_truth(s, artifacts.archetype_model, nu_u, cfg)
            mem_probs = artifacts.ensemble.predict_member_probs(s.patch_embeddings)
            core_cap = artifacts.core_capture_calibrator.predict_core_capture_probs(
                mem_probs, geom.w_u, geom.patch_in_core
            )
            pres_probs = artifacts.presence_calibrator.predict_presence_probs(mem_probs, geom.w_u)
            patient_cache.append((s, geom, mem_probs, core_cap, pres_probs))

            # Baselines wrapped under identical adaptive stopping rule
            rand_sel = _select_random_spacing_feasible(geom, cfg.b_max, seed=seed + 17 * idx)
            pur_sel = _select_top_purity(geom, cfg.b_max)
            fp_sel = _select_farthest_point_spatial(geom, cfg.b_max)
            morph_sel = _select_morphology_diversity(s.patch_embeddings, geom, cfg.b_max)
            oracle_sel = run_st_oracle_greedy(geom, cfg)

            by_method["1_random_feasible"].append(
                run_ordered_baseline_trace(geom, rand_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "random_feasible")
            )
            by_method["2_top_purity"].append(
                run_ordered_baseline_trace(geom, pur_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "top_purity")
            )
            by_method["3_farthest_point_spatial"].append(
                run_ordered_baseline_trace(geom, fp_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "farthest_point_spatial")
            )
            by_method["4_morphology_diversity"].append(
                run_ordered_baseline_trace(geom, morph_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "morphology_diversity")
            )
            by_method["5_spatial_only_lam1"].append(
                run_constrained_greedy_combined(geom, core_cap, pres_probs, artifacts.archetype_weights, cfg_spat_only, "spatial_only")
            )
            by_method["6_molecular_only_lam0"].append(
                run_constrained_greedy_combined(geom, core_cap, pres_probs, artifacts.archetype_weights, cfg_mol_only, "molecular_only")
            )
            by_method["7_combined_adaptive"].append(
                run_constrained_greedy_combined(geom, core_cap, pres_probs, artifacts.archetype_weights, cfg, "combined_adaptive")
            )
            by_method["8_st_oracle"].append(
                run_ordered_baseline_trace(geom, oracle_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "st_oracle")
            )

        return by_method, patient_cache

    cal_traces, _ = build_traces_for_cohort(split.cal_patients)
    test_traces, test_cache = build_traces_for_cohort(split.test_patients)

    results_by_method: dict[str, Any] = {}
    for m_name in cal_traces:
        c_tr = cal_traces[m_name]
        t_tr = test_traces[m_name]

        crc_cal: AdaptiveCalibrationResult = calibrate_crc_marginal_adaptive(c_tr, theta_grid, alpha=cfg.alpha)
        rcps_cal: AdaptiveCalibrationResult = calibrate_rcps_hoeffding_bentkus(c_tr, theta_grid, alpha=cfg.alpha, delta=cfg.delta)

        crc_test = evaluate_adaptive_calibration_on_test(crc_cal, t_tr)
        rcps_test = evaluate_adaptive_calibration_on_test(rcps_cal, t_tr)

        # Fixed-budget special case comparison
        fixed_b, _ = _calibrate_fixed_budget_crc(c_tr, cfg.b_max, alpha=cfg.alpha)
        t_elig = [t for t in t_tr if t.is_eligible]
        fixed_test_risk = (
            float(np.mean([t.loss_by_k[min(fixed_b, t.k_max)] for t in t_elig]))
            if (fixed_b is not None and t_elig)
            else None
        )
        fixed_mean_cores = (
            float(np.mean([min(fixed_b, t.k_max) for t in t_elig]))
            if (fixed_b is not None and t_elig)
            else None
        )

        # Uncalibrated loss at B=2 and B=4 for quick diagnostic comparison
        loss_b2 = float(np.mean([t.loss_by_k[min(2, t.k_max)] for t in t_elig])) if t_elig else None
        loss_b4 = float(np.mean([t.loss_by_k[min(4, t.k_max)] for t in t_elig])) if t_elig else None

        results_by_method[m_name] = {
            "test_loss_at_B2": loss_b2,
            "test_loss_at_B4": loss_b4,
            "adaptive_marginal_crc": crc_test,
            "adaptive_hoeffding_bentkus_rcps": rcps_test,
            "fixed_budget_crc": {
                "calibrated_B": fixed_b,
                "abstained": fixed_b is None,
                "realized_test_risk": fixed_test_risk,
                "mean_cores_selected": fixed_mean_cores,
            },
        }

    # Stage 5: Quantitative Dual Explainability Audit on locked test patients
    explainability_audit: dict[str, Any] = {}
    if test_cache:
        slides_t = [item[0] for item in test_cache]
        geoms_t = [item[1] for item in test_cache]
        mem_probs_t = [item[2] for item in test_cache]
        core_caps_t = [item[3] for item in test_cache]
        pres_probs_t = [item[4] for item in test_cache]

        for audit_method in ("7_combined_adaptive", "4_morphology_diversity"):
            res_m = results_by_method[audit_method]
            theta_star = res_m["adaptive_hoeffding_bentkus_rcps"]["calibrated_theta"]
            if theta_star is None:
                theta_star = res_m["adaptive_marginal_crc"]["calibrated_theta"]
            if theta_star is None:
                theta_star = 1.0
            sel_per_pt = [
                tr.selected_cores[: tr.stopping_k(float(theta_star))]
                for tr in test_traces[audit_method]
            ]
            audit_metrics = audit_cohort_explainability_against_st(
                slides=slides_t,
                geoms=geoms_t,
                selected_cores_per_patient=sel_per_pt,
                member_probs_per_patient=mem_probs_t,
                core_capture_probs_per_patient=core_caps_t,
                presence_probs_per_patient=pres_probs_t,
                archetype_weights=artifacts.archetype_weights,
                archetype_model=artifacts.archetype_model,
                cfg=cfg,
            )
            explainability_audit[audit_method] = {
                "audit_theta_used": float(theta_star),
                **asdict(audit_metrics),
            }

    report: dict[str, Any] = {
        "config": asdict(cfg),
        "split_summary": split.summary,
        "oof_training_summary": oof_summary,
        "rcps_min_n_cal_zero_loss": min_n_cal_hoeffding_bentkus(cfg.alpha, cfg.delta),
        "results_by_method": results_by_method,
        "explainability_audit": explainability_audit,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "adaptive_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report

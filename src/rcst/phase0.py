"""End-to-end Phase 0 Feasibility Pilot orchestrator (Section 14)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import json
import numpy as np

from .baselines import (
    evaluate_true_st_coverage,
    select_facility_location_variant,
    select_geometric_dispersion,
    select_morphology_kmedoids,
    select_purity_ranked,
    select_random_feasible,
    select_true_st_oracle,
)
from .config import ProtocolConfig
from .crc import (
    PatientLossCurve,
    calibrate_crc_budget,
    compute_patient_loss_curve,
    evaluate_crc_on_test,
)
from .geometry import construct_candidate_discs, verify_separation_constraint
from .optimization import (
    constrained_lazy_greedy,
    constrained_ordinary_greedy,
    estimate_max_feasible_packing,
    solve_exact_ilp,
)
from .prediction import (
    DiscPredictionBundle,
    EnsembleRidgePredictor,
    aggregate_disc_predictions_and_uncertainty,
    fit_oof_uncertainty_scale_q,
)
from .rarity import (
    ArchetypeModel,
    compute_normalized_rarity_weights,
    compute_predicted_archetype_prevalence,
    compute_rarity_weighted_patch_demand,
    compute_reference_presence_r_i,
    estimate_false_positive_rarity_floor,
    fit_reference_archetypes,
)
from .similarity import apply_uncertainty_penalty, compute_patch_disc_similarity, estimate_global_bandwidth
from .splits import make_patient_disjoint_split, make_patient_kfold_splits
from .types import CandidateDiscSet, PatientData


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    c = np.corrcoef(x, y)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


@dataclass
class FrozenPolicyArtifacts:
    """All artifacts fitted strictly on training patients and frozen before calibration/test."""

    predictor: EnsembleRidgePredictor
    archetypes: ArchetypeModel
    uncertainty_scale_q: float
    p_floor: float
    n_absent_oof_obs: int
    sigma_global_pred: float
    sigma_global_true: float


def fit_frozen_policy_on_training(
    train_patients: Sequence[PatientData],
    disc_sets: dict[str, CandidateDiscSet],
    cfg: ProtocolConfig,
) -> tuple[FrozenPolicyArtifacts, dict[str, Any]]:
    """Fit predictor, archetypes, OOF uncertainty scale Q, and OOF rarity floor p_floor on train_patients ONLY."""
    archetypes = fit_reference_archetypes(
        train_patients=train_patients,
        n_archetypes=cfg.model.n_archetypes,
        temperature=cfg.rarity.membership_temperature,
        seed=cfg.crc.random_seed,
    )

    # Patient-level K-fold OOF for Q, p_floor, and prediction quality audit (Section 3.3)
    folds = make_patient_kfold_splits(train_patients, n_folds=min(5, len(train_patients)), seed=cfg.crc.random_seed)
    oof_epi_vars: list[np.ndarray] = []
    oof_pred_prevs: list[np.ndarray] = []
    oof_true_r_i: list[set[int]] = []
    oof_gene_corrs: list[float] = []
    oof_unc_err_spearman: list[float] = []

    for f_idx, (tr_fold, val_fold) in enumerate(folds):
        fold_pred = EnsembleRidgePredictor(
            ensemble_size=cfg.model.ensemble_size,
            seed=cfg.crc.random_seed + f_idx + 1,
        ).fit(tr_fold)

        for p in val_fold:
            s = p.primary_slide
            dset = disc_sets[s.slide_id]
            mem_preds = fold_pred.predict_members(s.patch_embeddings)
            bundle = aggregate_disc_predictions_and_uncertainty(mem_preds, dset, uncertainty_scale_q=1.0)

            oof_epi_vars.append(bundle.disc_epistemic_var)
            pi_ur = archetypes.predict_soft_memberships(bundle.patch_mean_pred)
            oof_pred_prevs.append(compute_predicted_archetype_prevalence(pi_ur, dset.b_u))
            oof_true_r_i.append(compute_reference_presence_r_i(s, dset, archetypes, cfg.model))

            # Evaluate disc-level prediction quality & uncertainty-error correlation
            eval_mask = dset.eligible_st_evaluable
            if np.sum(eval_mask) >= 3:
                y_true = dset.eligible_st_expression[eval_mask]
                y_hat = bundle.disc_mean_pred[eval_mask]
                disc_mse = np.mean((y_hat - y_true) ** 2, axis=1)
                oof_unc_err_spearman.append(_spearman_corr(bundle.disc_epistemic_var[eval_mask], disc_mse))
                gene_r = [_pearson_corr(y_hat[:, g], y_true[:, g]) for g in range(y_true.shape[1])]
                oof_gene_corrs.append(float(np.mean(gene_r)))

    q_scale = fit_oof_uncertainty_scale_q(oof_epi_vars)
    p_floor, n_absent = estimate_false_positive_rarity_floor(oof_pred_prevs, oof_true_r_i, cfg.rarity)

    # Fit final frozen ensemble on ALL training patients
    final_predictor = EnsembleRidgePredictor(
        ensemble_size=cfg.model.ensemble_size,
        seed=cfg.crc.random_seed,
    ).fit(train_patients)

    # Global bandwidth scales on training patients
    train_pred_z = [
        archetypes.standardize(np.mean(final_predictor.predict_members(p.primary_slide.patch_embeddings), axis=0))
        for p in train_patients
    ]
    train_true_z = [
        archetypes.standardize(p.primary_slide.patch_st_targets)
        for p in train_patients
        if p.primary_slide.patch_st_targets is not None
    ]
    sigma_global_pred = estimate_global_bandwidth(train_pred_z, seed=cfg.crc.random_seed)
    sigma_global_true = estimate_global_bandwidth(train_true_z, seed=cfg.crc.random_seed) if train_true_z else sigma_global_pred

    artifacts = FrozenPolicyArtifacts(
        predictor=final_predictor,
        archetypes=archetypes,
        uncertainty_scale_q=q_scale,
        p_floor=p_floor,
        n_absent_oof_obs=n_absent,
        sigma_global_pred=sigma_global_pred,
        sigma_global_true=sigma_global_true,
    )
    audit = {
        "oof_mean_gene_pearson_r": float(np.mean(oof_gene_corrs)) if oof_gene_corrs else 0.0,
        "oof_mean_uncertainty_error_spearman": float(np.mean(oof_unc_err_spearman)) if oof_unc_err_spearman else 0.0,
        "fitted_uncertainty_scale_Q": q_scale,
        "fitted_rarity_p_floor": p_floor,
        "n_oof_absent_archetype_observations": n_absent,
        "sigma_global_pred": sigma_global_pred,
    }
    return artifacts, audit


def run_phase0_feasibility_pilot(
    patients: Sequence[PatientData],
    cfg: ProtocolConfig,
    output_dir: str | Path | None = None,
    ilp_audit_max_patients: int = 6,
    ilp_budget: int = 5,
) -> dict[str, Any]:
    """Run the complete Phase 0 Feasibility Pilot and return structured Go/No-Go diagnostics."""
    # 1. Patient-disjoint Train / Cal / Test partitioning (Section 3.3)
    split = make_patient_disjoint_split(
        patients,
        train_fraction=cfg.crc.train_fraction,
        cal_fraction=cfg.crc.cal_fraction,
        test_fraction=cfg.crc.test_fraction,
        stratify_by_cohort=True,
        seed=cfg.crc.random_seed,
    )
    crc_n_feasible, crc_floor = cfg.crc.check_calibration_feasibility(len(split.cal_patients))

    # 2. Construct physical candidate discs & Geometry Feasibility Audit (Section 5)
    disc_sets: dict[str, CandidateDiscSet] = {}
    elig_counts: list[int] = []
    b_feas_list: list[int] = []
    for p in patients:
        s = p.primary_slide
        dset = construct_candidate_discs(s, cfg.geometry, restrict_to_st_capture_region=True)
        disc_sets[s.slide_id] = dset
        elig_counts.append(dset.n_eligible)
        b_feas, _ = estimate_max_feasible_packing(dset.conflict_mask)
        b_feas_list.append(b_feas)

    geom_audit = {
        "n_patients_audited": len(patients),
        "median_eligible_candidates": float(np.median(elig_counts)),
        "min_eligible_candidates": int(np.min(elig_counts)),
        "median_B_feas": float(np.median(b_feas_list)),
        "min_B_feas": int(np.min(b_feas_list)),
        "frac_patients_B_feas_ge_B_max": float(np.mean(np.array(b_feas_list) >= cfg.geometry.b_max)),
        "frac_patients_B_feas_ge_4": float(np.mean(np.array(b_feas_list) >= 4)),
    }

    # 3. Fit frozen policy strictly on training patients (Section 3.3, 4, 6, 8)
    artifacts, pred_audit = fit_frozen_policy_on_training(split.train_patients, disc_sets, cfg)

    # Helper to run all 9 baselines on a patient under the frozen policy
    def evaluate_patient_all_methods(p: PatientData) -> tuple[dict[str, dict[str, float]], PatientLossCurve, tuple[np.ndarray, np.ndarray, CandidateDiscSet]]:
        s = p.primary_slide
        dset = disc_sets[s.slide_id]
        mem_preds = artifacts.predictor.predict_members(s.patch_embeddings)
        bundle: DiscPredictionBundle = aggregate_disc_predictions_and_uncertainty(
            mem_preds, dset, uncertainty_scale_q=artifacts.uncertainty_scale_q
        )

        z_patches_pred = artifacts.archetypes.standardize(bundle.patch_mean_pred)
        z_discs_pred = artifacts.archetypes.standardize(bundle.disc_mean_pred) if dset.n_eligible > 0 else None
        k_us, _ = compute_patch_disc_similarity(
            z_patches=z_patches_pred,
            disc_set=dset,
            sigma_global=artifacts.sigma_global_pred,
            cfg=cfg.similarity,
            z_discs=z_discs_pred,
        )

        pi_ur = artifacts.archetypes.predict_soft_memberships(bundle.patch_mean_pred)
        p_r = compute_predicted_archetype_prevalence(pi_ur, dset.b_u)
        rho_tilde = compute_normalized_rarity_weights(p_r, artifacts.p_floor, gamma=cfg.rarity.gamma)
        w_u_rare = compute_rarity_weighted_patch_demand(dset.b_u, pi_ur, rho_tilde, cfg.rarity.lambda_rare)
        w_u_base = dset.b_u.copy()

        B = cfg.geometry.b_max
        # Precompute ground-truth true-ST similarity matrix ONCE per slide
        k_us_true = None
        if s.patch_st_targets is not None and dset.n_eligible > 0:
            z_patches_true = artifacts.archetypes.standardize(s.patch_st_targets)
            z_discs_true = artifacts.archetypes.standardize(dset.eligible_st_expression)
            k_us_true, _ = compute_patch_disc_similarity(
                z_patches=z_patches_true,
                disc_set=dset,
                sigma_global=artifacts.sigma_global_true,
                cfg=cfg.similarity,
                z_discs=z_discs_true,
            )

        selections = {
            "1_random_feasible": select_random_feasible(dset, B, seed=cfg.crc.random_seed + hash(p.patient_id) % 10000),
            "2_purity_ranked": select_purity_ranked(dset, B),
            "3_geometric_dispersion": select_geometric_dispersion(dset, B),
            "4_morphology_kmedoids": select_morphology_kmedoids(s, dset, B),
            "5_deterministic_fl": select_facility_location_variant(
                w_u_base, k_us, bundle.disc_uncertainty, dset, B, 0.0, cfg.similarity.penalty_mode, "deterministic_fl"
            ),
            "6_uncertainty_only_fl": select_facility_location_variant(
                w_u_base, k_us, bundle.disc_uncertainty, dset, B, cfg.similarity.lambda_uncertainty, cfg.similarity.penalty_mode, "uncertainty_only_fl"
            ),
            "7_rarity_only_fl": select_facility_location_variant(
                w_u_rare, k_us, bundle.disc_uncertainty, dset, B, 0.0, cfg.similarity.penalty_mode, "rarity_only_fl"
            ),
            "8_full_rcst_fl": select_facility_location_variant(
                w_u_rare, k_us, bundle.disc_uncertainty, dset, B, cfg.similarity.lambda_uncertainty, cfg.similarity.penalty_mode, "full_rcst_fl"
            ),
            "9_true_st_oracle_fl": select_true_st_oracle(
                s, dset, w_u_base, artifacts.sigma_global_true, cfg, B, k_us_true=k_us_true
            ),
        }

        metrics_by_method: dict[str, dict[str, float]] = {}
        full_curve: PatientLossCurve | None = None

        for m_name, sel in selections.items():
            # Verify geometric constraint holds for every method
            if not verify_separation_constraint(dset.eligible_centers_um, sel.selected_indices, dset.d_min_um):
                raise RuntimeError(f"Separation constraint violated by {m_name} on {p.patient_id}!")

            curve = compute_patient_loss_curve(s, dset, sel.selected_indices, artifacts.archetypes, cfg.model, B)
            if m_name == "8_full_rcst_fl":
                full_curve = curve

            cov_b4 = evaluate_true_st_coverage(
                s, dset, sel.selected_indices[: min(4, len(sel.selected_indices))], artifacts.sigma_global_true, cfg, k_us_true=k_us_true
            )
            cov_bmax = evaluate_true_st_coverage(
                s, dset, sel.selected_indices, artifacts.sigma_global_true, cfg, k_us_true=k_us_true
            )
            loss_b4 = curve.loss_by_budget[min(4, B)]
            loss_bmax = curve.loss_by_budget[B]

            metrics_by_method[m_name] = {
                "true_st_coverage_B4": cov_b4,
                "true_st_coverage_Bmax": cov_bmax,
                "detection_loss_B4": loss_b4,
                "detection_loss_Bmax": loss_bmax,
                "recall_B4": 1.0 - loss_b4,
                "recall_Bmax": 1.0 - loss_bmax,
                "b_greedy": float(curve.b_greedy),
            }

        assert full_curve is not None
        a_full = apply_uncertainty_penalty(k_us, bundle.disc_uncertainty, cfg.similarity.lambda_uncertainty, cfg.similarity.penalty_mode)
        return metrics_by_method, full_curve, (w_u_rare, a_full, dset)

    # 4. Evaluate calibration patients (frozen policy) and perform CRC calibration (Section 11)
    cal_curves: list[PatientLossCurve] = []
    for p in split.cal_patients:
        _, curve, _ = evaluate_patient_all_methods(p)
        cal_curves.append(curve)

    crc_cal = calibrate_crc_budget(cal_curves, alpha=cfg.crc.alpha, b_max=cfg.geometry.b_max)

    # 5. Single locked evaluation on test patients + ILP optimality-gap audit on tractable instances
    test_curves: list[PatientLossCurve] = []
    method_agg: dict[str, dict[str, list[float]]] = {}
    ilp_gaps: list[dict[str, Any]] = []
    lazy_matches_ordinary = True

    for idx, p in enumerate(split.test_patients):
        m_metrics, curve, (w_u_rare, a_full, dset) = evaluate_patient_all_methods(p)
        test_curves.append(curve)
        for m_name, vals in m_metrics.items():
            method_agg.setdefault(m_name, {})
            for k, v in vals.items():
                method_agg[m_name].setdefault(k, []).append(v)

        # Verify Constrained Lazy Greedy == Ordinary Greedy & Exact ILP gap on first few patients
        if idx < ilp_audit_max_patients and dset.n_eligible > 0:
            ord_res = constrained_ordinary_greedy(w_u_rare, a_full, dset.conflict_mask, cfg.geometry.b_max)
            lazy_res = constrained_lazy_greedy(w_u_rare, a_full, dset.conflict_mask, cfg.geometry.b_max)
            if ord_res.selected_indices != lazy_res.selected_indices:
                lazy_matches_ordinary = False

            # Tractable ILP instance (sub-select up to 32 highest-potential candidates if huge, else full)
            if dset.n_eligible <= 35:
                ilp_res = solve_exact_ilp(w_u_rare, a_full, dset.conflict_mask, min(ilp_budget, cfg.geometry.b_max), time_limit_sec=3.0)
            else:
                top_c = np.argsort(w_u_rare @ a_full)[::-1][:30]
                ilp_res = solve_exact_ilp(
                    w_u_rare,
                    a_full[:, top_c],
                    dset.conflict_mask[np.ix_(top_c, top_c)],
                    min(ilp_budget, cfg.geometry.b_max),
                    time_limit_sec=3.0,
                )
            ilp_gaps.append(
                {
                    "patient_id": p.patient_id,
                    "n_candidates_tested": min(dset.n_eligible, 30) if dset.n_eligible > 35 else dset.n_eligible,
                    "solver": ilp_res.solver,
                    "is_proven_optimal": ilp_res.is_proven_optimal,
                    "greedy_value": ilp_res.greedy_value,
                    "optimal_value": ilp_res.optimal_value,
                    "optimality_gap": ilp_res.optimality_gap,
                    "approximation_ratio": ilp_res.approximation_ratio,
                    "runtime_sec": ilp_res.runtime_sec,
                }
            )

    crc_test_report = evaluate_crc_on_test(crc_cal, test_curves)

    baseline_summary = {
        m_name: {k: float(np.mean(vs)) for k, vs in metric_dict.items()}
        for m_name, metric_dict in sorted(method_agg.items())
    }

    mean_approx_ratio = float(np.mean([g["approximation_ratio"] for g in ilp_gaps])) if ilp_gaps else 1.0

    # 6. Go / No-Go Summary Gates (docs/phase0_protocol.md)
    det_cov = baseline_summary["5_deterministic_fl"]["true_st_coverage_B4"]
    best_morph_cov = max(
        baseline_summary[m]["true_st_coverage_B4"]
        for m in ("1_random_feasible", "2_purity_ranked", "3_geometric_dispersion", "4_morphology_kmedoids")
    )
    gates = {
        "G1_crc_sample_size_feasible": bool(crc_n_feasible),
        "G2_geometry_feasible": bool(geom_audit["frac_patients_B_feas_ge_4"] >= 0.80),
        "G3_molecular_prediction_signal": bool(pred_audit["oof_mean_gene_pearson_r"] > 0.10),
        "G4_molecular_beats_morphology_H1": bool(det_cov > best_morph_cov),
        "G7_lazy_equals_ordinary_and_near_ILP": bool(lazy_matches_ordinary and mean_approx_ratio >= 0.90),
    }

    report: dict[str, Any] = {
        "protocol_study_name": cfg.study_name,
        "split_summary": split.summary,
        "crc_sample_size_audit": {
            "alpha": cfg.crc.alpha,
            "n_cal": len(split.cal_patients),
            "attainable_risk_floor": crc_floor,
            "feasible_alpha_gt_floor": crc_n_feasible,
        },
        "geometry_audit": geom_audit,
        "prediction_and_oof_audit": pred_audit,
        "baseline_comparison_test": baseline_summary,
        "optimization_audit": {
            "lazy_matches_ordinary_exactly": lazy_matches_ordinary,
            "mean_greedy_to_ilp_ratio": mean_approx_ratio,
            "ilp_instances": ilp_gaps,
        },
        "crc_calibration": {
            "calibrated_budget": crc_cal.calibrated_budget,
            "abstained": crc_cal.abstained,
            "cal_empirical_risks": crc_cal.cal_empirical_risks,
            "cal_upper_bounds": crc_cal.cal_upper_bounds,
        },
        "crc_test_report": crc_test_report,
        "phase0_gates": gates,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cfg.to_json(out_path / "frozen_protocol_config.json")
        (out_path / "phase0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report

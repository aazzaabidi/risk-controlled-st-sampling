"""CLI: Run the Phase 0 Feasibility Pilot end-to-end on synthetic multi-cohort data."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcst.config import CRCConfig, GeometryConfig, ModelConfig, ProtocolConfig, RarityConfig, SimilarityConfig
from rcst.data.synthetic import generate_synthetic_multicohort_dataset
from rcst.phase0 import run_phase0_feasibility_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 Feasibility Pilot (Proposal v11.0).")
    parser.add_argument("--n-patients", type=int, default=48, help="Number of synthetic patients.")
    parser.add_argument("--alpha", type=float, default=0.15, help="Target CRC marginal risk.")
    parser.add_argument("--b-max", type=int, default=8, help="Maximum sampling budget B_max.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", default="outputs/phase0_synthetic", help="Directory for JSON artifacts.")
    args = parser.parse_args()

    cfg = ProtocolConfig(
        study_name="phase0_synthetic_feasibility_pilot",
        geometry=GeometryConfig(
            disc_radius_um=500.0,
            grid_spacing_um=300.0,
            d_min_um=1000.0,
            tau_purity=0.30,
            tau_coverage=0.70,
            b_max=args.b_max,
            quadrature_step_um=75.0,
            m_disc=8,
        ),
        model=ModelConfig(
            ensemble_size=10,
            n_archetypes=6,
            detectability_min_spots=3,
            detectability_min_fraction=0.18,
            detectability_mode="both",
        ),
        similarity=SimilarityConfig(
            beta_global_floor=0.5,
            upper_tail_q=0.25,
            aggregation_mode="upper_tail",
            lambda_uncertainty=0.25,
            lambda_max=0.5,
            penalty_mode="additive",
        ),
        rarity=RarityConfig(
            gamma=0.5,
            false_positive_percentile=95.0,
            min_floor_epsilon=0.01,
            lambda_rare=0.5,
            membership_temperature=1.0,
        ),
        crc=CRCConfig(
            alpha=args.alpha,
            train_fraction=0.50,
            cal_fraction=0.25,
            test_fraction=0.25,
            random_seed=args.seed,
        ),
    )

    print(f"Generating synthetic multi-cohort dataset ({args.n_patients} patients)...")
    patients, _ = generate_synthetic_multicohort_dataset(
        n_patients=args.n_patients,
        n_cohorts=3,
        seed=args.seed,
    )

    print("Running Phase 0 Feasibility Pilot...")
    report = run_phase0_feasibility_pilot(
        patients=patients,
        cfg=cfg,
        output_dir=ROOT / args.output_dir,
    )

    print("\n=== SPLIT & CRC SAMPLE-SIZE AUDIT ===")
    print(f"Splits: {report['split_summary']}")
    cs = report["crc_sample_size_audit"]
    print(
        f"N_cal={cs['n_cal']} | Floor 1/(N_cal+1)={cs['attainable_risk_floor']:.4f} "
        f"| alpha={cs['alpha']} | Feasible={cs['feasible_alpha_gt_floor']}"
    )

    print("\n=== GEOMETRY FEASIBILITY AUDIT ===")
    ga = report["geometry_audit"]
    print(
        f"Median |C_i|={ga['median_eligible_candidates']:.1f} | "
        f"Median B_feas={ga['median_B_feas']:.1f} | "
        f"Frac(B_feas>=B_max)={ga['frac_patients_B_feas_ge_B_max']:.2%}"
    )

    print("\n=== OOF PREDICTION & UNCERTAINTY AUDIT ===")
    pa = report["prediction_and_oof_audit"]
    print(
        f"Mean gene Pearson r={pa['oof_mean_gene_pearson_r']:.3f} | "
        f"Spearman(U_epi, MSE)={pa['oof_mean_uncertainty_error_spearman']:.3f} | "
        f"Q={pa['fitted_uncertainty_scale_Q']:.4f} | p_floor={pa['fitted_rarity_p_floor']:.4f}"
    )

    print("\n=== BASELINE COMPARISON ON LOCKED TEST SET ===")
    print(f"{'Method':<26} {'Cov@B4':>8} {'Cov@Bmax':>9} {'Recall@B4':>10} {'Recall@Bmax':>12} {'Loss@B4':>8}")
    print("-" * 78)
    for m_name, vals in report["baseline_comparison_test"].items():
        print(
            f"{m_name:<26} {vals['true_st_coverage_B4']:>8.3f} {vals['true_st_coverage_Bmax']:>9.3f} "
            f"{vals['recall_B4']:>10.3f} {vals['recall_Bmax']:>12.3f} {vals['detection_loss_B4']:>8.3f}"
        )

    print("\n=== OPTIMIZATION & EXACT ILP AUDIT ===")
    oa = report["optimization_audit"]
    print(
        f"Lazy == Ordinary exact match: {oa['lazy_matches_ordinary_exactly']} | "
        f"Mean Greedy/ILP ratio: {oa['mean_greedy_to_ilp_ratio']:.4f}"
    )

    print("\n=== PATIENT-LEVEL CRC CALIBRATION & TEST REPORT ===")
    ct = report["crc_test_report"]
    print(
        f"Calibrated B_hat={ct['calibrated_budget']} | Abstained={ct['abstained']} | "
        f"Marginal Test Risk={ct['marginal_test_risk']:.4f} (target alpha={ct['alpha']})"
    )

    print("\n=== PHASE 0 GO / NO-GO GATES ===")
    for gate, passed in report["phase0_gates"].items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {gate}")

    print(f"\nFull JSON report written to: {ROOT / args.output_dir / 'phase0_report.json'}")


if __name__ == "__main__":
    main()

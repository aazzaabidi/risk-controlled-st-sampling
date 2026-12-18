"""CLI: Run the finalized Risk-Aligned Adaptive Sampling + CRC/RCPS benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcst.adaptive_pipeline import run_adaptive_benchmark
from rcst.data.synthetic import generate_synthetic_multicohort_dataset
from rcst.noisy_or import AdaptiveCoreConfig


def _fmt(val: float | int | None, digits: int = 3) -> str:
    if val is None:
        return "ABSTAIN"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Risk-Aligned Adaptive Sampling + CRC/RCPS Benchmark.")
    parser.add_argument("--n-patients", type=int, default=60, help="Total synthetic patients.")
    parser.add_argument("--alpha", type=float, default=0.20, help="Target missed-archetype risk alpha.")
    parser.add_argument("--delta", type=float, default=0.10, help="High-probability RCPS failure level delta.")
    parser.add_argument("--lambda-spatial", type=float, default=0.25, help="Spatial vs molecular objective weight.")
    parser.add_argument("--b-max", type=int, default=8, help="Maximum core budget.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", default="outputs/adaptive_benchmark", help="Output report directory.")
    args = parser.parse_args()

    cfg = AdaptiveCoreConfig(
        core_radius_um=500.0,
        grid_stride_um=300.0,
        separation_margin_um=0.0,
        tau_purity=0.30,
        tau_coverage=0.50,
        b_max=args.b_max,
        n_archetypes=6,
        lambda_spatial=args.lambda_spatial,
        alpha=args.alpha,
        delta=args.delta,
    )

    print(f"Generating multi-cohort dataset ({args.n_patients} patients)...")
    patients, _ = generate_synthetic_multicohort_dataset(
        n_patients=args.n_patients,
        n_cohorts=3,
        seed=args.seed,
    )

    print("Running Risk-Aligned Adaptive Sampling + Marginal CRC + Hoeffding-Bentkus RCPS...")
    report = run_adaptive_benchmark(
        patients=patients,
        cfg=cfg,
        ensemble_size=10,
        seed=args.seed,
        output_dir=ROOT / args.output_dir,
    )

    print("\n=== SPLIT & FEASIBILITY SUMMARY ===")
    print(f"Splits: {report['split_summary']} | OOF patch archetype acc: {report['oof_training_summary']['oof_patch_archetype_accuracy']:.3f}")
    print(f"Target alpha={cfg.alpha}, delta={cfg.delta} | Min N_cal (Hoeffding-Bentkus @ 0 loss)={report['rcps_min_n_cal_zero_loss']}")

    print("\n=== ADAPTIVE vs FIXED-BUDGET BENCHMARK (LOCKED TEST SET) ===")
    header = (
        f"{'Method':<26} {'L@B2':>6} {'L@B4':>6} | "
        f"{'CRC_th':>7} {'CRC_R':>7} {'CRC_B':>7} | "
        f"{'Fix_B':>7} {'Fix_R':>7} | "
        f"{'HB_th':>7} {'HB_R':>7} {'HB_B':>7}"
    )
    print(header)
    print("-" * len(header))
    for m_name, vals in report["results_by_method"].items():
        crc = vals["adaptive_marginal_crc"]
        hb = vals["adaptive_hoeffding_bentkus_rcps"]
        fix = vals["fixed_budget_crc"]
        print(
            f"{m_name:<26} {_fmt(vals['test_loss_at_B2']):>6} {_fmt(vals['test_loss_at_B4']):>6} | "
            f"{_fmt(crc['calibrated_theta'], 2):>7} {_fmt(crc['realized_test_risk']):>7} {_fmt(crc['mean_cores_selected'], 2):>7} | "
            f"{_fmt(fix['calibrated_B']):>7} {_fmt(fix['realized_test_risk']):>7} | "
            f"{_fmt(hb['calibrated_theta'], 2):>7} {_fmt(hb['realized_test_risk']):>7} {_fmt(hb['mean_cores_selected'], 2):>7}"
        )

    if report.get("explainability_audit"):
        print("\n=== STAGE 5: DUAL EXPLAINABILITY AUDIT (LOCKED TEST SET) ===")
        ex_hdr = f"{'Method':<26} {'Swap_dL':>8} {'Gene_r':>8} {'DiffRec':>8} {'ST_Cos':>8} {'Stab_J':>8}"
        print(ex_hdr)
        print("-" * len(ex_hdr))
        for m_name, ex in report["explainability_audit"].items():
            print(
                f"{m_name:<26} {ex['swap_loss_degradation_mean']:>8.3f} "
                f"{ex['gene_signature_pearson_mean']:>8.3f} "
                f"{ex['diff_marker_topk_recall_mean']:>8.3f} "
                f"{ex['mean_offdiag_true_st_cosine']:>8.3f} "
                f"{ex['ensemble_marker_jaccard_stability']:>8.3f}"
            )

    print(f"\nReport saved to: {ROOT / args.output_dir / 'adaptive_benchmark_report.json'}")


if __name__ == "__main__":
    main()

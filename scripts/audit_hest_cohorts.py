"""CLI: Audit HEST-1k metadata CSV for patient counts, cohorts, and CRC feasibility."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Allow direct execution without editable install
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcst.data.hest_adapter import audit_hest_metadata_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit HEST-1k metadata for patient-level CRC feasibility.")
    parser.add_argument("--metadata-csv", required=True, help="Path to HEST_v*.csv metadata table.")
    parser.add_argument("--alpha", type=float, default=0.15, help="Target marginal CRC risk alpha.")
    parser.add_argument("--species", default="Homo sapiens", help="Species filter (empty for all).")
    parser.add_argument("--disease", default="Cancer", help="Disease state substring filter.")
    parser.add_argument("--cal-fraction", type=float, default=0.25, help="Planned calibration split fraction.")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top organ/cancer groups to display.")
    parser.add_argument("--output-json", default=None, help="Optional JSON path to save full audit.")
    args = parser.parse_args()

    rows = audit_hest_metadata_csv(
        metadata_csv_path=args.metadata_csv,
        alpha=args.alpha,
        species_filter=args.species,
        disease_filter=args.disease,
        cal_fraction=args.cal_fraction,
    )

    header = (
        f"{'Organ':<14} {'Oncotree':<12} {'Tech':<12} {'Slides':>6} "
        f"{'Patients':>8} {'NoPatID':>7} {'Cohorts':>7} {'EstNcal':>7} {'Floor':>7} {'CRC?':>5} {'LOCO?':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in rows[: args.top_k]:
        print(
            f"{r['organ'][:14]:<14} {r['oncotree_code'][:12]:<12} {r['st_technology'][:12]:<12} "
            f"{r['n_slides']:>6d} {r['n_unique_patients_explicit']:>8d} "
            f"{r['slides_missing_patient_id']:>7d} {r['n_cohorts']:>7d} "
            f"{r['est_n_cal']:>7d} {r['est_crc_floor']:>7.3f} "
            f"{'YES' if r['crc_feasible_at_alpha'] else 'no':>5} "
            f"{'YES' if r['loco_feasible_3plus_cohorts'] else 'no':>5}"
        )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved full audit ({len(rows)} groups) to {args.output_json}")


if __name__ == "__main__":
    main()

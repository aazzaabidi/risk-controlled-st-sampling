"""Fast CPU characterization of training ST molecular archetypes (marker genes, prevalence, stability).

Reproduces the exact seed-42 training split and k-means++ reference archetypes from
`run_hest_real_experiments.py`, extracts top up-regulated marker genes per archetype,
computes spot prevalence and patient-level presence rates (using the exact platform-adaptive
tau_pres floor), checks cross-fold centroid reproducibility across seeds 42..46, and
writes a clean JSON + LaTeX summary table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from rcst.noisy_or import AdaptiveCoreConfig
from rcst.rarity import ArchetypeModel, fit_reference_archetypes
from rcst.types import PatientData
from run_hest_real_experiments import load_track_patients_from_cache, read_manifest


def _patient_present_archetypes(
    patient: PatientData,
    archetype_model: ArchetypeModel,
    cfg: AdaptiveCoreConfig,
) -> set[int]:
    """Compute ground-truth patient archetype presence A_i^+ with the exact platform-adaptive floor."""
    slide = patient.primary_slide
    qc_mask = slide.spot_qc_pass
    n_qc = int(np.sum(qc_mask))
    if n_qc == 0:
        return set()
    labels = archetype_model.predict_hard_labels(slide.spot_expression[qc_mask])
    counts = np.bincount(labels, minlength=archetype_model.n_archetypes)
    tau_pres = max(
        cfg.presence_min_spots,
        int(np.ceil(cfg.presence_min_fraction * n_qc)),
    )
    return {int(a) for a in range(archetype_model.n_archetypes) if int(counts[a]) >= tau_pres}


def _best_match_centroid_cosine(c_ref: np.ndarray, c_other: np.ndarray) -> float:
    """Mean best-match cosine similarity from reference centroids to another fold's centroids."""
    n_ref = c_ref / np.maximum(np.linalg.norm(c_ref, axis=1, keepdims=True), 1e-12)
    n_oth = c_other / np.maximum(np.linalg.norm(c_other, axis=1, keepdims=True), 1e-12)
    sim = n_ref @ n_oth.T
    return float(np.mean(np.max(sim, axis=1)))


def characterize_archetypes_for_cohort(
    track_label: str,
    train_patients: Sequence[PatientData],
    eval_patients: Sequence[PatientData],
    all_patients: Sequence[PatientData],
    gene_panel: Sequence[str],
    cfg: AdaptiveCoreConfig,
    seed: int = 42,
    extra_train_splits: Sequence[tuple[int, Sequence[PatientData]]] = (),
    top_k: int = 8,
) -> dict[str, Any]:
    """Fit reference archetypes on train_patients and characterize each cluster's marker genes."""
    arch_model = fit_reference_archetypes(
        train_patients=train_patients,
        n_archetypes=cfg.n_archetypes,
        seed=seed,
    )
    A = arch_model.n_archetypes
    centroids = arch_model.centroids  # (A, G) in standardized expression space

    # Training QC spot prevalence
    tr_counts = np.zeros(A, dtype=np.int64)
    for p in train_patients:
        for s in p.slides:
            qc_expr = s.spot_expression[s.spot_qc_pass]
            if qc_expr.shape[0] > 0:
                lbl = arch_model.predict_hard_labels(qc_expr)
                tr_counts += np.bincount(lbl, minlength=A)
    total_tr_spots = int(np.sum(tr_counts))

    # Patient-level presence across all internal patients & held-out patients
    all_pres_counts = np.zeros(A, dtype=np.int64)
    for p in all_patients:
        for a in _patient_present_archetypes(p, arch_model, cfg):
            all_pres_counts[a] += 1

    eval_pres_counts = np.zeros(A, dtype=np.int64)
    for p in eval_patients:
        for a in _patient_present_archetypes(p, arch_model, cfg):
            eval_pres_counts[a] += 1

    # Pairwise off-diagonal centroid cosine similarity
    c_norm = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    cos_mat = c_norm @ c_norm.T
    off_diag = cos_mat[~np.eye(A, dtype=bool)]
    mean_offdiag_cos = float(np.mean(off_diag)) if off_diag.size else 0.0

    # Cross-fold centroid reproducibility (seeds 43..46 vs seed 42)
    fold_cosines: list[float] = []
    for sd_o, tr_o in extra_train_splits:
        am_o = fit_reference_archetypes(tr_o, n_archetypes=cfg.n_archetypes, seed=sd_o)
        fold_cosines.append(_best_match_centroid_cosine(centroids, am_o.centroids))

    archetypes_summary: list[dict[str, Any]] = []
    for a in range(A):
        mu_a = centroids[a]
        other_mask = np.arange(A) != a
        mu_rest = np.mean(centroids[other_mask], axis=0) if np.any(other_mask) else np.zeros_like(mu_a)
        contrast = mu_a - mu_rest

        # Rank by one-vs-rest specificity contrast (positive up-regulated markers)
        top_spec_idx = np.argsort(contrast)[::-1][:top_k]
        top_raw_idx = np.argsort(mu_a)[::-1][:top_k]
        top_down_idx = np.argsort(contrast)[:4]

        archetypes_summary.append(
            {
                "archetype_id": a + 1,
                "train_spot_count": int(tr_counts[a]),
                "train_spot_pct": round(100.0 * float(tr_counts[a]) / max(total_tr_spots, 1), 1),
                "all_patient_presence_n": int(all_pres_counts[a]),
                "all_patient_total": len(all_patients),
                "all_patient_presence_pct": round(100.0 * float(all_pres_counts[a]) / max(len(all_patients), 1), 1),
                "heldout_patient_presence_n": int(eval_pres_counts[a]),
                "heldout_patient_total": len(eval_patients),
                "centroid_l2_norm": round(float(np.linalg.norm(mu_a)), 2),
                "top_markers_specificity": [
                    {
                        "gene": str(gene_panel[int(j)]),
                        "z_centroid": round(float(mu_a[int(j)]), 2),
                        "delta_z": round(float(contrast[int(j)]), 2),
                    }
                    for j in top_spec_idx
                ],
                "top_markers_raw_z": [
                    {
                        "gene": str(gene_panel[int(j)]),
                        "z_centroid": round(float(mu_a[int(j)]), 2),
                    }
                    for j in top_raw_idx
                ],
                "top_downregulated": [
                    {
                        "gene": str(gene_panel[int(j)]),
                        "delta_z": round(float(contrast[int(j)]), 2),
                    }
                    for j in top_down_idx
                ],
            }
        )

    return {
        "track": track_label,
        "seed": seed,
        "n_archetypes": A,
        "n_train_patients": len(train_patients),
        "n_train_qc_spots": total_tr_spots,
        "n_all_patients": len(all_patients),
        "mean_offdiag_centroid_cosine": round(mean_offdiag_cos, 3),
        "cross_fold_best_match_cosine_mean": round(float(np.mean(fold_cosines)), 3) if fold_cosines else None,
        "cross_fold_best_match_cosine_std": round(float(np.std(fold_cosines)), 3) if fold_cosines else None,
        "archetypes": archetypes_summary,
    }


def format_latex_archetype_table(results: Sequence[dict[str, Any]], top_n_genes: int = 6) -> str:
    """Format a compact LaTeX table listing the top up-regulated marker genes per archetype."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Characterization of the $A = 6$ training ST molecular archetypes (seed~42 training folds) via spot prevalence, patient-level presence rate ($\mathcal{A}_i^+$), and top up-regulated marker genes ranked by one-vs-rest centroid $z$-score contrast ($\Delta z$).}",
        r"\label{tab:archetype_markers}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccp{8.5cm}}",
        r"\toprule",
        r"\textbf{Track} & \textbf{Arch.} & \textbf{Train Spots} & \textbf{Patients ($\mathcal{A}_i^+$)} & \textbf{Top Up-Regulated Marker Genes ($\Delta z$)} \\",
        r"\midrule",
    ]
    for idx_r, res in enumerate(results):
        if idx_r > 0:
            lines.append(r"\midrule")
        tname = res["track"]
        for ainfo in res["archetypes"]:
            aid = ainfo["archetype_id"]
            spct = f"{ainfo['train_spot_pct']:.1f}\\%"
            ppres = f"{ainfo['all_patient_presence_n']}/{ainfo['all_patient_total']} ({ainfo['all_patient_presence_pct']:.0f}\\%)"
            gstr = ", ".join(
                f"\\emph{{{m['gene'].replace('_', r'\_')}}} ({m['delta_z']:+.2f})"
                for m in ainfo["top_markers_specificity"][:top_n_genes]
            )
            lines.append(f"{tname} & A{aid} & {spct} & {ppres} & {gstr} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def _run_track(
    track: str,
    data_dir: Path,
    feat_dir: Path,
    encoder: str,
    n_genes: int,
    n_archetypes: int,
    seeds: list[int],
) -> dict[str, Any]:
    manifest_path = (
        ROOT / "manifests" / "kidney_ccrcc_visium.csv"
        if track == "ccrcc"
        else ROOT / "manifests" / "breast_idc_multicohort.csv"
    )
    rows = read_manifest(manifest_path)
    t_data_dir = data_dir / track
    t_feat_dir = feat_dir / f"{track}_{encoder}"

    # Match exact leak-free gene selection from run_hest_real_experiments.py
    all_pids = sorted({r["canonical_patient_id"].strip() for r in rows})
    rng0 = np.random.default_rng(seeds[0])
    perm0 = list(rng0.permutation(all_pids))
    n_tr0 = max(2, int(round(0.45 * len(perm0))))
    train_ids_init = set(perm0[:n_tr0])

    patients, gene_panel, role_by_patient = load_track_patients_from_cache(
        manifest_rows=rows,
        data_dir=t_data_dir,
        feat_dir=t_feat_dir,
        n_top_genes=n_genes,
        train_patient_ids_for_gene_selection=train_ids_init,
        pca_embed_dim=0,  # skip SVD; spot_expression & patient ordering are identical
    )

    cfg = AdaptiveCoreConfig(n_archetypes=n_archetypes)
    if track == "ccrcc":
        pool = patients
        frac_tr = 0.42
        label = "Kidney ccRCC"
    else:
        pool = [p for p in patients if role_by_patient.get(p.patient_id) != "external_visium_validation"]
        frac_tr = 0.40
        label = "Breast IDC"

    splits: list[tuple[int, list[PatientData], list[PatientData]]] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        perm = [pool[int(i)] for i in rng.permutation(len(pool))]
        n_tr = max(2, int(round(frac_tr * len(perm))))
        splits.append((sd, perm[:n_tr], perm[n_tr:]))

    sd0, tr0, ev0 = splits[0]
    extra = [(sd, tr) for sd, tr, _ in splits[1:]]
    return characterize_archetypes_for_cohort(
        track_label=label,
        train_patients=tr0,
        eval_patients=ev0,
        all_patients=pool,
        gene_panel=gene_panel,
        cfg=cfg,
        seed=sd0,
        extra_train_splits=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Characterize training ST k-means molecular archetypes.")
    parser.add_argument("--tracks", nargs="+", choices=["ccrcc", "idc"], default=["ccrcc", "idc"])
    parser.add_argument("--encoder", type=str, default="uni")
    parser.add_argument("--data-dir", type=str, default="data/hest_cache")
    parser.add_argument("--feat-dir", type=str, default="data/hest_features")
    parser.add_argument("--output-dir", type=str, default="outputs/archetype_char")
    parser.add_argument("--n-genes", type=int, default=250)
    parser.add_argument("--n-archetypes", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_res: list[dict[str, Any]] = []
    for trk in args.tracks:
        res = _run_track(
            track=trk,
            data_dir=Path(args.data_dir),
            feat_dir=Path(args.feat_dir),
            encoder=args.encoder,
            n_genes=args.n_genes,
            n_archetypes=args.n_archetypes,
            seeds=args.seeds,
        )
        all_res.append(res)

    (out_dir / "archetype_characterization.json").write_text(
        json.dumps(all_res, indent=2), encoding="utf-8"
    )
    tex = format_latex_archetype_table(all_res, top_n_genes=6)
    (out_dir / "archetype_markers_table.tex").write_text(tex, encoding="utf-8")

    print("\n================ ARCHETYPE BIOLOGICAL CHARACTERIZATION ================")
    for res in all_res:
        print(
            f"\n--- {res['track']} (seed={res['seed']}, train_pts={res['n_train_patients']}, "
            f"train_spots={res['n_train_qc_spots']}, mean_offdiag_cos={res['mean_offdiag_centroid_cosine']}, "
            f"cross_fold_cos={res['cross_fold_best_match_cosine_mean']} +/- {res['cross_fold_best_match_cosine_std']}) ---"
        )
        for a in res["archetypes"]:
            top_g = ", ".join(f"{m['gene']}({m['delta_z']:+.2f})" for m in a["top_markers_specificity"][:8])
            print(
                f"  A{a['archetype_id']} | spots={a['train_spot_pct']:5.1f}% ({a['train_spot_count']:5d}) | "
                f"patients={a['all_patient_presence_n']:2d}/{a['all_patient_total']:2d} ({a['all_patient_presence_pct']:5.1f}%) | "
                f"top markers: {top_g}"
            )

    print("\n================ LATEX TABLE ================")
    print(tex)
    print(f"[DONE] Saved JSON & LaTeX table to: {out_dir}")


if __name__ == "__main__":
    main()

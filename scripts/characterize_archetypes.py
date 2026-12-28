"""Fast ST-only CPU characterization of training molecular archetypes (marker genes, prevalence, stability).

Reproduces the exact seed-42 training split and k-means++ reference archetypes from
`run_hest_real_experiments.py` using ONLY the lightweight `st/{id}.h5ad` files
(no GPU, no UNI model, no large `patches/*.h5` downloads, no `.npz` embeddings required).
Automatically downloads missing `st/{id}.h5ad` files from `MahmoodLab/hest` when needed.
"""

from __future__ import annotations

import argparse
import json
import os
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
from rcst.types import PatientData, SlideData
from run_hest_real_experiments import (
    _build_ensg_to_symbol_map,
    _canonical_gene_col_map,
    _log1p_cpm,
    read_manifest,
)


def _download_missing_st_files(manifest_rows: list[dict[str, str]], data_dir: Path) -> None:
    """Download only lightweight `st/{id}.h5ad` files if missing locally."""
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    pending = [r for r in manifest_rows if not (data_dir / "st" / f"{r['id'].strip()}.h5ad").exists()]
    print(f"[ST-Only] Total slides: {len(manifest_rows)} | Cached: {len(manifest_rows) - len(pending)} | Downloading: {len(pending)}")
    for idx, row in enumerate(pending, start=1):
        sid = row["id"].strip()
        hf_hub_download(
            repo_id="MahmoodLab/hest",
            repo_type="dataset",
            filename=f"st/{sid}.h5ad",
            local_dir=str(data_dir),
            token=token,
        )
        if idx % 10 == 0 or idx == len(pending):
            print(f"  [{idx:3d}/{len(pending)}] downloaded st/{sid}.h5ad")


def load_track_patients_st_only(
    manifest_rows: list[dict[str, str]],
    data_dir: Path,
    n_top_genes: int = 250,
    train_patient_ids_for_gene_selection: set[str] | None = None,
) -> tuple[list[PatientData], list[str], dict[str, str]]:
    """Load `st/{id}.h5ad` slides directly (no `.npz` embeddings needed) matching exact gene/patient order."""
    import anndata as ad

    cached_rows: list[dict[str, str]] = []
    st_paths: list[Path] = []
    for row in manifest_rows:
        sid = row["id"].strip()
        st_p = data_dir / "st" / f"{sid}.h5ad"
        if st_p.exists():
            cached_rows.append(row)
            st_paths.append(st_p)

    if not cached_rows:
        raise RuntimeError(f"No .h5ad files found under {data_dir / 'st'}.")

    ensg_to_sym = _build_ensg_to_symbol_map(st_paths)
    if ensg_to_sym:
        print(f"[Load] Built Ensembl->HGNC symbol map with {len(ensg_to_sym)} genes.")

    valid_rows: list[dict[str, str]] = []
    col_maps: dict[str, dict[str, int]] = {}
    common_genes: set[str] | None = None
    for row in cached_rows:
        sid = row["id"].strip()
        st_p = data_dir / "st" / f"{sid}.h5ad"
        adata = ad.read_h5ad(str(st_p), backed="r")
        cmap = _canonical_gene_col_map(adata, ensg_to_sym)
        adata.file.close()
        gset = set(cmap.keys())
        new_common = gset if common_genes is None else (common_genes & gset)
        if not new_common:
            continue
        common_genes = new_common
        col_maps[sid] = cmap
        valid_rows.append(row)

    if not valid_rows or not common_genes:
        raise RuntimeError(f"No valid slides with overlapping genes under {data_dir}.")

    common_gene_list = sorted(common_genes)
    print(f"[Load] Valid slides: {len(valid_rows)}/{len(cached_rows)} | Common genes: {len(common_gene_list)}")

    # Exact leak-free variance gene selection on train_patient_ids_for_gene_selection
    gene_sum = np.zeros(len(common_gene_list), dtype=np.float64)
    gene_sq = np.zeros(len(common_gene_list), dtype=np.float64)
    n_spots_var = 0
    for row in valid_rows:
        pid = row["canonical_patient_id"].strip()
        if train_patient_ids_for_gene_selection is not None and pid not in train_patient_ids_for_gene_selection:
            continue
        sid = row["id"].strip()
        cmap = col_maps[sid]
        col_idx = [cmap[g] for g in common_gene_list]
        adata = ad.read_h5ad(str(data_dir / "st" / f"{sid}.h5ad"))
        X_raw = adata.X[:, col_idx]
        X = X_raw.toarray() if hasattr(X_raw, "toarray") else np.asarray(X_raw)
        X = _log1p_cpm(np.asarray(X, dtype=np.float64))
        gene_sum += np.sum(X, axis=0)
        gene_sq += np.sum(X**2, axis=0)
        n_spots_var += X.shape[0]

    mean_g = gene_sum / max(n_spots_var, 1)
    var_g = np.maximum(gene_sq / max(n_spots_var, 1) - mean_g**2, 0.0)
    g_keep = min(n_top_genes, len(common_gene_list))
    top_idx = np.argsort(var_g)[::-1][:g_keep]
    gene_panel = [common_gene_list[int(i)] for i in top_idx]
    print(f"[Load] Selected top {len(gene_panel)} variable genes (example markers: {gene_panel[:8]})")

    by_patient: dict[str, list[SlideData]] = {}
    role_by_patient: dict[str, str] = {}
    cohort_by_patient: dict[str, str] = {}

    for row in valid_rows:
        sid = row["id"].strip()
        pid = row["canonical_patient_id"].strip()
        cid = row["cohort_id"].strip()
        pixel_size = float(row.get("pixel_size_um_estimated") or 0.5)
        spot_diam = float(row.get("spot_diameter") or 55.0)
        pitch = float(row.get("inter_spot_dist") or 100.0)
        cmap = col_maps[sid]
        col_idx = [cmap[g] for g in gene_panel]
        adata = ad.read_h5ad(str(data_dir / "st" / f"{sid}.h5ad"))
        X_raw = adata.X[:, col_idx]
        X = X_raw.toarray() if hasattr(X_raw, "toarray") else np.asarray(X_raw)
        spot_expr = _log1p_cpm(np.asarray(X, dtype=np.float64))
        spot_coords_um = np.asarray(adata.obsm["spatial"], dtype=np.float64) * pixel_size
        qc_pass = (
            np.asarray(adata.obs["in_tissue"], dtype=bool)
            if "in_tissue" in adata.obs
            else np.ones(spot_expr.shape[0], dtype=bool)
        )
        qc_weight = np.ones(spot_expr.shape[0], dtype=np.float64)
        dummy_coords = np.zeros((1, 2), dtype=np.float64)
        slide = SlideData(
            slide_id=sid,
            patient_id=pid,
            cohort_id=cid,
            patch_coords_um=dummy_coords,
            patch_size_um=max(spot_diam, pitch * 0.8),
            patch_embeddings=np.zeros((1, 1), dtype=np.float64),
            patch_tumor_purity=np.ones(1, dtype=np.float64),
            spot_coords_um=spot_coords_um,
            spot_expression=spot_expr,
            spot_qc_pass=qc_pass,
            spot_qc_weight=qc_weight,
        )
        by_patient.setdefault(pid, []).append(slide)
        role_by_patient[pid] = row.get("role", "primary").strip()
        cohort_by_patient[pid] = cid

    patients: list[PatientData] = []
    for pid in sorted(by_patient):
        slides_sorted = sorted(by_patient[pid], key=lambda s: int(np.sum(s.spot_qc_pass)), reverse=True)
        patients.append(
            PatientData(
                patient_id=pid,
                cohort_id=cohort_by_patient[pid],
                slides=slides_sorted,
            )
        )
    print(f"[Load] Assembled {len(patients)} unique canonical patients.")
    return patients, gene_panel, role_by_patient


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

    tr_counts = np.zeros(A, dtype=np.int64)
    for p in train_patients:
        for s in p.slides:
            qc_expr = s.spot_expression[s.spot_qc_pass]
            if qc_expr.shape[0] > 0:
                lbl = arch_model.predict_hard_labels(qc_expr)
                tr_counts += np.bincount(lbl, minlength=A)
    total_tr_spots = int(np.sum(tr_counts))

    all_pres_counts = np.zeros(A, dtype=np.int64)
    for p in all_patients:
        for a in _patient_present_archetypes(p, arch_model, cfg):
            all_pres_counts[a] += 1

    eval_pres_counts = np.zeros(A, dtype=np.int64)
    for p in eval_patients:
        for a in _patient_present_archetypes(p, arch_model, cfg):
            eval_pres_counts[a] += 1

    c_norm = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    cos_mat = c_norm @ c_norm.T
    off_diag = cos_mat[~np.eye(A, dtype=bool)]
    mean_offdiag_cos = float(np.mean(off_diag)) if off_diag.size else 0.0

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
    n_genes: int,
    n_archetypes: int,
    seeds: list[int],
    download_st: bool,
) -> dict[str, Any]:
    manifest_path = (
        ROOT / "manifests" / "kidney_ccrcc_visium.csv"
        if track == "ccrcc"
        else ROOT / "manifests" / "breast_idc_multicohort.csv"
    )
    rows = read_manifest(manifest_path)
    t_data_dir = data_dir / track

    if download_st:
        _download_missing_st_files(rows, t_data_dir)

    all_pids = sorted({r["canonical_patient_id"].strip() for r in rows})
    rng0 = np.random.default_rng(seeds[0])
    perm0 = list(rng0.permutation(all_pids))
    n_tr0 = max(2, int(round(0.45 * len(perm0))))
    train_ids_init = set(perm0[:n_tr0])

    patients, gene_panel, role_by_patient = load_track_patients_st_only(
        manifest_rows=rows,
        data_dir=t_data_dir,
        n_top_genes=n_genes,
        train_patient_ids_for_gene_selection=train_ids_init,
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
    parser = argparse.ArgumentParser(description="ST-only characterization of training k-means molecular archetypes.")
    parser.add_argument("--tracks", nargs="+", choices=["ccrcc", "idc"], default=["ccrcc", "idc"])
    parser.add_argument("--data-dir", type=str, default="data/hest_cache")
    parser.add_argument("--output-dir", type=str, default="outputs/archetype_char")
    parser.add_argument("--n-genes", type=int, default=250)
    parser.add_argument("--n-archetypes", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--no-download", action="store_true", help="Do not download missing st/*.h5ad files.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_res: list[dict[str, Any]] = []
    for trk in args.tracks:
        res = _run_track(
            track=trk,
            data_dir=Path(args.data_dir),
            n_genes=args.n_genes,
            n_archetypes=args.n_archetypes,
            seeds=args.seeds,
            download_st=not args.no_download,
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

"""Fast ST-only CPU verification for:
  1. Residual-loss distribution at B_max and budget-exhaustion abstention verification (Remark 1),
  2. Formal MSigDB Hallmark Over-Representation Analysis (Fisher/hypergeometric + BH-FDR)
     across the full cohort common transcriptome for all A=6 training archetypes (Remark 4).

Uses ONLY cached `st/{id}.h5ad` files (e.g., `/kaggle/working/hest_st_only`), requiring no GPU
and no UNI embeddings.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from rcst.adaptive_pipeline import (
    _select_farthest_point_spatial,
    _select_random_spacing_feasible,
)
from rcst.noisy_or import (
    AdaptiveCoreConfig,
    build_cores_and_ground_truth,
    missed_archetype_loss,
    run_st_oracle_greedy,
)
from rcst.rarity import fit_reference_archetypes
from rcst.rcps import (
    hoeffding_bentkus_pvalue,
    min_n_cal_hoeffding_bentkus,
)
from rcst.types import PatientData
from characterize_archetypes import (
    _download_missing_st_files,
    load_track_patients_st_only,
)
from run_hest_real_experiments import (
    _build_ensg_to_symbol_map,
    _canonical_gene_col_map,
    _log1p_cpm,
    read_manifest,
)


# ---------------------------------------------------------------------------
# 1. Exact hypergeometric / Fisher ORA + BH-FDR against MSigDB Hallmark
# ---------------------------------------------------------------------------

ENRICHR_HALLMARK_URL = (
    "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020"
)


def fetch_msigdb_hallmark_gmt(cache_path: Path) -> dict[str, set[str]]:
    """Fetch official MSigDB_Hallmark_2020 (50 gene sets) from Enrichr and cache locally."""
    if cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(
            ENRICHR_HALLMARK_URL,
            headers={"User-Agent": "Mozilla/5.0 (rcst-archetype-ora)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")

    gene_sets: dict[str, set[str]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) < 3:
            continue
        name = parts[0]
        # Enrichr GMT format: name \t description(optional/empty) \t gene1 \t gene2 ...
        genes = {g.split(",")[0].strip().upper() for g in parts[1:] if g.strip()}
        if genes:
            gene_sets[name] = genes
    return gene_sets


def _hypergeom_sf_exact(k_overlap: int, bg_size: int, pathway_size: int, query_size: int) -> float:
    """Exact upper-tail hypergeometric p-value P(X >= k_overlap), scipy-backed with math.comb fallback."""
    if k_overlap <= 0:
        return 1.0
    try:
        from scipy.stats import hypergeom

        return float(hypergeom.sf(k_overlap - 1, bg_size, pathway_size, query_size))
    except ImportError:
        import math

        denom = math.comb(bg_size, query_size)
        if denom == 0:
            return 1.0
        k_max = min(pathway_size, query_size)
        num = sum(
            math.comb(pathway_size, j) * math.comb(bg_size - pathway_size, query_size - j)
            for j in range(k_overlap, k_max + 1)
        )
        return float(num / denom)


def _bh_fdr(pvals: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = int(order[rank_idx])
        rank = rank_idx + 1
        val = min(prev, float(pvals[i]) * m / rank)
        q[i] = val
        prev = val
    return [float(x) for x in np.clip(q, 0.0, 1.0)]


def run_ora_for_query(
    query_genes: set[str],
    background_genes: set[str],
    gene_sets: dict[str, set[str]],
) -> list[dict[str, Any]]:
    """Run exact one-sided hypergeometric ORA + BH-FDR across all gene sets."""
    bg = background_genes
    M = len(bg)
    q_in_bg = query_genes & bg
    N = len(q_in_bg)
    if M == 0 or N == 0:
        return []

    rows: list[dict[str, Any]] = []
    for pname, gset in sorted(gene_sets.items()):
        p_in_bg = gset & bg
        n = len(p_in_bg)
        if n == 0:
            continue
        ov = sorted(q_in_bg & p_in_bg)
        k = len(ov)
        pval = _hypergeom_sf_exact(k, M, n, N)
        # Haldane-Anscombe odds ratio
        a, b = k + 0.5, (N - k) + 0.5
        c, d = (n - k) + 0.5, (M - n - N + k) + 0.5
        odds = (a * d) / max(b * c, 1e-12)
        rows.append(
            {
                "pathway": pname,
                "overlap_k": k,
                "pathway_in_bg": n,
                "query_n": N,
                "bg_n": M,
                "odds_ratio": round(float(odds), 2),
                "p_value": float(pval),
                "overlap_genes": ov[:10],
            }
        )

    qvals = _bh_fdr([r["p_value"] for r in rows])
    for r, qv in zip(rows, qvals):
        r["fdr_q"] = float(qv)
    rows.sort(key=lambda r: (r["fdr_q"], r["p_value"], -r["overlap_k"]))
    return rows


def compute_full_transcriptome_archetype_ora(
    track: str,
    manifest_rows: list[dict[str, str]],
    t_data_dir: Path,
    train_patients: Sequence[PatientData],
    arch_model: Any,
    gene_sets: dict[str, set[str]],
    top_n_query: int = 100,
) -> dict[str, Any]:
    """Compute one-vs-rest standardized DE across ALL common genes for each training archetype, then run ORA."""
    import anndata as ad

    train_pids = {p.patient_id for p in train_patients}
    st_paths = [t_data_dir / "st" / f"{r['id'].strip()}.h5ad" for r in manifest_rows if (t_data_dir / "st" / f"{r['id'].strip()}.h5ad").exists()]
    ensg_to_sym = _build_ensg_to_symbol_map(st_paths)

    # Intersect common genes across all cached slides (exact match to main pipeline)
    col_maps: dict[str, dict[str, int]] = {}
    common_genes: set[str] | None = None
    for r in manifest_rows:
        sid = r["id"].strip()
        st_p = t_data_dir / "st" / f"{sid}.h5ad"
        if not st_p.exists():
            continue
        adata = ad.read_h5ad(str(st_p), backed="r")
        cmap = _canonical_gene_col_map(adata, ensg_to_sym)
        adata.file.close()
        gset = set(cmap.keys())
        new_c = gset if common_genes is None else (common_genes & gset)
        if not new_c:
            continue
        common_genes = new_c
        col_maps[sid] = cmap

    assert common_genes is not None
    common_list = sorted(common_genes)
    G_all = len(common_list)
    A = arch_model.n_archetypes

    # Map slide_id -> hard archetype labels on QC spots from the exact 250-gene ArchetypeModel
    slide_labels: dict[str, np.ndarray] = {}
    for p in train_patients:
        for s in p.slides:
            qc_expr = s.spot_expression[s.spot_qc_pass]
            slide_labels[s.slide_id] = arch_model.predict_hard_labels(qc_expr)

    # Accumulate per-archetype and global sums / squared sums across ALL G_all genes on training QC spots
    cls_sum = np.zeros((A, G_all), dtype=np.float64)
    cls_cnt = np.zeros(A, dtype=np.int64)
    tot_sum = np.zeros(G_all, dtype=np.float64)
    tot_sq = np.zeros(G_all, dtype=np.float64)
    tot_cnt = 0

    for r in manifest_rows:
        pid = r["canonical_patient_id"].strip()
        sid = r["id"].strip()
        if pid not in train_pids or sid not in slide_labels or sid not in col_maps:
            continue
        adata = ad.read_h5ad(str(t_data_dir / "st" / f"{sid}.h5ad"))
        qc_pass = (
            np.asarray(adata.obs["in_tissue"], dtype=bool)
            if "in_tissue" in adata.obs
            else np.ones(adata.shape[0], dtype=bool)
        )
        cmap = col_maps[sid]
        col_idx = [cmap[g] for g in common_list]
        X_raw = adata.X[qc_pass][:, col_idx]
        X = X_raw.toarray() if hasattr(X_raw, "toarray") else np.asarray(X_raw)
        X = _log1p_cpm(np.asarray(X, dtype=np.float64))
        lbl = slide_labels[sid]
        if lbl.shape[0] != X.shape[0]:
            continue

        tot_sum += np.sum(X, axis=0)
        tot_sq += np.sum(X**2, axis=0)
        tot_cnt += X.shape[0]
        for a in range(A):
            m = lbl == a
            if np.any(m):
                cls_sum[a] += np.sum(X[m], axis=0)
                cls_cnt[a] += int(np.sum(m))

    g_mean = tot_sum / max(tot_cnt, 1)
    g_std = np.sqrt(np.maximum(tot_sq / max(tot_cnt, 1) - g_mean**2, 1e-12))

    # Standardized per-archetype mean expression (A, G_all)
    z_means = np.zeros((A, G_all), dtype=np.float64)
    for a in range(A):
        if cls_cnt[a] > 0:
            z_means[a] = (cls_sum[a] / cls_cnt[a] - g_mean) / g_std

    bg_set = set(common_list)
    per_arch: list[dict[str, Any]] = []
    for a in range(A):
        other = np.arange(A) != a
        delta_z = z_means[a] - np.mean(z_means[other], axis=0)
        top_idx = np.argsort(delta_z)[::-1][:top_n_query]
        query = {common_list[int(j)] for j in top_idx if delta_z[int(j)] > 0.0}
        ora = run_ora_for_query(query, bg_set, gene_sets)
        sig = [row for row in ora if row["fdr_q"] < 0.05]
        per_arch.append(
            {
                "archetype_id": a + 1,
                "n_query_genes": len(query),
                "n_sig_fdr05": len(sig),
                "top_3_pathways": ora[:3],
            }
        )

    return {
        "track": track,
        "background_genes": G_all,
        "top_n_query": top_n_query,
        "library": "MSigDB_Hallmark_2020",
        "archetypes": per_arch,
    }


# ---------------------------------------------------------------------------
# 2. Residual-loss distribution at B_max & budget-exhaustion abstention check
# ---------------------------------------------------------------------------

def _build_st_only_geom(patient: PatientData, arch_model: Any, cfg: AdaptiveCoreConfig):
    """Build CoreGeometryAndTruth directly on ST spot coordinates (patch_coords = spot_coords)."""
    s = patient.primary_slide
    qc_mask = s.spot_qc_pass
    qc_coords = s.spot_coords_um[qc_mask]
    # Replace dummy 1-patch placeholder with QC spot locations so eligible cores match real tissue grid
    from dataclasses import replace

    s_geom = replace(
        s,
        patch_coords_um=qc_coords,
        patch_embeddings=np.zeros((qc_coords.shape[0], 1), dtype=np.float64),
        patch_tumor_purity=np.full(qc_coords.shape[0], 0.85, dtype=np.float64),
    )
    nu_u = np.ones(qc_coords.shape[0], dtype=np.float64)
    return build_cores_and_ground_truth(s_geom, arch_model, nu_u, cfg)


def evaluate_residual_loss_and_abstention(
    track_label: str,
    pool: Sequence[PatientData],
    frac_tr: float,
    frac_cal: float,
    seeds: Sequence[int],
    n_resplits_per_fold: int = 100,
) -> list[dict[str, Any]]:
    """Measure residual loss L_i(S_{i,K_i}) at B_max and CRC/HB abstention across budget truncations."""
    results: list[dict[str, Any]] = []
    regimes = [
        (1, 0.20, 8),
        (3, 0.20, 8),
        (3, 0.10, 8),
        (1, 0.20, 2),
        (1, 0.20, 1),
    ]

    for tau_cap, alpha, b_max in regimes:
        cfg = AdaptiveCoreConfig(
            core_radius_um=500.0,
            grid_stride_um=250.0,
            separation_margin_um=0.0,
            tau_purity=0.30,
            tau_coverage=0.50,
            b_max=b_max,
            n_archetypes=6,
            capture_min_spots=tau_cap,
            alpha=alpha,
            delta=0.10,
        )

        for method_name in ("ST-Oracle", "Farthest-point", "Random feasible"):
            heldout_res_losses: list[float] = []
            crc_abstain = 0
            crc_cert_risks: list[float] = []
            crc_joint_valid = 0
            hb_abstain = 0
            hb_cert_risks: list[float] = []
            hb_joint_valid = 0
            total_draws = 0

            for sd in seeds:
                rng = np.random.default_rng(sd)
                perm = [pool[int(i)] for i in rng.permutation(len(pool))]
                n_tr = max(2, int(round(frac_tr * len(perm))))
                tr_p = perm[:n_tr]
                heldout_p = perm[n_tr:]
                n_cal = max(2, int(round(frac_cal * len(perm))))
                n_cal = min(n_cal, len(heldout_p) - 1)

                arch_model = fit_reference_archetypes(tr_p, n_archetypes=6, seed=sd)

                # Compute exact residual loss at theta=1 (full feasible sequence up to B_max) for every held-out patient
                ho_losses = np.zeros(len(heldout_p), dtype=np.float64)
                for idx_p, p in enumerate(heldout_p):
                    geom = _build_st_only_geom(p, arch_model, cfg)
                    if method_name == "ST-Oracle":
                        sel = run_st_oracle_greedy(geom, cfg)
                    elif method_name == "Farthest-point":
                        sel = _select_farthest_point_spatial(geom, cfg.b_max)
                    else:
                        sel = _select_random_spacing_feasible(geom, cfg.b_max, seed=sd + 17 * idx_p)
                    res_l = float(missed_archetype_loss(geom, sel, cfg.capture_min_spots))
                    ho_losses[idx_p] = res_l
                    heldout_res_losses.append(res_l)

                # 100 random cal/test re-splits per fold checking exact theta=1 certification / abstention
                rng_rs = np.random.default_rng(sd * 1000 + b_max * 10 + tau_cap)
                n_hb_min = min_n_cal_hoeffding_bentkus(alpha, 0.10)
                for _ in range(n_resplits_per_fold):
                    total_draws += 1
                    idx_perm = rng_rs.permutation(len(heldout_p))
                    cal_l = ho_losses[idx_perm[:n_cal]]
                    te_l = ho_losses[idx_perm[n_cal:]]
                    mean_te = float(np.mean(te_l))

                    # Marginal CRC at theta=1 (B_max)
                    crc_ub = (1.0 + float(np.sum(cal_l))) / float(n_cal + 1)
                    if crc_ub <= alpha + 1e-12:
                        crc_cert_risks.append(mean_te)
                        if mean_te <= alpha + 1e-12:
                            crc_joint_valid += 1
                    else:
                        crc_abstain += 1
                        crc_joint_valid += 1  # abstention protects joint validity

                    # Hoeffding-Bentkus RCPS at theta=1 (B_max)
                    if n_cal >= n_hb_min:
                        pval = hoeffding_bentkus_pvalue(float(np.mean(cal_l)), n_cal, alpha)
                        if pval <= 0.10 + 1e-12:
                            hb_cert_risks.append(mean_te)
                            if mean_te <= alpha + 1e-12:
                                hb_joint_valid += 1
                        else:
                            hb_abstain += 1
                            hb_joint_valid += 1
                    else:
                        hb_abstain += 1
                        hb_joint_valid += 1

            arr = np.asarray(heldout_res_losses, dtype=np.float64)
            results.append(
                {
                    "track": track_label,
                    "tau_cap": tau_cap,
                    "alpha": alpha,
                    "b_max": b_max,
                    "method": method_name,
                    "frac_nonzero_residual": round(float(np.mean(arr > 1e-12)), 3),
                    "mean_residual_loss": round(float(np.mean(arr)), 3),
                    "max_residual_loss": round(float(np.max(arr)), 3),
                    "crc_abstain_rate": round(crc_abstain / max(total_draws, 1), 3),
                    "crc_cert_mean_risk": round(float(np.mean(crc_cert_risks)), 3) if crc_cert_risks else None,
                    "hb_abstain_rate": round(hb_abstain / max(total_draws, 1), 3),
                    "hb_cert_mean_risk": round(float(np.mean(hb_cert_risks)), 3) if hb_cert_risks else None,
                    "hb_joint_valid_rate": round(hb_joint_valid / max(total_draws, 1), 3),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Final ST-only verification: MSigDB Hallmark ORA + residual-loss audit.")
    parser.add_argument("--tracks", nargs="+", choices=["ccrcc", "idc"], default=["ccrcc", "idc"])
    parser.add_argument("--data-dir", type=str, default="data/hest_st_only")
    parser.add_argument("--output-dir", type=str, default="outputs/final_verification")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--top-n-query", type=int, default=100)
    parser.add_argument("--skip-ora", action="store_true", help="Skip MSigDB Hallmark ORA and run residual-loss audit only.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gene_sets = {} if args.skip_ora else fetch_msigdb_hallmark_gmt(out_dir / "MSigDB_Hallmark_2020.gmt")
    if not args.skip_ora:
        print(f"[ORA] Loaded {len(gene_sets)} official MSigDB_Hallmark_2020 gene sets.")

    ora_all: list[dict[str, Any]] = []
    res_all: list[dict[str, Any]] = []

    for trk in args.tracks:
        manifest_path = (
            ROOT / "manifests" / "kidney_ccrcc_visium.csv"
            if trk == "ccrcc"
            else ROOT / "manifests" / "breast_idc_multicohort.csv"
        )
        rows = read_manifest(manifest_path)
        t_data_dir = Path(args.data_dir) / trk
        _download_missing_st_files(rows, t_data_dir)

        all_pids = sorted({r["canonical_patient_id"].strip() for r in rows})
        rng0 = np.random.default_rng(args.seeds[0])
        perm0 = list(rng0.permutation(all_pids))
        train_ids_init = set(perm0[: max(2, int(round(0.45 * len(perm0))))])

        patients, gene_panel, role_by_patient = load_track_patients_st_only(
            manifest_rows=rows,
            data_dir=t_data_dir,
            n_top_genes=250,
            train_patient_ids_for_gene_selection=train_ids_init,
        )

        if trk == "ccrcc":
            pool = patients
            frac_tr, frac_cal, label = 0.42, 0.33, "Kidney ccRCC"
        else:
            pool = [p for p in patients if role_by_patient.get(p.patient_id) != "external_visium_validation"]
            frac_tr, frac_cal, label = 0.40, 0.35, "Breast IDC"

        # Seed-42 training split & exact 250-gene ArchetypeModel
        rng42 = np.random.default_rng(args.seeds[0])
        perm42 = [pool[int(i)] for i in rng42.permutation(len(pool))]
        tr42 = perm42[: max(2, int(round(frac_tr * len(perm42))))]
        arch42 = fit_reference_archetypes(tr42, n_archetypes=6, seed=args.seeds[0])

        if not args.skip_ora:
            ora_res = compute_full_transcriptome_archetype_ora(
                track=label,
                manifest_rows=rows,
                t_data_dir=t_data_dir,
                train_patients=tr42,
                arch_model=arch42,
                gene_sets=gene_sets,
                top_n_query=args.top_n_query,
            )
            ora_all.append(ora_res)

        res_rows = evaluate_residual_loss_and_abstention(
            track_label=label,
            pool=pool,
            frac_tr=frac_tr,
            frac_cal=frac_cal,
            seeds=args.seeds,
            n_resplits_per_fold=100,
        )
        res_all.extend(res_rows)

    (out_dir / "msigdb_hallmark_ora.json").write_text(json.dumps(ora_all, indent=2), encoding="utf-8")
    (out_dir / "residual_loss_audit.json").write_text(json.dumps(res_all, indent=2), encoding="utf-8")

    print("\n================ MSIGDB HALLMARK ORA (FULL TRANSCRIPTOME) ================")
    for o in ora_all:
        print(f"\n--- {o['track']} (bg={o['background_genes']} genes, top-{o['top_n_query']} query) ---")
        for a in o["archetypes"]:
            top_s = " | ".join(
                f"{p['pathway']} ({p['overlap_k']}/{p['pathway_in_bg']}, OR={p['odds_ratio']}, q={p['fdr_q']:.2e})"
                for p in a["top_3_pathways"]
            )
            print(f"  A{a['archetype_id']} (sig<0.05={a['n_sig_fdr05']:2d}): {top_s}")

    print("\n================ RESIDUAL LOSS & BUDGET-EXHAUSTION AUDIT ================")
    for r in res_all:
        print(
            f"{r['track']:12s} | tau={r['tau_cap']} alpha={r['alpha']:.2f} Bmax={r['b_max']} | {r['method']:15s} | "
            f"P(L>0)={r['frac_nonzero_residual']:.3f} meanL={r['mean_residual_loss']:.3f} maxL={r['max_residual_loss']:.3f} | "
            f"CRC_abs={r['crc_abstain_rate']:.3f} certR={r['crc_cert_mean_risk']} | "
            f"HB_abs={r['hb_abstain_rate']:.3f} certR={r['hb_cert_mean_risk']} jointOK={r['hb_joint_valid_rate']:.3f}"
        )

    print(f"\n[DONE] Saved verification reports to: {out_dir}")


if __name__ == "__main__":
    main()

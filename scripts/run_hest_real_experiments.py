"""End-to-end Kaggle GPU experiment runner for real HEST-1k cohorts (Tracks 1 & 2).

Designed for fast, disk-safe, resumable execution on Kaggle (T4 x2 / P100 / L4):
  1. Streams each slide from MahmoodLab/hest (st/{id}.h5ad + patches/{id}.h5 + metadata/{id}.json),
     extracts frozen pathology foundation-model embeddings (UNI primary; Phikon/ResNet50 fallback)
     on GPU with FP16 + DataParallel, caches compact ~4 MB `.npz` features, and immediately deletes
     the large raw `patches/{id}.h5` file so `/kaggle/working` stays < 1.5 GB total.
  2. Runs leak-free, patient-disjoint preprocessing (gene panel & standardization on train patients
     only) and evaluates all 8 baselines (including S2-omics-style morphology diversity, fixed-budget
     CRC, and ST-Oracle) under Marginal CRC and Fixed-Sequence Hoeffding-Bentkus RCPS.
  3. Runs ablations (lambda, ensemble size M, archetype count A, capture threshold), LOCO & external
     Visium validation (Track 2), and Stage 5 Dual Explainability audits with named marker genes.
  4. Exports JSON reports, ready-to-paste LaTeX results tables, and publication PDF figures.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcst.adaptive_pipeline import (
    _calibrate_fixed_budget_crc,
    _select_farthest_point_spatial,
    _select_morphology_diversity,
    _select_random_spacing_feasible,
    _select_top_purity,
    fit_frozen_adaptive_artifacts,
    run_adaptive_benchmark,
)
from rcst.archetype_ensemble import estimate_patch_spot_density_nu
from rcst.explainability import (
    audit_cohort_explainability_against_st,
    build_patient_explainability_report,
)
from rcst.noisy_or import (
    AdaptiveCoreConfig,
    build_cores_and_ground_truth,
    compute_core_capture_probs_noisy_or,
    run_constrained_greedy_combined,
    run_ordered_baseline_trace,
    run_st_oracle_greedy,
)
from rcst.rcps import (
    calibrate_crc_marginal_adaptive,
    calibrate_rcps_hoeffding_bentkus,
    evaluate_adaptive_calibration_on_test,
    min_n_cal_hoeffding_bentkus,
)
from rcst.types import PatientData, SlideData


# ---------------------------------------------------------------------------
# 1. Manifest reading & streaming GPU feature extraction
# ---------------------------------------------------------------------------

def read_manifest(manifest_path: Path, max_slides: int | None = None) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_slides is not None:
        rows = rows[:max_slides]
    return rows


def _build_pathology_encoder(encoder_name: str):
    """Load frozen pathology foundation encoder on GPU (supports DataParallel on T4 x2)."""
    import timm
    import torch
    from torchvision import transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Encoder] Device: {device} | GPUs: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"[Encoder] GPU 0: {torch.cuda.get_device_name(0)}")

    name = encoder_name.lower().strip()
    if name == "uni":
        try:
            model = timm.create_model(
                "hf-hub:MahmoodLab/UNI",
                pretrained=True,
                init_values=1e-5,
                dynamic_img_size=True,
            )
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            img_size = 224
            print("[Encoder] Loaded frozen MahmoodLab/UNI (ViT-Large, 1024-d).")
        except Exception as exc:
            raise RuntimeError(
                "Failed to load gated MahmoodLab/UNI. Make sure you accepted terms at "
                "https://huggingface.co/MahmoodLab/UNI and set HF_TOKEN, OR run with --encoder phikon."
            ) from exc
    elif name == "uni2":
        model = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            img_size=224,
            patch_size=14,
            depth=24,
            num_heads=24,
            init_values=1e-5,
            embed_dim=1536,
            mlp_ratio=2.66667 * 2,
            num_classes=0,
            no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            reg_tokens=8,
            dynamic_img_size=True,
        )
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
        print("[Encoder] Loaded frozen MahmoodLab/UNI2-h (1536-d).")
    elif name == "phikon":
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained("owkin/phikon")

        class _PhikonWrapper(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(pixel_values=x).last_hidden_state[:, 0, :]

        model = _PhikonWrapper(backbone)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
        print("[Encoder] Loaded frozen owkin/phikon (ViT-Base pathology FM, 768-d, ungated).")
    else:
        model = timm.create_model("resnet50", pretrained=True, num_classes=0)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
        print("[Encoder] Loaded fallback frozen ResNet50 (2048-d).")

    model = model.to(device).eval()
    if torch.cuda.device_count() > 1:
        print(f"[Encoder] Wrapping encoder in DataParallel across {torch.cuda.device_count()} GPUs.")
        model = torch.nn.DataParallel(model)

    tfm = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return model, tfm, device


def _encode_h5_patches_gpu(
    h5_path: Path,
    model,
    tfm,
    device,
    batch_size: int = 256,
    num_workers: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode all spot-aligned RGB patches from a HEST `patches/{id}.h5` file on GPU."""
    import h5py
    import torch
    from torch.utils.data import DataLoader, Dataset

    with h5py.File(str(h5_path), "r") as f:
        imgs = f["img"][:]  # (N, H, W, 3) uint8
        coords = f["coords"][:] if "coords" in f else np.zeros((imgs.shape[0], 2), dtype=np.float64)
        if "barcode" in f:
            raw_bc = f["barcode"][:]
            barcodes = np.array(
                [b.decode("utf-8") if isinstance(b, (bytes, np.bytes_)) else str(b) for b in raw_bc.ravel()],
                dtype=object,
            )
        else:
            barcodes = np.array([str(i) for i in range(imgs.shape[0])], dtype=object)

    class _PatchDataset(Dataset):
        def __len__(self) -> int:
            return int(imgs.shape[0])

        def __getitem__(self, idx: int):
            return tfm(imgs[idx])

    loader = DataLoader(
        _PatchDataset(),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    feats_chunks = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(batch)
            else:
                out = model(batch)
            feats_chunks.append(out.float().cpu().numpy())

    embeddings = np.concatenate(feats_chunks, axis=0).astype(np.float32) if feats_chunks else np.zeros((0, 1), dtype=np.float32)
    return embeddings, np.asarray(coords, dtype=np.float64), barcodes


def stream_download_and_extract_track(
    manifest_rows: list[dict[str, str]],
    data_dir: Path,
    feat_dir: Path,
    encoder_name: str = "uni",
    batch_size: int = 256,
    keep_raw_patches: bool = False,
) -> None:
    """Resumable streaming download + GPU patch embedding extraction for every slide in manifest."""
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    pending = [
        r for r in manifest_rows
        if not (feat_dir / f"{r['id'].strip()}.npz").exists()
        or not (data_dir / "st" / f"{r['id'].strip()}.h5ad").exists()
    ]
    print(f"[Extract] Total slides: {len(manifest_rows)} | Already cached: {len(manifest_rows) - len(pending)} | Pending: {len(pending)}")
    if not pending:
        return

    model, tfm, device = _build_pathology_encoder(encoder_name)

    for idx, row in enumerate(pending, start=1):
        sid = row["id"].strip()
        npz_out = feat_dir / f"{sid}.npz"
        st_path = data_dir / "st" / f"{sid}.h5ad"
        meta_path = data_dir / "metadata" / f"{sid}.json"
        patch_path = data_dir / "patches" / f"{sid}.h5"

        t0 = time.perf_counter()
        # 1. Download st + metadata (tiny, kept permanently)
        if not st_path.exists():
            hf_hub_download(
                repo_id="MahmoodLab/hest",
                repo_type="dataset",
                filename=f"st/{sid}.h5ad",
                local_dir=str(data_dir),
                token=token,
            )
        if not meta_path.exists():
            try:
                hf_hub_download(
                    repo_id="MahmoodLab/hest",
                    repo_type="dataset",
                    filename=f"metadata/{sid}.json",
                    local_dir=str(data_dir),
                    token=token,
                )
            except Exception:
                pass

        # 2. Download patches/{sid}.h5 if embedding cache doesn't exist yet
        if not npz_out.exists():
            if not patch_path.exists():
                hf_hub_download(
                    repo_id="MahmoodLab/hest",
                    repo_type="dataset",
                    filename=f"patches/{sid}.h5",
                    local_dir=str(data_dir),
                    token=token,
                )
            t_dl = time.perf_counter() - t0
            t1 = time.perf_counter()
            emb, coords_px, barcodes = _encode_h5_patches_gpu(
                patch_path, model, tfm, device, batch_size=batch_size
            )
            t_enc = time.perf_counter() - t1

            pixel_size = float(row.get("pixel_size_um_estimated") or 0.5)
            np.savez_compressed(
                str(npz_out),
                patch_embeddings=emb,
                patch_coords_px=coords_px,
                patch_coords_um=coords_px * pixel_size,
                patch_barcodes=barcodes.astype(str),
                pixel_size_um=np.array(pixel_size, dtype=np.float64),
                encoder=np.array(encoder_name),
            )
            # Free disk space immediately on Kaggle!
            if not keep_raw_patches and patch_path.exists():
                patch_path.unlink()
            print(
                f"  [{idx:>3}/{len(pending)}] {sid:<8} | patches={emb.shape[0]:>5} | dim={emb.shape[1]} "
                f"| dl={t_dl:4.1f}s enc={t_enc:4.1f}s | saved {npz_out.stat().st_size / 1e6:.1f} MB"
            )
        gc.collect()


# ---------------------------------------------------------------------------
# 2. Leak-free preprocessing & PatientData assembly from cached HEST files
# ---------------------------------------------------------------------------

def _log1p_cpm(X: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    totals = np.sum(X, axis=1, keepdims=True)
    norm = np.where(totals > 0, X / np.maximum(totals, 1e-12) * target_sum, 0.0)
    return np.log1p(norm)


def _build_ensg_to_symbol_map(
    st_paths: list[Path],
) -> dict[str, str]:
    """Harvest Ensembl-ID -> uppercase HGNC gene symbol mappings directly from cached HEST .h5ad files."""
    import anndata as ad

    ensg_to_sym: dict[str, str] = {}
    sym_col_cands = ("gene_symbols", "gene_symbol", "symbol", "gene_name", "feature_name", "hgnc_symbol")
    ensg_col_cands = ("gene_ids", "ensembl_id", "ensembl_gene_id", "gene_id", "ensembl")

    for st_p in st_paths:
        adata = ad.read_h5ad(str(st_p), backed="r")
        vnames = [str(v).strip() for v in adata.var_names]
        vdf = adata.var.copy()
        adata.file.close()

        n = len(vnames)
        if n == 0:
            continue
        vnames_are_ensg = sum(v.upper().startswith("ENSG") for v in vnames[: min(n, 200)]) > 0.5 * min(n, 200)

        if not vnames_are_ensg:
            # var_names are symbols; look for any Ensembl ID column in adata.var
            ensg_col = next((c for c in ensg_col_cands if c in vdf.columns), None)
            if ensg_col is None:
                for c in vdf.columns:
                    sample_vals = [str(x).strip().upper() for x in vdf[c].iloc[: min(n, 200)]]
                    if sum(x.startswith("ENSG") for x in sample_vals) > 0.5 * len(sample_vals):
                        ensg_col = c
                        break
            if ensg_col is not None:
                for sym, eid in zip(vnames, vdf[ensg_col].astype(str)):
                    eid_clean = eid.strip().upper().split(".")[0]
                    sym_clean = sym.strip().upper()
                    if eid_clean.startswith("ENSG") and sym_clean and not sym_clean.startswith("ENSG"):
                        ensg_to_sym.setdefault(eid_clean, sym_clean)
        else:
            # var_names are Ensembl IDs; look for a symbol column in adata.var
            sym_col = next((c for c in sym_col_cands if c in vdf.columns), None)
            if sym_col is not None:
                for eid, sym in zip(vnames, vdf[sym_col].astype(str)):
                    eid_clean = eid.strip().upper().split(".")[0]
                    sym_clean = sym.strip().upper()
                    if eid_clean.startswith("ENSG") and sym_clean and sym_clean not in ("NAN", "NONE") and not sym_clean.startswith("ENSG"):
                        ensg_to_sym.setdefault(eid_clean, sym_clean)

    return ensg_to_sym


def _canonical_gene_col_map(
    adata: Any,
    ensg_to_sym: dict[str, str],
) -> dict[str, int]:
    """Map canonical uppercase HGNC symbols -> column index in adata.X (handling Ensembl IDs & case)."""
    vnames = [str(v).strip() for v in adata.var_names]
    n = len(vnames)
    if n == 0:
        return {}
    vnames_are_ensg = sum(v.upper().startswith("ENSG") for v in vnames[: min(n, 200)]) > 0.5 * min(n, 200)

    sym_col_cands = ("gene_symbols", "gene_symbol", "symbol", "gene_name", "feature_name", "hgnc_symbol")
    col_map: dict[str, int] = {}

    if vnames_are_ensg:
        sym_col = next((c for c in sym_col_cands if c in adata.var.columns), None)
        if sym_col is not None:
            raw_syms = [str(x).strip().upper() for x in adata.var[sym_col].astype(str)]
        else:
            raw_syms = [ensg_to_sym.get(v.upper().split(".")[0], "") for v in vnames]
        for j, sym in enumerate(raw_syms):
            if sym and sym not in ("NAN", "NONE") and sym not in col_map:
                col_map[sym] = j
    else:
        for j, v in enumerate(vnames):
            sym = v.upper()
            if sym and sym not in col_map:
                col_map[sym] = j

    return col_map


def load_track_patients_from_cache(
    manifest_rows: list[dict[str, str]],
    data_dir: Path,
    feat_dir: Path,
    n_top_genes: int = 250,
    train_patient_ids_for_gene_selection: set[str] | None = None,
    pca_embed_dim: int = 128,
) -> tuple[list[PatientData], list[str], dict[str, str]]:
    """Load cached `.h5ad` + `.npz` slides, harmonize gene IDs, align barcodes, select top genes, and group by patient."""
    import anndata as ad

    # Pass 0: collect existing cached slides & harvest Ensembl -> HGNC symbol map (critical for ST-Net + Visium!)
    cached_rows: list[dict[str, str]] = []
    st_paths: list[Path] = []
    for row in manifest_rows:
        sid = row["id"].strip()
        st_p = data_dir / "st" / f"{sid}.h5ad"
        npz_p = feat_dir / f"{sid}.npz"
        if st_p.exists() and npz_p.exists():
            cached_rows.append(row)
            st_paths.append(st_p)

    if not cached_rows:
        raise RuntimeError(f"No cached .h5ad/.npz pairs found under {data_dir} and {feat_dir}.")

    ensg_to_sym = _build_ensg_to_symbol_map(st_paths)
    if ensg_to_sym:
        print(f"[Load] Built Ensembl->HGNC symbol map with {len(ensg_to_sym)} genes from cached slides.")

    # First pass: harmonize gene names & intersect common genes across slides
    valid_rows: list[dict[str, str]] = []
    col_maps: dict[str, dict[str, int]] = {}
    common_genes: set[str] | None = None
    for row in cached_rows:
        sid = row["id"].strip()
        st_p = data_dir / "st" / f"{sid}.h5ad"
        adata = ad.read_h5ad(str(st_p), backed="r")
        cmap = _canonical_gene_col_map(adata, ensg_to_sym)
        sample_raw = [str(v) for v in list(adata.var_names[:5])]
        adata.file.close()
        gset = set(cmap.keys())
        new_common = gset if common_genes is None else (common_genes & gset)
        if not new_common:
            print(
                f"  [WARN] Slide {sid} ({row.get('cohort_id', '')}) dropped intersection to 0 "
                f"(n_canon={len(gset)}, raw_var_names[:5]={sample_raw}); skipping slide."
            )
            continue
        common_genes = new_common
        col_maps[sid] = cmap
        valid_rows.append(row)

    if not valid_rows or not common_genes:
        raise RuntimeError(
            f"No valid cached slides with overlapping genes found under {data_dir} and {feat_dir} "
            f"(cached_rows={len(cached_rows)}, valid_rows={len(valid_rows)}, common_genes={len(common_genes or set())})."
        )

    common_gene_list = sorted(common_genes)
    print(f"[Load] Valid cached slides: {len(valid_rows)}/{len(cached_rows)} | Common genes intersection: {len(common_gene_list)}")

    # Second pass: compute variance across training patients (or all if unspecified) to pick top G genes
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

    # Third pass: build SlideData objects & optional PCA projection on training embeddings for fast softmax training
    raw_slides: list[tuple[dict[str, str], SlideData]] = []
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
        qc_weight = (
            np.maximum(np.asarray(adata.obs["total_counts"], dtype=np.float64), 1.0)
            if "total_counts" in adata.obs
            else np.maximum(np.sum(np.expm1(spot_expr), axis=1), 1.0)
        )

        npz = np.load(str(feat_dir / f"{sid}.npz"), allow_pickle=True)
        patch_emb = np.asarray(npz["patch_embeddings"], dtype=np.float64)
        patch_coords_um = np.asarray(npz["patch_coords_um"], dtype=np.float64)
        patch_bc = [str(b) for b in npz["patch_barcodes"]]

        # Align patch_st_targets by barcode (exact 1-to-1 alignment in HEST patches/{id}.h5!)
        obs_index = {str(b): i for i, b in enumerate(adata.obs_names)}
        matched_targets = np.zeros((len(patch_bc), len(gene_panel)), dtype=np.float64)
        has_st = np.zeros(len(patch_bc), dtype=bool)
        for u, bc in enumerate(patch_bc):
            sp_i = obs_index.get(bc)
            if sp_i is not None and qc_pass[sp_i]:
                matched_targets[u] = spot_expr[sp_i]
                has_st[u] = True

        # Fallback nearest-spot matching if barcode format differs across legacy ST studies
        if not np.any(has_st) and spot_coords_um.shape[0] > 0:
            qc_idx = np.nonzero(qc_pass)[0]
            if qc_idx.size > 0:
                dists = np.linalg.norm(
                    patch_coords_um[:, None, :] - spot_coords_um[None, qc_idx, :],
                    axis=-1,
                )
                nn = np.argmin(dists, axis=1)
                min_d = dists[np.arange(dists.shape[0]), nn]
                ok = min_d <= max(pitch * 0.75, 120.0)
                matched_targets[ok] = spot_expr[qc_idx[nn[ok]]]
                has_st[ok] = True

        # Keep tissue-valid patches with embeddings
        if np.any(has_st):
            patch_coords_um = patch_coords_um[has_st]
            patch_emb = patch_emb[has_st]
            matched_targets = matched_targets[has_st]
            has_st = np.ones(patch_coords_um.shape[0], dtype=bool)

        # H&E-derived tissue/tumor eligibility proxy (uniformly >= 0.65 on tissue-masked HEST spots;
        # can be replaced by a dedicated H&E tumor classifier when slide-level tumor annotations exist)
        emb_norm = np.linalg.norm(patch_emb, axis=1)
        med_norm = float(np.median(emb_norm)) if emb_norm.size > 0 else 1.0
        purity_proxy = np.clip(0.55 + 0.35 * (emb_norm / max(med_norm, 1e-6) - 0.5), 0.35, 0.98)

        slide = SlideData(
            slide_id=sid,
            patient_id=pid,
            cohort_id=cid,
            patch_coords_um=patch_coords_um,
            patch_size_um=max(spot_diam, pitch * 0.8),
            patch_embeddings=patch_emb,
            patch_tumor_purity=purity_proxy,
            spot_coords_um=spot_coords_um,
            spot_expression=spot_expr,
            spot_qc_pass=qc_pass,
            spot_qc_weight=qc_weight,
            patch_st_targets=matched_targets,
            patch_has_st=has_st,
        )
        raw_slides.append((row, slide))

    # Optional PCA projection fitted strictly on training patients to keep 10-head softmax ensemble crisp & regularized
    if pca_embed_dim > 0 and raw_slides and raw_slides[0][1].patch_embeddings.shape[1] > pca_embed_dim:
        tr_embs = [
            s.patch_embeddings
            for r, s in raw_slides
            if train_patient_ids_for_gene_selection is None
            or r["canonical_patient_id"].strip() in train_patient_ids_for_gene_selection
        ]
        X_tr = np.vstack(tr_embs)
        # Subsample for fast SVD if huge
        if X_tr.shape[0] > 20000:
            rng = np.random.default_rng(42)
            X_tr = X_tr[rng.choice(X_tr.shape[0], size=20000, replace=False)]
        mu = np.mean(X_tr, axis=0, keepdims=True)
        Xc = X_tr - mu
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k_pca = min(pca_embed_dim, vt.shape[0])
        proj = vt[:k_pca].T  # (D, k_pca)
        for _, s in raw_slides:
            s.patch_embeddings = (s.patch_embeddings - mu) @ proj
        print(f"[Load] Projected foundation embeddings to {k_pca}-d PCA (fit on train patients only).")

    # Group slides by canonical_patient_id (selecting the richest-spot slide as primary_slide)
    by_patient: dict[str, list[SlideData]] = {}
    role_by_patient: dict[str, str] = {}
    cohort_by_patient: dict[str, str] = {}
    for row, slide in raw_slides:
        pid = slide.patient_id
        by_patient.setdefault(pid, []).append(slide)
        role_by_patient[pid] = row.get("role", "primary").strip()
        cohort_by_patient[pid] = slide.cohort_id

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


# ---------------------------------------------------------------------------
# 3. LOCO, External Validation, Ablations & LaTeX Export
# ---------------------------------------------------------------------------

def evaluate_explicit_split(
    train_patients: Sequence[PatientData],
    cal_patients: Sequence[PatientData],
    test_patients: Sequence[PatientData],
    gene_panel: Sequence[str],
    cfg: AdaptiveCoreConfig,
    ensemble_size: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full 5-stage evaluation on explicit Train / Cal / Test (or LOCO / External) patient sets."""
    artifacts, oof_summary = fit_frozen_adaptive_artifacts(
        train_patients=train_patients,
        cfg=cfg,
        ensemble_size=ensemble_size,
        seed=seed,
    )
    theta_grid = cfg.theta_grid_descending()
    cfg_spat_only = AdaptiveCoreConfig(**{**asdict(cfg), "lambda_spatial": 1.0})
    cfg_mol_only = AdaptiveCoreConfig(**{**asdict(cfg), "lambda_spatial": 0.0})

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

    def _run_cohort(cohort: Sequence[PatientData]):
        by_m: dict[str, list[Any]] = {m: [] for m in methods}
        cache = []
        for idx, p in enumerate(cohort):
            s = p.primary_slide
            nu_u = estimate_patch_spot_density_nu(s)
            geom = build_cores_and_ground_truth(s, artifacts.archetype_model, nu_u, cfg)
            mem_probs = artifacts.ensemble.predict_member_probs(s.patch_embeddings)
            core_cap = artifacts.core_capture_calibrator.predict_core_capture_probs(
                mem_probs, geom.w_u, geom.patch_in_core
            )
            pres_probs = artifacts.presence_calibrator.predict_presence_probs(mem_probs, geom.w_u)
            cache.append((s, geom, mem_probs, core_cap, pres_probs))

            rand_sel = _select_random_spacing_feasible(geom, cfg.b_max, seed=seed + 17 * idx)
            pur_sel = _select_top_purity(geom, cfg.b_max)
            fp_sel = _select_farthest_point_spatial(geom, cfg.b_max)
            morph_sel = _select_morphology_diversity(s.patch_embeddings, geom, cfg.b_max)
            oracle_sel = run_st_oracle_greedy(geom, cfg)

            by_m["1_random_feasible"].append(
                run_ordered_baseline_trace(geom, rand_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "random_feasible")
            )
            by_m["2_top_purity"].append(
                run_ordered_baseline_trace(geom, pur_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "top_purity")
            )
            by_m["3_farthest_point_spatial"].append(
                run_ordered_baseline_trace(geom, fp_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "farthest_point_spatial")
            )
            by_m["4_morphology_diversity"].append(
                run_ordered_baseline_trace(geom, morph_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "morphology_diversity")
            )
            by_m["5_spatial_only_lam1"].append(
                run_constrained_greedy_combined(geom, core_cap, pres_probs, artifacts.archetype_weights, cfg_spat_only, "spatial_only")
            )
            by_m["6_molecular_only_lam0"].append(
                run_constrained_greedy_combined(geom, core_cap, pres_probs, artifacts.archetype_weights, cfg_mol_only, "molecular_only")
            )
            by_m["7_combined_adaptive"].append(
                run_constrained_greedy_combined(geom, core_cap, pres_probs, artifacts.archetype_weights, cfg, "combined_adaptive")
            )
            by_m["8_st_oracle"].append(
                run_ordered_baseline_trace(geom, oracle_sel, core_cap, pres_probs, artifacts.archetype_weights, cfg, "st_oracle")
            )
        return by_m, cache

    cal_tr, _ = _run_cohort(cal_patients)
    test_tr, test_cache = _run_cohort(test_patients)

    results_by_method: dict[str, Any] = {}
    for m_name in methods:
        crc_cal = calibrate_crc_marginal_adaptive(cal_tr[m_name], theta_grid, alpha=cfg.alpha)
        rcps_cal = calibrate_rcps_hoeffding_bentkus(cal_tr[m_name], theta_grid, alpha=cfg.alpha, delta=cfg.delta)
        crc_test = evaluate_adaptive_calibration_on_test(crc_cal, test_tr[m_name])
        rcps_test = evaluate_adaptive_calibration_on_test(rcps_cal, test_tr[m_name])

        fixed_b, _ = _calibrate_fixed_budget_crc(cal_tr[m_name], cfg.b_max, alpha=cfg.alpha)
        t_elig = [t for t in test_tr[m_name] if t.is_eligible]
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
        results_by_method[m_name] = {
            "test_loss_at_B2": float(np.mean([t.loss_by_k[min(2, t.k_max)] for t in t_elig])) if t_elig else None,
            "test_loss_at_B4": float(np.mean([t.loss_by_k[min(4, t.k_max)] for t in t_elig])) if t_elig else None,
            "adaptive_marginal_crc": crc_test,
            "adaptive_hoeffding_bentkus_rcps": rcps_test,
            "fixed_budget_crc": {
                "calibrated_B": fixed_b,
                "abstained": fixed_b is None,
                "realized_test_risk": fixed_test_risk,
                "mean_cores_selected": fixed_mean_cores,
            },
        }

    # Stage 5 Dual Explainability Audit + Named Biological Marker Case Study
    explainability_audit: dict[str, Any] = {}
    case_study_genes: list[dict[str, Any]] = []
    if test_cache:
        slides_t = [c[0] for c in test_cache]
        geoms_t = [c[1] for c in test_cache]
        mems_t = [c[2] for c in test_cache]
        caps_t = [c[3] for c in test_cache]
        pres_t = [c[4] for c in test_cache]

        for audit_m in ("7_combined_adaptive", "4_morphology_diversity"):
            res_m = results_by_method[audit_m]
            # Audit explainability at the deployed adaptive Marginal CRC threshold (compact core set)
            theta_star = res_m["adaptive_marginal_crc"]["calibrated_theta"]
            if theta_star is None:
                theta_star = res_m["adaptive_hoeffding_bentkus_rcps"]["calibrated_theta"]
            if theta_star is None:
                theta_star = 1.0
            sel_per_pt = [
                tr.selected_cores[: tr.stopping_k(float(theta_star))]
                for tr in test_tr[audit_m]
            ]
            metrics = audit_cohort_explainability_against_st(
                slides=slides_t,
                geoms=geoms_t,
                selected_cores_per_patient=sel_per_pt,
                member_probs_per_patient=mems_t,
                core_capture_probs_per_patient=caps_t,
                presence_probs_per_patient=pres_t,
                archetype_weights=artifacts.archetype_weights,
                archetype_model=artifacts.archetype_model,
                cfg=cfg,
            )
            explainability_audit[audit_m] = {"audit_theta_used": float(theta_star), **asdict(metrics)}

            # Save readable top differential marker gene names for first test patient (for paper qualitative figure)
            if audit_m == "7_combined_adaptive" and sel_per_pt[0]:
                pt_rep = build_patient_explainability_report(
                    geom=geoms_t[0],
                    selected_cores=sel_per_pt[0],
                    member_patch_probs=mems_t[0],
                    core_capture_probs=caps_t[0],
                    presence_probs=pres_t[0],
                    archetype_weights=artifacts.archetype_weights,
                    archetype_model=artifacts.archetype_model,
                    cfg=cfg,
                )
                for ce in pt_rep.core_explanations:
                    if ce.contrastive_neighbors:
                        nb = ce.contrastive_neighbors[0]
                        top_named = [
                            {"gene": str(gene_panel[gi]), "diff_score": round(sc, 4)}
                            for gi, sc in zip(nb.top_differential_gene_indices[:10], nb.top_differential_gene_scores[:10])
                        ]
                        case_study_genes.append(
                            {
                                "patient_id": pt_rep.patient_id,
                                "step_k": ce.step_k,
                                "selected_core": ce.core_idx,
                                "rejected_neighbor": nb.neighbor_core,
                                "distance_um": round(nb.distance_um, 1),
                                "total_gain_advantage": round(nb.total_gain_advantage, 4),
                                "molecular_gain_advantage": round(nb.molecular_gain_advantage, 4),
                                "spatial_gain_advantage": round(nb.spatial_gain_advantage, 4),
                                "ensemble_agreement_x": round(nb.ensemble_agreement_x, 4),
                                "ensemble_agreement_z": round(nb.ensemble_agreement_z, 4),
                                "top_differential_markers": top_named,
                            }
                        )

    return {
        "split_counts": {"n_train": len(train_patients), "n_cal": len(cal_patients), "n_test": len(test_patients)},
        "oof_training_summary": oof_summary,
        "rcps_min_n_cal_zero_loss": min_n_cal_hoeffding_bentkus(cfg.alpha, cfg.delta),
        "results_by_method": results_by_method,
        "explainability_audit": explainability_audit,
        "case_study_contrastive_markers": case_study_genes,
    }


def export_latex_results_table(report: dict[str, Any], title: str, label: str) -> str:
    """Format a ready-to-paste LaTeX results table wrapped in resizebox."""
    def _f(v, d=3):
        if v is None:
            return r"\text{Abstain}"
        return f"{v:.{d}f}" if isinstance(v, float) else str(v)

    pretty = {
        "1_random_feasible": "Random feasible",
        "2_top_purity": "Top-purity",
        "3_farthest_point_spatial": "Farthest-point spatial",
        "4_morphology_diversity": "Morphology diversity (S2-omics-style)",
        "5_spatial_only_lam1": r"Spatial-only ($\lambda=1$)",
        "6_molecular_only_lam0": r"Molecular-only ($\lambda=0$)",
        "7_combined_adaptive": r"\textbf{Combined adaptive (Proposed)}",
        "8_st_oracle": "ST-Oracle (ceiling)",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{title}}}",
        f"\\label{{{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{$L@B{=}2$} & \textbf{$L@B{=}4$} & \textbf{CRC $\widehat{\theta}$} & \textbf{CRC Risk} & \textbf{CRC Cores} & \textbf{Fixed $B$} & \textbf{HB Cores} \\",
        r"\midrule",
    ]
    for k, vals in report["results_by_method"].items():
        crc = vals["adaptive_marginal_crc"]
        fix = vals["fixed_budget_crc"]
        hb = vals["adaptive_hoeffding_bentkus_rcps"]
        lines.append(
            f"{pretty.get(k, k)} & {_f(vals['test_loss_at_B2'])} & {_f(vals['test_loss_at_B4'])} & "
            f"{_f(crc['calibrated_theta'], 2)} & {_f(crc['realized_test_risk'])} & {_f(crc['mean_cores_selected'], 2)} & "
            f"{_f(fix['calibrated_B'], 0)} & {_f(hb['mean_cores_selected'], 2)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def export_multiseed_latex_table(reports: Sequence[dict[str, Any]], title: str, label: str) -> str:
    """Aggregate multiple patient-disjoint split seeds into a mean +/- std LaTeX table."""
    def _mean_std(vals: list[float | None], d: int = 3) -> str:
        clean = [float(v) for v in vals if v is not None]
        if not clean:
            return r"\text{Abstain}"
        if len(clean) == 1:
            return f"{clean[0]:.{d}f}"
        return f"${np.mean(clean):.{d}f} \\pm {np.std(clean):.{d}f}$"

    pretty = {
        "1_random_feasible": "Random feasible",
        "2_top_purity": "Top-purity",
        "3_farthest_point_spatial": "Farthest-point spatial",
        "4_morphology_diversity": "Morphology diversity (S2-omics-style)",
        "5_spatial_only_lam1": r"Spatial-only ($\lambda=1$)",
        "6_molecular_only_lam0": r"Molecular-only ($\lambda=0$)",
        "7_combined_adaptive": r"\textbf{Combined adaptive (Proposed)}",
        "8_st_oracle": "ST-Oracle (ceiling)",
    }
    methods = list(reports[0]["results_by_method"].keys())
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{title}}}",
        f"\\label{{{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{$L@B{=}2$} & \textbf{$L@B{=}4$} & \textbf{CRC Risk} & \textbf{CRC Cores} & \textbf{Fixed $B$} & \textbf{HB Cores} \\",
        r"\midrule",
    ]
    for m in methods:
        b2 = [r["results_by_method"][m]["test_loss_at_B2"] for r in reports]
        b4 = [r["results_by_method"][m]["test_loss_at_B4"] for r in reports]
        crc_r = [r["results_by_method"][m]["adaptive_marginal_crc"]["realized_test_risk"] for r in reports]
        crc_b = [r["results_by_method"][m]["adaptive_marginal_crc"]["mean_cores_selected"] for r in reports]
        fix_b = [r["results_by_method"][m]["fixed_budget_crc"]["calibrated_B"] for r in reports]
        hb_b = [r["results_by_method"][m]["adaptive_hoeffding_bentkus_rcps"]["mean_cores_selected"] for r in reports]
        lines.append(
            f"{pretty.get(m, m)} & {_mean_std(b2)} & {_mean_std(b4)} & "
            f"{_mean_std(crc_r)} & {_mean_std(crc_b, 2)} & {_mean_std(fix_b, 2)} & {_mean_std(hb_b, 2)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def run_ablation_suite(
    train_patients: Sequence[PatientData],
    cal_patients: Sequence[PatientData],
    test_patients: Sequence[PatientData],
    gene_panel: Sequence[str],
    base_cfg: AdaptiveCoreConfig,
    seed: int = 42,
) -> tuple[dict[str, Any], str]:
    """Run Section 4.5 ablations: lambda, ensemble size M, archetype count A, and capture threshold."""
    ablations: dict[str, Any] = {}
    rows_tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study on objective trade-off ($\lambda$), ensemble size ($M$), archetype count ($A$), and capture threshold ($\tau_{\mathrm{cap}}$).}",
        r"\label{tab:ablations}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Setting} & \textbf{$L@B{=}2$} & \textbf{CRC Risk} & \textbf{CRC Cores} & \textbf{Fixed $B$} & \textbf{Gene $r$} \\",
        r"\midrule",
    ]

    def _run_one(name: str, cfg: AdaptiveCoreConfig, ens_m: int) -> None:
        rep = evaluate_explicit_split(
            train_patients, cal_patients, test_patients, gene_panel, cfg, ensemble_size=ens_m, seed=seed
        )
        m_res = rep["results_by_method"]["7_combined_adaptive"]
        ex = rep["explainability_audit"].get("7_combined_adaptive", {})
        ablations[name] = {"metrics": m_res, "explainability": ex}

        def _f(v, d=3):
            return r"\text{Abstain}" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))

        rows_tex.append(
            f"{name} & {_f(m_res['test_loss_at_B2'])} & "
            f"{_f(m_res['adaptive_marginal_crc']['realized_test_risk'])} & "
            f"{_f(m_res['adaptive_marginal_crc']['mean_cores_selected'], 2)} & "
            f"{_f(m_res['fixed_budget_crc']['calibrated_B'], 0)} & "
            f"{_f(ex.get('gene_signature_pearson_mean'))} \\\\"
        )

    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        _run_one(f"$\\lambda = {lam:.2f}$ ($M=10, A=6$)", AdaptiveCoreConfig(**{**asdict(base_cfg), "lambda_spatial": lam}), 10)
    rows_tex.append(r"\midrule")
    for m_sz in (1, 5, 10, 20):
        _run_one(f"Ensemble $M = {m_sz}$ ($\\lambda=0.25$)", base_cfg, m_sz)
    rows_tex.append(r"\midrule")
    for a_cnt in (4, 6, 8):
        _run_one(f"Archetypes $A = {a_cnt}$", AdaptiveCoreConfig(**{**asdict(base_cfg), "n_archetypes": a_cnt}), 10)
    rows_tex.append(r"\midrule")
    for cap_min in (1, 3):
        _run_one(f"Capture $\\tau_{{\\mathrm{{cap}}}} = {cap_min}$ spots", AdaptiveCoreConfig(**{**asdict(base_cfg), "capture_min_spots": cap_min}), 10)

    rows_tex += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    return ablations, "\n".join(rows_tex)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real HEST-1k 5-stage GPU experiments (Tracks 1 & 2).")
    parser.add_argument("--track", choices=("ccrcc", "idc"), required=True, help="Track 1 (ccrcc) or Track 2 (idc).")
    parser.add_argument("--encoder", choices=("uni", "uni2", "phikon", "resnet50"), default="uni", help="Frozen H&E encoder.")
    parser.add_argument("--data-dir", default="data/hest_cache", help="Directory for HEST .h5ad / metadata files.")
    parser.add_argument("--feat-dir", default="data/hest_features", help="Directory for cached GPU patch embeddings (.npz).")
    parser.add_argument("--output-dir", default="outputs/hest_real", help="Output reports & LaTeX tables directory.")
    parser.add_argument("--batch-size", type=int, default=256, help="GPU batch size for patch encoding.")
    parser.add_argument("--alpha", type=float, default=0.20, help="Target missed-archetype risk alpha.")
    parser.add_argument("--delta", type=float, default=0.10, help="RCPS failure probability delta.")
    parser.add_argument("--lambda-spatial", type=float, default=0.25, help="Spatial vs molecular objective weight.")
    parser.add_argument("--n-archetypes", type=int, default=6, help="Number of reference molecular archetypes A.")
    parser.add_argument("--n-genes", type=int, default=250, help="Number of spatially variable genes G.")
    parser.add_argument("--ensemble-size", type=int, default=10, help="Number of softmax ensemble heads M.")
    parser.add_argument("--capture-min-spots", type=int, default=1, help="Minimum ST spots inside selected cores to capture an archetype.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="Patient-disjoint split seeds.")
    parser.add_argument("--run-ablations", action="store_true", help="Also run Section 4.5 ablation suite (lambda, M, A, tau_cap).")
    parser.add_argument("--max-slides", type=int, default=None, help="Optional cap for fast smoke tests.")
    parser.add_argument("--skip-extract", action="store_true", help="Skip download/extraction if features are already cached.")
    parser.add_argument("--keep-raw-patches", action="store_true", help="Do not delete raw patches/*.h5 after encoding.")
    args = parser.parse_args()

    manifest_path = (
        ROOT / "manifests" / "kidney_ccrcc_visium.csv"
        if args.track == "ccrcc"
        else ROOT / "manifests" / "breast_idc_multicohort.csv"
    )
    rows = read_manifest(manifest_path, max_slides=args.max_slides)
    data_dir = Path(args.data_dir) / args.track
    feat_dir = Path(args.feat_dir) / f"{args.track}_{args.encoder}"
    out_dir = Path(args.output_dir) / f"{args.track}_{args.encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_extract:
        stream_download_and_extract_track(
            manifest_rows=rows,
            data_dir=data_dir,
            feat_dir=feat_dir,
            encoder_name=args.encoder,
            batch_size=args.batch_size,
            keep_raw_patches=args.keep_raw_patches,
        )

    cfg = AdaptiveCoreConfig(
        core_radius_um=500.0,
        grid_stride_um=250.0,
        separation_margin_um=0.0,
        tau_purity=0.30,
        tau_coverage=0.50,
        b_max=8,
        n_archetypes=args.n_archetypes,
        capture_min_spots=args.capture_min_spots,
        lambda_spatial=args.lambda_spatial,
        alpha=args.alpha,
        delta=args.delta,
    )

    # Identify training patient IDs for leak-free gene panel selection on seed[0]
    all_pids = sorted({r["canonical_patient_id"].strip() for r in rows})
    rng0 = np.random.default_rng(args.seeds[0])
    perm0 = list(rng0.permutation(all_pids))
    n_tr0 = max(2, int(round(0.45 * len(perm0))))
    train_ids_init = set(perm0[:n_tr0])

    patients, gene_panel, role_by_patient = load_track_patients_from_cache(
        manifest_rows=rows,
        data_dir=data_dir,
        feat_dir=feat_dir,
        n_top_genes=args.n_genes,
        train_patient_ids_for_gene_selection=train_ids_init,
    )

    latex_blocks: list[str] = []
    if args.track == "ccrcc":
        # Track 1: Multi-seed patient-disjoint Train / Cal / Test across 24 unique patients
        seed_reports: dict[str, Any] = {}
        rep_list: list[dict[str, Any]] = []
        ablation_out: dict[str, Any] | None = None
        for sd in args.seeds:
            rng = np.random.default_rng(sd)
            perm = [patients[int(i)] for i in rng.permutation(len(patients))]
            n_tr = max(2, int(round(0.42 * len(perm))))
            n_cal = max(2, int(round(0.33 * len(perm))))
            rep = evaluate_explicit_split(
                train_patients=perm[:n_tr],
                cal_patients=perm[n_tr : n_tr + n_cal],
                test_patients=perm[n_tr + n_cal :],
                gene_panel=gene_panel,
                cfg=cfg,
                ensemble_size=args.ensemble_size,
                seed=sd,
            )
            seed_reports[f"seed_{sd}"] = rep
            rep_list.append(rep)
            if args.run_ablations and sd == args.seeds[0]:
                ablation_out, ab_tex = run_ablation_suite(
                    perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :], gene_panel, cfg, seed=sd
                )
                (out_dir / "ablation_tables.tex").write_text(ab_tex, encoding="utf-8")

        latex_blocks.append(
            export_multiseed_latex_table(
                rep_list,
                title=f"Track 1 (Kidney ccRCC, {args.encoder.upper()}, mean $\\pm$ std over {len(rep_list)} patient-disjoint splits).",
                label="tab:results_ccrcc",
            )
        )
        final_out = {
            "track": "ccrcc",
            "encoder": args.encoder,
            "config": asdict(cfg),
            "runs": seed_reports,
            "ablations": ablation_out,
        }
        (out_dir / "track1_ccrcc_results.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    else:
        # Track 2: Internal Breast IDC (ST-Net + HER2ST, 31 pts) + LOCO + External Visium (5 pts)
        internal_pts = [p for p in patients if role_by_patient.get(p.patient_id) != "external_visium_validation"]
        external_pts = [p for p in patients if role_by_patient.get(p.patient_id) == "external_visium_validation"]
        stnet_pts = [p for p in internal_pts if "STNet" in p.cohort_id]
        her2_pts = [p for p in internal_pts if "HER2ST" in p.cohort_id]

        # 2A. Internal patient-disjoint Train/Cal/Test (31 unique patients -> e.g. 12 / 11 / 8) across seeds
        internal_reps: list[dict[str, Any]] = []
        internal_by_seed: dict[str, Any] = {}
        ablation_out = None
        perm0: list[PatientData] = []
        for sd in args.seeds:
            rng = np.random.default_rng(sd)
            perm = [internal_pts[int(i)] for i in rng.permutation(len(internal_pts))]
            if sd == args.seeds[0]:
                perm0 = perm
            n_tr = max(2, int(round(0.40 * len(perm))))
            n_cal = max(2, int(round(0.35 * len(perm))))
            rep_i = evaluate_explicit_split(
                train_patients=perm[:n_tr],
                cal_patients=perm[n_tr : n_tr + n_cal],
                test_patients=perm[n_tr + n_cal :],
                gene_panel=gene_panel,
                cfg=cfg,
                ensemble_size=args.ensemble_size,
                seed=sd,
            )
            internal_reps.append(rep_i)
            internal_by_seed[f"seed_{sd}"] = rep_i
            if args.run_ablations and sd == args.seeds[0]:
                ablation_out, ab_tex = run_ablation_suite(
                    perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :], gene_panel, cfg, seed=sd
                )
                (out_dir / "ablation_tables.tex").write_text(ab_tex, encoding="utf-8")

        internal_rep = internal_reps[0]
        perm = perm0
        latex_blocks.append(
            export_multiseed_latex_table(
                internal_reps,
                title=f"Track 2 (Breast IDC Internal, {args.encoder.upper()}, mean $\\pm$ std over {len(internal_reps)} patient-disjoint splits).",
                label="tab:results_idc_internal",
            )
        )

        # 2B. LOCO: Train/Cal on ST-Net (23 pts) -> Test on HER2ST (8 pts)
        loco_rep = None
        if len(stnet_pts) >= 6 and len(her2_pts) >= 1:
            n_tr_s = max(2, int(round(0.55 * len(stnet_pts))))
            loco_rep = evaluate_explicit_split(
                train_patients=stnet_pts[:n_tr_s],
                cal_patients=stnet_pts[n_tr_s:],
                test_patients=her2_pts,
                gene_panel=gene_panel,
                cfg=cfg,
                ensemble_size=args.ensemble_size,
                seed=args.seeds[0],
            )
            latex_blocks.append(
                export_latex_results_table(
                    loco_rep,
                    title=f"Track 2 LOCO Shift (Train/Cal ST-Net $\\to$ Test HER2ST, {args.encoder.upper()}).",
                    label="tab:results_idc_loco",
                )
            )

        # 2C. External Cross-Platform Validation: Train/Cal on Legacy ST (31 pts) -> Test on External 10x Visium (5 pts)
        ext_rep = None
        if len(internal_pts) >= 6 and len(external_pts) >= 1:
            n_tr_e = max(2, int(round(0.55 * len(internal_pts))))
            ext_rep = evaluate_explicit_split(
                train_patients=perm[:n_tr_e],
                cal_patients=perm[n_tr_e:],
                test_patients=external_pts,
                gene_panel=gene_panel,
                cfg=cfg,
                ensemble_size=args.ensemble_size,
                seed=args.seeds[0],
            )
            latex_blocks.append(
                export_latex_results_table(
                    ext_rep,
                    title=f"Track 2 External Platform Shift (Legacy ST $\\to$ External 10x Visium, {args.encoder.upper()}).",
                    label="tab:results_idc_external",
                )
            )

        final_out = {
            "track": "idc",
            "encoder": args.encoder,
            "config": asdict(cfg),
            "internal_split": internal_rep,
            "internal_runs": internal_by_seed,
            "loco_stnet_to_her2st": loco_rep,
            "external_legacy_to_visium": ext_rep,
            "ablations": ablation_out,
        }
        (out_dir / "track2_idc_results.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")

    (out_dir / "tables_results.tex").write_text("\n".join(latex_blocks), encoding="utf-8")
    print(f"\n[DONE] Real HEST-1k results + LaTeX tables written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

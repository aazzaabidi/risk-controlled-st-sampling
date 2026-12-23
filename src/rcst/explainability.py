"""Dual Contrastive Spatial and Molecular/Genetic Explainability (Stage 5).

Implements all H&E-only deployment explanations and retrospective ST-grounded
quantitative audit metrics described in Methods (Section 2.5), Experimental
Design (Section 4.4), and Appendix A.5:

1. Attention-like contrastive spatial attribution:
   - Normalized patch-to-core spatial attention alpha_{x -> u}.
   - Exact additive greedy margin decomposition Delta_i(x | S_{k-1}) - Delta_i(z | S_{k-1})
     comparing selected core x against nearby rejected neighbors z in N(x) (within 2d)
     across novel molecular gain, ensemble agreement, and uncovered tumor gain.
2. Molecular & genetic pathway explainability:
   - Archetype-to-gene signature projection g_hat_x = sum_a p_bar_{x,a} mu_a.
   - Pairwise differential marker genes g_hat_x - g_hat_z.
   - Inter-core genetic complementarity graph cos(g_hat_x, g_hat_{x'}).
3. Retrospective ST-grounded explainability audit (4 quantitative criteria):
   - Contrastive swap-test faithfulness.
   - Molecular/genetic correlation & top-k differential marker recall.
   - Inter-core true-ST genetic complementarity.
   - Ensemble explanation stability & disagreement-error alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np

from .noisy_or import AdaptiveCoreConfig, CoreGeometryAndTruth, missed_archetype_loss
from .rarity import ArchetypeModel
from .types import SlideData


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2 or y.size != x.size:
        return 0.0
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / denom, -1.0, 1.0))


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Average-tie ranking in pure NumPy (no SciPy dependency)."""
    arr = np.asarray(arr, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    return _safe_pearson(_rankdata(x), _rankdata(y))


def _pairwise_cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    k = vectors.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, vectors / np.maximum(norms, 1e-12), 0.0)
    return np.clip(safe @ safe.T, -1.0, 1.0)


def _mean_offdiag(mat: np.ndarray) -> float:
    k = mat.shape[0]
    if k < 2:
        return 0.0
    mask = ~np.eye(k, dtype=bool)
    return float(np.mean(mat[mask]))


@dataclass
class ContrastiveNeighborExplanation:
    """Contrastive breakdown of why selected core x outperformed rejected neighbor z."""

    selected_core: int
    step_k: int
    neighbor_core: int
    distance_um: float
    total_gain_advantage: float
    molecular_gain_advantage: float
    spatial_gain_advantage: float
    ensemble_agreement_x: float
    ensemble_agreement_z: float
    top_archetype_gains: list[tuple[int, float]]
    top_differential_gene_indices: list[int]
    top_differential_gene_scores: list[float]


@dataclass
class CoreExplanation:
    """Per-core dual explanation (spatial attention + contrastive + gene signature)."""

    core_idx: int
    step_k: int
    patch_attention_indices: np.ndarray
    patch_attention_weights: np.ndarray
    mean_archetype_probs: np.ndarray
    projected_gene_signature: np.ndarray
    ensemble_disagreement: float
    contrastive_neighbors: list[ContrastiveNeighborExplanation] = field(default_factory=list)


@dataclass
class PatientExplainabilityReport:
    """Complete H&E-only dual explainability readout for a patient's selected core set."""

    patient_id: str
    selected_cores: list[int]
    core_explanations: list[CoreExplanation]
    inter_core_pred_cosine: np.ndarray
    mean_offdiag_pred_cosine: float


@dataclass
class ExplainabilityAuditMetrics:
    """Quantitative ST-grounded explainability audit across a patient or cohort."""

    n_selected_cores_audited: int
    n_contrastive_swaps_audited: int
    swap_loss_degradation_mean: float
    swap_faithfulness_corr: float
    gene_signature_pearson_mean: float
    gene_signature_spearman_mean: float
    diff_gene_pearson_mean: float
    diff_marker_topk_recall_mean: float
    mean_offdiag_pred_cosine: float
    mean_offdiag_true_st_cosine: float
    ensemble_marker_jaccard_stability: float
    disagreement_error_corr: float
    null_random_gene_pearson_mean: float = 0.0
    null_mean_centroid_gene_pearson_mean: float = 0.0
    null_random_diff_gene_pearson_mean: float = 0.0
    null_random_topk_recall_expected: float = 0.0


def compute_core_patch_attention(
    geom: CoreGeometryAndTruth,
    core_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized patch spatial attention weights alpha_{x -> u} = w_tilde_u * H_{u,x} / Z."""
    in_core = np.nonzero(geom.patch_in_core[:, core_idx])[0]
    if in_core.size == 0:
        return in_core, np.zeros(0, dtype=np.float64)
    raw = geom.w_tilde[in_core]
    total = float(np.sum(raw))
    if total > 1e-12:
        weights = raw / total
    else:
        weights = np.full(in_core.size, 1.0 / float(in_core.size), dtype=np.float64)
    return in_core, weights


def compute_core_archetype_and_gene_profiles(
    member_patch_probs: np.ndarray,
    geom: CoreGeometryAndTruth,
    archetype_model: ArchetypeModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-core archetype distributions and H&E-projected gene signatures.

    Returns:
        core_member_arch_probs: (M, S, A) tumor-weighted archetype mix per member & core.
        core_mean_arch_probs:   (S, A) ensemble-averaged archetype mix p_bar_{x,a}.
        core_projected_genes:   (S, G) projected standardized gene profiles g_hat_x = sum_a p_bar_{x,a} mu_a.
    """
    M, U, A = member_patch_probs.shape
    S = geom.eligible_centers_um.shape[0]
    G = archetype_model.centroids.shape[1]
    if S == 0:
        return (
            np.zeros((M, 0, A), dtype=np.float64),
            np.zeros((0, A), dtype=np.float64),
            np.zeros((0, G), dtype=np.float64),
        )

    H = geom.patch_in_core.astype(np.float64)  # (U, S)
    # Weight patches by w_u inside each core (fallback to uniform over enclosed patches if sum=0)
    patch_weights = geom.w_u[:, None] * H  # (U, S)
    col_sums = np.sum(patch_weights, axis=0, keepdims=True)
    counts = np.maximum(np.sum(H, axis=0, keepdims=True), 1.0)
    norm_weights = np.where(col_sums > 1e-12, patch_weights / np.maximum(col_sums, 1e-12), H / counts)

    core_member_probs = np.einsum("mua,us->msa", member_patch_probs, norm_weights)  # (M, S, A)
    core_mean_probs = np.mean(core_member_probs, axis=0)  # (S, A)
    core_projected_genes = core_mean_probs @ archetype_model.centroids  # (S, G)
    return core_member_probs, core_mean_probs, core_projected_genes


def build_patient_explainability_report(
    geom: CoreGeometryAndTruth,
    selected_cores: Sequence[int],
    member_patch_probs: np.ndarray,
    core_capture_probs: np.ndarray,
    presence_probs: np.ndarray,
    archetype_weights: np.ndarray,
    archetype_model: ArchetypeModel,
    cfg: AdaptiveCoreConfig,
    neighbor_radius_factor: float = 2.0,
    max_neighbors_per_core: int = 3,
    top_k_markers: int = 20,
) -> PatientExplainabilityReport:
    """Generate H&E-only Stage 5 dual explainability report for a patient's selected core set."""
    sel_list = [int(c) for c in selected_cores]
    S = geom.eligible_centers_um.shape[0]
    M, _, A = core_capture_probs.shape
    lam = cfg.lambda_spatial
    neighbor_radius_um = neighbor_radius_factor * cfg.core_diameter_um

    z_i = float(np.dot(archetype_weights, presence_probs))
    use_floor = z_i < cfg.z_epsilon
    mol_weights = (archetype_weights * presence_probs) / z_i if not use_floor else np.zeros(A, dtype=np.float64)

    core_member_probs, core_mean_probs, core_proj_genes = compute_core_archetype_and_gene_profiles(
        member_patch_probs=member_patch_probs,
        geom=geom,
        archetype_model=archetype_model,
    )
    # Per-core epistemic disagreement directly on ensemble archetype distributions (non-saturating)
    core_var = np.mean(np.var(core_member_probs, axis=0), axis=1) if S > 0 else np.zeros(0, dtype=np.float64)
    core_agreement = np.clip(1.0 - 4.0 * core_var, 0.0, 1.0)
    min_neighbor_dist_um = 0.5 * cfg.core_diameter_um  # Require distinct nearby regions (r <= d_xz <= 2d)

    # Replay greedy state step-by-step to compute exact contrastive advantages against neighbors z in N(x)
    covered_patch = np.zeros(geom.w_tilde.shape[0], dtype=bool)
    member_miss = np.ones((M, A), dtype=np.float64)
    core_miss = 1.0 - core_capture_probs
    feasible = np.ones(S, dtype=bool)

    if S > 0:
        dist_mat = np.linalg.norm(
            geom.eligible_centers_um[:, None, :] - geom.eligible_centers_um[None, :, :],
            axis=-1,
        )
    else:
        dist_mat = np.zeros((0, 0), dtype=np.float64)

    def step_marginal_breakdown(s_idx: int) -> tuple[float, float, float, np.ndarray]:
        new_cov = geom.patch_in_core[:, s_idx] & (~covered_patch)
        dg_spat = float(np.sum(geom.w_tilde[new_cov])) if geom.total_w > 0.0 else 0.0
        if not use_floor:
            delta_c = np.mean(member_miss * core_capture_probs[:, s_idx, :], axis=0)
            weighted_arch = mol_weights * delta_c
            dg_mol = float(np.sum(weighted_arch))
        else:
            weighted_arch = np.zeros(A, dtype=np.float64)
            dg_mol = 0.0
        dg_comb = lam * dg_spat + (1.0 - lam) * dg_mol
        return dg_comb, dg_spat, dg_mol, weighted_arch

    core_explanations: list[CoreExplanation] = []
    sel_set = set(sel_list)

    for step_idx, x in enumerate(sel_list):
        gx_comb, gx_spat, gx_mol, gx_arch = step_marginal_breakdown(x)
        att_idx, att_w = compute_core_patch_attention(geom, x)

        # Find nearby distinct rejected candidates z in N(x) (r <= d_xz <= 2d) that were feasible before step_idx
        neighbors: list[tuple[float, int, float, float, float, np.ndarray]] = []
        fallback_neighbors: list[tuple[float, int, float, float, float, np.ndarray]] = []
        for z in range(S):
            if z == x or z in sel_set or not feasible[z]:
                continue
            d_xz = float(dist_mat[x, z])
            if d_xz <= neighbor_radius_um + 1e-9:
                gz_comb, gz_spat, gz_mol, gz_arch = step_marginal_breakdown(z)
                entry = (gz_comb, z, d_xz, gz_spat, gz_mol, gz_arch)
                if d_xz >= min_neighbor_dist_um - 1e-9:
                    neighbors.append(entry)
                else:
                    fallback_neighbors.append(entry)
        if not neighbors:
            neighbors = fallback_neighbors

        # Rank nearby rejected competitors by highest runner-up score (hardest contrastive comparisons)
        neighbors.sort(key=lambda item: (-item[0], item[2], item[1]))
        contrastive_list: list[ContrastiveNeighborExplanation] = []
        for gz_comb, z, d_xz, gz_spat, gz_mol, gz_arch in neighbors[:max_neighbors_per_core]:
            arch_diff = (1.0 - lam) * (gx_arch - gz_arch)
            arch_order = np.argsort(np.abs(arch_diff))[::-1]
            top_arch = [(int(a), float(arch_diff[a])) for a in arch_order[:3]]

            gene_diff = core_proj_genes[x] - core_proj_genes[z]
            k_eff = min(top_k_markers, gene_diff.size)
            gene_order = np.argsort(np.abs(gene_diff))[::-1][:k_eff]

            contrastive_list.append(
                ContrastiveNeighborExplanation(
                    selected_core=x,
                    step_k=step_idx + 1,
                    neighbor_core=z,
                    distance_um=d_xz,
                    total_gain_advantage=float(gx_comb - gz_comb),
                    molecular_gain_advantage=float((1.0 - lam) * (gx_mol - gz_mol)),
                    spatial_gain_advantage=float(lam * (gx_spat - gz_spat)),
                    ensemble_agreement_x=float(core_agreement[x]),
                    ensemble_agreement_z=float(core_agreement[z]),
                    top_archetype_gains=top_arch,
                    top_differential_gene_indices=[int(g) for g in gene_order],
                    top_differential_gene_scores=[float(gene_diff[g]) for g in gene_order],
                )
            )

        core_explanations.append(
            CoreExplanation(
                core_idx=x,
                step_k=step_idx + 1,
                patch_attention_indices=att_idx,
                patch_attention_weights=att_w,
                mean_archetype_probs=core_mean_probs[x].copy(),
                projected_gene_signature=core_proj_genes[x].copy(),
                ensemble_disagreement=float(core_var[x]),
                contrastive_neighbors=contrastive_list,
            )
        )

        # Advance greedy state to step_idx + 1
        covered_patch |= geom.patch_in_core[:, x]
        member_miss *= core_miss[:, x, :]
        feasible[x] = False
        feasible[geom.conflict_mask[x]] = False

    sel_genes = core_proj_genes[sel_list] if sel_list else np.zeros((0, archetype_model.centroids.shape[1]))
    pred_cos = _pairwise_cosine_matrix(sel_genes)

    return PatientExplainabilityReport(
        patient_id=geom.patient_id,
        selected_cores=sel_list,
        core_explanations=core_explanations,
        inter_core_pred_cosine=pred_cos,
        mean_offdiag_pred_cosine=_mean_offdiag(pred_cos),
    )


def _compute_true_core_expression(
    slide: SlideData,
    geom: CoreGeometryAndTruth,
    archetype_model: ArchetypeModel,
    cfg: AdaptiveCoreConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute standardized mean ground-truth ST gene expression inside each eligible core."""
    S = geom.eligible_centers_um.shape[0]
    G = archetype_model.centroids.shape[1]
    true_expr = np.zeros((S, G), dtype=np.float64)
    has_spots = np.zeros(S, dtype=bool)
    if S == 0:
        return true_expr, has_spots

    qc_mask = slide.spot_qc_pass
    qc_coords = slide.spot_coords_um[qc_mask]
    qc_expr_std = archetype_model.standardize(slide.spot_expression[qc_mask])
    if qc_coords.shape[0] == 0:
        return true_expr, has_spots

    r_sq = cfg.core_radius_um**2
    diff = qc_coords[:, None, :] - geom.eligible_centers_um[None, :, :]
    in_core = (diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2) <= r_sq  # (N_qc, S)
    for s in range(S):
        idx = np.nonzero(in_core[:, s])[0]
        if idx.size > 0:
            true_expr[s] = np.mean(qc_expr_std[idx], axis=0)
            has_spots[s] = True
    return true_expr, has_spots


def audit_cohort_explainability_against_st(
    slides: Sequence[SlideData],
    geoms: Sequence[CoreGeometryAndTruth],
    selected_cores_per_patient: Sequence[Sequence[int]],
    member_probs_per_patient: Sequence[np.ndarray],
    core_capture_probs_per_patient: Sequence[np.ndarray],
    presence_probs_per_patient: Sequence[np.ndarray],
    archetype_weights: np.ndarray,
    archetype_model: ArchetypeModel,
    cfg: AdaptiveCoreConfig,
    top_k_markers: int = 20,
) -> ExplainabilityAuditMetrics:
    """Audit all four quantitative explainability criteria against measured ST ground truth."""
    swap_degradations: list[float] = []
    swap_pred_advantages: list[float] = []
    gene_pearsons: list[float] = []
    gene_spearmans: list[float] = []
    diff_gene_pearsons: list[float] = []
    diff_marker_recalls: list[float] = []
    pred_offdiag_cosines: list[float] = []
    true_offdiag_cosines: list[float] = []
    ensemble_jaccards: list[float] = []
    core_disagreements: list[float] = []
    core_gene_errors: list[float] = []
    null_rand_gene_pearsons: list[float] = []
    null_mean_gene_pearsons: list[float] = []
    null_rand_diff_pearsons: list[float] = []
    n_cores_audited = 0

    G = archetype_model.centroids.shape[1]
    k_eff = min(top_k_markers, G)
    mean_centroid = np.mean(archetype_model.centroids, axis=0) if archetype_model.centroids.size > 0 else np.zeros(G)
    null_rng = np.random.default_rng(12345)

    for slide, geom, sel_cores, mem_probs, core_cap, pres_probs in zip(
        slides,
        geoms,
        selected_cores_per_patient,
        member_probs_per_patient,
        core_capture_probs_per_patient,
        presence_probs_per_patient,
    ):
        sel_list = [int(c) for c in sel_cores]
        if not sel_list:
            continue

        report = build_patient_explainability_report(
            geom=geom,
            selected_cores=sel_list,
            member_patch_probs=mem_probs,
            core_capture_probs=core_cap,
            presence_probs=pres_probs,
            archetype_weights=archetype_weights,
            archetype_model=archetype_model,
            cfg=cfg,
            top_k_markers=top_k_markers,
        )
        core_mem_probs, _, core_proj_genes = compute_core_archetype_and_gene_profiles(
            member_patch_probs=mem_probs,
            geom=geom,
            archetype_model=archetype_model,
        )
        true_core_expr, has_spots = _compute_true_core_expression(slide, geom, archetype_model, cfg)
        base_loss = missed_archetype_loss(geom, sel_list, cfg.capture_min_spots)

        if len(sel_list) >= 2:
            pred_offdiag_cosines.append(report.mean_offdiag_pred_cosine)
            valid_sel = [c for c in sel_list if has_spots[c]]
            if len(valid_sel) >= 2:
                true_offdiag_cosines.append(_mean_offdiag(_pairwise_cosine_matrix(true_core_expr[valid_sel])))

        M = core_mem_probs.shape[0]
        for c_exp in report.core_explanations:
            x = c_exp.core_idx
            n_cores_audited += 1

            # 2. Molecular & genetic grounding on core x
            if has_spots[x]:
                pred_g = c_exp.projected_gene_signature
                true_g = true_core_expr[x]
                gene_pearsons.append(_safe_pearson(pred_g, true_g))
                gene_spearmans.append(_safe_spearman(pred_g, true_g))
                null_rand_gene_pearsons.append(_safe_pearson(null_rng.permutation(pred_g), true_g))
                null_mean_gene_pearsons.append(_safe_pearson(mean_centroid, true_g))
                core_disagreements.append(c_exp.ensemble_disagreement)
                core_gene_errors.append(float(np.linalg.norm(pred_g - true_g)))

            # 4. Ensemble stability of top-k projected markers on core x
            if M >= 2 and k_eff > 0:
                member_top_sets = []
                for m in range(M):
                    g_m = core_mem_probs[m, x] @ archetype_model.centroids
                    top_m = set(int(g) for g in np.argsort(np.abs(g_m))[::-1][:k_eff])
                    member_top_sets.append(top_m)
                j_vals = []
                for m1 in range(M):
                    for m2 in range(m1 + 1, M):
                        union = len(member_top_sets[m1] | member_top_sets[m2])
                        if union > 0:
                            j_vals.append(len(member_top_sets[m1] & member_top_sets[m2]) / float(union))
                if j_vals:
                    ensemble_jaccards.append(float(np.mean(j_vals)))

            # 1. Contrastive swap-test faithfulness & differential marker recall vs top rejected neighbor z
            if c_exp.contrastive_neighbors:
                top_nb = c_exp.contrastive_neighbors[0]
                z = top_nb.neighbor_core
                swapped = [z if c == x else c for c in sel_list]
                swap_loss = missed_archetype_loss(geom, swapped, cfg.capture_min_spots)
                swap_degradations.append(float(swap_loss - base_loss))
                swap_pred_advantages.append(float(top_nb.total_gain_advantage))

                if has_spots[x] and has_spots[z] and k_eff > 0:
                    pred_diff = core_proj_genes[x] - core_proj_genes[z]
                    true_diff = true_core_expr[x] - true_core_expr[z]
                    diff_gene_pearsons.append(_safe_pearson(pred_diff, true_diff))
                    null_rand_diff_pearsons.append(_safe_pearson(null_rng.permutation(pred_diff), true_diff))
                    pred_top = set(int(g) for g in np.argsort(np.abs(pred_diff))[::-1][:k_eff])
                    true_top = set(int(g) for g in np.argsort(np.abs(true_diff))[::-1][:k_eff])
                    diff_marker_recalls.append(len(pred_top & true_top) / float(k_eff))

    return ExplainabilityAuditMetrics(
        n_selected_cores_audited=n_cores_audited,
        n_contrastive_swaps_audited=len(swap_degradations),
        swap_loss_degradation_mean=float(np.mean(swap_degradations)) if swap_degradations else 0.0,
        swap_faithfulness_corr=_safe_pearson(np.array(swap_pred_advantages), np.array(swap_degradations)),
        gene_signature_pearson_mean=float(np.mean(gene_pearsons)) if gene_pearsons else 0.0,
        gene_signature_spearman_mean=float(np.mean(gene_spearmans)) if gene_spearmans else 0.0,
        diff_gene_pearson_mean=float(np.mean(diff_gene_pearsons)) if diff_gene_pearsons else 0.0,
        diff_marker_topk_recall_mean=float(np.mean(diff_marker_recalls)) if diff_marker_recalls else 0.0,
        mean_offdiag_pred_cosine=float(np.mean(pred_offdiag_cosines)) if pred_offdiag_cosines else 0.0,
        mean_offdiag_true_st_cosine=float(np.mean(true_offdiag_cosines)) if true_offdiag_cosines else 0.0,
        ensemble_marker_jaccard_stability=float(np.mean(ensemble_jaccards)) if ensemble_jaccards else 0.0,
        disagreement_error_corr=_safe_pearson(np.array(core_disagreements), np.array(core_gene_errors)),
        null_random_gene_pearson_mean=float(np.mean(null_rand_gene_pearsons)) if null_rand_gene_pearsons else 0.0,
        null_mean_centroid_gene_pearson_mean=float(np.mean(null_mean_gene_pearsons)) if null_mean_gene_pearsons else 0.0,
        null_random_diff_gene_pearson_mean=float(np.mean(null_rand_diff_pearsons)) if null_rand_diff_pearsons else 0.0,
        null_random_topk_recall_expected=(float(k_eff) / float(G)) if G > 0 else 0.0,
    )

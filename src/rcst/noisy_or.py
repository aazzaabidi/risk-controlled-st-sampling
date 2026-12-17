"""Noisy-OR molecular capture, spatial coverage, constrained greedy, and adaptive stopping."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time
import numpy as np

from .rarity import ArchetypeModel
from .types import SlideData


@dataclass(frozen=True)
class AdaptiveCoreConfig:
    """Frozen parameters for the finalized risk-aligned adaptive spatial sampling method."""

    core_radius_um: float = 500.0
    grid_stride_um: float = 250.0
    separation_margin_um: float = 0.0     # d_min = 2*r + delta_margin
    tau_purity: float = 0.30
    tau_coverage: float = 0.50
    b_max: int = 8

    # Archetype & ground-truth event definitions
    n_archetypes: int = 6
    presence_min_spots: int = 5           # tau_pres = max(5, ceil(0.01 * N_QC))
    presence_min_fraction: float = 0.01
    capture_min_spots: int = 1            # Default > 0 (1 spot); sensitivity check e.g. 3
    a_min_eligible: int = 1               # Eligibility E_i = 1[|A_i^+| >= A_min]

    # Combined objective & adaptive stopping
    lambda_spatial: float = 0.25          # F = lambda * F_spatial + (1 - lambda) * F_molecular
    z_epsilon: float = 1e-3               # Abstention floor when Z_i < epsilon
    theta_step: float = 0.02              # Threshold grid spacing Delta_theta

    # Statistical calibration
    alpha: float = 0.20                   # Target population missed-archetype risk
    delta: float = 0.10                   # High-probability failure level for Hoeffding-Bentkus

    @property
    def core_diameter_um(self) -> float:
        return 2.0 * self.core_radius_um

    @property
    def d_min_um(self) -> float:
        return self.core_diameter_um + self.separation_margin_um

    def theta_grid_descending(self) -> np.ndarray:
        """Prespecified descending grid theta_0=1, 1-Delta, ..., 0 for fixed-sequence testing."""
        n_steps = max(1, int(round(1.0 / self.theta_step)))
        grid = np.linspace(1.0, 0.0, n_steps + 1)
        return np.round(grid, 6)

    def theta_grid_ascending(self) -> np.ndarray:
        return self.theta_grid_descending()[::-1].copy()


@dataclass
class CoreGeometryAndTruth:
    """Candidate cores, center-based patch/spot assignments, and ST ground-truth counts."""

    slide_id: str
    patient_id: str

    eligible_centers_um: np.ndarray        # (S, 2)
    eligible_purity: np.ndarray            # (S,)
    eligible_coverage: np.ndarray          # (S,)
    conflict_mask: np.ndarray              # (S, S) bool: ||c_s - c_s'|| < d + delta_margin
    patch_in_core: np.ndarray              # (U, S) bool: H_{i,u,s} = 1[||x_u - c_s|| <= r]

    # Patch spatial weights
    w_u: np.ndarray                        # (U,) nu_u * t_u
    w_tilde: np.ndarray                    # (U,) normalized spatial weights summing to 1 (or 0 if W_i=0)
    total_w: float                         # W_i

    # Ground-truth ST counts & eligibility
    n_core_arch_spots: np.ndarray          # (S, A) int: N_{i,s,a}
    present_archetypes: set[int]           # A_i^+
    is_eligible: bool                      # E_i = 1[|A_i^+| >= A_min]
    n_qc_spots_total: int


def build_cores_and_ground_truth(
    slide: SlideData,
    archetype_model: ArchetypeModel,
    nu_u: np.ndarray,
    cfg: AdaptiveCoreConfig,
    restrict_to_st_capture_region: bool = True,
) -> CoreGeometryAndTruth:
    """Construct center-assigned candidate cores, spatial weights, and ST ground-truth counts."""
    r = cfg.core_radius_um
    r_sq = r**2
    stride = cfg.grid_stride_um
    A = archetype_model.n_archetypes

    # Patch spatial weights w_u = nu_u * t_u
    w_u = np.maximum(nu_u * slide.patch_tumor_purity, 0.0)
    W_i = float(np.sum(w_u))
    w_tilde = (w_u / W_i) if W_i > 0.0 else np.zeros_like(w_u)

    # Candidate center grid over valid tissue bounding box
    min_xy = np.min(slide.patch_coords_um, axis=0)
    max_xy = np.max(slide.patch_coords_um, axis=0)
    xs = np.arange(min_xy[0], max_xy[0] + 1e-6, stride)
    ys = np.arange(min_xy[1], max_xy[1] + 1e-6, stride)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cand_centers = np.column_stack([gx.ravel(), gy.ravel()])

    # Expected number of patches in a full-tissue disc of radius r
    patch_area = slide.patch_size_um**2
    # Approximate max patch density from median nearest-neighbor spacing or patch_area
    max_patches_per_disc = max(1.0, (np.pi * r_sq) / max(patch_area, 1.0))

    # Center-based patch-to-core membership H_{u,s} = 1[||x_u - c_s|| <= r]
    diff_p = slide.patch_coords_um[:, None, :] - cand_centers[None, :, :]  # (U, M_raw, 2)
    dist_sq_p = diff_p[:, :, 0] ** 2 + diff_p[:, :, 1] ** 2
    H_raw = dist_sq_p <= r_sq  # (U, M_raw)

    patch_counts = np.sum(H_raw, axis=0)  # (M_raw,)
    non_empty = patch_counts > 0
    cand_centers = cand_centers[non_empty]
    H_raw = H_raw[:, non_empty]
    patch_counts = patch_counts[non_empty]

    # Coverage & mean predicted tumor purity per candidate core (H&E-derived only)
    # Coverage normalized by max observed patch count or theoretical disc/patch ratio
    ref_patch_cap = max(float(np.max(patch_counts)) if patch_counts.size > 0 else 1.0, max_patches_per_disc)
    cov_raw = np.clip(patch_counts.astype(np.float64) / ref_patch_cap, 0.0, 1.0)
    pur_raw = (slide.patch_tumor_purity @ H_raw.astype(np.float64)) / np.maximum(patch_counts, 1)

    # Ground-truth QC ST spot counts per core & slide-level presence A_i^+
    qc_mask = slide.spot_qc_pass
    qc_coords = slide.spot_coords_um[qc_mask]
    qc_expr = slide.spot_expression[qc_mask]
    n_qc_total = int(qc_coords.shape[0])

    if n_qc_total > 0:
        spot_labels = archetype_model.predict_hard_labels(qc_expr)
        slide_arch_counts = np.bincount(spot_labels, minlength=A)
        tau_pres = max(cfg.presence_min_spots, int(np.ceil(cfg.presence_min_fraction * n_qc_total)))
        present_archetypes = {a for a in range(A) if int(slide_arch_counts[a]) >= tau_pres}
    else:
        spot_labels = np.zeros((0,), dtype=np.int64)
        present_archetypes = set()

    is_eligible = len(present_archetypes) >= cfg.a_min_eligible

    # Assign QC spots to candidate cores by center position: ||x_spot - c_s|| <= r
    M_cand = cand_centers.shape[0]
    n_spots_in_core = np.zeros(M_cand, dtype=np.int32)
    n_arch_raw = np.zeros((M_cand, A), dtype=np.int32)
    if n_qc_total > 0 and M_cand > 0:
        diff_s = qc_coords[:, None, :] - cand_centers[None, :, :]
        in_core_s = (diff_s[:, :, 0] ** 2 + diff_s[:, :, 1] ** 2) <= r_sq  # (N_qc, M_cand)
        n_spots_in_core = np.sum(in_core_s, axis=0)
        for a in range(A):
            a_mask = spot_labels == a
            if np.any(a_mask):
                n_arch_raw[:, a] = np.sum(in_core_s[a_mask, :], axis=0)

    # Candidate filtering (H&E purity & coverage; optional ST capture region restriction)
    elig_mask = (pur_raw >= cfg.tau_purity) & (cov_raw >= cfg.tau_coverage)
    if restrict_to_st_capture_region:
        elig_mask &= n_spots_in_core > 0

    elig_centers = cand_centers[elig_mask]
    elig_pur = pur_raw[elig_mask]
    elig_cov = cov_raw[elig_mask]
    H_elig = H_raw[:, elig_mask]
    n_arch_elig = n_arch_raw[elig_mask, :]
    S = elig_centers.shape[0]

    # Non-overlap conflict graph: ||c_s - c_s'||_2 < d + delta_margin
    if S > 0:
        dmat = np.linalg.norm(elig_centers[:, None, :] - elig_centers[None, :, :], axis=-1)
        conflict_mask = (dmat < cfg.d_min_um - 1e-9) & (~np.eye(S, dtype=bool))
    else:
        conflict_mask = np.zeros((0, 0), dtype=bool)

    return CoreGeometryAndTruth(
        slide_id=slide.slide_id,
        patient_id=slide.patient_id,
        eligible_centers_um=elig_centers,
        eligible_purity=elig_pur,
        eligible_coverage=elig_cov,
        conflict_mask=conflict_mask,
        patch_in_core=H_elig,
        w_u=w_u,
        w_tilde=w_tilde,
        total_w=W_i,
        n_core_arch_spots=n_arch_elig,
        present_archetypes=present_archetypes,
        is_eligible=is_eligible,
        n_qc_spots_total=n_qc_total,
    )


def compute_core_capture_probs_noisy_or(
    member_patch_probs: np.ndarray,
    w_u: np.ndarray,
    patch_in_core: np.ndarray,
) -> np.ndarray:
    """Compute core-level capture probabilities c^{(m)}_{i,s,a} via log-stable noisy-OR.

    Equation:
        c^{(m)}_{i,s,a} = 1 - prod_{u in U_{i,s}} (1 - p^{(m)}_{u,a})^{nu_u * t_u}
    """
    M, U, A = member_patch_probs.shape
    S = patch_in_core.shape[1]
    if S == 0:
        return np.zeros((M, 0, A), dtype=np.float64)

    # log(1 - p) weighted by w_u = nu_u * t_u
    p_clip = np.clip(member_patch_probs, 0.0, 1.0 - 1e-12)
    log_miss_patch = np.log1p(-p_clip) * w_u[None, :, None]  # (M, U, A)
    # Sum over u in U_{i,s}
    log_miss_core = np.einsum("mua,us->msa", log_miss_patch, patch_in_core.astype(np.float64))
    return np.clip(1.0 - np.exp(log_miss_core), 0.0, 1.0)


@dataclass
class AdaptiveSelectionTrace:
    """Ordered greedy sequence and patient-adaptive stopping curves across theta in Theta."""

    patient_id: str
    method: str
    selected_cores: list[int]              # S_{i,1}, ..., S_{i,K_i} (nested)
    spatial_trace: list[float]             # F_spatial(S_{i,k}) for k=0..K_i
    molecular_trace: list[float]           # F_molecular(S_{i,k}) == C_hat_i(S_{i,k}) for k=0..K_i
    combined_trace: list[float]            # F_i(S_{i,k}) for k=0..K_i
    z_i: float                             # Z_i = sum_a omega_a P^+_{i,a}
    used_abstention_floor: bool            # True if Z_i < epsilon
    is_eligible: bool                      # E_i
    present_archetypes: set[int]           # A_i^+
    loss_by_k: list[float]                 # L_i(S_{i,k}) for k=0..K_i
    runtime_sec: float
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def k_max(self) -> int:
        return len(self.selected_cores)

    def stopping_k(self, theta: float) -> int:
        """Patient-adaptive stopping rule k_i(theta) (with abstention floor when Z_i < epsilon)."""
        if self.used_abstention_floor or theta >= 1.0 - 1e-12:
            return self.k_max
        for k in range(self.k_max + 1):
            if self.molecular_trace[k] >= theta - 1e-12:
                return k
        return self.k_max

    def loss_at_theta(self, theta: float) -> float:
        return self.loss_by_k[self.stopping_k(theta)]

    def cores_at_theta(self, theta: float) -> int:
        return self.stopping_k(theta)


def missed_archetype_loss(
    geom: CoreGeometryAndTruth,
    selected_cores: list[int],
    capture_min_spots: int = 1,
) -> float:
    """Actual ST missed-archetype loss L_i(S) in [0, 1]."""
    if not geom.present_archetypes:
        return 0.0
    if not selected_cores:
        return 1.0
    captured_counts = np.sum(geom.n_core_arch_spots[selected_cores, :], axis=0)
    missed = sum(1 for a in geom.present_archetypes if int(captured_counts[a]) < capture_min_spots)
    return missed / float(len(geom.present_archetypes))


def run_constrained_greedy_combined(
    geom: CoreGeometryAndTruth,
    core_capture_probs: np.ndarray,
    presence_probs: np.ndarray,
    archetype_weights: np.ndarray,
    cfg: AdaptiveCoreConfig,
    method_name: str = "combined_adaptive",
) -> AdaptiveSelectionTrace:
    """Constrained Lazy Greedy (CELF) maximizing F_i(S) = lambda*F_spatial + (1-lambda)*F_molecular."""
    t0 = time.perf_counter()
    S = geom.eligible_centers_um.shape[0]
    M, _, A = core_capture_probs.shape

    z_i = float(np.dot(archetype_weights, presence_probs))
    use_floor = z_i < cfg.z_epsilon
    mol_weights = (archetype_weights * presence_probs) / z_i if not use_floor else np.zeros(A, dtype=np.float64)

    # Current state at k = 0
    covered_patch = np.zeros(geom.w_tilde.shape[0], dtype=bool)
    # Member miss probability prod_{s in S} (1 - c^{(m)}_{s,a}): starts at 1.0
    member_miss = np.ones((M, A), dtype=np.float64)
    core_miss = 1.0 - core_capture_probs  # (M, S, A)

    cur_spatial = 0.0
    cur_mol = 0.0
    cur_comb = 0.0

    spatial_trace = [0.0]
    mol_trace = [0.0]
    comb_trace = [0.0]
    loss_by_k = [missed_archetype_loss(geom, [], cfg.capture_min_spots)]
    selected: list[int] = []

    if S == 0 or cfg.b_max <= 0:
        return AdaptiveSelectionTrace(
            patient_id=geom.patient_id,
            method=method_name,
            selected_cores=[],
            spatial_trace=spatial_trace,
            molecular_trace=mol_trace,
            combined_trace=comb_trace,
            z_i=z_i,
            used_abstention_floor=use_floor,
            is_eligible=geom.is_eligible,
            present_archetypes=geom.present_archetypes,
            loss_by_k=loss_by_k,
            runtime_sec=time.perf_counter() - t0,
        )

    lam = cfg.lambda_spatial
    feasible = np.ones(S, dtype=bool)

    def marginal_gain(s_idx: int) -> tuple[float, float, float]:
        # Spatial marginal gain
        new_cov = geom.patch_in_core[:, s_idx] & (~covered_patch)
        dg_spat = float(np.sum(geom.w_tilde[new_cov])) if geom.total_w > 0.0 else 0.0
        # Molecular marginal gain: Delta C^{(m)}_a(s | S) = member_miss_{m,a} * c^{(m)}_{s,a}
        if not use_floor:
            delta_c = np.mean(member_miss * core_capture_probs[:, s_idx, :], axis=0)  # (A,)
            dg_mol = float(np.dot(mol_weights, delta_c))
        else:
            dg_mol = 0.0
        dg_comb = lam * dg_spat + (1.0 - lam) * dg_mol
        return dg_comb, dg_spat, dg_mol

    # Initialize CELF max-heap with exact step-0 marginal gains (deterministic tie-break on index asc)
    heap: list[tuple[float, int, int]] = []
    for s_idx in range(S):
        g_comb, _, _ = marginal_gain(s_idx)
        heap.append((-g_comb, s_idx, 0))
    heapq.heapify(heap)
    n_evals = S

    for step in range(min(cfg.b_max, S)):
        chosen = -1
        while heap:
            neg_g, s_idx, last_step = heapq.heappop(heap)
            if not feasible[s_idx]:
                continue
            if last_step == step:
                chosen = s_idx
                break
            g_comb, _, _ = marginal_gain(s_idx)
            n_evals += 1
            heapq.heappush(heap, (-g_comb, s_idx, step))

        if chosen < 0:
            break

        _, dg_spat, dg_mol = marginal_gain(chosen)
        selected.append(chosen)
        covered_patch |= geom.patch_in_core[:, chosen]
        member_miss *= core_miss[:, chosen, :]

        cur_spatial = min(1.0, cur_spatial + dg_spat)
        cur_mol = min(1.0, cur_mol + dg_mol)
        cur_comb = lam * cur_spatial + (1.0 - lam) * cur_mol

        spatial_trace.append(cur_spatial)
        mol_trace.append(cur_mol)
        comb_trace.append(cur_comb)
        loss_by_k.append(missed_archetype_loss(geom, selected, cfg.capture_min_spots))

        feasible[chosen] = False
        feasible[geom.conflict_mask[chosen]] = False

    return AdaptiveSelectionTrace(
        patient_id=geom.patient_id,
        method=method_name,
        selected_cores=selected,
        spatial_trace=spatial_trace,
        molecular_trace=mol_trace,
        combined_trace=comb_trace,
        z_i=z_i,
        used_abstention_floor=use_floor,
        is_eligible=geom.is_eligible,
        present_archetypes=geom.present_archetypes,
        loss_by_k=loss_by_k,
        runtime_sec=time.perf_counter() - t0,
        metadata={"marginal_gain_evaluations": n_evals},
    )


def run_ordered_baseline_trace(
    geom: CoreGeometryAndTruth,
    selected_cores: list[int],
    core_capture_probs: np.ndarray,
    presence_probs: np.ndarray,
    archetype_weights: np.ndarray,
    cfg: AdaptiveCoreConfig,
    method_name: str,
) -> AdaptiveSelectionTrace:
    """Wrap any spacing-feasible baseline sequence under the exact same adaptive stopping rule."""
    t0 = time.perf_counter()
    M, _, A = core_capture_probs.shape
    z_i = float(np.dot(archetype_weights, presence_probs))
    use_floor = z_i < cfg.z_epsilon
    mol_weights = (archetype_weights * presence_probs) / z_i if not use_floor else np.zeros(A, dtype=np.float64)

    covered_patch = np.zeros(geom.w_tilde.shape[0], dtype=bool)
    member_miss = np.ones((M, A), dtype=np.float64)
    core_miss = 1.0 - core_capture_probs

    spatial_trace = [0.0]
    mol_trace = [0.0]
    comb_trace = [0.0]
    loss_by_k = [missed_archetype_loss(geom, [], cfg.capture_min_spots)]
    running: list[int] = []

    for s_idx in selected_cores:
        running.append(s_idx)
        covered_patch |= geom.patch_in_core[:, s_idx]
        member_miss *= core_miss[:, s_idx, :]
        f_spat = float(np.sum(geom.w_tilde[covered_patch])) if geom.total_w > 0.0 else 0.0
        f_mol = float(np.dot(mol_weights, np.mean(1.0 - member_miss, axis=0))) if not use_floor else 0.0
        spatial_trace.append(min(1.0, f_spat))
        mol_trace.append(min(1.0, f_mol))
        comb_trace.append(cfg.lambda_spatial * f_spat + (1.0 - cfg.lambda_spatial) * f_mol)
        loss_by_k.append(missed_archetype_loss(geom, running, cfg.capture_min_spots))

    return AdaptiveSelectionTrace(
        patient_id=geom.patient_id,
        method=method_name,
        selected_cores=list(selected_cores),
        spatial_trace=spatial_trace,
        molecular_trace=mol_trace,
        combined_trace=comb_trace,
        z_i=z_i,
        used_abstention_floor=use_floor,
        is_eligible=geom.is_eligible,
        present_archetypes=geom.present_archetypes,
        loss_by_k=loss_by_k,
        runtime_sec=time.perf_counter() - t0,
    )


def run_st_oracle_greedy(
    geom: CoreGeometryAndTruth,
    cfg: AdaptiveCoreConfig,
) -> list[int]:
    """Optimistic ST-oracle baseline respecting identical candidate cores & separation constraints."""
    S = geom.eligible_centers_um.shape[0]
    if S == 0 or cfg.b_max <= 0:
        return []
    A = geom.n_core_arch_spots.shape[1]
    present_mask = np.array([a in geom.present_archetypes for a in range(A)], dtype=bool)
    feasible = np.ones(S, dtype=bool)
    cum_counts = np.zeros(A, dtype=np.int32)
    selected: list[int] = []

    for _ in range(min(cfg.b_max, S)):
        rem = np.nonzero(feasible)[0]
        if rem.size == 0:
            break
        cur_captured = (cum_counts >= cfg.capture_min_spots) & present_mask
        best_s = -1
        best_score = (-1, -1.0)
        for s in rem:
            new_counts = cum_counts + geom.n_core_arch_spots[s]
            new_cap = int(np.sum((new_counts >= cfg.capture_min_spots) & present_mask)) - int(np.sum(cur_captured))
            # Tie-break by total newly added present-archetype spots
            tie_spots = float(np.sum(geom.n_core_arch_spots[s, present_mask]))
            score = (new_cap, tie_spots)
            if score > best_score:
                best_score = score
                best_s = int(s)
        if best_s < 0:
            break
        selected.append(best_s)
        cum_counts += geom.n_core_arch_spots[best_s]
        feasible[best_s] = False
        feasible[geom.conflict_mask[best_s]] = False

    return selected

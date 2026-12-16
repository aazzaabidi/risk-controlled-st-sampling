"""Core data structures for slides, patients, candidate discs, and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class SlideData:
    """Single H&E whole-slide image paired with registered ST measurements.

    All spatial coordinates are in micrometers (um) in a shared registered frame.
    """

    slide_id: str
    patient_id: str
    cohort_id: str

    # Patch-level H&E representations (U patches)
    patch_coords_um: np.ndarray        # (U, 2) patch centers (x, y) in um
    patch_size_um: float               # Side length of square patch footprint P_u
    patch_embeddings: np.ndarray       # (U, D) frozen foundation-model features phi(I_u)
    patch_tumor_purity: np.ndarray     # (U,) H&E-predicted patch tumor fraction bar{p}_u in [0, 1]

    # Spot-level registered ST ground truth (N_spots spots)
    spot_coords_um: np.ndarray         # (N_spots, 2) ST spot centers (x, y) in um
    spot_expression: np.ndarray        # (N_spots, G) normalized/standardized gene expression
    spot_qc_pass: np.ndarray           # (N_spots,) bool QC pass mask
    spot_qc_weight: np.ndarray         # (N_spots,) nonnegative QC weights (e.g., UMI/lib weight)

    # Optional patch-aligned ground-truth ST targets (for training H&E->ST models)
    patch_st_targets: np.ndarray | None = None  # (U, G) optional aggregated ST at patch footprints
    patch_has_st: np.ndarray | None = None      # (U,) bool mask of patches with valid ST supervision
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_patches(self) -> int:
        return int(self.patch_coords_um.shape[0])

    @property
    def n_spots(self) -> int:
        return int(self.spot_coords_um.shape[0])

    @property
    def n_qc_spots(self) -> int:
        return int(np.sum(self.spot_qc_pass))

    @property
    def gene_dim(self) -> int:
        return int(self.spot_expression.shape[1])


@dataclass
class PatientData:
    """Patient-level statistical unit (Section 3.1).

    In Phase 0/I-III, a patient may have one primary slide (or multiple slides;
    patient_id is strictly enforced as the independent statistical unit).
    """

    patient_id: str
    cohort_id: str
    slides: list[SlideData]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_slide(self) -> SlideData:
        if not self.slides:
            raise ValueError(f"Patient {self.patient_id} has no slides.")
        return self.slides[0]


@dataclass
class CandidateDiscSet:
    """Constructed candidate physical sampling discs and mappings for a slide (Section 5)."""

    slide_id: str
    patient_id: str

    # All candidate centers on the tissue grid (M_all)
    all_centers_um: np.ndarray          # (M_all, 2)
    all_purity: np.ndarray              # (M_all,)
    all_coverage: np.ndarray            # (M_all,)
    all_st_evaluable: np.ndarray        # (M_all,) bool: >= m_disc QC spots
    all_st_spot_counts: np.ndarray      # (M_all,) int QC spots per disc
    all_st_expression: np.ndarray       # (M_all, G) QC-weighted ground-truth expression (NaN if not evaluable)
    all_disc_spot_indices: list[np.ndarray]  # length M_all, QC-passing spot indices per disc

    # Eligible candidate subset C_i (H&E-derived eligibility only; optional ST restriction in benchmarking)
    eligible_indices: np.ndarray        # (C,) indices into all_* arrays
    eligible_centers_um: np.ndarray     # (C, 2)
    q_uc: np.ndarray                    # (U, C) multiplicity-corrected area contribution of patch u to eligible disc c
    b_u: np.ndarray                     # (U,) multiplicity-corrected patch area inside Omega_elig

    # Conflict graph among eligible candidates: conflict_mask[i, j] True iff ||c_i - c_j|| < d_min (i != j)
    conflict_mask: np.ndarray           # (C, C) bool
    disc_radius_um: float
    d_min_um: float

    @property
    def n_eligible(self) -> int:
        return int(self.eligible_centers_um.shape[0])

    @property
    def eligible_st_evaluable(self) -> np.ndarray:
        return self.all_st_evaluable[self.eligible_indices]

    @property
    def eligible_st_expression(self) -> np.ndarray:
        return self.all_st_expression[self.eligible_indices]


@dataclass
class SelectionResult:
    """Result of a constrained disc selection procedure."""

    method: str
    selected_indices: list[int]         # Ordered indices into eligible candidates (nested S_1 subset S_2 ...)
    objective_trace: list[float]        # F(S_1), F(S_2), ..., F(S_k)
    marginal_gains: list[float]         # Delta(s_t | S_{t-1})
    runtime_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def budget_used(self) -> int:
        return len(self.selected_indices)


@dataclass
class CRCResult:
    """Output of patient-level Conformal Risk Control calibration (Section 11.4-11.5)."""

    alpha: float
    n_cal: int
    attainable_risk_floor: float        # 1 / (N_cal + 1)
    feasible_by_sample_size: bool       # alpha > 1 / (N_cal + 1)
    calibrated_budget: int | None       # None represents abstention (bot)
    abstained: bool
    cal_empirical_risks: dict[int, float]
    cal_upper_bounds: dict[int, float]  # (N/(N+1))*R_hat(B) + 1/(N+1)
    b_max: int

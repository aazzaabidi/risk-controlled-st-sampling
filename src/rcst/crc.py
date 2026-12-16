"""Patient-level Conformal Risk Control (CRC) calibration and reporting (Section 11)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .config import ModelConfig
from .rarity import ArchetypeModel, compute_reference_presence_r_i, disc_detected_archetypes
from .types import CandidateDiscSet, CRCResult, SlideData


@dataclass
class PatientLossCurve:
    """Precomputed nested-set molecular-state detection losses for one patient (Section 11.2)."""

    patient_id: str
    reference_presence: set[int]       # R_i (H&E-independent)
    b_greedy: int                      # Greedy termination budget B_greedy(i)
    detected_by_budget: dict[int, set[int]]
    loss_by_budget: dict[int, float]   # L_i(B) = L_i(S_{min(B, B_greedy(i))})


def compute_patient_loss_curve(
    slide: SlideData,
    disc_set: CandidateDiscSet,
    selected_eligible_order: list[int],
    archetype_model: ArchetypeModel,
    model_cfg: ModelConfig,
    b_max: int,
) -> PatientLossCurve:
    """Compute monotone union-based patient-level detection loss L_i(B) for B=1..B_max (Section 11.1-11.2).

    - R_i is computed across ALL ST-evaluable discs independent of H&E purity.
    - For nonempty R_i, L_i(S) = (1 / |R_i|) * sum_{r in R_i} 1{r not detected by S}.
    - If R_i is empty, L_i(S) = 0.
    - For budget B > B_greedy(i), L_i(B) = L_i(S_{B_greedy(i)}).
    """
    r_i = compute_reference_presence_r_i(slide, disc_set, archetype_model, model_cfg)
    spot_labels = archetype_model.predict_hard_labels(slide.spot_expression)
    b_greedy = len(selected_eligible_order)

    # Precompute cumulative detected archetypes along nested sets S_1 subset S_2 ...
    cum_detected: list[set[int]] = []
    running: set[int] = set()
    for elig_idx in selected_eligible_order:
        all_idx = int(disc_set.eligible_indices[elig_idx])
        if disc_set.all_st_evaluable[all_idx]:
            det_s = disc_detected_archetypes(
                spot_labels,
                disc_set.all_disc_spot_indices[all_idx],
                archetype_model.n_archetypes,
                model_cfg,
            )
            running = running.union(det_s)
        cum_detected.append(set(running))

    detected_by_budget: dict[int, set[int]] = {}
    loss_by_budget: dict[int, float] = {}

    for B in range(1, b_max + 1):
        eff_k = min(B, b_greedy)
        det = cum_detected[eff_k - 1] if eff_k > 0 else set()
        detected_by_budget[B] = det
        if not r_i:
            loss_by_budget[B] = 0.0
        else:
            missed = len(r_i.difference(det))
            loss_by_budget[B] = missed / float(len(r_i))

    return PatientLossCurve(
        patient_id=slide.patient_id,
        reference_presence=r_i,
        b_greedy=b_greedy,
        detected_by_budget=detected_by_budget,
        loss_by_budget=loss_by_budget,
    )


def verify_monotone_bounded_losses(curves: Sequence[PatientLossCurve], b_max: int) -> bool:
    """Verify L_i(B) in [0, 1] and non-increasing in B for every patient (CRC precondition)."""
    for curve in curves:
        prev = 1.0 + 1e-12
        for B in range(1, b_max + 1):
            val = curve.loss_by_budget[B]
            if val < -1e-12 or val > 1.0 + 1e-12:
                return False
            if val > prev + 1e-12:
                return False
            prev = val
    return True


def calibrate_crc_budget(
    cal_curves: Sequence[PatientLossCurve],
    alpha: float,
    b_max: int,
) -> CRCResult:
    """Patient-level bounded monotone Conformal Risk Control (Angelopoulos et al., 2024; Section 11.4).

    Selects the smallest B in {1, ..., B_max} satisfying:
        (N_cal / (N_cal + 1)) * R_hat_cal(B) + 1 / (N_cal + 1) <= alpha.
    If no non-abstention budget satisfies the inequality, returns calibrated_budget=None (abstention bot).
    """
    n_cal = len(cal_curves)
    if n_cal < 1:
        raise ValueError("CRC calibration requires at least 1 calibration patient.")
    if not verify_monotone_bounded_losses(cal_curves, b_max):
        raise ValueError("CRC precondition violated: losses must be bounded in [0, 1] and non-increasing in B.")

    floor = 1.0 / (n_cal + 1.0)
    feasible_by_n = alpha > floor

    empirical_risks: dict[int, float] = {}
    upper_bounds: dict[int, float] = {}
    chosen_b: int | None = None

    for B in range(1, b_max + 1):
        r_hat = float(np.mean([c.loss_by_budget[B] for c in cal_curves]))
        ub = (n_cal / (n_cal + 1.0)) * r_hat + floor
        empirical_risks[B] = r_hat
        upper_bounds[B] = ub
        if chosen_b is None and ub <= alpha + 1e-12:
            chosen_b = B

    return CRCResult(
        alpha=alpha,
        n_cal=n_cal,
        attainable_risk_floor=floor,
        feasible_by_sample_size=feasible_by_n,
        calibrated_budget=chosen_b,
        abstained=(chosen_b is None),
        cal_empirical_risks=empirical_risks,
        cal_upper_bounds=upper_bounds,
        b_max=b_max,
    )


def evaluate_crc_on_test(
    crc_result: CRCResult,
    test_curves: Sequence[PatientLossCurve],
) -> dict[str, float | int | bool | None]:
    """Produce the full mandatory CRC reporting suite (Section 11.5).

    Remember: L_i(bot) = 0 is an administrative certification convention, NOT biological
    detection, so abstention rate and conditional non-abstained risk are always reported.
    """
    n_test = len(test_curves)
    if n_test == 0:
        raise ValueError("No test patients provided for CRC evaluation.")

    if crc_result.abstained or crc_result.calibrated_budget is None:
        return {
            "n_test": n_test,
            "alpha": crc_result.alpha,
            "calibrated_budget": None,
            "certified": False,
            "abstained": True,
            "marginal_test_risk": 0.0,  # Administrative L_i(bot) = 0
            "conditional_risk_non_abstained": None,
            "risk_among_nonempty_R_i": None,
            "fraction_nonempty_R_i": float(np.mean([len(c.reference_presence) > 0 for c in test_curves])),
            "mean_b_greedy_test": float(np.mean([c.b_greedy for c in test_curves])),
            "attainable_risk_floor": crc_result.attainable_risk_floor,
        }

    B = crc_result.calibrated_budget
    losses = np.array([c.loss_by_budget[B] for c in test_curves], dtype=np.float64)
    nonempty_losses = [c.loss_by_budget[B] for c in test_curves if len(c.reference_presence) > 0]
    met_budget_frac = float(np.mean([c.b_greedy >= B for c in test_curves]))

    return {
        "n_test": n_test,
        "alpha": crc_result.alpha,
        "calibrated_budget": B,
        "certified": True,
        "abstained": False,
        "marginal_test_risk": float(np.mean(losses)),
        "conditional_risk_non_abstained": float(np.mean(losses)),
        "risk_among_nonempty_R_i": float(np.mean(nonempty_losses)) if nonempty_losses else 0.0,
        "fraction_nonempty_R_i": len(nonempty_losses) / float(n_test),
        "fraction_meeting_calibrated_budget": met_budget_frac,
        "mean_b_greedy_test": float(np.mean([c.b_greedy for c in test_curves])),
        "attainable_risk_floor": crc_result.attainable_risk_floor,
    }

"""Risk-Controlled Spatial Sampling from H&E Slides."""

from .adaptive_pipeline import run_adaptive_benchmark
from .archetype_ensemble import (
    ArchetypeClassifierEnsemble,
    CoreCaptureCalibrator,
    PresenceCalibrator,
)
from .config import ProtocolConfig
from .explainability import (
    ContrastiveNeighborExplanation,
    CoreExplanation,
    ExplainabilityAuditMetrics,
    PatientExplainabilityReport,
    audit_cohort_explainability_against_st,
    build_patient_explainability_report,
    compute_core_archetype_and_gene_profiles,
    compute_core_patch_attention,
)
from .noisy_or import (
    AdaptiveCoreConfig,
    AdaptiveSelectionTrace,
    CoreGeometryAndTruth,
    build_cores_and_ground_truth,
    compute_core_capture_probs_noisy_or,
    run_constrained_greedy_combined,
)
from .rcps import (
    AdaptiveCalibrationResult,
    calibrate_crc_marginal_adaptive,
    calibrate_rcps_hoeffding_bentkus,
    hoeffding_bentkus_pvalue,
    min_n_cal_hoeffding_bentkus,
)
from .types import (
    CandidateDiscSet,
    CRCResult,
    PatientData,
    SelectionResult,
    SlideData,
)

__all__ = [
    "ProtocolConfig",
    "AdaptiveCoreConfig",
    "SlideData",
    "PatientData",
    "CandidateDiscSet",
    "CoreGeometryAndTruth",
    "SelectionResult",
    "AdaptiveSelectionTrace",
    "CRCResult",
    "AdaptiveCalibrationResult",
    "ArchetypeClassifierEnsemble",
    "CoreCaptureCalibrator",
    "PresenceCalibrator",
    "build_cores_and_ground_truth",
    "compute_core_capture_probs_noisy_or",
    "run_constrained_greedy_combined",
    "hoeffding_bentkus_pvalue",
    "min_n_cal_hoeffding_bentkus",
    "calibrate_rcps_hoeffding_bentkus",
    "calibrate_crc_marginal_adaptive",
    "run_adaptive_benchmark",
    "ContrastiveNeighborExplanation",
    "CoreExplanation",
    "PatientExplainabilityReport",
    "ExplainabilityAuditMetrics",
    "compute_core_patch_attention",
    "compute_core_archetype_and_gene_profiles",
    "build_patient_explainability_report",
    "audit_cohort_explainability_against_st",
]

"""Risk-Controlled Spatial Sampling from H&E Slides (Proposal v11.0)."""

from .config import ProtocolConfig
from .types import (
    CandidateDiscSet,
    CRCResult,
    PatientData,
    SelectionResult,
    SlideData,
)

__all__ = [
    "ProtocolConfig",
    "SlideData",
    "PatientData",
    "CandidateDiscSet",
    "SelectionResult",
    "CRCResult",
]

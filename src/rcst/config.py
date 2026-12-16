"""Frozen protocol configuration and invariant validation (Section 3.2)."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal
import json


@dataclass(frozen=True)
class GeometryConfig:
    """Physical sampling disc and ST mapping geometry parameters (Section 5)."""

    disc_radius_um: float = 500.0
    grid_spacing_um: float = 250.0
    d_min_um: float = 1000.0
    tau_purity: float = 0.30
    tau_coverage: float = 0.70
    b_max: int = 8
    quadrature_step_um: float = 50.0
    spot_diameter_um: float = 55.0
    spot_assignment_rule: Literal["centroid", "overlap_50pct"] = "centroid"
    m_patient: int = 200
    m_disc: int = 10

    def validate(self) -> None:
        if self.disc_radius_um <= 0:
            raise ValueError("disc_radius_um must be positive.")
        if self.grid_spacing_um <= 0:
            raise ValueError("grid_spacing_um must be positive.")
        if self.d_min_um < 2.0 * self.disc_radius_um - 1e-9:
            raise ValueError(
                f"Geometric separation violated: d_min_um ({self.d_min_um}) "
                f"must satisfy d_min >= 2*R ({2.0 * self.disc_radius_um})."
            )
        if not (0.0 <= self.tau_purity <= 1.0):
            raise ValueError("tau_purity must be in [0, 1].")
        if not (0.0 < self.tau_coverage <= 1.0):
            raise ValueError("tau_coverage must be in (0, 1].")
        if self.b_max < 1:
            raise ValueError("b_max must be >= 1.")
        if self.quadrature_step_um <= 0:
            raise ValueError("quadrature_step_um must be positive.")
        if self.m_disc < 1 or self.m_patient < 1:
            raise ValueError("m_disc and m_patient must be >= 1.")


@dataclass(frozen=True)
class ModelConfig:
    """H&E-to-ST ensemble and archetype parameters (Sections 4, 6, 8, 11)."""

    ensemble_size: int = 10
    n_archetypes: int = 6
    detectability_min_spots: int = 3
    detectability_min_fraction: float = 0.20
    detectability_mode: Literal["spots", "fraction", "both"] = "both"

    def validate(self) -> None:
        if self.ensemble_size < 2:
            raise ValueError("ensemble_size M must be >= 2 for epistemic disagreement.")
        if self.n_archetypes < 2:
            raise ValueError("n_archetypes K must be >= 2.")
        if self.detectability_min_spots < 1:
            raise ValueError("detectability_min_spots must be >= 1.")
        if not (0.0 < self.detectability_min_fraction <= 1.0):
            raise ValueError("detectability_min_fraction must be in (0, 1].")


@dataclass(frozen=True)
class SimilarityConfig:
    """Uncertainty-aware molecular similarity parameters (Section 7)."""

    beta_global_floor: float = 0.5
    upper_tail_q: float = 0.25
    aggregation_mode: Literal["upper_tail", "max", "mean", "centroid"] = "upper_tail"
    lambda_uncertainty: float = 0.25
    lambda_max: float = 0.5
    penalty_mode: Literal["additive", "multiplicative"] = "additive"

    def validate(self) -> None:
        if self.beta_global_floor <= 0:
            raise ValueError("beta_global_floor must be positive.")
        if not (0.0 < self.upper_tail_q <= 1.0):
            raise ValueError("upper_tail_q must be in (0, 1].")
        if not (0.0 < self.lambda_max < 1.0):
            raise ValueError("lambda_max must be in (0, 1).")
        if not (0.0 <= self.lambda_uncertainty <= self.lambda_max):
            raise ValueError(
                f"lambda_uncertainty ({self.lambda_uncertainty}) must lie in "
                f"[0, lambda_max={self.lambda_max}]."
            )


@dataclass(frozen=True)
class RarityConfig:
    """Rarity-weighted patch demand parameters (Section 8)."""

    gamma: float = 0.5
    false_positive_percentile: float = 95.0
    min_floor_epsilon: float = 0.01
    lambda_rare: float = 0.5
    membership_temperature: float = 1.0

    def validate(self) -> None:
        if not (0.0 < self.gamma < 1.0):
            raise ValueError("gamma must be in (0, 1).")
        if not (0.0 < self.false_positive_percentile < 100.0):
            raise ValueError("false_positive_percentile must be in (0, 100).")
        if self.min_floor_epsilon <= 0:
            raise ValueError("min_floor_epsilon must be strictly positive.")
        if self.lambda_rare < 0:
            raise ValueError("lambda_rare must be >= 0.")
        if self.membership_temperature <= 0:
            raise ValueError("membership_temperature must be > 0.")


@dataclass(frozen=True)
class CRCConfig:
    """Patient-level Conformal Risk Control parameters (Section 11)."""

    alpha: float = 0.15
    train_fraction: float = 0.50
    cal_fraction: float = 0.25
    test_fraction: float = 0.25
    random_seed: int = 42

    def validate(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        total = self.train_fraction + self.cal_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1.0, got {total}.")

    def check_calibration_feasibility(self, n_cal: int) -> tuple[bool, float]:
        """Check necessary feasibility condition alpha > 1 / (N_cal + 1) (Section 3.2)."""
        if n_cal < 1:
            return False, 1.0
        min_floor = 1.0 / (n_cal + 1.0)
        return (self.alpha > min_floor), min_floor


@dataclass(frozen=True)
class ProtocolConfig:
    """Top-level frozen protocol configuration (Section 3.2)."""

    study_name: str = "phase0_feasibility_pilot"
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    rarity: RarityConfig = field(default_factory=RarityConfig)
    crc: CRCConfig = field(default_factory=CRCConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        self.geometry.validate()
        self.model.validate()
        self.similarity.validate()
        self.rarity.validate()
        self.crc.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

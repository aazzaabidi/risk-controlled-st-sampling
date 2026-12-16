"""Patient-disjoint data partitioning and LOCO splits with strict leakage guards (Section 3.3-3.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .types import PatientData


@dataclass(frozen=True)
class PatientSplit:
    """Strictly disjoint patient-level Train / Calibration / Locked-Test split."""

    train_patients: list[PatientData]
    cal_patients: list[PatientData]
    test_patients: list[PatientData]

    def __post_init__(self) -> None:
        assert_patient_disjoint(self.train_patients, self.cal_patients, self.test_patients)

    @property
    def summary(self) -> dict[str, int]:
        return {
            "n_train": len(self.train_patients),
            "n_cal": len(self.cal_patients),
            "n_test": len(self.test_patients),
            "n_total": len(self.train_patients) + len(self.cal_patients) + len(self.test_patients),
        }


def assert_patient_disjoint(*groups: Sequence[PatientData]) -> None:
    """Raise ValueError if any patient_id appears in more than one split."""
    seen: set[str] = set()
    for idx, group in enumerate(groups):
        group_ids = {p.patient_id for p in group}
        overlap = seen.intersection(group_ids)
        if overlap:
            raise ValueError(
                f"Patient leakage detected in split group {idx}: overlapping patient_ids={sorted(overlap)}"
            )
        seen.update(group_ids)


def make_patient_disjoint_split(
    patients: Sequence[PatientData],
    train_fraction: float = 0.50,
    cal_fraction: float = 0.25,
    test_fraction: float = 0.25,
    stratify_by_cohort: bool = True,
    seed: int = 42,
) -> PatientSplit:
    """Partition patients into disjoint train, calibration, and locked-test sets.

    Ensures no patient appears in multiple partitions. When stratify_by_cohort=True,
    each cohort is distributed proportionally across splits.
    """
    if abs((train_fraction + cal_fraction + test_fraction) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0.")

    # Verify unique patients
    patient_ids = [p.patient_id for p in patients]
    if len(patient_ids) != len(set(patient_ids)):
        raise ValueError("Duplicate patient_id entries found; aggregate slides under PatientData first.")

    rng = np.random.default_rng(seed)

    train: list[PatientData] = []
    cal: list[PatientData] = []
    test: list[PatientData] = []

    if stratify_by_cohort:
        by_cohort: dict[str, list[PatientData]] = {}
        for p in patients:
            by_cohort.setdefault(p.cohort_id, []).append(p)
        groups = [by_cohort[c] for c in sorted(by_cohort)]
    else:
        groups = [list(patients)]

    for grp in groups:
        perm = rng.permutation(len(grp))
        shuffled = [grp[i] for i in perm]
        n = len(shuffled)
        n_train = max(1, int(round(n * train_fraction))) if n >= 3 else max(1, n - 1)
        remaining = n - n_train
        if remaining <= 0:
            train.extend(shuffled)
            continue
        cal_share = cal_fraction / max(cal_fraction + test_fraction, 1e-12)
        n_cal = int(round(remaining * cal_share))
        n_cal = min(max(n_cal, 1 if remaining >= 2 else 0), remaining)
        train.extend(shuffled[:n_train])
        cal.extend(shuffled[n_train : n_train + n_cal])
        test.extend(shuffled[n_train + n_cal :])

    return PatientSplit(train_patients=train, cal_patients=cal, test_patients=test)


def make_patient_kfold_splits(
    patients: Sequence[PatientData],
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list[PatientData], list[PatientData]]]:
    """Patient-level k-fold cross-validation splits (for training-set OOF & tuning only)."""
    n = len(patients)
    if n < 2:
        raise ValueError("Need at least 2 patients for cross-validation.")
    k = min(n_folds, n)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    fold_indices = np.array_split(order, k)
    folds: list[tuple[list[PatientData], list[PatientData]]] = []
    for f in range(k):
        val_idx = set(fold_indices[f].tolist())
        val_pts = [patients[i] for i in range(n) if i in val_idx]
        tr_pts = [patients[i] for i in range(n) if i not in val_idx]
        assert_patient_disjoint(tr_pts, val_pts)
        folds.append((tr_pts, val_pts))
    return folds


def make_loco_splits(
    patients: Sequence[PatientData],
) -> dict[str, tuple[list[PatientData], list[PatientData]]]:
    """Leave-One-Cohort-Out (LOCO) splits (Section 3.4).

    Returns mapping: heldout_cohort_id -> (in_domain_patients, heldout_cohort_patients).
    """
    cohorts = sorted({p.cohort_id for p in patients})
    if len(cohorts) < 2:
        raise ValueError("LOCO requires at least 2 distinct cohorts.")
    splits: dict[str, tuple[list[PatientData], list[PatientData]]] = {}
    for heldout in cohorts:
        in_dom = [p for p in patients if p.cohort_id != heldout]
        out_dom = [p for p in patients if p.cohort_id == heldout]
        assert_patient_disjoint(in_dom, out_dom)
        splits[heldout] = (in_dom, out_dom)
    return splits

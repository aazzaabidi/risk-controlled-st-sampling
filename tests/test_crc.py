"""Unit tests for Sections 3.3 & 11: Patient splits, CRC calibration, abstention, and HEST audit."""

import tempfile
from pathlib import Path
import unittest
import numpy as np

from rcst.crc import (
    PatientLossCurve,
    calibrate_crc_budget,
    evaluate_crc_on_test,
    verify_monotone_bounded_losses,
)
from rcst.data.hest_adapter import audit_hest_metadata_csv
from rcst.splits import assert_patient_disjoint
from rcst.types import PatientData


class TestCRCAndAudits(unittest.TestCase):
    def _make_curve(self, pid: str, losses: list[float]) -> PatientLossCurve:
        b_max = len(losses)
        return PatientLossCurve(
            patient_id=pid,
            reference_presence={0, 1},
            b_greedy=b_max,
            detected_by_budget={b: set() for b in range(1, b_max + 1)},
            loss_by_budget={b: losses[b - 1] for b in range(1, b_max + 1)},
        )

    def test_crc_abstains_when_sample_size_too_small(self) -> None:
        # N_cal = 4 => floor = 1/5 = 0.20; alpha = 0.15 < 0.20 => MUST abstain even with 0 loss!
        curves = [self._make_curve(f"P{i}", [0.0, 0.0, 0.0]) for i in range(4)]
        res = calibrate_crc_budget(curves, alpha=0.15, b_max=3)
        self.assertFalse(res.feasible_by_sample_size)
        self.assertTrue(res.abstained)
        self.assertIsNone(res.calibrated_budget)

        test_rep = evaluate_crc_on_test(res, curves)
        self.assertTrue(test_rep["abstained"])
        self.assertEqual(test_rep["marginal_test_risk"], 0.0)
        self.assertIsNone(test_rep["conditional_risk_non_abstained"])

    def test_crc_exact_threshold_selection(self) -> None:
        # N_cal = 9 => floor = 0.10.
        # B=1: R_hat = 0.50 => ub = 0.9*0.50 + 0.10 = 0.55 > 0.20
        # B=2: R_hat = 0.10 => ub = 0.9*0.10 + 0.10 = 0.19 <= 0.20 => choose B=2!
        curves = [self._make_curve(f"P{i}", [0.5, 0.1, 0.0]) for i in range(9)]
        self.assertTrue(verify_monotone_bounded_losses(curves, b_max=3))
        res = calibrate_crc_budget(curves, alpha=0.20, b_max=3)
        self.assertFalse(res.abstained)
        self.assertEqual(res.calibrated_budget, 2)
        self.assertAlmostEqual(res.cal_upper_bounds[2], 0.19, places=8)

    def test_crc_finite_sample_marginal_guarantee_monte_carlo(self) -> None:
        """Verify E[L_test(B_hat)] <= alpha under exchangeable draws (Angelopoulos et al., 2024)."""
        rng = np.random.default_rng(2026)
        alpha = 0.15
        n_cal = 19
        b_max = 5
        trials = 400
        test_losses = []

        for _ in range(trials):
            # Exchangeable monotone curves drawn i.i.d.
            all_curves = []
            for i in range(n_cal + 1):
                raw = rng.uniform(0.0, 0.7, size=b_max)
                monotone = np.sort(raw)[::-1].tolist()
                all_curves.append(self._make_curve(f"P{i}", monotone))
            cal = all_curves[:n_cal]
            test_pt = all_curves[n_cal]
            res = calibrate_crc_budget(cal, alpha=alpha, b_max=b_max)
            loss = 0.0 if res.abstained or res.calibrated_budget is None else test_pt.loss_by_budget[res.calibrated_budget]
            test_losses.append(loss)

        empirical_marginal_risk = float(np.mean(test_losses))
        # Should be <= alpha (plus tiny Monte Carlo SE ~0.015)
        self.assertLessEqual(empirical_marginal_risk, alpha + 0.025)

    def test_patient_leakage_guard(self) -> None:
        p1 = PatientData(patient_id="P1", cohort_id="C1", slides=[])
        p2 = PatientData(patient_id="P2", cohort_id="C1", slides=[])
        assert_patient_disjoint([p1], [p2])
        with self.assertRaises(ValueError):
            assert_patient_disjoint([p1], [p1, p2])

    def test_hest_metadata_csv_auditor_counts_unique_patients(self) -> None:
        csv_text = (
            "id,species,disease_state,organ,oncotree_code,st_technology,study_title,patient\n"
            "S1,Homo sapiens,Cancer,Breast,IDC,Visium,StudyA,P1\n"
            "S2,Homo sapiens,Cancer,Breast,IDC,Visium,StudyA,P1\n"
            "S3,Homo sapiens,Cancer,Breast,IDC,Visium,StudyB,P1\n"
            "S4,Homo sapiens,Cancer,Breast,IDC,Visium,StudyC,\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "HEST_mock.csv"
            p.write_text(csv_text, encoding="utf-8")
            rows = audit_hest_metadata_csv(p, alpha=0.20)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            # S1 & S2 share StudyA::P1 => 1 patient; S3 is StudyB::P1 => 2nd distinct patient!
            self.assertEqual(r["n_slides"], 4)
            self.assertEqual(r["n_unique_patients_explicit"], 2)
            self.assertEqual(r["slides_missing_patient_id"], 1)
            self.assertEqual(r["n_cohorts"], 3)
            self.assertTrue(r["loco_feasible_3plus_cohorts"])


if __name__ == "__main__":
    unittest.main()

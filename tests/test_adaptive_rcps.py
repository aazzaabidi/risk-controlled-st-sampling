"""Unit tests for the finalized Risk-Aligned Adaptive Sampling + Hoeffding-Bentkus RCPS / Marginal CRC."""

import math
import unittest
import numpy as np

from rcst.noisy_or import (
    AdaptiveCoreConfig,
    AdaptiveSelectionTrace,
    CoreGeometryAndTruth,
    compute_core_capture_probs_noisy_or,
    run_constrained_greedy_combined,
)
from rcst.rcps import (
    binomial_cdf,
    calibrate_crc_marginal_adaptive,
    calibrate_rcps_hoeffding_bentkus,
    hoeffding_bentkus_pvalue,
    min_n_cal_hoeffding_bentkus,
)


class TestAdaptiveNoisyORAndRCPS(unittest.TestCase):
    def test_noisy_or_exact_formula(self) -> None:
        # 1 member, 2 patches, 2 archetypes, 1 core containing both patches
        probs = np.array([[[0.2, 0.8], [0.5, 0.5]]])  # (M=1, U=2, A=2)
        w_u = np.array([2.0, 1.0])                    # nu_u * t_u
        patch_in_core = np.array([[True], [True]])

        c = compute_core_capture_probs_noisy_or(probs, w_u, patch_in_core)
        expected_a0 = 1.0 - ((1.0 - 0.2) ** 2.0) * ((1.0 - 0.5) ** 1.0)
        expected_a1 = 1.0 - ((1.0 - 0.8) ** 2.0) * ((1.0 - 0.5) ** 1.0)
        self.assertAlmostEqual(float(c[0, 0, 0]), expected_a0, places=10)
        self.assertAlmostEqual(float(c[0, 0, 1]), expected_a1, places=10)

    def test_hoeffding_bentkus_zero_loss_exact_identity(self) -> None:
        """Under zero observed calibration loss, p(theta) reduces identically to (1 - alpha)^N_cal."""
        for alpha in (0.10, 0.15, 0.20, 0.25):
            for n_cal in (5, 11, 20, 40):
                pv = hoeffding_bentkus_pvalue(0.0, n_cal=n_cal, alpha=alpha)
                self.assertAlmostEqual(pv, (1.0 - alpha) ** n_cal, places=12)

        self.assertEqual(min_n_cal_hoeffding_bentkus(0.20, 0.10), 11)
        self.assertEqual(min_n_cal_hoeffding_bentkus(0.15, 0.10), 15)
        self.assertEqual(min_n_cal_hoeffding_bentkus(0.10, 0.10), 22)

        # At emp_loss >= alpha, KL term = 1.0 and binomial CDF >= 0.5 so e*CDF >= 1.0 => p=1.0
        self.assertAlmostEqual(hoeffding_bentkus_pvalue(0.25, n_cal=20, alpha=0.20), 1.0, places=12)
        # Exact binomial CDF check for Bin(3, 0.5) <= 1 => (1 + 3)/8 = 0.5
        self.assertAlmostEqual(binomial_cdf(1, 3, 0.5), 0.5, places=12)

    def test_adaptive_stopping_monotone_nested_and_abstention_floor(self) -> None:
        # Construct minimal geometry with 3 separated cores
        geom = CoreGeometryAndTruth(
            slide_id="S1",
            patient_id="P1",
            eligible_centers_um=np.array([[0.0, 0.0], [2000.0, 0.0], [4000.0, 0.0]]),
            eligible_purity=np.array([0.8, 0.8, 0.8]),
            eligible_coverage=np.array([1.0, 1.0, 1.0]),
            conflict_mask=np.zeros((3, 3), dtype=bool),
            patch_in_core=np.eye(3, dtype=bool),
            w_u=np.array([1.0, 1.0, 1.0]),
            w_tilde=np.array([1 / 3, 1 / 3, 1 / 3]),
            total_w=3.0,
            n_core_arch_spots=np.array([[5, 0], [0, 5], [1, 1]], dtype=np.int32),
            present_archetypes={0, 1},
            is_eligible=True,
            n_qc_spots_total=12,
        )
        # 2 members, 3 cores, 2 archetypes
        core_cap = np.array([
            [[0.9, 0.05], [0.05, 0.9], [0.4, 0.4]],
            [[0.8, 0.10], [0.10, 0.8], [0.3, 0.3]],
        ])
        pres_probs = np.array([0.9, 0.9])
        omega = np.array([1.0, 1.0])
        cfg = AdaptiveCoreConfig(b_max=3, n_archetypes=2, lambda_spatial=0.25)

        trace = run_constrained_greedy_combined(geom, core_cap, pres_probs, omega, cfg)
        self.assertFalse(trace.used_abstention_floor)
        self.assertEqual(trace.k_max, 3)

        # Verify monotonic nested stopping & non-increasing loss across theta
        grid_asc = cfg.theta_grid_ascending()
        ks = [trace.stopping_k(float(th)) for th in grid_asc]
        ls = [trace.loss_at_theta(float(th)) for th in grid_asc]
        self.assertTrue(all(ks[i] <= ks[i + 1] for i in range(len(ks) - 1)))
        self.assertTrue(all(ls[i] >= ls[i + 1] - 1e-12 for i in range(len(ls) - 1)))
        self.assertEqual(trace.stopping_k(1.0), trace.k_max)

        # Verify abstention floor when Z_i < epsilon returns maximum feasible budget for ALL theta
        trace_floor = run_constrained_greedy_combined(geom, core_cap, np.array([0.0, 0.0]), omega, cfg)
        self.assertTrue(trace_floor.used_abstention_floor)
        for th in grid_asc:
            self.assertEqual(trace_floor.stopping_k(float(th)), trace_floor.k_max)

    def test_fixed_sequence_rcps_stops_at_first_failure_and_abstains_if_small_n(self) -> None:
        def make_trace(pid: str, losses_by_k: list[float], mol_trace: list[float]) -> AdaptiveSelectionTrace:
            return AdaptiveSelectionTrace(
                patient_id=pid,
                method="test",
                selected_cores=list(range(len(losses_by_k) - 1)),
                spatial_trace=mol_trace,
                molecular_trace=mol_trace,
                combined_trace=mol_trace,
                z_i=1.0,
                used_abstention_floor=False,
                is_eligible=True,
                present_archetypes={0, 1},
                loss_by_k=losses_by_k,
                runtime_sec=0.0,
            )

        grid = np.array([1.0, 0.8, 0.5, 0.2, 0.0])

        # Too small N_cal=5 for alpha=0.20, delta=0.10 (min_n=11) -> MUST abstain even with 0 loss!
        small_cal = [make_trace(f"P{i}", [1.0, 0.5, 0.0], [0.0, 0.6, 0.95]) for i in range(5)]
        res_small = calibrate_rcps_hoeffding_bentkus(small_cal, grid, alpha=0.20, delta=0.10)
        self.assertTrue(res_small.abstained)
        self.assertIsNone(res_small.calibrated_theta)

        # Sufficient N_cal=15 with 0 loss at k=2 (theta >= 0.8) and 0.5 loss at k=1 (theta=0.5)
        big_cal = [make_trace(f"P{i}", [1.0, 0.5, 0.0], [0.0, 0.6, 0.95]) for i in range(15)]
        res_big = calibrate_rcps_hoeffding_bentkus(big_cal, grid, alpha=0.20, delta=0.10)
        self.assertFalse(res_big.abstained)
        self.assertAlmostEqual(res_big.calibrated_theta, 0.8)  # 1.0 and 0.8 pass; 0.5 fails -> stops at 0.8!

        # Marginal CRC on same small cohort (N_cal=5): floor = 1/6 = 0.167 <= 0.20 -> CAN certify!
        res_crc = calibrate_crc_marginal_adaptive(small_cal, grid, alpha=0.20)
        self.assertFalse(res_crc.abstained)
        self.assertAlmostEqual(res_crc.calibrated_theta, 0.8)

    def test_rcps_high_probability_guarantee_monte_carlo(self) -> None:
        """Empirical check that Pr[R(theta_hat_delta) <= alpha] >= 1 - delta over calibration draws."""
        rng = np.random.default_rng(2026)
        alpha, delta = 0.20, 0.10
        n_cal = 25
        grid = np.array([1.0, 0.7, 0.4, 0.0])
        # True population risks at the 4 thresholds: [0.08, 0.16, 0.30, 0.60]
        # Notice 0.4 and 0.0 violate R(theta) <= 0.20!
        true_risks = {1.0: 0.08, 0.7: 0.16, 0.4: 0.30, 0.0: 0.60}

        violations = 0
        trials = 300
        for _ in range(trials):
            # Generate coupled monotone Bernoulli losses matching true_risks
            u = rng.random(n_cal)
            cal_traces = []
            for i in range(n_cal):
                # loss(th) = 1[u_i < true_risks[th]], strictly non-increasing in th
                l_by_k = [
                    float(u[i] < true_risks[0.0]),
                    float(u[i] < true_risks[0.4]),
                    float(u[i] < true_risks[0.7]),
                    float(u[i] < true_risks[1.0]),
                ]
                cal_traces.append(
                    AdaptiveSelectionTrace(
                        patient_id=f"P{i}",
                        method="mc",
                        selected_cores=[0, 1, 2],
                        spatial_trace=[0.0, 0.4, 0.7, 1.0],
                        molecular_trace=[0.0, 0.4, 0.7, 1.0],
                        combined_trace=[0.0, 0.4, 0.7, 1.0],
                        z_i=1.0,
                        used_abstention_floor=False,
                        is_eligible=True,
                        present_archetypes={0},
                        loss_by_k=l_by_k,
                        runtime_sec=0.0,
                    )
                )
            res = calibrate_rcps_hoeffding_bentkus(cal_traces, grid, alpha=alpha, delta=delta)
            if not res.abstained and res.calibrated_theta is not None:
                if true_risks[res.calibrated_theta] > alpha + 1e-12:
                    violations += 1

        emp_violation_rate = violations / float(trials)
        # Must be well below delta=0.10 (Hoeffding-Bentkus is conservative)
        self.assertLessEqual(emp_violation_rate, delta + 0.02)


if __name__ == "__main__":
    unittest.main()

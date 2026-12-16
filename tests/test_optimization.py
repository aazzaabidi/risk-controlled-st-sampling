"""Unit tests for Sections 9 & 10: Submodular facility location, Lazy Greedy, and Exact ILP."""

import itertools
import unittest
import numpy as np

from rcst.optimization import (
    constrained_lazy_greedy,
    constrained_ordinary_greedy,
    facility_location_value,
    solve_exact_ilp,
)


class TestOptimization(unittest.TestCase):
    def test_lazy_greedy_matches_ordinary_greedy_identically(self) -> None:
        rng = np.random.default_rng(123)
        for trial in range(10):
            U, C = 40, 25
            w_u = rng.uniform(0.1, 2.0, size=U)
            a_us = rng.uniform(0.0, 1.0, size=(U, C))
            # Introduce intentional ties on trial 0
            if trial == 0:
                a_us[:, 1] = a_us[:, 0]
                a_us[:, 3] = a_us[:, 2]
            coords = rng.uniform(0.0, 3000.0, size=(C, 2))
            dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
            conflict = (dists < 800.0) & (~np.eye(C, dtype=bool))

            ord_res = constrained_ordinary_greedy(w_u, a_us, conflict, budget=6)
            lazy_res = constrained_lazy_greedy(w_u, a_us, conflict, budget=6)

            self.assertEqual(ord_res.selected_indices, lazy_res.selected_indices)
            np.testing.assert_allclose(ord_res.objective_trace, lazy_res.objective_trace, atol=1e-10)

            # Verify no conflicting pair was selected
            for a, b in itertools.combinations(lazy_res.selected_indices, 2):
                self.assertFalse(bool(conflict[a, b]))

    def test_exact_ilp_matches_brute_force_optimum(self) -> None:
        rng = np.random.default_rng(7)
        U, C, B = 20, 12, 4
        w_u = rng.uniform(0.5, 3.0, size=U)
        a_us = rng.uniform(0.0, 1.0, size=(U, C))
        coords = rng.uniform(0.0, 2000.0, size=(C, 2))
        dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        conflict = (dists < 700.0) & (~np.eye(C, dtype=bool))

        # Exhaustive brute-force ground truth
        brute_best = 0.0
        for r in range(1, B + 1):
            for comb in itertools.combinations(range(C), r):
                if any(conflict[i, j] for i, j in itertools.combinations(comb, 2)):
                    continue
                val = facility_location_value(w_u, a_us, list(comb))
                if val > brute_best:
                    brute_best = val

        ilp_res = solve_exact_ilp(w_u, a_us, conflict, budget=B, time_limit_sec=5.0)
        self.assertTrue(ilp_res.is_proven_optimal)
        self.assertAlmostEqual(ilp_res.optimal_value, brute_best, places=7)
        self.assertGreaterEqual(ilp_res.optimal_value + 1e-9, ilp_res.greedy_value)
        self.assertGreaterEqual(ilp_res.approximation_ratio, 0.0)
        self.assertLessEqual(ilp_res.approximation_ratio, 1.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()

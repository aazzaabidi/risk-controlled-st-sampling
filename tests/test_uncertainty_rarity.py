"""Unit tests for Sections 6 & 8: Disc-level uncertainty and rarity-weighted demand."""

import unittest
import numpy as np

from rcst.config import RarityConfig
from rcst.prediction import aggregate_disc_predictions_and_uncertainty
from rcst.rarity import (
    compute_normalized_rarity_weights,
    compute_rarity_weighted_patch_demand,
    estimate_false_positive_rarity_floor,
)
from rcst.types import CandidateDiscSet


class TestUncertaintyAndRarity(unittest.TestCase):
    def test_disc_aggregation_before_epistemic_variance(self) -> None:
        """Verify U_s^epi aggregates correlated patches inside a disc BEFORE taking variance."""
        # 2 ensemble members, 2 patches with equal weight inside 1 disc, 1 gene
        # Member 0 predicts [+1, -1] -> disc avg 0
        # Member 1 predicts [-1, +1] -> disc avg 0
        # Disc-level disagreement MUST be 0 (unlike naive patch-level variance which would be 1.0)!
        patch_member_preds = np.array([[[1.0], [-1.0]], [[-1.0], [1.0]]])  # (M=2, U=2, G=1)
        dset = CandidateDiscSet(
            slide_id="S",
            patient_id="P",
            all_centers_um=np.array([[0.0, 0.0]]),
            all_purity=np.array([0.8]),
            all_coverage=np.array([1.0]),
            all_st_evaluable=np.array([True]),
            all_st_spot_counts=np.array([10]),
            all_st_expression=np.array([[0.0]]),
            all_disc_spot_indices=[np.arange(10)],
            eligible_indices=np.array([0]),
            eligible_centers_um=np.array([[0.0, 0.0]]),
            q_uc=np.array([[50.0], [50.0]]),
            b_u=np.array([50.0, 50.0]),
            conflict_mask=np.array([[False]]),
            disc_radius_um=500.0,
            d_min_um=1000.0,
        )
        bundle = aggregate_disc_predictions_and_uncertainty(patch_member_preds, dset, uncertainty_scale_q=1.0)
        self.assertAlmostEqual(float(bundle.disc_epistemic_var[0]), 0.0, places=10)
        self.assertAlmostEqual(float(bundle.disc_uncertainty[0]), 0.0, places=10)

        # Now give genuine disc-level disagreement: member 0 -> +2, member 1 -> 0 => mean=1, var=1, U=1/(1+Q)
        patch_member_preds2 = np.array([[[2.0], [2.0]], [[0.0], [0.0]]])
        bundle2 = aggregate_disc_predictions_and_uncertainty(patch_member_preds2, dset, uncertainty_scale_q=3.0)
        self.assertAlmostEqual(float(bundle2.disc_epistemic_var[0]), 1.0, places=10)
        self.assertAlmostEqual(float(bundle2.disc_uncertainty[0]), 0.25, places=10)
        self.assertGreaterEqual(float(bundle2.disc_uncertainty[0]), 0.0)
        self.assertLess(float(bundle2.disc_uncertainty[0]), 1.0)

    def test_rarity_weights_peak_at_p_floor_for_default_gamma(self) -> None:
        p_floor = 0.04
        grid = np.array([0.0, 0.01, 0.04, 0.10, 0.50, 1.0])
        rho_tilde = compute_normalized_rarity_weights(grid, p_floor=p_floor, gamma=0.5)
        self.assertAlmostEqual(float(rho_tilde[0]), 0.0, places=10)
        self.assertAlmostEqual(float(rho_tilde[2]), 1.0, places=10)
        self.assertTrue(np.all((rho_tilde >= 0.0) & (rho_tilde <= 1.0 + 1e-12)))
        # Strictly decreases above p_floor for gamma=0.5
        self.assertLess(float(rho_tilde[3]), float(rho_tilde[2]))
        self.assertLess(float(rho_tilde[4]), float(rho_tilde[3]))

        # Also check gamma < 0.5 stays bounded in [0, 1]
        rho_g03 = compute_normalized_rarity_weights(np.linspace(0.0, 1.0, 200), p_floor=0.05, gamma=0.3)
        self.assertTrue(np.all((rho_g03 >= 0.0) & (rho_g03 <= 1.0 + 1e-12)))

    def test_rarity_floor_edge_cases_and_demand(self) -> None:
        cfg = RarityConfig(min_floor_epsilon=0.02)
        # Fewer than 5 absent observations -> explicit fallback to min_floor_epsilon
        p_floor, n_abs = estimate_false_positive_rarity_floor(
            [np.array([0.5, 0.5])], [{0, 1}], cfg
        )
        self.assertEqual(n_abs, 0)
        self.assertAlmostEqual(p_floor, 0.02)

        b_u = np.array([10.0, 20.0])
        pi_ur = np.array([[1.0, 0.0], [0.0, 1.0]])
        rho_tilde = np.array([0.2, 1.0])
        w_u = compute_rarity_weighted_patch_demand(b_u, pi_ur, rho_tilde, lambda_rare=0.5)
        self.assertAlmostEqual(float(w_u[0]), 10.0 * 1.1)
        self.assertAlmostEqual(float(w_u[1]), 20.0 * 1.5)


if __name__ == "__main__":
    unittest.main()

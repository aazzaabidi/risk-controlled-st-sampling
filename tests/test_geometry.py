"""Unit tests for Section 5: Physical disc geometry and multiplicity correction."""

import math
import unittest
import numpy as np

from rcst.config import GeometryConfig
from rcst.geometry import (
    circle_circle_intersection_area,
    construct_candidate_discs,
    verify_separation_constraint,
)
from rcst.types import SlideData


class TestGeometry(unittest.TestCase):
    def test_d_min_invariant_enforced(self) -> None:
        with self.assertRaises(ValueError):
            GeometryConfig(disc_radius_um=500.0, d_min_um=999.0).validate()

    def test_multiplicity_corrected_area_no_double_counting(self) -> None:
        """Heavily overlapping patches must still give coverage <= 1.0 and conserved area."""
        # Create a 2000 x 2000 um patch block with 50% overlap (step=100, size=200)
        xs = np.arange(0.0, 2001.0, 100.0)
        ys = np.arange(0.0, 2001.0, 100.0)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        p_coords = np.column_stack([gx.ravel(), gy.ravel()])
        U = p_coords.shape[0]

        # Dense ST spots covering the whole block
        s_coords = p_coords.copy()
        slide = SlideData(
            slide_id="S1",
            patient_id="P1",
            cohort_id="C1",
            patch_coords_um=p_coords,
            patch_size_um=200.0,
            patch_embeddings=np.zeros((U, 4)),
            patch_tumor_purity=np.full(U, 0.8),
            spot_coords_um=s_coords,
            spot_expression=np.ones((U, 3)),
            spot_qc_pass=np.ones(U, dtype=bool),
            spot_qc_weight=np.ones(U),
        )

        cfg = GeometryConfig(
            disc_radius_um=400.0,
            grid_spacing_um=400.0,
            d_min_um=800.0,
            tau_purity=0.5,
            tau_coverage=0.8,
            quadrature_step_um=25.0,
            m_disc=5,
        )
        dset = construct_candidate_discs(slide, cfg, restrict_to_st_capture_region=True)
        self.assertGreater(dset.n_eligible, 0)
        self.assertTrue(np.all(dset.all_coverage <= 1.0 + 1e-9))

        # Interior disc area sum_u q_uc should closely match pi * R^2 (not 4x due to overlap!)
        exact_disc_area = math.pi * (400.0**2)
        col_areas = np.sum(dset.q_uc, axis=0)
        max_col_area = float(np.max(col_areas))
        self.assertAlmostEqual(max_col_area / exact_disc_area, 1.0, delta=0.03)

    def test_circle_intersection_and_separation(self) -> None:
        # Identical circles overlap 100%; tangent circles overlap 0%
        a_same = circle_circle_intersection_area(10.0, 10.0, np.array([0.0, 20.0]))
        self.assertAlmostEqual(a_same[0], math.pi * 100.0, places=5)
        self.assertAlmostEqual(a_same[1], 0.0, places=5)

        centers = np.array([[0.0, 0.0], [1000.0, 0.0], [500.0, 0.0]])
        self.assertTrue(verify_separation_constraint(centers, [0, 1], 1000.0))
        self.assertFalse(verify_separation_constraint(centers, [0, 2], 1000.0))


if __name__ == "__main__":
    unittest.main()

"""Unit and end-to-end faithfulness tests for Stage 5 Dual Explainability."""

from __future__ import annotations

import unittest
import numpy as np

from rcst.adaptive_pipeline import fit_frozen_adaptive_artifacts
from rcst.archetype_ensemble import estimate_patch_spot_density_nu
from rcst.data.synthetic import generate_synthetic_multicohort_dataset
from rcst.explainability import (
    audit_cohort_explainability_against_st,
    build_patient_explainability_report,
    compute_core_archetype_and_gene_profiles,
    compute_core_patch_attention,
)
from rcst.noisy_or import (
    AdaptiveCoreConfig,
    build_cores_and_ground_truth,
    compute_core_capture_probs_noisy_or,
    run_constrained_greedy_combined,
)


class TestDualExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = AdaptiveCoreConfig(
            core_radius_um=500.0,
            grid_stride_um=300.0,
            separation_margin_um=0.0,
            tau_purity=0.30,
            tau_coverage=0.50,
            b_max=6,
            n_archetypes=6,
            lambda_spatial=0.25,
            alpha=0.20,
            delta=0.10,
        )
        patients, _ = generate_synthetic_multicohort_dataset(n_patients=24, n_cohorts=2, seed=123)
        cls.train_patients = patients[:16]
        cls.test_patients = patients[16:]
        cls.artifacts, _ = fit_frozen_adaptive_artifacts(
            cls.train_patients,
            cls.cfg,
            ensemble_size=5,
            seed=123,
        )

    def test_patch_attention_and_exact_contrastive_advantage(self) -> None:
        slide = self.test_patients[0].primary_slide
        nu_u = estimate_patch_spot_density_nu(slide)
        geom = build_cores_and_ground_truth(slide, self.artifacts.archetype_model, nu_u, self.cfg)
        mem_probs = self.artifacts.ensemble.predict_member_probs(slide.patch_embeddings)
        core_cap = compute_core_capture_probs_noisy_or(mem_probs, geom.w_u, geom.patch_in_core)
        pres_probs = self.artifacts.presence_calibrator.predict_presence_probs(mem_probs, geom.w_u)

        trace = run_constrained_greedy_combined(
            geom=geom,
            core_capture_probs=core_cap,
            presence_probs=pres_probs,
            archetype_weights=self.artifacts.archetype_weights,
            cfg=self.cfg,
        )
        self.assertGreaterEqual(len(trace.selected_cores), 2)

        report = build_patient_explainability_report(
            geom=geom,
            selected_cores=trace.selected_cores,
            member_patch_probs=mem_probs,
            core_capture_probs=core_cap,
            presence_probs=pres_probs,
            archetype_weights=self.artifacts.archetype_weights,
            archetype_model=self.artifacts.archetype_model,
            cfg=self.cfg,
            neighbor_radius_factor=2.5,
        )
        self.assertEqual(len(report.core_explanations), len(trace.selected_cores))

        found_neighbor = False
        for c_exp in report.core_explanations:
            idx, w = compute_core_patch_attention(geom, c_exp.core_idx)
            self.assertTrue(np.array_equal(idx, c_exp.patch_attention_indices))
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=6)
            self.assertTrue(np.all(geom.patch_in_core[idx, c_exp.core_idx]))

            expected_g = c_exp.mean_archetype_probs @ self.artifacts.archetype_model.centroids
            np.testing.assert_allclose(c_exp.projected_gene_signature, expected_g, atol=1e-10)

            for nb in c_exp.contrastive_neighbors:
                found_neighbor = True
                # Exact additive decomposition identity
                self.assertAlmostEqual(
                    nb.total_gain_advantage,
                    nb.molecular_gain_advantage + nb.spatial_gain_advantage,
                    places=10,
                )
                # Greedy optimality at step k: selected core x must beat feasible nearby competitor z
                self.assertGreaterEqual(nb.total_gain_advantage, -1e-9)
                self.assertGreaterEqual(nb.ensemble_agreement_x, 0.0)
                self.assertLessEqual(nb.ensemble_agreement_x, 1.0)
                self.assertGreater(len(nb.top_differential_gene_indices), 0)

        self.assertTrue(found_neighbor, "Expected at least one nearby rejected neighbor in N(x).")
        K = len(trace.selected_cores)
        self.assertEqual(report.inter_core_pred_cosine.shape, (K, K))
        np.testing.assert_allclose(report.inter_core_pred_cosine, report.inter_core_pred_cosine.T, atol=1e-10)

    def test_cohort_st_grounded_explainability_audit(self) -> None:
        slides, geoms, sel_lists, mem_list, cap_list, pres_list = [], [], [], [], [], []
        for p in self.test_patients:
            s = p.primary_slide
            nu_u = estimate_patch_spot_density_nu(s)
            geom = build_cores_and_ground_truth(s, self.artifacts.archetype_model, nu_u, self.cfg)
            mem_probs = self.artifacts.ensemble.predict_member_probs(s.patch_embeddings)
            core_cap = compute_core_capture_probs_noisy_or(mem_probs, geom.w_u, geom.patch_in_core)
            pres_probs = self.artifacts.presence_calibrator.predict_presence_probs(mem_probs, geom.w_u)
            trace = run_constrained_greedy_combined(
                geom, core_cap, pres_probs, self.artifacts.archetype_weights, self.cfg
            )
            slides.append(s)
            geoms.append(geom)
            sel_lists.append(trace.selected_cores[:3])
            mem_list.append(mem_probs)
            cap_list.append(core_cap)
            pres_list.append(pres_probs)

        audit = audit_cohort_explainability_against_st(
            slides=slides,
            geoms=geoms,
            selected_cores_per_patient=sel_lists,
            member_probs_per_patient=mem_list,
            core_capture_probs_per_patient=cap_list,
            presence_probs_per_patient=pres_list,
            archetype_weights=self.artifacts.archetype_weights,
            archetype_model=self.artifacts.archetype_model,
            cfg=self.cfg,
            top_k_markers=10,
        )
        self.assertGreater(audit.n_selected_cores_audited, 0)
        self.assertGreater(audit.n_contrastive_swaps_audited, 0)
        # On well-structured synthetic data, H&E-projected gene profiles should correlate strongly with true ST
        self.assertGreater(audit.gene_signature_pearson_mean, 0.35)
        self.assertGreater(audit.ensemble_marker_jaccard_stability, 0.50)
        self.assertGreaterEqual(audit.diff_marker_topk_recall_mean, 0.0)
        self.assertLessEqual(audit.diff_marker_topk_recall_mean, 1.0)


if __name__ == "__main__":
    unittest.main()

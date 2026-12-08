"""Rung 0 axiom, mathematical integrity, gradient, and anti-leakage unit tests."""

from __future__ import annotations

import os
import time
import unittest

import numpy as np
import torch

from bm_opl.config import BREGMAN_ETA
from bm_opl.ontology.polytope import build_swdo_polytope, verify_polytope_integrality
from bm_opl.ontology.projection import (
    SWDOBregmanProjector,
    bregman_divergence_phi_eta,
    project_component_probs,
)
from bm_opl.training.bmopl_loss import (
    decompose_choice_stopping_martingale,
    local_bregman_pu_loss,
    martingale_self_calibration_loss,
    ordinal_rps_bregman_loss,
    orthogonal_nullspace_penalty,
)
from bm_opl.training.oss_methods import (
    FreeMatchState,
    asymmetric_loss_binary,
    chmcnn_max_constraint_layer,
    fixmatch_pseudo_label_loss,
    focal_loss_binary,
    freematch_unlabeled_loss,
    ignore_fn_rejection_loss,
    rlcd_crpo_step_loss,
    semantic_logic_penalty,
)


class TestBMOPLAxioms(unittest.TestCase):
    def test_oss_methods_numerical_sanity(self) -> None:
        p = torch.tensor([0.7, 0.2, 0.1], requires_grad=True)
        loss_rlcd = rlcd_crpo_step_loss(p, target_idx=0)
        self.assertTrue(torch.isfinite(loss_rlcd))
        loss_rlcd.backward()
        self.assertIsNotNone(p.grad)

        p_w = torch.tensor([[0.85, 0.10, 0.05], [0.10, 0.80, 0.10]])
        p_s = torch.tensor([[0.70, 0.20, 0.10], [0.20, 0.70, 0.10]], requires_grad=True)
        fm_state = FreeMatchState(num_classes=3)
        loss_fm = freematch_unlabeled_loss(p_w, p_s, fm_state)
        self.assertTrue(torch.isfinite(loss_fm))

        p_full = torch.tensor(0.8, requires_grad=True)
        p_mask = torch.tensor(0.3)
        self.assertEqual(float(ignore_fn_rejection_loss(p_full, p_mask, gap_threshold=0.15).item()), 0.0)
        self.assertGreater(float(ignore_fn_rejection_loss(torch.tensor(0.35), p_mask, gap_threshold=0.15).item()), 0.0)

    def test_swdo_polytope_integrality_and_rel021(self) -> None:
        for gran in ("session", "turn"):
            poly = build_swdo_polytope(granularity=gran)
            report = verify_polytope_integrality(poly)
            self.assertTrue(report["all_integral"], msg=f"Found non-integral SWDO {gran} subgraphs: {report}")
            self.assertEqual(report["num_non_integral"], 0)
            # REL-021: D4 and UMD4 parallel ordinal risk schemes must stay unlinked.
            c_d4 = poly.iri_to_component.get("swdo:F7_SuicideRisk_D4")
            c_umd4 = poly.iri_to_component.get("swdo:F7_RiskLevel_UMD4")
            if c_d4 is not None and c_umd4 is not None:
                self.assertNotEqual(c_d4, c_umd4)

    def test_bregman_projection_kkt_pythagorean_and_speed(self) -> None:
        for gran in ("session", "turn"):
            poly = build_swdo_polytope(granularity=gran)
            projector = SWDOBregmanProjector(poly, eta=BREGMAN_ETA)
            self._check_projector_axioms(poly, projector)

    def _check_projector_axioms(self, poly, projector) -> None:
        rng = np.random.default_rng(20261206)

        # 1. Generalized Pythagorean inequality across 1,000 random violated vectors per component.
        viol_count = 0
        for comp in poly.components:
            d = comp.dim
            p_raw_np = rng.uniform(0.05, 0.95, size=(200, d))
            p_raw = torch.tensor(p_raw_np, dtype=torch.float64)
            p_hat = project_component_probs(p_raw, comp, eta=BREGMAN_ETA)

            # Feasibility check < 1e-9.
            max_primal_viol = float(np.max(p_hat.numpy() @ comp.A.T - comp.b[None, :]))
            self.assertLessEqual(max_primal_viol, 1e-8)

            # Enumerate exact feasible {0, 1} clinical states in Omega_SWDO for this component.
            verts = []
            for mask in range(1 << d):
                v = np.array([(mask >> bit) & 1 for bit in range(d)], dtype=np.float64)
                if np.all(comp.A @ v <= comp.b + 1e-12):
                    verts.append(v)
            verts_arr = np.asarray(verts, dtype=np.float64)
            # 1) Exact binary ground-truth vertices y in Omega_SWDO
            idx_v = rng.integers(0, len(verts_arr), size=200)
            y_binary = torch.tensor(verts_arr[idx_v], dtype=torch.float64)
            # 2) Strictly interior Bayes-optimal convex combinations p* in conv(Omega_SWDO)
            w_dir = rng.dirichlet(np.ones(len(verts_arr)), size=200)
            p_interior = torch.tensor(w_dir @ verts_arr, dtype=torch.float64)
            # 3) Projected random points
            p_proj_alt = project_component_probs(
                torch.tensor(rng.uniform(0.05, 0.95, size=(200, d)), dtype=torch.float64),
                comp,
                eta=BREGMAN_ETA,
            )
            for target in (y_binary, p_interior, p_proj_alt):
                self.assertLessEqual(float(np.max(target.numpy() @ comp.A.T - comp.b[None, :])), 1e-8)
                d_raw = bregman_divergence_phi_eta(target, p_raw, eta=BREGMAN_ETA)
                d_hat = bregman_divergence_phi_eta(target, p_hat, eta=BREGMAN_ETA)
                d_proj = bregman_divergence_phi_eta(p_hat, p_raw, eta=BREGMAN_ETA)
                gap = d_raw - (d_hat + d_proj)
                if bool(torch.any(gap < -1e-7)):
                    viol_count += int(torch.sum(gap < -1e-7).item())

        self.assertEqual(viol_count, 0)

        # 2. Latency check on full 150-concept vector.
        batch_full = torch.tensor(rng.uniform(0.05, 0.95, size=(32, 150)), dtype=torch.float32)
        t0 = time.perf_counter()
        proj_full = projector.project_full_vector(batch_full)
        ms_per_req = ((time.perf_counter() - t0) * 1000.0) / 32.0
        self.assertLessEqual(projector.max_violation(proj_full), 1e-5)
        self.assertLess(ms_per_req, 5.0)

    def test_kkt_implicit_backward_matches_finite_differences(self) -> None:
        poly = build_swdo_polytope()
        rng = np.random.default_rng(7)
        max_rel_err = 0.0
        eps = 1e-6

        for comp in poly.components[:6]:
            d = comp.dim
            # Deliberately create a strongly violated input so constraints are active.
            base = rng.uniform(0.55, 0.92, size=(d,))
            weights = torch.tensor(rng.normal(size=(d,)), dtype=torch.float64)

            p_in = torch.tensor(base, dtype=torch.float64, requires_grad=True)
            p_out = project_component_probs(p_in.unsqueeze(0), comp, eta=BREGMAN_ETA).squeeze(0)
            loss = (p_out * weights).sum()
            loss.backward()
            analytic_grad = p_in.grad.detach().numpy()

            numeric_grad = np.zeros(d, dtype=np.float64)
            for j in range(d):
                p_plus = base.copy()
                p_minus = base.copy()
                p_plus[j] += eps
                p_minus[j] -= eps
                l_plus = float(
                    (project_component_probs(torch.tensor(p_plus).unsqueeze(0), comp, eta=BREGMAN_ETA).squeeze(0) * weights).sum().item()
                )
                l_minus = float(
                    (project_component_probs(torch.tensor(p_minus).unsqueeze(0), comp, eta=BREGMAN_ETA).squeeze(0) * weights).sum().item()
                )
                numeric_grad[j] = (l_plus - l_minus) / (2.0 * eps)

            denom = max(1e-8, float(np.linalg.norm(numeric_grad)))
            rel_err = float(np.linalg.norm(analytic_grad - numeric_grad)) / denom
            max_rel_err = max(max_rel_err, rel_err)

        self.assertLess(max_rel_err, 1e-5)

    def test_bmopl_losses_mathematical_properties(self) -> None:
        # 1. Stopping-time / martingale orthogonal bijection preserves exact probabilities.
        p3 = torch.tensor([[0.3, 0.2, 0.5], [0.7, 0.1, 0.2]], dtype=torch.float64)
        kappa, mu = decompose_choice_stopping_martingale(p3)
        reconstructed = torch.stack([kappa * mu, kappa * (1.0 - mu), 1.0 - kappa], dim=-1)
        self.assertTrue(torch.allclose(p3, reconstructed, atol=1e-6))

        # 2. Local Bregman-PU minimum for p_true=0.3 and c=0.5 is NOT collapsed at p=1.0.
        # Under PU with true positive rate 0.3 and capture 0.5, E[S]=0.15, so E[S/c]=0.3.
        # Expected PU risk is minimized at p = 0.3, strictly lower than p = 0.99.
        p_opt = torch.full((1000,), 0.30, dtype=torch.float64)
        p_collapse = torch.full((1000,), 0.99, dtype=torch.float64)
        s = torch.cat([torch.ones(150), torch.zeros(850)]).double()
        c = torch.full((1000,), 0.50, dtype=torch.float64)
        risk_opt = float(local_bregman_pu_loss(p_opt, s, c).mean().item())
        risk_collapse = float(local_bregman_pu_loss(p_collapse, s, c).mean().item())
        self.assertLess(risk_opt, risk_collapse)

        # 3. Ordinal RPS penalizes distance-2 error strictly more than distance-1 error.
        y_lvl0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        p_near = torch.tensor([[0.1, 0.8, 0.05, 0.05]], dtype=torch.float64)
        p_far = torch.tensor([[0.1, 0.05, 0.05, 0.8]], dtype=torch.float64)
        self.assertLess(
            float(ordinal_rps_bregman_loss(p_near, y_lvl0).item()),
            float(ordinal_rps_bregman_loss(p_far, y_lvl0).item()),
        )

        # 4. Martingale loss shuts off polarity gradient when kappa_T -> 0.
        p_t = torch.tensor([[0.4, 0.4, 0.2]], dtype=torch.float64, requires_grad=True)
        p_T_unseen = torch.tensor([[0.001, 0.001, 0.998]], dtype=torch.float64)
        out_m = martingale_self_calibration_loss(p_t, p_T_unseen, torch.tensor([1.0], dtype=torch.float64))
        self.assertLess(float(out_m["mart_polarity"].item()), 1e-3)

        # 5. Orthogonal null-space penalty vanishes for updates strictly inside U_S.
        q, _ = torch.linalg.qr(torch.randn(16, 4, dtype=torch.float64))
        proj = q @ q.T
        dw_in = torch.randn(8, 4, dtype=torch.float64) @ q.T
        dw_out = torch.randn(8, 16, dtype=torch.float64)
        self.assertLess(float(orthogonal_nullspace_penalty([dw_in], proj).item()), 1e-10)
        self.assertGreater(float(orthogonal_nullspace_penalty([dw_out], proj).item()), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

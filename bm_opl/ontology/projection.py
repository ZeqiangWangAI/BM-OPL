"""Exact first-argument Bregman projection onto SWDO polytope with KKT implicit backward.

Minimizes D_{Phi_eta}(m || p_tilde) subject to A m <= b, 0 < m < 1, where:
    Phi_eta(u) = 0.5 * ||u||_2^2 + eta * sum_i (u_i log u_i - u_i),  eta = 0.20.

Because the log barrier enforces m_i > 0 automatically, only upper bounds m_i <= 1 - eps
and SWDO linear inequalities A m <= b enter the dual. Each small connected component
(|C_r| <= 8) is solved in float64 via projected damped Newton in dual space to <1e-10 KKT
accuracy, and backward uses the exact KKT implicit-function Jacobian:
    dL / dp_tilde = H_tilde * H^{-1} * (v - A_act^T (A_act H^{-1} A_act^T)^{-1} A_act H^{-1} v),
where H = diag(1 + eta / p_hat) and H_tilde = diag(1 + eta / p_tilde).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from bm_opl.config import BREGMAN_ETA
from bm_opl.ontology.polytope import PolytopeComponent, SWDOPolytope

_PROB_EPS = 1e-6


def bregman_divergence_phi_eta(
    u: torch.Tensor,
    v: torch.Tensor,
    eta: float = BREGMAN_ETA,
) -> torch.Tensor:
    """Elementwise sum Bregman divergence D_{Phi_eta}(u || v) along the last dimension."""
    u_safe = u.clamp(min=_PROB_EPS)
    v_safe = v.clamp(min=_PROB_EPS)
    quad = 0.5 * (u - v).pow(2)
    # Handle exact u = 0 cleanly: lim_{u->0+} u log(u/v) = 0.
    kl_term = torch.where(u > 0, u * (torch.log(u_safe) - torch.log(v_safe)), torch.zeros_like(u))
    kl_gen = kl_term - u + v
    return (quad + eta * kl_gen).sum(dim=-1)


def _solve_scalar_exp_plus_eta_w(r: np.ndarray, eta: float) -> np.ndarray:
    """Solve exp(w) + eta * w = r for m = exp(w) > 0 to float64 machine precision (~1e-14).

    Strictly convex monotone 1D equation; 6 Newton steps in log-space are overflow-free
    for all r in [-1e4, +1e4].
    """
    # Safe initial guess in both regimes (r >> 0 -> m ~ r; r << 0 -> w ~ r / eta).
    w = np.where(r > eta, np.log(np.maximum(r, 1e-12)), r / eta)
    w = np.clip(w, -80.0, 20.0)
    for _ in range(8):
        ew = np.exp(w)
        f = ew + eta * w - r
        fp = ew + eta
        step = f / fp
        w = np.clip(w - step, -80.0, 20.0)
        if float(np.max(np.abs(step))) < 1e-13:
            break
    return np.exp(w)


def _build_minimal_A_ext(comp: PolytopeComponent) -> tuple[np.ndarray, np.ndarray]:
    """Append upper bound m_j <= 1.0 ONLY for variables j with a negative entry in comp.A.

    For any variable j with A[:, j] >= 0 and lam >= 0, stationarity gives
    m_j + eta log m_j = p0_j + eta log p0_j - (A^T lam)_j <= p0_j + eta log p0_j < 1.0,
    so m_j < 1.0 holds strictly automatically without needing a dual multiplier.
    """
    neg_cols = np.flatnonzero(np.any(comp.A < 0.0, axis=0))
    if neg_cols.size == 0:
        return comp.A.astype(np.float64), comp.b.astype(np.float64)
    ub = np.zeros((neg_cols.size, comp.dim), dtype=np.float64)
    ub[np.arange(neg_cols.size), neg_cols] = 1.0
    A_ext = np.vstack([comp.A.astype(np.float64), ub])
    b_ext = np.concatenate([comp.b.astype(np.float64), np.ones(neg_cols.size, dtype=np.float64)])
    return A_ext, b_ext


def _project_batch_np(
    p_tilde_batch: np.ndarray,
    A_ext: np.ndarray,
    b_ext: np.ndarray,
    eta: float,
    max_iter: int = 25,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact float64 Bertsekas projected dual Newton for a batch (B, d) of violated vectors."""
    B, d = p_tilde_batch.shape
    m_con = A_ext.shape[0]
    p0 = p_tilde_batch.astype(np.float64)
    lam = np.zeros((B, m_con), dtype=np.float64)
    base_r = p0 + eta * np.log(p0)
    log_p0 = np.log(p0)
    eye_m = np.eye(m_con, dtype=np.float64)[None, :, :]
    A_T = A_ext.T

    def eval_dual(lv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = base_r - lv @ A_ext  # (B, d)
        m_val = _solve_scalar_exp_plus_eta_w(r, eta)
        quad = 0.5 * np.sum((m_val - p0) ** 2, axis=1)
        kl = np.sum(m_val * (np.log(np.maximum(m_val, 1e-300)) - log_p0) - m_val + p0, axis=1)
        res = m_val @ A_T - b_ext[None, :]  # (B, m_con)
        neg_dual = -(quad + eta * kl + np.sum(lv * res, axis=1))
        grad_neg_dual = -res  # (B, m_con)
        return neg_dual, grad_neg_dual, m_val

    J_cur, g_cur, m_cur = eval_dual(lam)

    for _ in range(max_iter):
        primal_viol = np.max(-g_cur, axis=1)
        comp_viol = np.max(np.abs(lam * g_cur), axis=1)
        active_rows = (primal_viol > tol) | (comp_viol > tol)
        if not np.any(active_rows):
            break

        idx = np.flatnonzero(active_rows)
        lam_a = lam[idx]
        g_a = g_cur[idx]
        J_a = J_cur[idx]
        m_a = m_cur[idx]
        p0_a = p0[idx]
        base_r_a = base_r[idx]
        log_p0_a = log_p0[idx]
        Ba = idx.shape[0]

        free = ~((lam_a <= 1e-14) & (g_a > 0.0))  # (Ba, m_con)
        inv_H = 1.0 / (1.0 + eta / np.maximum(m_a, 1e-30))  # (Ba, d)

        if m_con == 1:
            # Closed-form 1D scalar Newton (zero linear-system solve overhead).
            h_scalar = np.sum((A_ext[0][None, :] ** 2) * inv_H, axis=1, keepdims=True)
            d_dir = np.where(free, -g_a / np.maximum(h_scalar, 1e-12), 0.0)
        else:
            # Pure BLAS batched Hessian: (Ba, m_con, m_con) = (A * inv_H) @ A^T
            Hess = (A_ext[None, :, :] * inv_H[:, None, :]) @ A_T
            free_f = free.astype(np.float64)
            mask_2d = free_f[:, :, None] * free_f[:, None, :]
            diag_scale = np.maximum(1.0, np.max(np.diagonal(Hess, axis1=1, axis2=2), axis=1))
            reg = (1e-12 * diag_scale)[:, None, None] * eye_m
            Hess_m = Hess * mask_2d + (1.0 - free_f[:, :, None]) * eye_m + reg
            g_m = g_a * free_f
            d_dir = -np.linalg.solve(Hess_m, g_m[:, :, None])[:, :, 0] * free_f

        # Vectorized projected Armijo backtracking with float64 KKT-optimality fast accept.
        alpha = np.ones(Ba, dtype=np.float64)
        pending = np.ones(Ba, dtype=bool)
        lam_next = lam_a.copy()
        J_next = J_a.copy()
        g_next = g_a.copy()
        m_next = m_a.copy()

        for _ls in range(25):
            if not np.any(pending):
                break
            pi = np.flatnonzero(pending)
            a_p = alpha[pi][:, None]
            lam_try = np.maximum(0.0, lam_a[pi] + a_p * d_dir[pi])
            delta = lam_try - lam_a[pi]
            slope = np.sum(g_a[pi] * delta, axis=1)
            bad_slope = slope >= 0.0
            if np.any(bad_slope):
                lam_try[bad_slope] = np.maximum(0.0, lam_a[pi][bad_slope] - a_p[bad_slope] * g_a[pi][bad_slope])
                delta = lam_try - lam_a[pi]
                slope = np.sum(g_a[pi] * delta, axis=1)

            r_t = base_r_a[pi] - lam_try @ A_ext
            m_t = _solve_scalar_exp_plus_eta_w(r_t, eta)
            quad_t = 0.5 * np.sum((m_t - p0_a[pi]) ** 2, axis=1)
            kl_t = np.sum(m_t * (np.log(np.maximum(m_t, 1e-300)) - log_p0_a[pi]) - m_t + p0_a[pi], axis=1)
            res_t = m_t @ A_T - b_ext[None, :]
            J_t = -(quad_t + eta * kl_t + np.sum(lam_try * res_t, axis=1))
            g_t = -res_t

            kkt_ok = (np.max(-g_t, axis=1) <= tol) & (np.max(np.abs(lam_try * g_t), axis=1) <= tol)
            round_tol = 1e-14 * (1.0 + np.abs(J_a[pi]))
            step_norm = np.linalg.norm(delta, axis=1)
            ok = kkt_ok | (J_t <= J_a[pi] + 1e-4 * slope + round_tol) | (step_norm < 1e-15)
            if np.any(ok):
                acc = pi[ok]
                lam_next[acc] = lam_try[ok]
                J_next[acc] = J_t[ok]
                g_next[acc] = g_t[ok]
                m_next[acc] = m_t[ok]
                pending[acc] = False
            alpha[pi[~ok]] *= 0.5

        lam[idx] = lam_next
        J_cur[idx] = J_next
        g_cur[idx] = g_next
        m_cur[idx] = m_next

    return m_cur, lam


def _project_single_vector_np(
    p_tilde: np.ndarray,
    A_ext: np.ndarray,
    b_ext: np.ndarray,
    eta: float,
    max_iter: int = 30,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-vector wrapper around exact vectorized batch dual Newton."""
    p0 = np.clip(p_tilde.astype(np.float64), _PROB_EPS, 1.0 - _PROB_EPS)
    if float(np.max(A_ext @ p0 - b_ext)) <= tol:
        return p0, np.zeros(A_ext.shape[0], dtype=np.float64)
    out, lams = _project_batch_np(p0[None, :], A_ext, b_ext, eta=eta, max_iter=max_iter, tol=tol)
    return out[0], lams[0]


def _backward_single_vector_np(
    p_tilde: np.ndarray,
    p_hat: np.ndarray,
    lam: np.ndarray,
    grad_out: np.ndarray,
    A_ext: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Exact KKT implicit-function VJP for dL / dp_tilde."""
    active = lam > 1e-9
    v = grad_out.astype(np.float64)
    if not np.any(active):
        return v

    p0 = np.clip(p_tilde.astype(np.float64), _PROB_EPS, 1.0 - _PROB_EPS)
    ph = np.maximum(p_hat.astype(np.float64), 1e-30)

    H_diag = 1.0 + eta / ph
    H_tilde_diag = 1.0 + eta / p0
    inv_H = 1.0 / H_diag

    A_act = A_ext[active]
    # Reduce linearly dependent active rows via SVD/QR if degenerate.
    if A_act.shape[0] > 1:
        _, s_vals, vt = np.linalg.svd(A_act, full_matrices=False)
        rank = int(np.sum(s_vals > 1e-10 * s_vals[0]))
        if rank < A_act.shape[0]:
            A_act = vt[:rank]

    S = (A_act * inv_H[None, :]) @ A_act.T
    rhs = A_act @ (inv_H * v)
    reg = 1e-12 * max(1.0, float(np.max(np.diag(S))))
    try:
        u = np.linalg.solve(S + reg * np.eye(S.shape[0]), rhs)
    except np.linalg.LinAlgError:
        u = np.linalg.lstsq(S + reg * np.eye(S.shape[0]), rhs, rcond=None)[0]

    proj_v = v - (A_act.T @ u)
    return H_tilde_diag * inv_H * proj_v


class _ComponentBregmanProjectionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        p_tilde: torch.Tensor,
        A_ext_np: np.ndarray,
        b_ext_np: np.ndarray,
        eta: float,
    ) -> torch.Tensor:
        orig_dtype = p_tilde.dtype
        orig_device = p_tilde.device
        p_np = p_tilde.detach().to(device="cpu", dtype=torch.float64).numpy()
        flat = p_np.reshape(-1, p_np.shape[-1])
        out = np.empty_like(flat)
        lams = np.zeros((flat.shape[0], A_ext_np.shape[0]), dtype=np.float64)

        # Vectorized feasibility pre-filter so feasible rows pay near-zero overhead.
        clipped = np.clip(flat, _PROB_EPS, 1.0 - _PROB_EPS)
        max_viol = np.max(clipped @ A_ext_np.T - b_ext_np[None, :], axis=1)
        violated_idx = np.flatnonzero(max_viol > 1e-11)
        out[:] = clipped
        if violated_idx.size > 0:
            ph_b, lv_b = _project_batch_np(clipped[violated_idx], A_ext_np, b_ext_np, eta=eta)
            out[violated_idx] = ph_b
            lams[violated_idx] = lv_b

        ctx.A_ext_np = A_ext_np
        ctx.eta = eta
        ctx.p_tilde_np = clipped
        ctx.p_hat_np = out
        ctx.lams_np = lams
        ctx.orig_shape = p_np.shape
        return torch.from_numpy(out.reshape(p_np.shape)).to(device=orig_device, dtype=orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        orig_dtype = grad_output.dtype
        orig_device = grad_output.device
        g_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1, ctx.p_hat_np.shape[-1])
        grad_in = np.empty_like(g_np)

        active_rows = np.any(ctx.lams_np > 1e-9, axis=1)
        grad_in[~active_rows] = g_np[~active_rows]
        for idx in np.flatnonzero(active_rows):
            grad_in[idx] = _backward_single_vector_np(
                ctx.p_tilde_np[idx],
                ctx.p_hat_np[idx],
                ctx.lams_np[idx],
                g_np[idx],
                ctx.A_ext_np,
                ctx.eta,
            )

        grad_tensor = torch.from_numpy(grad_in.reshape(ctx.orig_shape)).to(
            device=orig_device, dtype=orig_dtype
        )
        return grad_tensor, None, None, None


def project_component_probs(
    p_tilde: torch.Tensor,
    comp: PolytopeComponent,
    eta: float = BREGMAN_ETA,
) -> torch.Tensor:
    """Differentiably project p_tilde (..., d) onto exact component polytope A p <= b, 0 < p <= 1."""
    A_ext, b_ext = _build_minimal_A_ext(comp)
    return _ComponentBregmanProjectionFn.apply(p_tilde, A_ext, b_ext, float(eta))


class SWDOBregmanProjector(nn.Module):
    """Parameter-free terminal projection layer onto M_SWDO for arbitrary concept subsets."""

    def __init__(self, polytope: SWDOPolytope, eta: float = BREGMAN_ETA) -> None:
        super().__init__()
        self.polytope = polytope
        self.eta = float(eta)
        self._comp_ext: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for comp in polytope.components:
            self._comp_ext[comp.component_id] = _build_minimal_A_ext(comp)

    def project_full_vector(self, p_tilde: torch.Tensor) -> torch.Tensor:
        """Project full 150-concept presence probabilities (..., 150) onto M_SWDO."""
        if p_tilde.shape[-1] != len(self.polytope.operational_iris):
            raise ValueError(
                f"Expected last dim {len(self.polytope.operational_iris)}, got {p_tilde.shape[-1]}"
            )
        p_out = p_tilde.clamp(min=_PROB_EPS, max=1.0 - _PROB_EPS).clone()
        for comp in self.polytope.components:
            idxs = [self.polytope.iri_to_index[iri] for iri in comp.iris]
            sub = p_out[..., idxs]
            A_ext, b_ext = self._comp_ext[comp.component_id]
            proj = _ComponentBregmanProjectionFn.apply(sub, A_ext, b_ext, self.eta)
            p_out[..., idxs] = proj
        return p_out

    def project_query_dict(
        self,
        present_probs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Project any dictionary {concept_iri: prob_tensor} over complete present components.

        For a component C_r whose concepts are all present in `present_probs`, runs exact
        joint projection; for partial subsets containing at least one induced constraint row,
        runs exact projection onto the induced sub-constraints.
        """
        out = {k: v.clamp(min=_PROB_EPS, max=1.0 - _PROB_EPS) for k, v in present_probs.items()}
        present_set = set(out.keys())
        for comp in self.polytope.components:
            overlap = [iri for iri in comp.iris if iri in present_set]
            if len(overlap) < 2:
                continue
            if len(overlap) == comp.dim:
                stacked = torch.stack([out[iri] for iri in comp.iris], dim=-1)
                A_ext, b_ext = self._comp_ext[comp.component_id]
                proj = _ComponentBregmanProjectionFn.apply(stacked, A_ext, b_ext, self.eta)
                for i, iri in enumerate(comp.iris):
                    out[iri] = proj[..., i]
                continue

            # Induced sub-constraints whose every non-zero variable lies inside `overlap`.
            local_map = {iri: i for i, iri in enumerate(comp.iris)}
            keep_cols = [local_map[iri] for iri in overlap]
            drop_cols = [i for i in range(comp.dim) if i not in keep_cols]
            sub_rows = []
            sub_rhs = []
            for r_idx in range(comp.num_constraints):
                row = comp.A[r_idx]
                if np.all(row[drop_cols] == 0.0):
                    sub_rows.append(row[keep_cols])
                    sub_rhs.append(comp.b[r_idx])
            if not sub_rows:
                continue
            A_sub = np.vstack(sub_rows)
            b_sub = np.array(sub_rhs, dtype=np.float64)
            d_sub = len(overlap)
            A_ext = np.vstack([A_sub, np.eye(d_sub, dtype=np.float64)])
            b_ext = np.concatenate([b_sub, np.ones(d_sub, dtype=np.float64)])
            stacked = torch.stack([out[iri] for iri in overlap], dim=-1)
            proj = _ComponentBregmanProjectionFn.apply(stacked, A_ext, b_ext, self.eta)
            for i, iri in enumerate(overlap):
                out[iri] = proj[..., i]
        return out

    def max_violation(self, p_full: torch.Tensor) -> float:
        """Compute maximum linear constraint violation across all 150 operational concepts."""
        p_np = p_full.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1, p_full.shape[-1])
        worst = 0.0
        for comp in self.polytope.components:
            idxs = [self.polytope.iri_to_index[iri] for iri in comp.iris]
            viol = float(np.max(p_np[:, idxs] @ comp.A.T - comp.b[None, :]))
            worst = max(worst, viol)
        return max(0.0, worst)

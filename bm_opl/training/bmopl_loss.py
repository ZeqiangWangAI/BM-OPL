"""BM-OPL unified objective: Bregman proper scoring, local PU, stopping-time martingale, and nullspace protection."""

from __future__ import annotations

import torch

from bm_opl.config import BREGMAN_ETA, DEFAULT_LAMBDA_MART, DEFAULT_LAMBDA_ORTH
from bm_opl.ontology.projection import bregman_divergence_phi_eta

_EPS = 1e-6


def decompose_choice_stopping_martingale(probs_3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bijective orthogonal decomposition of 3-way Choice (p_pos, p_neg, p_insuff).

    Returns:
      kappa: disclosure completeness p_pos + p_neg in (0, 1)  (monotone non-decreasing / 1-kappa supermartingale)
      mu:    conditional latent polarity p_pos / (p_pos + p_neg) in (0, 1) (Doob martingale)
    """
    p_pos = probs_3[..., 0].clamp(min=_EPS, max=1.0 - _EPS)
    p_neg = probs_3[..., 1].clamp(min=_EPS, max=1.0 - _EPS)
    kappa = (p_pos + p_neg).clamp(min=_EPS, max=1.0 - _EPS)
    mu = (p_pos / kappa).clamp(min=_EPS, max=1.0 - _EPS)
    return kappa, mu


def rebalance_choice_after_projection(probs_3: torch.Tensor, p_pos_proj: torch.Tensor) -> torch.Tensor:
    """Propagate projected presence probability p_hat^+ back into 3-way Choice simplex."""
    p_pos_new = p_pos_proj.clamp(min=_EPS, max=1.0 - 2.0 * _EPS)
    rem_old = (probs_3[..., 1] + probs_3[..., 2]).clamp(min=_EPS)
    rem_new = (1.0 - p_pos_new).clamp(min=_EPS)
    scale = rem_new / rem_old
    p_neg_new = (probs_3[..., 1] * scale).clamp(min=_EPS)
    p_ins_new = (probs_3[..., 2] * scale).clamp(min=_EPS)
    out = torch.stack([p_pos_new, p_neg_new, p_ins_new], dim=-1)
    return out / out.sum(dim=-1, keepdim=True)


def binary_bregman_score(
    target_prob: torch.Tensor,
    pred_prob: torch.Tensor,
    eta: float = BREGMAN_ETA,
) -> torch.Tensor:
    """Strictly proper binary Bregman divergence D_{Phi_eta}((y, 1-y) || (p, 1-p))."""
    u = torch.stack([target_prob, 1.0 - target_prob], dim=-1)
    v = torch.stack([pred_prob.clamp(min=_EPS, max=1.0 - _EPS), (1.0 - pred_prob).clamp(min=_EPS, max=1.0 - _EPS)], dim=-1)
    return bregman_divergence_phi_eta(u, v, eta=eta)


def ordinal_rps_bregman_loss(
    pred_probs: torch.Tensor,
    target_probs: torch.Tensor,
    eta: float = BREGMAN_ETA,
) -> torch.Tensor:
    """Strictly proper ordinal Ranked Probability Score + eta * KL over K ordered levels."""
    K = pred_probs.shape[-1]
    if K < 2:
        raise ValueError(f"Ordinal score requires K >= 2, got {K}")
    p = pred_probs.clamp(min=_EPS)
    p = p / p.sum(dim=-1, keepdim=True)
    y = target_probs.to(dtype=p.dtype)

    cdf_p = torch.cumsum(p[..., :-1], dim=-1)
    cdf_y = torch.cumsum(y[..., :-1], dim=-1)
    rps = (cdf_p - cdf_y).pow(2).mean(dim=-1)

    kl_term = torch.where(y > 0, y * (torch.log(y.clamp(min=_EPS)) - torch.log(p)), torch.zeros_like(y))
    kl = kl_term.sum(dim=-1)
    return rps + eta * kl


def local_bregman_pu_loss(
    pred_pos: torch.Tensor,
    s_observed: torch.Tensor,
    c_capture: torch.Tensor,
    eta: float = BREGMAN_ETA,
) -> torch.Tensor:
    """Strictly proper Composite Bregman-PU loss for narrowerMatch concepts (SPEC §2.4).

    Under dataset-local SCAR capture rate c_{d,c} = P(S_{d,c}=1 | Y_c=1, D=d),
    the observed label probability is q_{d,c}(x) = c_{d,c} * p_c(x). Evaluating the
    strictly proper Bregman divergence D_{Phi_eta}(S_{d,c} || c_{d,c} * p_c) is
    strictly proper per single sample with unique Bayes minimizer p_c*(x) = P(Y_c=1 | x, d),
    bounded gradients, and zero negative-risk clipping bias (Elkan-Noto 2008 / Menon et al. 2015).
    """
    c = c_capture.clamp(min=0.25, max=1.0)
    q_obs = (c * pred_pos.clamp(min=_EPS, max=1.0 - _EPS)).clamp(min=_EPS, max=1.0 - _EPS)
    return binary_bregman_score(s_observed, q_obs, eta=eta)


def broad_disjunction_bregman_loss(
    pred_pos_members: torch.Tensor,
    eta: float = BREGMAN_ETA,
) -> torch.Tensor:
    """Exact Bregman loss for a positive broadMatch disjunction L = OR(C_1, ..., C_k) = 1.

    Projects onto the disjunctive face {m in (0,1)^k : sum_j m_j >= 1}. When sum(p_j) >= 1
    the sample already satisfies the disjunction (0 loss); otherwise evaluates the exact
    minimum-Bregman distance to the hyperplane sum(m_j) = 1 via the dominant probability mass.
    """
    p = pred_pos_members.clamp(min=_EPS, max=1.0 - _EPS)
    s = p.sum(dim=-1)
    # Disjunctive probability capped at 1 matches the hyperplane sum(m) >= 1 boundary cleanly.
    eff = s.clamp(max=1.0 - _EPS)
    active = (s < 1.0).to(dtype=p.dtype)
    return active * binary_bregman_score(torch.ones_like(eff), eff, eta=eta)


def martingale_self_calibration_loss(
    probs_t: torch.Tensor,
    probs_T: torch.Tensor,
    identifiability_gate: torch.Tensor,
    probs_T_perm: torch.Tensor | None = None,
    eta: float = BREGMAN_ETA,
) -> dict[str, torch.Tensor]:
    """Stopping-time / Doob martingale loss on (x_{<=t}, x_{<=T}) pairs (SPEC §2.3 & §2.6).

    Args:
      probs_t: 3-way Choice probabilities at prefix t, shape (..., 3).
      probs_T: 3-way Choice probabilities at full dialogue T, shape (..., 3).
      identifiability_gate: e_hat_c(x)^{1/2} in [0, 1], shape (...).
      probs_T_perm: optional 3-way Choice probabilities under permuted options (already unpermuted
                    back to canonical order) for permutation-group invariance.
    """
    kappa_t, mu_t = decompose_choice_stopping_martingale(probs_t)
    kappa_T, mu_T = decompose_choice_stopping_martingale(probs_T.detach())

    alpha = identifiability_gate.detach().clamp(min=0.0, max=1.0) * kappa_T
    mart_polarity = (alpha * binary_bregman_score(mu_T, mu_t, eta=eta)).mean()
    kappa_mono = torch.clamp(kappa_t - kappa_T, min=0.0).pow(2).mean()

    if probs_T_perm is not None:
        perm_inv = bregman_divergence_phi_eta(probs_T_perm.detach(), probs_T, eta=eta).mean()
    else:
        perm_inv = torch.zeros_like(mart_polarity)

    total = mart_polarity + kappa_mono + perm_inv
    return {
        "total": total,
        "mart_polarity": mart_polarity,
        "kappa_mono": kappa_mono,
        "perm_inv": perm_inv,
    }


def orthogonal_nullspace_penalty(
    delta_weights: list[torch.Tensor],
    proj_U_S: torch.Tensor,
) -> torch.Tensor:
    """Compute sum || Delta_W (I - Pi_{U_S}) ||_F^2 to preserve unseen Tier-Z geometry (SPEC §2.5).

    Supports LoRA effective weight updates Delta_W = B @ A with right dimension matching proj_U_S.
    """
    if not delta_weights:
        return torch.tensor(0.0, device=proj_U_S.device, dtype=proj_U_S.dtype)
    eye = torch.eye(proj_U_S.shape[0], device=proj_U_S.device, dtype=proj_U_S.dtype)
    orth_proj = eye - proj_U_S
    total = torch.tensor(0.0, device=proj_U_S.device, dtype=proj_U_S.dtype)
    for dw in delta_weights:
        dw_f = dw.to(dtype=orth_proj.dtype)
        if dw_f.shape[-1] == orth_proj.shape[0]:
            projected = dw_f @ orth_proj
        elif dw_f.shape[0] == orth_proj.shape[0]:
            projected = orth_proj @ dw_f
        else:
            raise ValueError(
                f"Delta weight shape {tuple(dw_f.shape)} incompatible with proj_U_S {tuple(orth_proj.shape)}"
            )
        total = total + projected.pow(2).sum()
    return total


def combine_bmopl_total_loss(
    supervised_loss: torch.Tensor,
    martingale_loss: torch.Tensor | None = None,
    orth_penalty: torch.Tensor | None = None,
    lambda_mart: float = DEFAULT_LAMBDA_MART,
    lambda_orth: float = DEFAULT_LAMBDA_ORTH,
) -> torch.Tensor:
    total = supervised_loss
    if martingale_loss is not None and lambda_mart > 0.0:
        total = total + lambda_mart * martingale_loss
    if orth_penalty is not None and lambda_orth > 0.0:
        total = total + lambda_orth * orth_penalty
    return total

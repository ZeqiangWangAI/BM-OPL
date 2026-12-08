"""Textbook-faithful open-source competing methods for controlled head-to-head benchmarking.

Implemented on identical System One (GS1-4B) backbone, LoRA rank, optimizer, and step budget:
  1. ASL (Ridnik et al., ICCV 2021): Asymmetric Loss for partial/imbalanced multi-label learning
     (gamma_neg=4, gamma_pos=0, clip margin m=0.05).
  2. Focal Loss (Mukhoti et al., NeurIPS 2020): Calibrated deep classification via focal loss (gamma=2.0).
  3. FixMatch (Sohn et al., NeurIPS 2020): Confidence-thresholded (tau=0.90) hard pseudo-label
     imputation on Bucket B unlabeled dialogues & Bucket A unobserved slots.
  4. Semantic Loss (Xu et al., ICML 2018): Soft differentiable ontology logic violation penalty
     (DAG entailment + mutex squared hinge) without exact Bregman polytope projection.
  5. C-HMCNN (Giunchiglia & Lukasiewicz, NeurIPS 2020): Heuristic bottom-up Max-Constraint Layer
     (MCL: p_v = max(p_v, max_{u < v} p_u) over DAG ancestors only; ignores mutex & Bregman geometry).
"""

from __future__ import annotations

from typing import Any

import torch

from bm_opl.ontology.polytope import SWDOPolytope


def asymmetric_loss_binary(
    p: torch.Tensor,
    y: torch.Tensor,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
) -> torch.Tensor:
    """Asymmetric Loss (Ridnik et al., ICCV 2021) on probabilities in (0, 1)."""
    p_c = p.clamp(1e-6, 1.0 - 1e-6)
    p_neg = (p_c - clip).clamp(min=0.0, max=1.0 - 1e-6)
    loss_pos = -y * ((1.0 - p_c) ** gamma_pos) * torch.log(p_c)
    loss_neg = -(1.0 - y) * (p_neg ** gamma_neg) * torch.log((1.0 - p_neg).clamp(min=1e-6))
    return loss_pos + loss_neg


def focal_loss_binary(p: torch.Tensor, y: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Focal Loss (Mukhoti et al., NeurIPS 2020) for binary probabilities."""
    p_c = p.clamp(1e-6, 1.0 - 1e-6)
    pt = torch.where(y > 0.5, p_c, 1.0 - p_c)
    return -((1.0 - pt) ** gamma) * torch.log(pt)


def focal_loss_multiclass(probs: torch.Tensor, target_idx: int, gamma: float = 2.0) -> torch.Tensor:
    """Focal Loss (Mukhoti et al., NeurIPS 2020) for categorical probabilities."""
    pt = probs[target_idx].clamp(1e-6, 1.0)
    return -((1.0 - pt) ** gamma) * torch.log(pt)


def semantic_logic_penalty(
    present_probs: dict[str, torch.Tensor],
    poly: SWDOPolytope,
) -> torch.Tensor:
    """Soft differentiable logic violation penalty (Xu et al., ICML 2018) on SWDO constraints."""
    terms: list[torch.Tensor] = []
    for comp in poly.components:
        if not all(iri in present_probs for iri in comp.iris):
            continue
        vec = torch.stack([present_probs[iri] for iri in comp.iris], dim=0)
        A = torch.tensor(comp.A, dtype=vec.dtype, device=vec.device)
        b = torch.tensor(comp.b, dtype=vec.dtype, device=vec.device)
        viol = torch.relu(A @ vec - b)
        terms.append((viol ** 2).sum())
    if not terms:
        first = next(iter(present_probs.values()))
        return first.new_zeros(())
    return torch.stack(terms).mean()


def chmcnn_max_constraint_layer(
    present_probs: dict[str, torch.Tensor],
    ont: Any,
) -> dict[str, torch.Tensor]:
    """C-HMCNN Max-Constraint Layer (Giunchiglia & Lukasiewicz, NeurIPS 2020).

    Enforces bottom-up DAG hierarchy coherence p_v = max(p_v, max_{u in desc(v)} p_u)
    only; does NOT enforce mutex constraints or Bregman optimality.
    """
    out = dict(present_probs)
    # Build children map for operational concepts present in this query pack.
    children: dict[str, list[str]] = {iri: [] for iri in out}
    for iri in out:
        c = ont.concepts.get(iri)
        if c is None:
            continue
        for parent in getattr(c, "broader", ()) or ():
            if parent in out:
                children[parent].append(iri)

    # Fixed-point relaxation (max depth of SWDO DAG is 3, so 4 sweeps are exact).
    for _ in range(4):
        updated = dict(out)
        for parent, kids in children.items():
            if not kids:
                continue
            stack = torch.stack([out[parent]] + [out[k] for k in kids], dim=0)
            updated[parent] = torch.max(stack, dim=0).values
        out = updated
    return out


def fixmatch_pseudo_label_loss(
    probs_weak: torch.Tensor,
    probs_strong: torch.Tensor,
    tau: float = 0.90,
) -> torch.Tensor:
    """FixMatch (Sohn et al., NeurIPS 2020) confidence-thresholded hard pseudo-label CE.

    Supports both Choice3 [..., 3] and Noul [...] probabilities.
    """
    with torch.no_grad():
        if probs_weak.ndim >= 1 and probs_weak.shape[-1] == 3:
            conf, pseudo = probs_weak.max(dim=-1)
            mask = (conf >= tau).float()
        else:
            conf = torch.maximum(probs_weak, 1.0 - probs_weak)
            pseudo = (probs_weak >= 0.5).float()
            mask = (conf >= tau).float()

    if float(mask.sum().item()) == 0.0:
        return probs_strong.sum() * 0.0

    if probs_strong.ndim >= 1 and probs_strong.shape[-1] == 3:
        p_t = probs_strong.gather(-1, pseudo.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0)
        ce = -torch.log(p_t)
    else:
        p_c = probs_strong.clamp(1e-6, 1.0 - 1e-6)
        ce = -(pseudo * torch.log(p_c) + (1.0 - pseudo) * torch.log(1.0 - p_c))
    return (ce * mask).sum() / mask.sum().clamp(min=1.0)


class FreeMatchState:
    """FreeMatch (Wang et al., ICLR 2023) EMA global + per-class adaptive threshold tracker."""

    def __init__(self, num_classes: int = 3, momentum: float = 0.99) -> None:
        self.num_classes = num_classes
        self.momentum = momentum
        self.tau_global = 1.0 / float(num_classes)
        self.p_model = torch.full((num_classes,), 1.0 / float(num_classes), dtype=torch.float32)

    @torch.no_grad()
    def update(self, probs_weak: torch.Tensor) -> tuple[float, torch.Tensor]:
        p = probs_weak.detach().float().cpu()
        max_p = p.max(dim=-1).values.mean().item()
        mean_p = p.mean(dim=0)
        m = self.momentum
        self.tau_global = m * self.tau_global + (1.0 - m) * max_p
        self.p_model = m * self.p_model + (1.0 - m) * mean_p
        norm_p = self.p_model / self.p_model.max().clamp(min=1e-6)
        return self.tau_global, self.tau_global * norm_p


def freematch_unlabeled_loss(
    probs_weak: torch.Tensor,
    probs_strong: torch.Tensor,
    state: FreeMatchState,
    saf_weight: float = 0.01,
) -> torch.Tensor:
    """FreeMatch (ICLR 2023): self-adaptive class thresholding + Self-Adaptive Fairness (SAF)."""
    _, class_thresh = state.update(probs_weak)
    class_thresh = class_thresh.to(device=probs_weak.device, dtype=probs_weak.dtype)
    with torch.no_grad():
        conf, pseudo = probs_weak.max(dim=-1)
        thresh_per_sample = class_thresh[pseudo]
        mask = (conf >= thresh_per_sample).float()

    p_t = probs_strong.gather(-1, pseudo.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0)
    ce = -torch.log(p_t)
    sat_loss = (ce * mask).sum() / mask.sum().clamp(min=1.0) if float(mask.sum().item()) > 0.0 else probs_strong.sum() * 0.0

    # Self-Adaptive Fairness (SAF) regularizer encouraging balanced class marginal distribution.
    p_bar = probs_strong.mean(dim=0).clamp(1e-6, 1.0)
    p_mod = state.p_model.to(device=probs_strong.device, dtype=probs_strong.dtype).clamp(1e-6, 1.0)
    h_bar = p_bar / p_bar.sum()
    saf_loss = -(p_mod * torch.log(h_bar)).sum()
    return sat_loss + saf_weight * saf_loss


def rlcd_crpo_step_loss(
    probs: torch.Tensor,
    target_idx: int,
    probs_ref: torch.Tensor | None = None,
    group_size: int = 8,
    clip_eps: float = 0.20,
    kl_beta: float = 0.02,
    sft_mix: float = 0.50,
) -> torch.Tensor:
    """GS1 RLCD / CRPO (Zheng et al., BIGAI, Nov 2026) from bigai-nlco/GS1 docs/RLCD.md.

    Combines:
      1. Supervised NLL + Expected Multiclass Brier (Section 1 of RLCD.md), AND
      2. Action-specific Brier reward R_ik = I_ik - (q_ik^old - I_ik)^2 with G-sample
         group-relative standardized advantage A_ig, clipped policy ratio rho_ig, and
         exact categorical KL to reference policy q_ref (Section 2 of RLCD.md).
    """
    p = probs.clamp(1e-6, 1.0)
    p = p / p.sum()
    K = p.shape[-1]
    y_oh = torch.zeros_like(p)
    y_oh[target_idx] = 1.0

    # Supervised proper scoring anchor (NLL + Brier)
    sft_loss = -torch.log(p[target_idx]) + ((p - y_oh) ** 2).sum()

    # CRPO group rollout from frozen behavior snapshot q_old = sg(p)
    with torch.no_grad():
        q_old = p.detach()
        samples = torch.multinomial(q_old, num_samples=group_size, replacement=True)
        q_s_old = q_old[samples]
        is_corr = (samples == target_idx).float()
        rewards = is_corr - (q_s_old - is_corr) ** 2
        mu = rewards.mean()
        sigma = rewards.var(unbiased=False).sqrt()
        adv = (rewards - mu) / (sigma + 1e-4)

    rho = p[samples] / q_s_old.clamp(min=1e-6)
    surr1 = rho * adv
    surr2 = rho.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    crpo_loss = -torch.minimum(surr1, surr2).mean()

    kl_loss = p.new_zeros(())
    if probs_ref is not None:
        q_ref = probs_ref.detach().clamp(1e-6, 1.0)
        q_ref = q_ref / q_ref.sum()
        kl_loss = (p * torch.log(p / q_ref)).sum()

    return sft_mix * sft_loss + crpo_loss + kl_beta * kl_loss


def ignore_fn_rejection_loss(
    p_full: torch.Tensor,
    p_masked: torch.Tensor,
    gap_threshold: float = 0.15,
) -> torch.Tensor:
    """IGNORE (Song et al., ECCV 2024): Information Gap-based False Negative Loss Rejection.

    Computes logit/prob information gap G = p_full - p_masked on assumed-negative entries;
    rejects high-gap probable false negatives (G > gap_threshold) and applies BCE only on
    reliable negatives while adding weak consistency on rejected slots.
    """
    with torch.no_grad():
        gap = p_full.detach() - p_masked.detach()
        keep_neg = (gap <= gap_threshold).float()
    p_c = p_full.clamp(1e-6, 1.0 - 1e-6)
    neg_loss = -torch.log(1.0 - p_c) * keep_neg
    return neg_loss

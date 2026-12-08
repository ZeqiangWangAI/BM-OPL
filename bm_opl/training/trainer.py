"""Unified single-stage BM-OPL trainer supporting progressive RSI Rung 1..5 toggles.

Modes (1:1 with SPEC §4):
  - closed_world_ce    : unobserved concepts treated as absent + standard CE (negative baseline)
  - scoped_masked_ce   : exact observed scope CE only (strong supervised baseline)
  - r1_scoped_breg_pu  : Phi_eta proper scoring + Hajek IPW + dataset-local Bregman-PU + M=16 mixed pack
  - r2_onto_proj       : R1 + parameter-free terminal SWDO exact Bregman projection Pi_M^{Phi_eta}
  - r3_martingale      : R2 + stopping-time/martingale decomposition on Bucket B + permutation invariance
  - r4_full_bmopl      : R3 + 50% anonymous definitions + U_S^perp orthogonal null-space protection
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from bm_opl.config import (
    BREGMAN_ETA,
    COMPILED_DATA_DIR,
    DEFAULT_LAMBDA_MART,
    DEFAULT_LAMBDA_ORTH,
    DEFAULT_SEED,
    DEV_HOLDOUT_8_IRIS,
    MIXED_QUERY_PACK_SIZE,
    RUNS_DIR,
    STATIC_CONSTANTS_DIR,
)
from bm_opl.eval.probes import (
    evaluate_martingale_attribution,
    measure_companion_query_drift,
    measure_option_flip_rate,
)
from bm_opl.eval.run_dev_eval import evaluate_gs1_on_dev_calib, load_jsonl
from bm_opl.models.clef_adapter import ClefSystemOneAdapter
from bm_opl.models.gs1_adapter import (
    GS1SystemOneAdapter,
    build_concept_question,
    format_dialogue_state,
)
from bm_opl.ontology.polytope import SWDOPolytope, build_swdo_polytope
from bm_opl.ontology.projection import SWDOBregmanProjector, bregman_divergence_phi_eta
from bm_opl.registry.whitelist import load_sys1_registry
from bm_opl.training.bmopl_loss import (
    binary_bregman_score,
    broad_disjunction_bregman_loss,
    combine_bmopl_total_loss,
    local_bregman_pu_loss,
    martingale_self_calibration_loss,
    ordinal_rps_bregman_loss,
    orthogonal_nullspace_penalty,
    rebalance_choice_after_projection,
)

from bm_opl.training.oss_methods import (
    FreeMatchState,
    asymmetric_loss_binary,
    chmcnn_max_constraint_layer,
    fixmatch_pseudo_label_loss,
    focal_loss_binary,
    focal_loss_multiclass,
    freematch_unlabeled_loss,
    ignore_fn_rejection_loss,
    rlcd_crpo_step_loss,
    semantic_logic_penalty,
)

VALID_MODES = (
    "closed_world_ce",
    "scoped_masked_ce",
    "r1_scoped_breg_pu",
    "r2_onto_proj",
    "r3_martingale",
    "r4_full_bmopl",
    "asl",
    "focal",
    "fixmatch",
    "semantic_loss",
    "c_hmcnn",
    "rlcd_crpo",
    "freematch",
    "ignore_spml",
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def compute_model_native_tier_s_projector(
    adapter: GS1SystemOneAdapter,
    tier_s_iris: list[str],
    ont,
) -> torch.Tensor:
    """Compute Pi_{U_S} directly in the model's own hidden space (works for 0.8B/2B/4B/9B identically)."""
    device = adapter.device
    embs = []
    emb_layer = adapter.model.get_input_embeddings()
    for iri in tier_s_iris:
        c = ont.concepts[iri]
        text = f"{c.definition} {c.boundary_rules}".strip()
        ids = adapter.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        t_ids = torch.tensor([ids[:256]], dtype=torch.long, device=device)
        vec = emb_layer(t_ids).float().mean(dim=1).squeeze(0)
        vec = F.normalize(vec, p=2, dim=-1)
        embs.append(vec.cpu().numpy())
    mat = np.vstack(embs).astype(np.float64)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    keep = s > (1e-4 * s[0])
    q = vt[keep].T
    proj = (q @ q.T).astype(np.float32)
    return torch.from_numpy(proj).to(device=device)


def attach_lora_and_unfreeze_head(
    adapter: GS1SystemOneAdapter,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> tuple[list[tuple[str, torch.nn.Module]], list[torch.nn.Parameter]]:
    """Attach LoRA to GS1 language_model projections while keeping decision_head fully trainable."""
    model = adapter.model
    # Freeze everything first, including vision tower.
    for p in model.parameters():
        p.requires_grad = False

    # Discover linear projection target names present in GS1TextModel.
    candidate_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"}
    present_targets = set()
    for name, mod in model.language_model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in candidate_targets and isinstance(mod, torch.nn.Linear):
            present_targets.add(leaf)
    if not present_targets:
        raise RuntimeError("No target linear layers found in GS1 language_model for LoRA")

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=sorted(present_targets),
        bias="none",
    )
    model.language_model = get_peft_model(model.language_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Ensure inputs_embeds carry requires_grad=True so LoRA layers receive gradients under checkpointing.
    emb = model.get_input_embeddings()
    if emb is not None:
        emb.register_forward_hook(
            lambda _m, _inp, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) and torch.is_grad_enabled() else out
        )

    # Keep native FP32 decision_head + calibrator trainable.
    for p in model.decision_head.parameters():
        p.requires_grad = True
    if hasattr(model, "calibrator"):
        for p in model.calibrator.parameters():
            p.requires_grad = True

    # Collect decision_head linear layers whose input dim equals hidden_size for U_S^perp protection.
    hidden_size = int(model.config.text_config.hidden_size)
    orth_targets: list[tuple[str, torch.nn.Module]] = []
    for name, mod in model.decision_head.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.in_features == hidden_size:
            orth_targets.append((name, mod))

    trainable = [p for p in model.parameters() if p.requires_grad]
    return orth_targets, trainable


def _select_mixed_query_iris(
    ctx_obs: list[dict[str, Any]],
    allowed_tier_s: list[str],
    poly: SWDOPolytope,
    pack_size: int,
    rng: random.Random,
    include_companions: bool = True,
) -> list[str]:
    """Pack observed concepts FIRST (never starving gold observations), then SWDO component siblings, then random companions."""
    obs_iris = [
        o["concept_iri"] for o in ctx_obs if o["concept_iri"] in allowed_tier_s
    ]
    selected: list[str] = []
    seen: set[str] = set()

    def _add(iri: str) -> None:
        if iri not in seen and iri in allowed_tier_s:
            seen.add(iri)
            selected.append(iri)

    # 1. Always pack observed concepts first so multi-label clinical records (d4, pita) never starve.
    rng.shuffle(obs_iris)
    for iri in obs_iris:
        if len(selected) >= pack_size:
            break
        _add(iri)

    # 2. Expand full SWDO connected components of observed concepts so Pi_M^{Phi_eta} activates tightly.
    for iri in list(selected):
        if len(selected) >= pack_size:
            break
        comp_id = poly.iri_to_component.get(iri)
        if comp_id is not None:
            for c in poly.components[comp_id].iris:
                if len(selected) >= pack_size:
                    break
                _add(c)

    # 3. Fill remaining slots with random Tier-S companions to break dataset query-fingerprint shortcuts.
    if include_companions and len(selected) < pack_size:
        pool = [c for c in allowed_tier_s if c not in seen]
        rng.shuffle(pool)
        for iri in pool[: pack_size - len(selected)]:
            _add(iri)
    return selected[:pack_size]


def _compute_bucket_a_step_loss(
    adapter: GS1SystemOneAdapter,
    rec: dict[str, Any],
    mode: str,
    ont,
    poly_session: SWDOPolytope,
    poly_turn: SWDOPolytope,
    proj_session: SWDOBregmanProjector | None,
    proj_turn: SWDOBregmanProjector | None,
    allowed_tier_s: list[str],
    tier_s_to_col: dict[str, int],
    hajek_row: np.ndarray | None,
    e_hat_row: np.ndarray | None,
    pu_captures: dict[str, dict[str, float]],
    rng: random.Random,
    lambda_mart: float,
    anonymous_prob: float,
    pack_size: int,
    max_chars: int = 4800,
    chunk_size: int = 4,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    turns = rec["turns"]
    ds = rec["dataset_id"]

    # Leak-free session-level training: EVERY positive and negative observation shares the
    # identical full-session prompt (NEVER inject [TARGET_TURN] hints from first_turn_index,
    # which would leak present vs absent!) and projects onto M_SWDO^session.
    ctx_obs = [o for o in rec["observations"] if o["concept_iri"] in allowed_tier_s]
    if not ctx_obs:
        return None, {}

    obs_by_iri = {o["concept_iri"]: o for o in ctx_obs}
    poly = poly_session
    projector = proj_session

    use_projection = mode in ("r2_onto_proj", "r3_martingale", "r4_full_bmopl")
    use_proper = mode in ("r1_scoped_breg_pu", "r2_onto_proj", "r3_martingale", "r4_full_bmopl")
    use_mart = mode in ("r3_martingale", "r4_full_bmopl")
    use_mixed_pack = mode != "scoped_masked_ce"

    query_iris = _select_mixed_query_iris(
        ctx_obs,
        allowed_tier_s=allowed_tier_s,
        poly=poly,
        pack_size=pack_size,
        rng=rng,
        include_companions=use_mixed_pack,
    )
    if not query_iris:
        return None, {}

    state_T = format_dialogue_state(turns, max_chars=max_chars)
    built_qs = []
    for iri in query_iris:
        obs = obs_by_iri.get(iri)
        prim = obs["primitive"] if obs is not None else ("choice3" if ont.concepts[iri].facet in ("F1", "F2", "F6") else "noul")
        is_anon = (rng.random() < anonymous_prob)
        do_perm = use_proper and (prim == "choice3") and (rng.random() < 0.5)
        built_qs.append(
            build_concept_question(
                ont.concepts[iri],
                primitive=prim,
                question_id=iri,
                anonymous=is_anon,
                permute_options=do_perm,
                rng=rng,
            )
        )

    logits_T = adapter.forward_logits_dict(state_T, built_qs, chunk_size=chunk_size, max_batch_tokens=6144)
    probs_T = {
        q.question_id: adapter.logits_to_probs(logits_T[q.question_id], q.primitive) for q in built_qs
    }

    # Optional terminal SWDO exact Bregman projection onto M_SWDO.
    present_raw: dict[str, torch.Tensor] = {}
    for q in built_qs:
        if q.primitive == "noul":
            present_raw[q.concept_iri] = probs_T[q.question_id]
        elif q.primitive == "choice3":
            present_raw[q.concept_iri] = probs_T[q.question_id][0]

    use_chmcnn = mode == "c_hmcnn"
    use_sem_loss = mode == "semantic_loss"
    if use_projection and projector is not None:
        present_proj = projector.project_query_dict(present_raw)
    elif use_chmcnn:
        present_proj = chmcnn_max_constraint_layer(present_raw, ont)
    else:
        present_proj = present_raw

    # Rebuild projected full distributions for Choice3 and Noul.
    final_probs: dict[str, torch.Tensor] = {}
    for q in built_qs:
        iri = q.concept_iri
        if q.primitive == "score":
            final_probs[iri] = probs_T[q.question_id]
        elif q.primitive == "noul":
            final_probs[iri] = present_proj[iri]
        else:
            final_probs[iri] = (
                rebalance_choice_after_projection(probs_T[q.question_id], present_proj[iri])
                if (use_projection or use_chmcnn)
                else probs_T[q.question_id]
            )

    # Compute masked-dialogue probs once for IGNORE (Song et al., ECCV 2024) information-gap rejection.
    masked_pos: dict[str, torch.Tensor] = {}
    if mode == "ignore_spml" and len(turns) >= 2:
        state_masked = format_dialogue_state(turns[: max(1, len(turns) // 2)], max_chars=max_chars)
        with torch.no_grad():
            l_mask = adapter.forward_logits_dict(state_masked, built_qs, chunk_size=chunk_size, max_batch_tokens=6144)
            for q in built_qs:
                pr_m = adapter.logits_to_probs(l_mask[q.question_id], q.primitive)
                if q.primitive == "noul":
                    masked_pos[q.concept_iri] = pr_m
                elif q.primitive == "choice3":
                    masked_pos[q.concept_iri] = pr_m[0]

    # Compute supervised loss over observations in this packed batch.
    sup_terms: list[torch.Tensor] = []
    weights_sum = 0.0
    device = adapter.device

    for q in built_qs:
        iri = q.concept_iri
        obs = obs_by_iri.get(iri)
        w = 1.0
        if use_proper and hajek_row is not None and iri in tier_s_to_col:
            w = float(hajek_row[tier_s_to_col[iri]])

        if obs is None:
            if mode == "closed_world_ce":
                # Negative baseline: unobserved concepts forced to absent under CE.
                if q.primitive == "noul":
                    p = final_probs[iri].clamp(1e-6, 1.0 - 1e-6)
                    sup_terms.append(-torch.log(1.0 - p))
                    weights_sum += 1.0
                elif q.primitive == "choice3":
                    p = final_probs[iri].clamp(1e-6, 1.0)
                    sup_terms.append(-torch.log(p[1]))
                    weights_sum += 1.0
            elif mode == "asl":
                # ASL (Ridnik et al., ICCV 2021): unobserved treated as down-weighted asymmetric negatives.
                p_pos = final_probs[iri] if q.primitive == "noul" else final_probs[iri][0]
                sup_terms.append(asymmetric_loss_binary(p_pos, p_pos.new_zeros(())))
                weights_sum += 1.0
            elif mode == "ignore_spml" and iri in masked_pos:
                p_pos = final_probs[iri] if q.primitive == "noul" else final_probs[iri][0]
                sup_terms.append(ignore_fn_rejection_loss(p_pos, masked_pos[iri], gap_threshold=0.15))
                weights_sum += 1.0
            continue

        if q.primitive == "score":
            lvl = int(obs["ordinal_level"])
            K = int(obs["num_levels"])
            y_oh = F.one_hot(torch.tensor(lvl, device=device), num_classes=K).float()
            if use_proper:
                loss_i = ordinal_rps_bregman_loss(final_probs[iri].unsqueeze(0), y_oh.unsqueeze(0), eta=BREGMAN_ETA).squeeze(0)
            elif mode == "focal":
                loss_i = focal_loss_multiclass(final_probs[iri], lvl, gamma=2.0)
            elif mode == "rlcd_crpo":
                loss_i = rlcd_crpo_step_loss(final_probs[iri], lvl)
            else:
                loss_i = -torch.log(final_probs[iri][lvl].clamp(min=1e-6))
            sup_terms.append(w * loss_i)
            weights_sum += w
            continue

        mtype = obs["match_type"]
        if mtype == "exactMatch" and obs.get("status") in ("present", "absent"):
            is_pos = obs["status"] == "present"
            if q.primitive == "noul":
                y_t = torch.tensor(1.0 if is_pos else 0.0, device=device)
                if use_proper:
                    loss_i = binary_bregman_score(y_t, final_probs[iri], eta=BREGMAN_ETA)
                elif mode == "asl":
                    loss_i = asymmetric_loss_binary(final_probs[iri], y_t)
                elif mode == "focal":
                    loss_i = focal_loss_binary(final_probs[iri], y_t, gamma=2.0)
                elif mode == "rlcd_crpo":
                    p2 = torch.stack([final_probs[iri], 1.0 - final_probs[iri]], dim=-1)
                    loss_i = rlcd_crpo_step_loss(p2, 0 if is_pos else 1)
                else:
                    p = final_probs[iri].clamp(1e-6, 1.0 - 1e-6)
                    loss_i = -(y_t * torch.log(p) + (1.0 - y_t) * torch.log(1.0 - p))
            else:
                target_idx = 0 if is_pos else 1
                y_oh = F.one_hot(torch.tensor(target_idx, device=device), num_classes=3).float()
                if use_proper:
                    loss_i = bregman_divergence_phi_eta(y_oh, final_probs[iri], eta=BREGMAN_ETA)
                elif mode == "asl":
                    y_t = torch.tensor(1.0 if is_pos else 0.0, device=device)
                    loss_i = asymmetric_loss_binary(final_probs[iri][0], y_t)
                elif mode == "focal":
                    loss_i = focal_loss_multiclass(final_probs[iri], target_idx, gamma=2.0)
                elif mode == "rlcd_crpo":
                    loss_i = rlcd_crpo_step_loss(final_probs[iri], target_idx)
                else:
                    loss_i = -torch.log(final_probs[iri][target_idx].clamp(min=1e-6))
            sup_terms.append(w * loss_i)
            weights_sum += w
            continue

        if mtype == "narrowerMatch":
            if not use_proper:
                if obs.get("s_observed", 0) == 1:
                    p_pos = final_probs[iri] if q.primitive == "noul" else final_probs[iri][0]
                    if mode == "asl":
                        sup_terms.append(asymmetric_loss_binary(p_pos, p_pos.new_ones(())))
                    elif mode == "focal":
                        sup_terms.append(focal_loss_binary(p_pos, p_pos.new_ones(()), gamma=2.0))
                    elif mode == "rlcd_crpo":
                        p2 = torch.stack([p_pos, 1.0 - p_pos], dim=-1)
                        sup_terms.append(rlcd_crpo_step_loss(p2, 0))
                    else:
                        sup_terms.append(-torch.log(p_pos.clamp(min=1e-6)))
                    weights_sum += 1.0
                elif mode == "asl":
                    p_pos = final_probs[iri] if q.primitive == "noul" else final_probs[iri][0]
                    sup_terms.append(asymmetric_loss_binary(p_pos, p_pos.new_zeros(())))
                    weights_sum += 1.0
                elif mode == "ignore_spml" and iri in masked_pos:
                    p_pos = final_probs[iri] if q.primitive == "noul" else final_probs[iri][0]
                    sup_terms.append(ignore_fn_rejection_loss(p_pos, masked_pos[iri], gap_threshold=0.15))
                    weights_sum += 1.0
                continue
            p_pos = final_probs[iri] if q.primitive == "noul" else final_probs[iri][0]
            s_val = torch.tensor(float(obs.get("s_observed", 0)), device=device)
            c_cap = float(pu_captures.get(ds, {}).get(iri, 0.50))
            loss_i = local_bregman_pu_loss(p_pos, s_val, torch.tensor(c_cap, device=device), eta=BREGMAN_ETA)
            sup_terms.append(w * loss_i)
            weights_sum += w

    # BroadMatch disjunction positive observations if member concepts are in this query pack.
    if use_proper:
        for bdis in rec.get("broad_disjunctions", ()):
            members = [m for m in bdis["member_iris"] if m in present_proj]
            if len(members) >= 2:
                mem_vec = torch.stack([present_proj[m] for m in members], dim=-1)
                sup_terms.append(broad_disjunction_bregman_loss(mem_vec, eta=BREGMAN_ETA))
                weights_sum += 1.0

    # Two-zone causal early prefix supervision (t <= t* - 2 -> insufficient_information).
    early_candidates = [
        o for o in ctx_obs
        if o.get("early_prefix_end") is not None
        and o["primitive"] == "choice3"
        and o["concept_iri"] in final_probs
    ]
    if early_candidates:
        pick = rng.choice(early_candidates)
        iri = pick["concept_iri"]
        state_early = format_dialogue_state(turns, prefix_end=int(pick["early_prefix_end"]), max_chars=max_chars)
        q_e = build_concept_question(
            ont.concepts[iri],
            primitive="choice3",
            question_id=iri,
            anonymous=(rng.random() < anonymous_prob),
            permute_options=use_proper and (rng.random() < 0.5),
            rng=rng,
        )
        logits_e = adapter.forward_logits_dict(state_early, [q_e], chunk_size=1, max_batch_tokens=6144)[iri]
        probs_e = adapter.logits_to_probs(logits_e, "choice3")
        y_insuff = torch.tensor([0.0, 0.0, 1.0], device=device)
        loss_e = (
            bregman_divergence_phi_eta(y_insuff, probs_e, eta=BREGMAN_ETA)
            if use_proper
            else -torch.log(probs_e[2].clamp(min=1e-6))
        )
        sup_terms.append(loss_e)
        weights_sum += 1.0

    if not sup_terms:
        return None, {}

    sup_loss = torch.stack(sup_terms).sum() / max(1.0, weights_sum)
    if use_sem_loss and present_proj:
        sup_loss = sup_loss + semantic_logic_penalty(present_proj, poly)
    mart_loss = None

    # Rung 3+: stopping-time martingale + permutation invariance on session-level Choice3 latent concepts.
    # Only activated when lambda_mart > 0 (ramped smoothly after warmup so p_T is well-calibrated first).
    if use_mart and lambda_mart > 0.0 and len(turns) >= 4:
        always_pos_meta = {
            "swdo:F1_MainIssue",
            "swdo:F1_TopicLifeDomain",
            "swdo:F1_ExplicitConditionMention",
        }
        choice3_qs = [q for q in built_qs if q.primitive == "choice3" and q.concept_iri not in always_pos_meta][:2]
        if choice3_qs:
            t_cut = rng.randint(1, max(1, len(turns) - 2))
            state_t = format_dialogue_state(turns, prefix_end=t_cut, max_chars=max_chars)
            logits_t = adapter.forward_logits_dict(state_t, choice3_qs, chunk_size=min(4, chunk_size), max_batch_tokens=6144)
            p_t_stack = torch.stack(
                [adapter.logits_to_probs(logits_t[q.question_id], "choice3") for q in choice3_qs], dim=0
            )
            p_T_stack = torch.stack([final_probs[q.concept_iri] for q in choice3_qs], dim=0)
            gates = []
            for q in choice3_qs:
                e_val = (
                    float(e_hat_row[tier_s_to_col[q.concept_iri]])
                    if (e_hat_row is not None and q.concept_iri in tier_s_to_col)
                    else 0.5
                )
                gates.append(math.sqrt(max(1e-3, e_val)))
            gate_t = torch.tensor(gates, device=device, dtype=torch.float32)

            # Permuted views across ALL choice3_qs in the martingale subset for symmetric option invariance.
            q_perms = [
                build_concept_question(
                    ont.concepts[q.concept_iri],
                    primitive="choice3",
                    question_id=q.question_id,
                    anonymous=False,
                    permute_options=True,
                    rng=rng,
                )
                for q in choice3_qs
            ]
            with torch.no_grad():
                logits_perm = adapter.forward_logits_dict(
                    state_T, q_perms, chunk_size=min(4, chunk_size), max_batch_tokens=6144
                )
                p_T_perm_batch = torch.stack(
                    [adapter.logits_to_probs(logits_perm[q.question_id], "choice3") for q in q_perms], dim=0
                )

            m_dict = martingale_self_calibration_loss(
                p_t_stack, p_T_stack, gate_t, probs_T_perm=p_T_perm_batch, eta=BREGMAN_ETA
            )
            mart_loss = m_dict["total"]

    total = combine_bmopl_total_loss(sup_loss, mart_loss, None, lambda_mart=lambda_mart, lambda_orth=0.0)
    stats = {
        "sup_loss": float(sup_loss.detach().item()),
        "mart_loss": float(mart_loss.detach().item()) if mart_loss is not None else 0.0,
    }
    return total, stats


def _compute_bucket_b_martingale_step(
    adapter: GS1SystemOneAdapter,
    rec: dict[str, Any],
    ont,
    poly: SWDOPolytope,
    projector: SWDOBregmanProjector | None,
    latent_tier_s: list[str],
    tier_s_to_col: dict[str, int],
    e_hat_row: np.ndarray | None,
    domain_weight: float,
    rng: random.Random,
    anonymous_prob: float,
    max_chars: int = 4800,
    chunk_size: int = 4,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    turns = rec["turns"]
    if len(turns) < 3 or domain_weight <= 0.0:
        return None, {}
    chosen_iris = rng.sample(latent_tier_s, k=min(4, len(latent_tier_s)))
    t_cut = rng.randint(0, len(turns) - 2)
    state_T = format_dialogue_state(turns, max_chars=max_chars)
    state_t = format_dialogue_state(turns, prefix_end=t_cut, max_chars=max_chars)

    qs = [
        build_concept_question(
            ont.concepts[iri],
            primitive="choice3",
            question_id=iri,
            anonymous=(rng.random() < anonymous_prob),
            permute_options=(rng.random() < 0.5),
            rng=rng,
        )
        for iri in chosen_iris
    ]

    with torch.no_grad():
        logits_T = adapter.forward_logits_dict(state_T, qs, chunk_size=chunk_size, max_batch_tokens=6144)
        p_T_raw = {q.concept_iri: adapter.logits_to_probs(logits_T[q.question_id], "choice3") for q in qs}
        if projector is not None:
            pos_proj = projector.project_query_dict({k: v[0] for k, v in p_T_raw.items()})
            p_T_map = {k: rebalance_choice_after_projection(v, pos_proj[k]) for k, v in p_T_raw.items()}
        else:
            p_T_map = p_T_raw

    logits_t = adapter.forward_logits_dict(state_t, qs, chunk_size=chunk_size, max_batch_tokens=6144)
    p_t_map = {q.concept_iri: adapter.logits_to_probs(logits_t[q.question_id], "choice3") for q in qs}

    p_t_stack = torch.stack([p_t_map[iri] for iri in chosen_iris], dim=0)
    p_T_stack = torch.stack([p_T_map[iri] for iri in chosen_iris], dim=0)
    gates = []
    for iri in chosen_iris:
        e_val = float(e_hat_row[tier_s_to_col[iri]]) if (e_hat_row is not None and iri in tier_s_to_col) else 0.5
        gates.append(math.sqrt(max(1e-3, e_val)))
    gate_t = torch.tensor(gates, device=adapter.device, dtype=torch.float32)

    m_dict = martingale_self_calibration_loss(p_t_stack, p_T_stack, gate_t, eta=BREGMAN_ETA)
    loss = domain_weight * m_dict["total"]
    return loss, {"bucket_b_mart": float(m_dict["total"].detach().item())}


def train_bmopl(args: argparse.Namespace) -> dict[str, Any]:
    _seed_everything(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = load_sys1_registry()
    ont = reg.ontology
    poly_session = build_swdo_polytope(ont, granularity="session")
    poly_turn = build_swdo_polytope(ont, granularity="turn")
    proj_session = SWDOBregmanProjector(poly_session, eta=BREGMAN_ETA)
    proj_turn = SWDOBregmanProjector(poly_turn, eta=BREGMAN_ETA)

    all_tier_s = sorted(reg.tier_s_iris)
    allowed_tier_s = sorted(set(all_tier_s) - DEV_HOLDOUT_8_IRIS) if args.holdout8 else all_tier_s
    always_pos_meta = {
        "swdo:F1_MainIssue",
        "swdo:F1_TopicLifeDomain",
        "swdo:F1_ExplicitConditionMention",
    }
    latent_tier_s = [
        iri for iri in allowed_tier_s
        if iri not in always_pos_meta
        and (ont.concepts[iri].facet in ("F1", "F2", "F6") or iri in ("swdo:F7_Suicidality",))
    ]

    # Load compiled datasets and static propensity/PU tables.
    bucket_a = load_jsonl(Path(args.compiled_dir) / "bucket_a_train.jsonl")
    bucket_b = load_jsonl(Path(args.compiled_dir) / "bucket_b_train.jsonl")
    bucket_b_real = [r for r in bucket_b if r["authenticity"] == "real_human"]
    bucket_b_syn = [r for r in bucket_b if r["authenticity"] != "real_human"]

    # Temperature-smoothed dataset-balanced sampling for Bucket A: P(d) proportional to |D_d|^0.35
    # so small high-value datasets (annomi, d4, esconv, pita, psyinsight) are not starved by giant corpora.
    bucket_a_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bucket_a:
        bucket_a_by_ds[r["dataset_id"]].append(r)
    ds_names = sorted(bucket_a_by_ds.keys())
    ds_weights = [float(len(bucket_a_by_ds[d]) ** 0.35) for d in ds_names]

    prop_npz = np.load(Path(args.static_dir) / "propensity_and_hajek.npz", allow_pickle=False)
    prop_tier_s = [str(x) for x in prop_npz["tier_s_iris"].tolist()]
    tier_s_to_col = {iri: i for i, iri in enumerate(prop_tier_s)}
    rec_id_to_row = {str(rid): i for i, rid in enumerate(prop_npz["record_ids"].tolist())}
    n_a_prop = int(prop_npz["n_bucket_a"])
    e_hat_mat = prop_npz["e_hat"]
    hajek_mat = prop_npz["hajek_w"]
    pu_captures = json.loads((Path(args.static_dir) / "pu_capture_rates.json").read_text(encoding="utf-8"))

    is_clef = "clef" in args.model.lower()
    if is_clef:
        adapter = ClefSystemOneAdapter(args.model, device="cuda" if torch.cuda.is_available() else "cpu")
        proj_U_S = None
        orth_targets, trainable_params = adapter.attach_lora_and_unfreeze_head(
            lora_r=args.lora_r, lora_alpha=args.lora_r * 2
        )
        lora_params = [p for p in adapter.model.language_model.parameters() if p.requires_grad]
        head_params = [p for p in adapter.model.head.parameters() if p.requires_grad]
    else:
        adapter = GS1SystemOneAdapter(args.model, device="cuda" if torch.cuda.is_available() else "cpu")
        proj_U_S = compute_model_native_tier_s_projector(adapter, allowed_tier_s, ont)
        orth_targets, trainable_params = attach_lora_and_unfreeze_head(
            adapter, lora_r=args.lora_r, lora_alpha=args.lora_r * 2
        )
        lora_params = [p for p in adapter.model.language_model.parameters() if p.requires_grad]
        head_params = [p for p in adapter.model.decision_head.parameters() if p.requires_grad]
        if hasattr(adapter.model, "calibrator"):
            head_params += [p for p in adapter.model.calibrator.parameters() if p.requires_grad]

    # Snapshot initial decision_head linear weights for orthogonal Delta_W = W - W_0 penalty.
    init_head_weights = {name: mod.weight.detach().clone() for name, mod in orth_targets}
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.head_lr_mult},
        ],
        weight_decay=0.01,
    )
    total_steps = args.max_steps
    warmup_steps = max(10, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_bucket_b = args.mode in ("r3_martingale", "r4_full_bmopl", "fixmatch", "freematch")
    freematch_state = FreeMatchState(num_classes=3, momentum=0.99) if args.mode == "freematch" else None
    use_orth = args.mode == "r4_full_bmopl"
    anon_prob = 0.50 if args.mode == "r4_full_bmopl" else 0.0

    adapter.model.train()
    optimizer.zero_grad(set_to_none=True)

    log_path = out_dir / "train_log.jsonl"
    t0 = time.perf_counter()
    running = defaultdict(float)
    step = 0
    accum = 0

    while step < total_steps:
        # Smooth warmup ramp for martingale self-calibration so terminal p_T is well-calibrated first.
        if use_bucket_b and args.lambda_mart > 0.0:
            mart_scale = min(1.0, max(0.0, float(step - args.mart_warmup_steps) / 60.0))
        else:
            mart_scale = 0.0
        eff_lambda_mart = args.lambda_mart * mart_scale

        # Preserve 100% of Bucket A gold supervision budget (all grad_accum microbatches per step).
        chosen_ds = rng.choices(ds_names, weights=ds_weights, k=1)[0]
        rec = rng.choice(bucket_a_by_ds[chosen_ds])
        r_idx = rec_id_to_row.get(rec["record_id"])
        h_row = hajek_mat[r_idx] if (r_idx is not None and r_idx < n_a_prop) else None
        e_row = e_hat_mat[r_idx] if r_idx is not None else None
        loss, stats = _compute_bucket_a_step_loss(
            adapter=adapter,
            rec=rec,
            mode=args.mode,
            ont=ont,
            poly_session=poly_session,
            poly_turn=poly_turn,
            proj_session=proj_session,
            proj_turn=proj_turn,
            allowed_tier_s=allowed_tier_s,
            tier_s_to_col=tier_s_to_col,
            hajek_row=h_row,
            e_hat_row=e_row,
            pu_captures=pu_captures,
            rng=rng,
            lambda_mart=eff_lambda_mart,
            anonymous_prob=anon_prob,
            pack_size=args.pack_size,
            max_chars=args.max_chars,
            chunk_size=args.chunk_size,
        )

        if loss is None or not torch.isfinite(loss):
            continue

        (loss / float(args.grad_accum)).backward()
        for k, v in stats.items():
            running[k] += v
        running["loss"] += float(loss.detach().item())
        accum += 1

        if accum >= args.grad_accum:
            # Additive Bucket B unlabeled step after warmup (BM-OPL martingale vs FixMatch pseudo-label).
            if use_bucket_b and eff_lambda_mart > 0.0 and latent_tier_s:
                n_b_draws = 2
                for _ in range(n_b_draws):
                    if args.gamma_syn > 0.0 and bucket_b_syn and rng.random() < 0.40:
                        rec_b = rng.choice(bucket_b_syn)
                        dom_w = args.gamma_syn
                    else:
                        rec_b = rng.choice(bucket_b_real)
                        dom_w = 0.50
                    if args.mode in ("fixmatch", "freematch"):
                        turns_b = rec_b["turns"]
                        if len(turns_b) >= 3:
                            chosen_iris = rng.sample(latent_tier_s, k=min(4, len(latent_tier_s)))
                            st_weak = format_dialogue_state(turns_b, max_chars=args.max_chars)
                            st_strong = format_dialogue_state(turns_b, prefix_end=rng.randint(1, len(turns_b) - 1), max_chars=args.max_chars)
                            qs_w = [build_concept_question(ont.concepts[iri], "choice3", question_id=iri, permute_options=False) for iri in chosen_iris]
                            qs_s = [build_concept_question(ont.concepts[iri], "choice3", question_id=iri, permute_options=True, rng=rng) for iri in chosen_iris]
                            with torch.no_grad():
                                l_w = adapter.forward_logits_dict(st_weak, qs_w, chunk_size=args.chunk_size, max_batch_tokens=6144)
                                p_w = torch.stack([adapter.logits_to_probs(l_w[q.question_id], "choice3") for q in qs_w], dim=0)
                            l_s = adapter.forward_logits_dict(st_strong, qs_s, chunk_size=args.chunk_size, max_batch_tokens=6144)
                            p_s = torch.stack([adapter.logits_to_probs(l_s[q.question_id], "choice3") for q in qs_s], dim=0)
                            u_loss = (
                                freematch_unlabeled_loss(p_w, p_s, freematch_state)
                                if args.mode == "freematch"
                                else fixmatch_pseudo_label_loss(p_w, p_s, tau=0.90)
                            )
                            b_loss = ((dom_w * eff_lambda_mart) / float(n_b_draws)) * u_loss
                            b_stats = {"bucket_b_mart": float(b_loss.detach().item())}
                        else:
                            b_loss, b_stats = None, {}
                    else:
                        b_idx = rec_id_to_row.get(rec_b["record_id"])
                        e_row_b = e_hat_mat[b_idx] if b_idx is not None else None
                        b_loss, b_stats = _compute_bucket_b_martingale_step(
                            adapter=adapter,
                            rec=rec_b,
                            ont=ont,
                            poly=poly_session,
                            projector=proj_session,
                            latent_tier_s=latent_tier_s,
                            tier_s_to_col=tier_s_to_col,
                            e_hat_row=e_row_b,
                            domain_weight=(dom_w * eff_lambda_mart) / float(n_b_draws),
                            rng=rng,
                            anonymous_prob=anon_prob,
                            max_chars=args.max_chars,
                            chunk_size=args.chunk_size,
                        )
                    if b_loss is not None and torch.isfinite(b_loss):
                        b_loss.backward()
                        running["mart_loss"] += b_stats.get("bucket_b_mart", 0.0)
                        running["loss"] += float(b_loss.detach().item())
            if use_orth and args.lambda_orth > 0.0:
                deltas = [mod.weight - init_head_weights[name] for name, mod in orth_targets]
                orth_loss = orthogonal_nullspace_penalty(deltas, proj_U_S)
                # Factorized O(r * d^2) null-space penalty for LoRA Delta_W = scale * B @ A:
                # || (scale * B @ A) @ (I - Pi_{U_S}) ||_F^2 = || scale * B @ (A @ (I - Pi_{U_S})) ||_F^2
                h_dim = proj_U_S.shape[0]
                orth_proj = torch.eye(h_dim, device=proj_U_S.device, dtype=proj_U_S.dtype) - proj_U_S
                for mod in adapter.model.language_model.modules():
                    if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                        a_w = mod.lora_A["default"].weight
                        b_w = mod.lora_B["default"].weight
                        scale = float(mod.scaling["default"]) if hasattr(mod, "scaling") else 1.0
                        if a_w.shape[1] == h_dim:
                            a_orth = a_w.to(dtype=orth_proj.dtype) @ orth_proj
                            b_f = b_w.to(dtype=orth_proj.dtype)
                            # || (s B) A_perp ||_F^2 = s^2 * tr((B^T B)(A_perp A_perp^T)), O(r^2) memory
                            gram_b = b_f.transpose(0, 1) @ b_f
                            gram_a = a_orth @ a_orth.transpose(0, 1)
                            orth_loss = orth_loss + (scale * scale) * (gram_b * gram_a).sum()
                orth_loss = args.lambda_orth * orth_loss
                orth_loss.backward()
                running["orth_loss"] += float(orth_loss.detach().item())

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            if step == 0:
                lora_grads = [
                    p.grad.abs().max().item()
                    for n, p in adapter.model.language_model.named_parameters()
                    if p.requires_grad and p.grad is not None
                ]
                if not lora_grads or max(lora_grads) == 0.0:
                    raise RuntimeError("LoRA parameters received zero gradients on optimizer step 1")
                print(
                    f"[sanity] Step 1 LoRA grad OK: {len(lora_grads)} tensors, max_grad={max(lora_grads):.5f}",
                    flush=True,
                )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            accum = 0

            if step % args.log_every == 0 or step == total_steps:
                entry = {
                    "step": step,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                    "loss": round(running["loss"] / max(1, args.log_every * args.grad_accum), 5),
                    "sup_loss": round(running["sup_loss"] / max(1, args.log_every * args.grad_accum), 5),
                    "mart_loss": round(running["mart_loss"] / max(1, args.log_every * args.grad_accum), 5),
                    "orth_loss": round(running["orth_loss"] / max(1, args.log_every), 6),
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(entry) + "\n")
                print(json.dumps(entry), flush=True)
                running.clear()

            if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
                ckpt_dir = out_dir / "checkpoint"
                if is_clef:
                    adapter.save_checkpoint(ckpt_dir, {"mode": args.mode, "model": args.model, "step": step, "args": vars(args)})
                else:
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    adapter.model.language_model.save_pretrained(ckpt_dir / "lora_lm")
                    torch.save(
                        {
                            "decision_head": adapter.model.decision_head.state_dict(),
                            "calibrator": adapter.model.calibrator.state_dict() if hasattr(adapter.model, "calibrator") else None,
                            "mode": args.mode,
                            "model": args.model,
                            "step": step,
                            "args": vars(args),
                        },
                        ckpt_dir / "decision_head.pt",
                    )

    # Save LoRA adapter + decision_head + calibrator weights cleanly.
    ckpt_dir = out_dir / "checkpoint"
    if is_clef:
        adapter.save_checkpoint(ckpt_dir, {"mode": args.mode, "model": args.model, "args": vars(args)})
    else:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        adapter.model.language_model.save_pretrained(ckpt_dir / "lora_lm")
        torch.save(
            {
                "decision_head": adapter.model.decision_head.state_dict(),
                "calibrator": adapter.model.calibrator.state_dict() if hasattr(adapter.model, "calibrator") else None,
                "mode": args.mode,
                "model": args.model,
                "args": vars(args),
            },
            ckpt_dir / "decision_head.pt",
        )

    # Evaluate on Dev-Calib + robustness/attribution probes immediately after training completes.
    adapter.model.eval()
    apply_proj = args.mode in ("r2_onto_proj", "r3_martingale", "r4_full_bmopl")
    dev_calib_path = Path(args.compiled_dir) / "dev_calib.jsonl"
    eval_res = evaluate_gs1_on_dev_calib(
        adapter,
        dev_calib_path=dev_calib_path,
        apply_projection=apply_proj,
        max_records=args.eval_max_records,
    )
    eval_res["flip_probe"] = measure_option_flip_rate(adapter, dev_calib_path, max_queries=80)
    eval_res["companion_probe"] = measure_companion_query_drift(adapter, dev_calib_path, max_records=40)
    eval_res["martingale_attribution"] = evaluate_martingale_attribution(adapter, dev_calib_path, max_anchors=50)
    eval_res["option_flip_rate"] = eval_res["flip_probe"]["option_flip_rate"]
    eval_res["companion_mean_drift"] = eval_res["companion_probe"]["companion_mean_drift"]

    (out_dir / "dev_calib_eval.json").write_text(
        json.dumps(eval_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in eval_res.items() if k != "per_concept"}, ensure_ascii=False, indent=2),
        flush=True,
    )
    return eval_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SWDO-Sys1 BM-OPL model for a given RSI rung mode.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=VALID_MODES)
    parser.add_argument("--compiled-dir", type=Path, default=COMPILED_DATA_DIR)
    parser.add_argument("--static-dir", type=Path, default=STATIC_CONSTANTS_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr-mult", type=float, default=0.75)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--pack-size", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=4800)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--lambda-mart", type=float, default=DEFAULT_LAMBDA_MART)
    parser.add_argument("--mart-warmup-steps", type=int, default=80)
    parser.add_argument("--lambda-orth", type=float, default=DEFAULT_LAMBDA_ORTH)
    parser.add_argument("--gamma-syn", type=float, default=0.15)
    parser.add_argument("--holdout8", action="store_true")
    parser.add_argument("--eval-max-records", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parsed = parser.parse_args()
    train_bmopl(parsed)

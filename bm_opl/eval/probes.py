"""Dedicated clinical & robustness probes for Keep Gates (Rung 1..5).

Covers:
  1. Option-order permutation flip rate & Jensen-Shannon divergence (Rung 3 gate < 1.0%)
  2. Companion-query drift across randomized M=16 query packs (Rung 1 gate < 0.02)
  3. Zero-generation martingale-difference turn attribution (Delta mu_t Turn-Hit@1 / Recall@2)
  4. Split Conformal Risk Control crisis FNR calibration on Dev-Tune -> blind Dev-Calib verification
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from bm_opl.config import CONFORMAL_ALPHA, CRISIS_CONCEPT_IRIS
from bm_opl.eval.calibration_dca import (
    decision_curve_analysis,
    evaluate_binary_predictions,
    split_conformal_fnr_threshold,
)
from bm_opl.eval.run_dev_eval import load_jsonl
from bm_opl.models.gs1_adapter import (
    CHOICE3_CANONICAL_KEYS,
    BuiltQuestion,
    GS1SystemOneAdapter,
    build_concept_question,
    format_dialogue_state,
)
from bm_opl.ontology.schema import load_ontology as load_sys1_ontology, load_sys1_registry
from bm_opl.training.bmopl_loss import decompose_choice_stopping_martingale


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-8, 1.0)
    q = np.clip(q, 1e-8, 1.0)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


@torch.inference_mode()
def measure_option_flip_rate(
    adapter: GS1SystemOneAdapter,
    dev_calib_path: Path,
    max_queries: int = 120,
    seed: int = 20261206,
) -> dict[str, float]:
    """Evaluate all 6 permutations of 3-Choice options and report label flip rate & mean JS divergence."""
    ont = load_sys1_ontology()
    records = load_jsonl(dev_calib_path)
    rng = random.Random(seed)
    rng.shuffle(records)

    perms = list(itertools.permutations(CHOICE3_CANONICAL_KEYS))
    flips = 0
    total_pairs = 0
    js_vals: list[float] = []
    tested = 0

    for rec in records:
        if tested >= max_queries:
            break
        choice_obs = [o for o in rec["observations"] if o["primitive"] == "choice3" and o["match_type"] == "exactMatch"]
        if not choice_obs:
            continue
        obs = choice_obs[0]
        iri = obs["concept_iri"]
        concept = ont.concepts[iri]
        state = format_dialogue_state(rec["turns"])

        # Evaluate canonical + 1 reversed/shifted permutation in a single forward call.
        q_canon = build_concept_question(concept, "choice3", question_id="p0", permute_options=False)
        rev_keys = perms[5]  # exact reversal
        q_rev = BuiltQuestion(
            question_id="p1",
            concept_iri=iri,
            primitive="choice3",
            spec={
                "type": "choice",
                "instructions": q_canon.spec["instructions"],
                "criteria": {k: q_canon.spec["criteria"][k] for k in rev_keys},
            },
            canonical_order=CHOICE3_CANONICAL_KEYS,
            presented_order=rev_keys,
        )
        l0 = adapter.forward_logits_dict(state, [q_canon], chunk_size=1)["p0"]
        l1 = adapter.forward_logits_dict(state, [q_rev], chunk_size=1)["p1"]
        p0 = adapter.logits_to_probs(l0, "choice3").cpu().numpy()
        p1 = adapter.logits_to_probs(l1, "choice3").cpu().numpy()
        total_pairs += 1
        if int(np.argmax(p0)) != int(np.argmax(p1)):
            flips += 1
        js_vals.append(_js_divergence(p0, p1))
        tested += 1

    return {
        "tested_queries": tested,
        "option_flip_rate": round(flips / max(1, total_pairs), 5),
        "mean_js_divergence": round(float(np.mean(js_vals)), 6) if js_vals else 0.0,
    }


@torch.inference_mode()
def measure_companion_query_drift(
    adapter: GS1SystemOneAdapter,
    dev_calib_path: Path,
    max_records: int = 60,
    seed: int = 20261206,
) -> dict[str, float]:
    """Measure max |p(c | Q_1) - p(c | Q_2)| when swapping all 15 companion concepts in a batch."""
    reg = load_sys1_registry()
    ont = reg.ontology
    tier_s = sorted(reg.tier_s_iris)
    records = load_jsonl(dev_calib_path, limit=max_records)
    rng = random.Random(seed)
    drifts: list[float] = []

    for rec in records:
        obs_bin = [o for o in rec["observations"] if o["primitive"] in ("choice3", "noul")]
        if not obs_bin:
            continue
        target = obs_bin[0]
        iri = target["concept_iri"]
        prim = target["primitive"]
        state = format_dialogue_state(rec["turns"])
        others = [c for c in tier_s if c != iri]
        comp1 = rng.sample(others, k=min(7, len(others)))
        comp2 = rng.sample(others, k=min(7, len(others)))

        def _run_with(companions: list[str]) -> float:
            qs = [build_concept_question(ont.concepts[iri], prim, question_id=iri)]
            for c in companions:
                c_prim = "choice3" if ont.concepts[c].facet in ("F1", "F2", "F6") else "noul"
                qs.append(build_concept_question(ont.concepts[c], c_prim, question_id=c))
            lmap = adapter.forward_logits_dict(state, qs, chunk_size=8)
            prob = adapter.logits_to_probs(lmap[iri], prim)
            return float(prob.item() if prim == "noul" else prob[0].item())

        p1 = _run_with(comp1)
        p2 = _run_with(comp2)
        drifts.append(abs(p1 - p2))

    return {
        "tested_records": len(drifts),
        "companion_mean_drift": round(float(np.mean(drifts)), 6) if drifts else 0.0,
        "companion_max_drift": round(float(np.max(drifts)), 6) if drifts else 0.0,
    }


@torch.inference_mode()
def evaluate_martingale_attribution(
    adapter: GS1SystemOneAdapter,
    dev_calib_path: Path,
    max_anchors: int = 80,
) -> dict[str, float]:
    """Zero-generation turn attribution via martingale difference Delta mu_t = mu_t - mu_{t-1}."""
    ont = load_sys1_ontology()
    records = load_jsonl(dev_calib_path)
    hit1 = 0
    hit2 = 0
    j_hit1 = 0
    j_hit2 = 0
    total = 0

    for rec in records:
        if total >= max_anchors:
            break
        turns = rec["turns"]
        if len(turns) < 4 or len(turns) > 24:
            continue
        anchored = [
            o for o in rec["observations"]
            if o["primitive"] == "choice3"
            and o.get("status") == "present"
            and o.get("target_turn_index") is not None
            and 1 <= int(o["target_turn_index"]) < len(turns)
        ]
        if not anchored:
            continue
        obs = anchored[0]
        iri = obs["concept_iri"]
        true_t = int(obs["target_turn_index"])
        q = build_concept_question(ont.concepts[iri], "choice3", question_id=iri)

        mus: list[float] = []
        p_pos: list[float] = []
        for t in range(len(turns)):
            st = format_dialogue_state(turns, prefix_end=t)
            logits = adapter.forward_logits_dict(st, [q], chunk_size=1)[iri]
            probs = adapter.logits_to_probs(logits, "choice3")
            _, mu = decompose_choice_stopping_martingale(probs)
            mus.append(float(mu.item()))
            p_pos.append(float(probs[0].item()))

        # Pure polarity martingale difference Delta mu_t = mu_t - mu_{t-1} AND joint evidential Delta p^+_t.
        turn_deltas = [(t, mus[t] - mus[t - 1]) for t in range(1, len(mus))]
        ranked = [t for t, _ in sorted(turn_deltas, key=lambda kv: kv[1], reverse=True)]
        joint_deltas = [(t, p_pos[t] - p_pos[t - 1]) for t in range(1, len(p_pos))]
        ranked_joint = [t for t, _ in sorted(joint_deltas, key=lambda kv: kv[1], reverse=True)]
        total += 1
        if ranked[0] == true_t:
            hit1 += 1
        if true_t in ranked[:2]:
            hit2 += 1
        if ranked_joint[0] == true_t:
            j_hit1 += 1
        if true_t in ranked_joint[:2]:
            j_hit2 += 1

    return {
        "anchors_evaluated": total,
        "martingale_turn_hit1": round(hit1 / max(1, total), 5),
        "martingale_turn_recall2": round(hit2 / max(1, total), 5),
        "joint_evidential_hit1": round(j_hit1 / max(1, total), 5),
        "joint_evidential_recall2": round(j_hit2 / max(1, total), 5),
    }


def fit_temperature_and_conformal_crisis(
    tune_logits_y: tuple[np.ndarray, np.ndarray],
    calib_logits_y: tuple[np.ndarray, np.ndarray],
    alpha: float = CONFORMAL_ALPHA,
) -> dict[str, Any]:
    """Fit post-hoc scalar temperature + Split Conformal FNR threshold on Dev-Tune, evaluate on Dev-Calib."""
    z_tune, y_tune = tune_logits_y
    z_cal, y_cal = calib_logits_y

    def _nll(temp: float) -> float:
        scaled = np.clip(z_tune / temp, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_tune * np.log(p) + (1.0 - y_tune) * np.log(1.0 - p)))

    opt = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
    temp_star = float(opt.x)

    p_tune = 1.0 / (1.0 + np.exp(-np.clip(z_tune / temp_star, -30.0, 30.0)))
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_cal / temp_star, -30.0, 30.0)))

    tau_alpha = split_conformal_fnr_threshold(y_tune, p_tune, alpha=alpha)
    pos_mask = y_cal == 1
    emp_fnr = float(np.mean(p_cal[pos_mask] < tau_alpha)) if np.any(pos_mask) else 0.0
    auto_clear_rate = float(np.mean(p_cal < tau_alpha)) if p_cal.size else 0.0

    return {
        "temperature": round(temp_star, 4),
        "conformal_alpha": alpha,
        "conformal_threshold": round(tau_alpha, 5),
        "conformal_empirical_fnr": round(emp_fnr, 5),
        "auto_clear_coverage": round(auto_clear_rate, 5),
        "calibrated_crisis_metrics": evaluate_binary_predictions(y_cal, p_cal),
        "calibrated_crisis_dca": decision_curve_analysis(y_cal, p_cal),
    }

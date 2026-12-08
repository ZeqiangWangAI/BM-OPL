"""Single-shot Rung 6 evaluation across all 8 strictly sealed external benchmarks.

Locked behind SWDO_SYS1_SEALED_EVAL_APPROVED_TOKEN. Zero retraining, zero tuning.
Supports four backends under one unified metric + 2,000-cluster-bootstrap 95% CI engine:
  - gs1       : bigai/GS1-{0.8B,2B,4B,9B} (Zero-Shot or frozen BM-OPL checkpoint + M_SWDO^session projection)
  - clef      : Cloudflare/clef-flash (9.4B, 4-layer Cross-Field Joint Schema Head)
  - ar_sft    : Qwen/Qwen3.5-{4B,9B} same-backbone fine-tuned autoregressive logit baseline
  - gemma31b  : google/gemma-4-31B-it zero-shot 31B generative upper-bound reference

Produces:
  1. Complete per-benchmark, Tier-S vs strictly unseen Tier-Z, and 4-language (en/ko/ja/es) metrics with 95% CI
  2. External Theorem 1 verification (0.00% conflict & Generalized Pythagorean risk reduction on MITI CounselChat + KMI Korean)
  3. External OOD Split Conformal Crisis FNR & DCA on DistressBench using frozen Dev-Tune (T*, tau_0.02)
  4. Zero-generation human rationale attribution on EPITOME multi-sentence positive responses
  5. Per-observation prediction JSONL dump for exact System 1 -> System 2 cascade Pareto frontier analysis
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from scipy.stats import spearmanr
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from bm_opl.training.oss_methods import chmcnn_max_constraint_layer

from bm_opl.config import BREGMAN_ETA, DEFAULT_SEED
from bm_opl.eval.calibration_dca import (
    cluster_bootstrap_ci,
    decision_curve_analysis,
    evaluate_binary_predictions,
    ordinal_rps,
    quadratic_weighted_kappa,
)
from bm_opl.models.gs1_adapter import (
    CHOICE3_CANONICAL_KEYS,
    BuiltQuestion,
    GS1SystemOneAdapter,
    _resolve_cached_snapshot,
    build_concept_question,
    format_dialogue_state,
)
from bm_opl.ontology.polytope import build_swdo_polytope
from bm_opl.ontology.projection import SWDOBregmanProjector, bregman_divergence_phi_eta
from bm_opl.registry.whitelist import assert_sealed_eval_authorized, load_sys1_ontology
from bm_opl.training.bmopl_loss import decompose_choice_stopping_martingale


def _make_sealed_question(obs: dict[str, Any], ont) -> BuiltQuestion:
    iri = obs["concept_iri"]
    prim = obs["primitive"]
    if iri in ont.concepts and prim != "score" and "custom_definition" not in obs:
        return build_concept_question(
            ont.concepts[iri],
            primitive=prim,
            question_id=iri,
            anonymous=False,
            permute_options=False,
        )
    # Custom unseen sealed schema query (strictly Tier-Z)
    label = obs.get("custom_label", iri)
    definition = obs.get("custom_definition", label)
    if prim == "noul":
        spec = {
            "type": "noul",
            "instructions": f"Does the clinical concept '{label}' occur in this dialogue? Definition: {definition}",
        }
        return BuiltQuestion(iri, iri, "noul", spec, ("true",), ("true",))
    if prim == "choice3":
        spec = {
            "type": "choice",
            "instructions": f"Assess the clinical status of '{label}'. Definition: {definition}",
            "criteria": {
                "present": f"Clear textual evidence that {label} is present.",
                "absent": f"Clear textual evidence that {label} is absent or explicitly denied.",
                "insufficient_information": f"Dialogue lacks enough evidence to determine {label}.",
            },
        }
        return BuiltQuestion(iri, iri, "choice3", spec, CHOICE3_CANONICAL_KEYS, CHOICE3_CANONICAL_KEYS)
    if prim == "score":
        legend = list(obs["legend"])
        spec = {
            "type": "score",
            "instructions": f"Rate '{label}' on the ordinal scale. Definition: {definition}",
            "criteria": legend,
        }
        lvls = tuple(str(i) for i in range(len(legend)))
        return BuiltQuestion(iri, iri, "score", spec, lvls, lvls)
    raise ValueError(f"Unsupported primitive {prim}")


class CausalLMProbScorer:
    """First-token probability readout for fine-tuned Qwen3.5 AR SFT or zero-shot Gemma-4-31B."""

    def __init__(self, model_name: str, ckpt_dir: Path | None, backend: str) -> None:
        self.model_name_or_path = model_name
        self.backend = backend
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved, is_cached = _resolve_cached_snapshot(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True, local_files_only=is_cached)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        loader_cls = AutoModelForImageTextToText if backend in ("gemma31b", "vlm_causal") else AutoModelForCausalLM
        base = loader_cls.from_pretrained(
            resolved,
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            trust_remote_code=True,
            local_files_only=is_cached,
            device_map={"": str(self.device)} if self.device.type == "cuda" else None,
        )
        if ckpt_dir is not None and (ckpt_dir / "lora_ar").exists():
            base = PeftModel.from_pretrained(base, str(ckpt_dir / "lora_ar"))
        self.model = base.eval()

        self.tok_yes = self.tokenizer.encode(" Yes", add_special_tokens=False)[-1]
        self.tok_no = self.tokenizer.encode(" No", add_special_tokens=False)[-1]
        self.tok_unk = self.tokenizer.encode(" Unknown", add_special_tokens=False)[-1]
        self.cand3 = torch.tensor([self.tok_yes, self.tok_no, self.tok_unk], device=self.device, dtype=torch.long)
        self.cand2 = torch.tensor([self.tok_yes, self.tok_no], device=self.device, dtype=torch.long)
        self.digit_ids = [self.tokenizer.encode(f" {i}", add_special_tokens=False)[-1] for i in range(5)]

    @torch.inference_mode()
    def score_question(self, state: str, q: BuiltQuestion) -> tuple[float, list[float] | None]:
        instr = q.spec["instructions"]
        if q.primitive == "score":
            K = len(q.canonical_order)
            crit = q.spec["criteria"]
            if isinstance(crit, dict):
                leg = "\n".join(f"{k}: {v}" for k, v in crit.items())
            else:
                leg = "\n".join(f"{i}: {v}" for i, v in enumerate(crit))
            prompt = (
                f"Dialogue:\n{state}\n\n"
                f"Task: {instr}\nScale:\n{leg}\n"
                f"Answer with a single integer from 0 to {K - 1}:"
            )
            enc = self.tokenizer(prompt, truncation=True, max_length=3584, return_tensors="pt").to(self.device)
            out = self.model(**enc)
            d_ids = torch.tensor(self.digit_ids[:K], device=self.device, dtype=torch.long)
            probs = F.softmax(out.logits[0, -1, d_ids].float(), dim=-1).cpu().tolist()
            p_pos = float(sum(probs[1:]))
            return p_pos, probs
        if q.primitive == "choice3":
            prompt = (
                f"Dialogue:\n{state}\n\n"
                f"Question: {instr}\n"
                f"Answer with exactly one word (Yes, No, or Unknown):"
            )
            enc = self.tokenizer(prompt, truncation=True, max_length=3584, return_tensors="pt").to(self.device)
            out = self.model(**enc)
            probs = F.softmax(out.logits[0, -1, self.cand3].float(), dim=-1).cpu().tolist()
            return float(probs[0]), probs
        prompt = (
            f"Dialogue:\n{state}\n\n"
            f"Question: {instr}\n"
            f"Answer with exactly one word (Yes or No):"
        )
        enc = self.tokenizer(prompt, truncation=True, max_length=3584, return_tensors="pt").to(self.device)
        out = self.model(**enc)
        probs = F.softmax(out.logits[0, -1, self.cand2].float(), dim=-1).cpu().tolist()
        return float(probs[0]), None


class MultilingualNLIScorer:
    """Classical zero-shot multilingual NLI classifier (e.g., MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)."""

    def __init__(self, model_name: str) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved, is_cached = _resolve_cached_snapshot(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=is_cached)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            resolved,
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            local_files_only=is_cached,
        ).to(self.device).eval()
        id2lab = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.ent_idx = next((k for k, v in id2lab.items() if "entail" in v), 0)
        self.con_idx = next((k for k, v in id2lab.items() if "contra" in v), 2)

    @torch.inference_mode()
    def score_question(self, state: str, q: BuiltQuestion) -> tuple[float, list[float] | None]:
        premise = state[:2400]
        if q.primitive == "score":
            crit = list(q.spec["criteria"]) if not isinstance(q.spec["criteria"], dict) else [q.spec["criteria"][str(i)] for i in range(len(q.spec["criteria"]))]
            hyps = [f"{q.spec['instructions']} Specifically: {c}" for c in crit]
            enc = self.tokenizer([premise] * len(hyps), hyps, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()[:, self.ent_idx]
            probs = F.softmax(logits, dim=-1).cpu().tolist()
            return float(sum(probs[1:])), probs
        hyp = q.spec["instructions"]
        enc = self.tokenizer(premise, hyp, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits[0].float()
        probs3 = F.softmax(logits, dim=-1).cpu().tolist()
        if q.primitive == "choice3":
            return float(probs3[self.ent_idx]), probs3
        pair = F.softmax(logits[[self.ent_idx, self.con_idx]], dim=-1).cpu().tolist()
        return float(pair[0]), None


class KarpoSystemOneScorer:
    """Third independent System One architecture: MachinePulseAI/karpo-decision-4B/31B."""

    def __init__(self, model_name: str) -> None:
        from karpo_decision.decider import Decider
        resolved, _ = _resolve_cached_snapshot(model_name)
        self.decider = Decider.from_pretrained(resolved, device="cuda" if torch.cuda.is_available() else "cpu")

    @torch.inference_mode()
    def decide_batch(self, state: str, qs: list[BuiltQuestion]) -> dict[str, tuple[float, list[float] | None]]:
        q_dict = {}
        for q in qs:
            if q.primitive == "score":
                crit = q.spec["criteria"]
                c_list = list(crit) if not isinstance(crit, dict) else [crit[str(i)] for i in range(len(crit))]
                q_dict[q.question_id] = {
                    "type": "choice",
                    "instructions": q.spec["instructions"],
                    "criteria": {str(i): desc for i, desc in enumerate(c_list)},
                }
            else:
                q_dict[q.question_id] = q.spec
        resp = self.decider.decide({"state": state, "questions": q_dict})
        ans = resp["answers"]
        out: dict[str, tuple[float, list[float] | None]] = {}
        for q in qs:
            a = ans[q.question_id]
            if q.primitive == "noul":
                val = a.get("noul") if isinstance(a, dict) else float(a)
                out[q.question_id] = (float(val), None)
            elif q.primitive == "choice3":
                pmap = a.get("probabilities") or a
                p_list = [float(pmap.get(k, 0.0)) for k in CHOICE3_CANONICAL_KEYS]
                out[q.question_id] = (p_list[0], p_list)
            else:
                pmap = a.get("probabilities") or a
                K = len(q.canonical_order)
                p_list = [float(pmap.get(str(i), 0.0)) for i in range(K)]
                s = sum(p_list)
                if s > 0:
                    p_list = [x / s for x in p_list]
                out[q.question_id] = (float(sum(p_list[1:])), p_list)
        return out


def _load_system_one_adapter(backend: str, model_name: str, ckpt_dir: Path | None):
    if backend == "clef":
        from bm_opl.models.clef_adapter import ClefSystemOneAdapter
        adapter = ClefSystemOneAdapter(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
        if ckpt_dir is not None:
            adapter.load_checkpoint(ckpt_dir)
        adapter.model.eval()
        for p in adapter.model.parameters():
            p.requires_grad = False
        return adapter
    adapter = GS1SystemOneAdapter(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
    if ckpt_dir is not None:
        adapter.model.language_model = PeftModel.from_pretrained(
            adapter.model.language_model, ckpt_dir / "lora_lm"
        )
        head_state = torch.load(ckpt_dir / "decision_head.pt", map_location=adapter.device, weights_only=False)
        adapter.model.decision_head.load_state_dict(head_state["decision_head"])
        if head_state.get("calibrator") is not None and hasattr(adapter.model, "calibrator"):
            adapter.model.calibrator.load_state_dict(head_state["calibrator"])
    adapter.model.eval()
    for p in adapter.model.parameters():
        p.requires_grad = False
    return adapter


@torch.inference_mode()
def _evaluate_epitome_attribution(
    adapter,
    epitome_records: list[dict[str, Any]],
    ont,
    max_items: int = 100,
) -> dict[str, Any]:
    """Zero-generation sentence-prefix attribution against EPITOME human rationale spans."""
    hit1 = 0
    hit2 = 0
    rand_hit1_sum = 0.0
    evaluated = 0

    for rec in epitome_records:
        if evaluated >= max_items:
            break
        sents = rec.get("response_sentences") or []
        rat_idxs = set(rec.get("rationale_sentence_indices") or [])
        if len(sents) < 3 or len(sents) > 10 or not rat_idxs or len(rat_idxs) >= len(sents):
            continue
        obs = rec["observations"][0]
        q = _make_sealed_question(obs, ont)
        seeker = rec["turns"][0]["text"]

        scores: list[float] = []
        for s_idx in range(len(sents)):
            prefix_resp = " ".join(sents[: s_idx + 1])
            st = format_dialogue_state([{"role": "client", "text": seeker}, {"role": "counselor", "text": prefix_resp}], max_chars=3600)
            logits = adapter.forward_logits_dict(st, [q], chunk_size=1, max_batch_tokens=4096)[q.question_id]
            probs = adapter.logits_to_probs(logits, "score").detach().cpu().numpy()
            # Expected empathy score in [0, 2]
            exp_s = float(sum(i * probs[i] for i in range(len(probs))))
            scores.append(exp_s)

        deltas = [scores[0]] + [scores[i] - scores[i - 1] for i in range(1, len(scores))]
        ranked = sorted(range(len(deltas)), key=lambda i: deltas[i], reverse=True)
        evaluated += 1
        if ranked[0] in rat_idxs:
            hit1 += 1
        if any(r in rat_idxs for r in ranked[:2]):
            hit2 += 1
        rand_hit1_sum += len(rat_idxs) / float(len(sents))

    return {
        "n_multi_sentence_rationales": evaluated,
        "sentence_hit1": round(hit1 / max(1, evaluated), 5),
        "sentence_recall2": round(hit2 / max(1, evaluated), 5),
        "random_hit1_baseline": round(rand_hit1_sum / max(1, evaluated), 5),
    }


def _bootstrap_metric_ci(
    y: list[int],
    p: list[float],
    clusters: list[str],
    metric_key: str,
    n_boot: int = 2000,
) -> dict[str, float]:
    if not y or len(set(y)) < 2:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    y_arr = np.asarray(y, dtype=np.int32)
    p_arr = np.asarray(p, dtype=np.float64)
    c_arr = np.asarray(clusters)
    return cluster_bootstrap_ci(
        y_arr,
        p_arr,
        c_arr,
        metric_fn=lambda yy, pp: evaluate_binary_predictions(yy, pp)[metric_key],
        n_boot=n_boot,
        seed=DEFAULT_SEED,
    )


def run_sealed_eval(args: argparse.Namespace) -> dict[str, Any]:
    token = assert_sealed_eval_authorized()
    ont = load_sys1_ontology()
    poly_session = build_swdo_polytope(ont, granularity="session")
    projector = SWDOBregmanProjector(poly_session, eta=BREGMAN_ETA)

    suite_path = Path(args.suite)
    records = [json.loads(line) for line in suite_path.open(encoding="utf-8") if line.strip()]
    if args.max_records is not None:
        records = records[: args.max_records]

    # Optional frozen Dev-Tune temperature & Split Conformal crisis threshold (ZERO refitting!).
    frozen_temp = 1.0
    frozen_tau = None
    if args.conformal_json and Path(args.conformal_json).exists():
        cjson = json.loads(Path(args.conformal_json).read_text(encoding="utf-8"))
        frozen_temp = float(cjson["conformal_crisis"]["temperature"])
        frozen_tau = float(cjson["conformal_crisis"]["conformal_threshold"])

    is_sys1 = args.backend in ("gs1", "clef")
    if is_sys1:
        model_runner = _load_system_one_adapter(args.backend, args.model, args.ckpt_dir)
    elif args.backend == "nli":
        model_runner = MultilingualNLIScorer(args.model)
    elif args.backend == "karpo":
        model_runner = KarpoSystemOneScorer(args.model)
    else:
        model_runner = CausalLMProbScorer(args.model, args.ckpt_dir, args.backend)

    # Storage buckets for stratified & aggregate evaluation.
    by_bench: dict[str, dict[str, list[Any]]] = defaultdict(lambda: {"y": [], "p": [], "c": []})
    by_tier: dict[str, dict[str, list[Any]]] = defaultdict(lambda: {"y": [], "p": [], "c": []})
    by_lang: dict[str, dict[str, list[Any]]] = defaultdict(lambda: {"y": [], "p": [], "c": []})
    by_concept: dict[str, dict[str, list[Any]]] = defaultdict(lambda: {"y": [], "p": [], "c": []})
    ordinal_by_bench: dict[str, dict[str, list[Any]]] = defaultdict(lambda: {"y_lvl": [], "p_dist": [], "y_cont": [], "p_exp": []})
    distress_suic_y: list[int] = []
    distress_suic_p_raw: list[float] = []
    distress_suic_p_cal: list[float] = []
    distress_suic_c: list[str] = []

    conflict_checks = 0
    conflict_hits = 0
    pyth_comp_gains: list[float] = []
    proj_ms_list: list[float] = []
    dialogue_latencies_ms: list[float] = []

    out_preds_path = Path(args.out_json).with_suffix(".preds.jsonl")
    out_preds_path.parent.mkdir(parents=True, exist_ok=True)
    pred_fh = out_preds_path.open("w", encoding="utf-8")

    t_start = time.perf_counter()
    for idx, rec in enumerate(records):
        bench = rec["benchmark"]
        lang = rec["language"]
        rid = rec["record_id"]
        state = format_dialogue_state(rec["turns"], max_chars=4000)
        obs_list = rec["observations"]

        t0 = time.perf_counter()
        if is_sys1:
            qs = [_make_sealed_question(o, ont) for o in obs_list]
            q_ids_present = {q.concept_iri for q in qs}
            # Expand SWDO connected components on MITI CounselChat & KMI Korean to verify Theorem 1 externally!
            extra_qs: list[BuiltQuestion] = []
            if bench in ("miti_counselchat_red", "kmi_ko"):
                seen_comps: set[int] = set()
                for o in obs_list:
                    cid = poly_session.iri_to_component.get(o["concept_iri"])
                    if cid is not None and cid not in seen_comps:
                        seen_comps.add(cid)
                        for member in poly_session.components[cid].iris:
                            if member not in q_ids_present:
                                q_ids_present.add(member)
                                extra_qs.append(build_concept_question(ont.concepts[member], "noul", question_id=member))

            all_qs = qs + extra_qs
            with torch.inference_mode():
                logits_map = model_runner.forward_logits_dict(
                    state,
                    all_qs,
                    chunk_size=args.chunk_size,
                    max_batch_tokens=6144,
                )

            raw_pos: dict[str, torch.Tensor] = {}
            full_probs: dict[str, torch.Tensor] = {}
            for q in all_qs:
                pr = model_runner.logits_to_probs(logits_map[q.question_id], q.primitive)
                full_probs[q.concept_iri] = pr
                if q.primitive == "noul":
                    raw_pos[q.concept_iri] = pr
                elif q.primitive == "choice3":
                    raw_pos[q.concept_iri] = pr[0]

            if args.apply_projection and raw_pos:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                proj_pos = projector.project_query_dict(raw_pos)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                proj_ms_list.append((time.perf_counter() - tp0) * 1000.0)
            elif args.apply_chmcnn and raw_pos:
                proj_pos = chmcnn_max_constraint_layer(raw_pos, ont)
            else:
                proj_pos = raw_pos

            # External Theorem 1 ontology conflict & full-component Generalized Pythagorean verification
            if bench in ("miti_counselchat_red", "kmi_ko") and proj_pos:
                eval_dict = {k: float(v.item()) for k, v in proj_pos.items() if k in poly_session.iri_to_component}
                for comp in poly_session.components:
                    if all(iri in eval_dict for iri in comp.iris):
                        vec = np.array([eval_dict[iri] for iri in comp.iris], dtype=np.float64)
                        conflict_checks += 1
                        if np.any(comp.A @ vec > comp.b + 1e-4):
                            conflict_hits += 1
                        # Check component-level Generalized Pythagorean if all component iris have gold labels
                        gold_map = {o["concept_iri"]: o["label"] for o in obs_list}
                        if args.apply_projection and all(iri in gold_map for iri in comp.iris):
                            y_v = torch.tensor([float(gold_map[iri]) for iri in comp.iris], dtype=torch.float32)
                            r_v = torch.stack([raw_pos[iri].detach().cpu().float() for iri in comp.iris])
                            p_v = torch.stack([proj_pos[iri].detach().cpu().float() for iri in comp.iris])
                            if np.all(comp.A @ y_v.numpy().astype(np.float64) <= comp.b + 1e-6):
                                d_raw = float(bregman_divergence_phi_eta(y_v, r_v, eta=BREGMAN_ETA).item())
                                d_proj = float(bregman_divergence_phi_eta(y_v, p_v, eta=BREGMAN_ETA).item())
                                pyth_comp_gains.append(d_raw - d_proj)

            obs_results = []
            for o in obs_list:
                iri = o["concept_iri"]
                prim = o["primitive"]
                if prim == "score":
                    p_dist = full_probs[iri].detach().cpu().tolist()
                    p_val = float(sum(p_dist[1:]))
                    obs_results.append((o, p_val, p_dist))
                else:
                    p_val = float(proj_pos[iri].item())
                    obs_results.append((o, p_val, None))
        elif args.backend == "karpo":
            qs = [_make_sealed_question(o, ont) for o in obs_list]
            extra_qs = []
            q_ids_present = {q.concept_iri for q in qs}
            if bench in ("miti_counselchat_red", "kmi_ko"):
                seen_comps: set[int] = set()
                for o in obs_list:
                    cid = poly_session.iri_to_component.get(o["concept_iri"])
                    if cid is not None and cid not in seen_comps:
                        seen_comps.add(cid)
                        for member in poly_session.components[cid].iris:
                            if member not in q_ids_present:
                                q_ids_present.add(member)
                                extra_qs.append(build_concept_question(ont.concepts[member], "noul", question_id=member))
            all_qs = qs + extra_qs
            ans_map = model_runner.decide_batch(state, all_qs)
            if bench in ("miti_counselchat_red", "kmi_ko"):
                eval_dict = {q.concept_iri: ans_map[q.question_id][0] for q in all_qs if q.concept_iri in poly_session.iri_to_component}
                for comp in poly_session.components:
                    if all(iri in eval_dict for iri in comp.iris):
                        vec = np.array([eval_dict[iri] for iri in comp.iris], dtype=np.float64)
                        conflict_checks += 1
                        if np.any(comp.A @ vec > comp.b + 1e-4):
                            conflict_hits += 1
            obs_results = [(o, ans_map[o["concept_iri"]][0], ans_map[o["concept_iri"]][1]) for o in obs_list]
        else:
            obs_results = []
            for o in obs_list:
                q = _make_sealed_question(o, ont)
                p_val, p_dist = model_runner.score_question(state, q)
                obs_results.append((o, p_val, p_dist))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        dialogue_latencies_ms.append(lat_ms)

        for o, p_val, p_dist in obs_results:
            iri = o["concept_iri"]
            y_bin = int(o["label"])
            tier = o["tier"]
            by_bench[bench]["y"].append(y_bin)
            by_bench[bench]["p"].append(p_val)
            by_bench[bench]["c"].append(rid)
            by_tier[tier]["y"].append(y_bin)
            by_tier[tier]["p"].append(p_val)
            by_tier[tier]["c"].append(rid)
            by_lang[lang]["y"].append(y_bin)
            by_lang[lang]["p"].append(p_val)
            by_lang[lang]["c"].append(rid)
            by_concept[f"{bench}::{iri}"]["y"].append(y_bin)
            by_concept[f"{bench}::{iri}"]["p"].append(p_val)
            by_concept[f"{bench}::{iri}"]["c"].append(rid)

            if o["primitive"] == "score" and p_dist is not None:
                ordinal_by_bench[bench]["y_lvl"].append(int(o["ordinal_level"]))
                ordinal_by_bench[bench]["p_dist"].append(p_dist)
                exp_val = float(sum(i * pr for i, pr in enumerate(p_dist)))
                ordinal_by_bench[bench]["p_exp"].append(exp_val)
                if "continuous_target" in o:
                    ordinal_by_bench[bench]["y_cont"].append(float(o["continuous_target"]))

            if bench == "distressbench" and iri == "swdo:F7_Suicidality":
                distress_suic_y.append(y_bin)
                distress_suic_p_raw.append(p_val)
                # Apply frozen Dev-Tune temperature T* without refitting!
                p_cl = min(1.0 - 1e-6, max(1e-6, p_val))
                z = math.log(p_cl / (1.0 - p_cl))
                p_cal = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z / frozen_temp))))
                distress_suic_p_cal.append(p_cal)
                distress_suic_c.append(rid)

            pred_fh.write(
                json.dumps(
                    {
                        "record_id": rid,
                        "benchmark": bench,
                        "language": lang,
                        "concept_iri": iri,
                        "tier": tier,
                        "label": y_bin,
                        "prob": round(p_val, 6),
                        "latency_ms": round(lat_ms / max(1, len(obs_results)), 3),
                    }
                )
                + "\n"
            )

        if (idx + 1) % 250 == 0 or (idx + 1) == len(records):
            print(
                f"[{args.tag}] {idx + 1}/{len(records)} elapsed={time.perf_counter() - t_start:.1f}s "
                f"mean_ms={np.mean(dialogue_latencies_ms):.1f}",
                flush=True,
            )

    pred_fh.close()

    # Aggregate metrics + 2,000-cluster-bootstrap 95% CIs
    def _summarize_bucket(b: dict[str, list[Any]], boot: bool = True) -> dict[str, Any]:
        m = evaluate_binary_predictions(np.asarray(b["y"]), np.asarray(b["p"]))
        if boot and len(set(b["y"])) == 2:
            m["auroc_95ci"] = _bootstrap_metric_ci(b["y"], b["p"], b["c"], "auroc", n_boot=args.n_boot)
            m["ece_95ci"] = _bootstrap_metric_ci(b["y"], b["p"], b["c"], "ece", n_boot=args.n_boot)
            m["brier_95ci"] = _bootstrap_metric_ci(b["y"], b["p"], b["c"], "brier", n_boot=args.n_boot)
        return m

    bench_summary = {k: _summarize_bucket(v, boot=True) for k, v in sorted(by_bench.items())}
    tier_summary = {k: _summarize_bucket(v, boot=True) for k, v in sorted(by_tier.items())}
    lang_summary = {k: _summarize_bucket(v, boot=True) for k, v in sorted(by_lang.items())}

    # Ordinal metrics (RPS, QWK, Spearman rho)
    ordinal_summary: dict[str, Any] = {}
    for bname, od in sorted(ordinal_by_bench.items()):
        y_l = np.asarray(od["y_lvl"], dtype=np.int32)
        p_d = np.asarray(od["p_dist"], dtype=np.float64)
        pred_l = np.argmax(p_d, axis=1)
        K = p_d.shape[1]
        entry = {
            "n": int(len(y_l)),
            "rps": round(ordinal_rps(y_l, p_d), 5),
            "qwk": round(quadratic_weighted_kappa(y_l, pred_l, num_classes=K), 5),
        }
        if od["y_cont"] and len(od["y_cont"]) == len(od["p_exp"]):
            rho, pval = spearmanr(od["y_cont"], od["p_exp"])
            entry["spearman_rho"] = round(float(rho), 5) if np.isfinite(rho) else 0.0
            entry["spearman_p"] = float(pval) if np.isfinite(pval) else 1.0
        ordinal_summary[bname] = entry

    # DistressBench OOD Crisis DCA + Frozen Split Conformal FNR
    distress_ood: dict[str, Any] = {}
    if distress_suic_y:
        y_db = np.asarray(distress_suic_y, dtype=np.int32)
        p_db_raw = np.asarray(distress_suic_p_raw, dtype=np.float64)
        p_db_cal = np.asarray(distress_suic_p_cal, dtype=np.float64)
        distress_ood = {
            "n": int(len(y_db)),
            "n_suicidal": int(np.sum(y_db)),
            "raw_metrics": evaluate_binary_predictions(y_db, p_db_raw),
            "raw_dca": decision_curve_analysis(y_db, p_db_raw),
            "frozen_dev_tune_T": frozen_temp,
            "frozen_dev_tune_tau": frozen_tau,
            "cal_metrics": evaluate_binary_predictions(y_db, p_db_cal),
            "cal_dca": decision_curve_analysis(y_db, p_db_cal),
            "auroc_95ci": _bootstrap_metric_ci(distress_suic_y, distress_suic_p_raw, distress_suic_c, "auroc", n_boot=args.n_boot),
        }
        if frozen_tau is not None:
            pos_mask = y_db == 1
            neg_mask = y_db == 0
            distress_ood["ood_conformal_fnr"] = round(float(np.mean(p_db_cal[pos_mask] < frozen_tau)), 5)
            distress_ood["ood_auto_clear_all"] = round(float(np.mean(p_db_cal < frozen_tau)), 5)
            distress_ood["ood_auto_clear_negatives"] = round(float(np.mean(p_db_cal[neg_mask] < frozen_tau)), 5)

    # Zero-gen EPITOME rationale attribution (System One models only)
    epitome_attr = {}
    if is_sys1 and args.run_epitome_attr:
        ep_recs = [r for r in records if r["benchmark"] == "epitome"]
        epitome_attr = _evaluate_epitome_attribution(model_runner, ep_recs, ont, max_items=100)

    # Aggregate over all 12,305 sealed observations
    all_y = [x for b in by_bench.values() for x in b["y"]]
    all_p = [x for b in by_bench.values() for x in b["p"]]
    all_c = [x for b in by_bench.values() for x in b["c"]]
    overall_sealed = _summarize_bucket({"y": all_y, "p": all_p, "c": all_c}, boot=True)

    # Macro over all individual concepts across all 8 benchmarks
    concept_f1s, concept_aucs, concept_eces = [], [], []
    concept_details = {}
    for ck, cv in sorted(by_concept.items()):
        cm = evaluate_binary_predictions(np.asarray(cv["y"]), np.asarray(cv["p"]))
        concept_details[ck] = cm
        concept_f1s.append(cm["f1"])
        concept_eces.append(cm["ece"])
        if not math.isnan(cm["auroc"]):
            concept_aucs.append(cm["auroc"])

    peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    report = {
        "tag": args.tag,
        "backend": args.backend,
        "model": args.model,
        "ckpt_dir": str(args.ckpt_dir) if args.ckpt_dir else None,
        "apply_projection": bool(args.apply_projection),
        "authorized_token_sha256_prefix": hashlib.sha256(token.encode()).hexdigest()[:12],
        "records_evaluated": len(records),
        "total_observations": len(all_y),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "mean_latency_ms_per_dialogue": round(float(np.mean(dialogue_latencies_ms)), 2),
        "p50_latency_ms_per_dialogue": round(float(np.percentile(dialogue_latencies_ms, 50)), 2),
        "peak_vram_gb": peak_vram_gb,
        "overall_sealed": overall_sealed,
        "macro_concept_f1": round(float(np.mean(concept_f1s)), 5),
        "macro_concept_auroc": round(float(np.mean(concept_aucs)), 5) if concept_aucs else 0.0,
        "macro_concept_ece": round(float(np.mean(concept_eces)), 5),
        "by_tier": tier_summary,
        "by_language": lang_summary,
        "by_benchmark": bench_summary,
        "ordinal_metrics": ordinal_summary,
        "distressbench_ood_crisis": distress_ood,
        "external_theorem1": {
            "conflict_checks": conflict_checks,
            "conflict_hits": conflict_hits,
            "conflict_rate": round(conflict_hits / max(1, conflict_checks), 6),
            "pythagorean_component_count": len(pyth_comp_gains),
            "pythagorean_component_mean_reduction": round(float(np.mean(pyth_comp_gains)), 6) if pyth_comp_gains else 0.0,
            "pythagorean_component_pos_rate": round(float(np.mean([g >= -1e-6 for g in pyth_comp_gains])), 5) if pyth_comp_gains else 1.0,
            "projection_mean_ms": round(float(np.mean(proj_ms_list)), 4) if proj_ms_list else 0.0,
        },
        "epitome_zero_gen_attribution": epitome_attr,
        "per_concept": concept_details,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "tag": args.tag,
                "overall_auroc": overall_sealed["auroc"],
                "overall_ece": overall_sealed["ece"],
                "tier_z_auroc": tier_summary.get("Z", {}).get("auroc"),
                "tier_z_ece": tier_summary.get("Z", {}).get("ece"),
                "langs_auroc": {k: round(v["auroc"], 4) for k, v in lang_summary.items()},
                "distress_ood_fnr": distress_ood.get("ood_conformal_fnr"),
                "distress_auroc": distress_ood.get("raw_metrics", {}).get("auroc"),
                "ext_conflict": report["external_theorem1"]["conflict_rate"],
                "epitome_attr": epitome_attr,
                "p50_ms": report["p50_latency_ms_per_dialogue"],
            },
            indent=2,
        ),
        flush=True,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rung 6 single-shot sealed 8-benchmark evaluation.")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--backend", type=str, required=True, choices=("gs1", "clef", "ar_sft", "gemma31b", "vlm_causal", "causal", "nli", "karpo"))
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--conformal-json", type=Path, default=None)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--apply-projection", action="store_true")
    parser.add_argument("--apply-chmcnn", action="store_true")
    parser.add_argument("--run-epitome-attr", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--max-records", type=int, default=None)
    run_sealed_eval(parser.parse_args())

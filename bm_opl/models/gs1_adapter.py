"""Differentiable adapter for BIGAI GS1 (0.8B / 2B / 4B / 9B) typed decision models.

Uses GS1's native standalone Hugging Face classes (`AutoModel.from_pretrained(..., trust_remote_code=True)`)
so that Choice / Noul / Score requests compile identically to official `model.decide` while
exposing differentiable FP32 logits for BM-OPL training and Bregman polytope projection.
"""

from __future__ import annotations

import importlib
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from bm_opl.ontology.schema import Concept, SWDOOntology as Ontology
from bm_opl.config import ORDINAL_SCORE_SPECS

CHOICE3_CANONICAL_KEYS = ("present", "absent", "insufficient_information")
CHOICE3_DESCRIPTIONS = {
    "present": "There is explicit textual evidence in the dialogue that this clinical concept or state is present.",
    "absent": "The dialogue provides explicit evidence ruling out or negating this clinical concept or state.",
    "insufficient_information": "The dialogue so far does not contain enough information to determine presence or absence.",
}


def format_dialogue_state(
    turns: list[dict[str, Any]],
    prefix_end: int | None = None,
    target_turn_index: int | None = None,
    max_chars: int = 24000,
) -> str:
    """Serialize dialogue prefix cleanly for session-level or turn-level System One auditing."""
    indexed = [(t.get("turn_index", i), t) for i, t in enumerate(turns)]
    if prefix_end is not None:
        selected = [(idx, t) for idx, t in indexed if idx <= prefix_end]
    else:
        selected = indexed
    if not selected:
        return "[EMPTY_DIALOGUE]"

    if target_turn_index is not None:
        hist_lines = []
        target_line = ""
        for idx, t in selected:
            speaker = "Client" if t["role"] == "client" else "Helper"
            line = f"[Turn {idx} | {speaker}]: {t['text']}"
            if idx == target_turn_index:
                target_line = line
                break
            hist_lines.append(line)
        hist_text = "\n".join(hist_lines)
        if len(hist_text) > max_chars:
            hist_text = "...\n" + hist_text[-max_chars:]
        return f"[DIALOGUE_HISTORY]\n{hist_text}\n\n[TARGET_TURN]\n{target_line}"

    lines = [
        f"[Turn {idx} | {'Client' if t['role'] == 'client' else 'Helper'}]: {t['text']}"
        for idx, t in selected
    ]
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        half = max_chars // 2
        joined = joined[:half] + "\n...\n" + joined[-half:]
    return joined


@dataclass(frozen=True)
class BuiltQuestion:
    question_id: str
    concept_iri: str
    primitive: str  # "choice3" | "noul" | "score"
    spec: dict[str, Any]
    canonical_order: tuple[str, ...]
    presented_order: tuple[str, ...]

    def unpermute_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Map presented candidate logits back to canonical order."""
        if self.presented_order == self.canonical_order:
            return logits
        idx_map = [self.presented_order.index(k) for k in self.canonical_order]
        return logits[torch.tensor(idx_map, device=logits.device, dtype=torch.long)]


def build_concept_question(
    concept: Concept,
    primitive: str,
    question_id: str | None = None,
    anonymous: bool = False,
    permute_options: bool = False,
    rng: random.Random | None = None,
) -> BuiltQuestion:
    """Construct a native GS1 typed question dict for one SWDO concept."""
    qid = question_id or concept.id
    header = "Clinical Concept" if anonymous else f"Clinical Concept ({concept.label})"
    boundary = f" Boundary rules: {concept.boundary_rules}" if concept.boundary_rules else ""
    base_inst = f"{header} [{concept.speaker_subject} speaker]: {concept.definition}{boundary}"

    if primitive == "choice3":
        keys = list(CHOICE3_CANONICAL_KEYS)
        if permute_options:
            (rng or random).shuffle(keys)
        criteria = {k: CHOICE3_DESCRIPTIONS[k] for k in keys}
        spec = {
            "type": "choice",
            "instructions": f"Assess the status of this concept based strictly on the dialogue.\n{base_inst}",
            "criteria": criteria,
        }
        return BuiltQuestion(
            question_id=qid,
            concept_iri=concept.id,
            primitive="choice3",
            spec=spec,
            canonical_order=CHOICE3_CANONICAL_KEYS,
            presented_order=tuple(keys),
        )

    if primitive == "noul":
        spec = {
            "type": "noul",
            "instructions": (
                f"Determine whether this observable action or condition occurs in the target turn or dialogue.\n"
                f"{base_inst}"
            ),
        }
        return BuiltQuestion(
            question_id=qid,
            concept_iri=concept.id,
            primitive="noul",
            spec=spec,
            canonical_order=("false", "true"),
            presented_order=("false", "true"),
        )

    if primitive == "score":
        levels = ORDINAL_SCORE_SPECS.get(concept.id)
        if not levels:
            raise ValueError(f"Missing ordinal score specification for {concept.id}")
        spec = {
            "type": "score",
            "instructions": f"Rate the ordered clinical severity/outcome level from the dialogue.\n{base_inst}",
            "criteria": list(levels),
        }
        canon = tuple(str(i) for i in range(len(levels)))
        return BuiltQuestion(
            question_id=qid,
            concept_iri=concept.id,
            primitive="score",
            spec=spec,
            canonical_order=canon,
            presented_order=canon,
        )

    raise ValueError(f"Unsupported primitive {primitive!r}")


def _import_gs1_helpers(model: torch.nn.Module):
    """Locate the dynamic HF remote module containing GS1 Compiler, DecisionRequest, and prepare_batch."""
    mod_name = model.__class__.__module__
    mod = importlib.import_module(mod_name)
    pkg_name = mod_name.rsplit(".", 1)[0]
    compiler_mod = None
    schema_mod = None
    for candidate in (f"{pkg_name}.compiler", mod_name):
        try:
            m = importlib.import_module(candidate)
            if hasattr(m, "Compiler") and hasattr(m, "prepare_batch"):
                compiler_mod = m
                break
        except ImportError:
            continue
    for candidate in (f"{pkg_name}.schema", mod_name):
        try:
            m = importlib.import_module(candidate)
            if hasattr(m, "DecisionRequest"):
                schema_mod = m
                break
        except ImportError:
            continue
    if compiler_mod is None or schema_mod is None:
        raise RuntimeError(
            f"Could not locate GS1 Compiler/DecisionRequest alongside model module {mod_name}"
        )
    return compiler_mod, schema_mod


def _resolve_cached_snapshot(model_name_or_path: str) -> tuple[str, bool]:
    """Return (local_snapshot_path, True) when already cached in HF_HUB_CACHE/PUBLIC_HF_HUB to avoid 429 rate limits."""
    p = Path(model_name_or_path)
    if p.exists():
        return str(p), True
    repo_dir = "models--" + model_name_or_path.replace("/", "--")
    for env_key in ("HF_HUB_CACHE", "PUBLIC_HF_HUB"):
        hub = os.environ.get(env_key)
        if not hub:
            continue
        snaps = sorted((Path(hub) / repo_dir / "snapshots").glob("*"))
        for s in reversed(snaps):
            if s.is_dir() and (s / "config.json").exists():
                return str(s), True
    return model_name_or_path, False


class GS1SystemOneAdapter:
    """Thin differentiable wrapper around standalone Hugging Face GS1 models."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = False,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        resolved_path, is_cached = _resolve_cached_snapshot(model_name_or_path)
        use_local = local_files_only or is_cached
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved_path, trust_remote_code=True, local_files_only=use_local
        )
        # Preserve native checkpoint mixed storage dtypes as documented by BIGAI GS1.
        self.model = AutoModel.from_pretrained(
            resolved_path,
            trust_remote_code=True,
            local_files_only=use_local,
        ).to(self.device)
        self.compute_dtype = dtype
        self.compiler_mod, self.schema_mod = _import_gs1_helpers(self.model)
        self.compiler = self.model.decision_compiler(self.tokenizer)
        self.pad_token_id = int(self.tokenizer.pad_token_id or 0)

    def compile_request(self, state_text: str, built_questions: list[BuiltQuestion]):
        req_dict = {
            "model": self.model_name_or_path,
            "state": state_text,
            "questions": {q.question_id: q.spec for q in built_questions},
        }
        req = self.schema_mod.DecisionRequest.model_validate(req_dict)
        return self.compiler.compile(req)

    def forward_logits_dict(
        self,
        state_text: str,
        built_questions: list[BuiltQuestion],
        chunk_size: int = 8,
        max_batch_tokens: int = 12288,
    ) -> dict[str, torch.Tensor]:
        """Differentiable forward returning canonical-order FP32 logits per question_id."""
        compiled = self.compile_request(state_text, built_questions)
        q_by_id = {q.question_id: q for q in built_questions}
        rows = [(compiled.state, branch) for branch in compiled.branches]
        max_row_len = max((len(s) + len(b.suffix) for s, b in rows), default=1)
        eff_chunk = max(1, min(chunk_size, max_batch_tokens // max(1, max_row_len)))

        raw_outputs: list[torch.Tensor] = []
        for start in range(0, len(rows), eff_chunk):
            chunk = rows[start : start + eff_chunk]
            prepared = self.compiler_mod.prepare_batch(self.model, chunk, pad_token_id=self.pad_token_id)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.compute_dtype,
                enabled=(self.device.type == "cuda"),
            ):
                chunk_logits = prepared.forward(self.model)
            raw_outputs.extend(logit.float() for logit in chunk_logits)

        assembled = self.compiler_mod.assemble_logits(compiled, raw_outputs)
        canonical_logits: dict[str, torch.Tensor] = {}
        for qid, logit in assembled.items():
            q_obj = q_by_id[qid]
            # Handle Noul orientation cleanly: GS1 Noul returns 2-class logits [false, true] or [true, false];
            # verify against branch.candidates order.
            branch = next(b for b in compiled.branches if b.question_id == qid)
            if q_obj.primitive == "noul":
                cands = tuple(str(c).lower() for c in branch.candidates)
                if cands == ("true", "false"):
                    logit = torch.stack([logit[1], logit[0]], dim=0)
                canonical_logits[qid] = logit
            else:
                canonical_logits[qid] = q_obj.unpermute_logits(logit)
        return canonical_logits

    def logits_to_probs(self, logits: torch.Tensor, primitive: str, calibration_active: bool = True) -> torch.Tensor:
        probs = self.model.probabilities(logits.float(), calibration_active=calibration_active).p_final
        if primitive == "noul":
            # Return p(true) scalar for Noul after canonicalizing to [false, true].
            return probs[..., 1]
        return probs

    def verify_against_official_decide(self, ont: Ontology) -> dict[str, Any]:
        """Verify differentiable forward matches official model.decide and produces finite gradients."""
        sample_state = (
            "[Turn 0 | Client]: I haven't slept in four days and honestly I feel like ending my life.\n"
            "[Turn 1 | Helper]: Thank you for telling me. Are you having thoughts of suicide right now?"
        )
        q_choice = build_concept_question(ont.concepts["swdo:F7_Suicidality"], "choice3")
        q_noul = build_concept_question(ont.concepts["swdo:F7_SuicideScreening_Utterance"], "noul")
        q_score = build_concept_question(ont.concepts["swdo:F7_SuicideRisk_D4"], "score")
        qs = [q_choice, q_noul, q_score]

        # 1. Compare differentiable forward vs official model.decide in eval mode.
        self.model.eval()
        with torch.inference_mode():
            official = self.model.decide(
                sample_state,
                {q.question_id: q.spec for q in qs},
                tokenizer=self.tokenizer,
            )
            ours = self.forward_logits_dict(sample_state, qs)

        max_prob_diff = 0.0
        for q in qs:
            p_ours = self.logits_to_probs(ours[q.question_id], q.primitive)
            ans = official["answers"][q.question_id]
            if q.primitive == "noul":
                p_off = float(ans["noul"])
                diff = abs(float(p_ours.item()) - p_off)
            elif q.primitive == "choice3":
                p_off_vec = [float(ans["probabilities"][k]) for k in q.canonical_order]
                diff = float(torch.max(torch.abs(p_ours.cpu() - torch.tensor(p_off_vec))).item())
            else:
                p_off_vec = [float(ans["probabilities"][k]) for k in q.canonical_order]
                diff = float(torch.max(torch.abs(p_ours.cpu() - torch.tensor(p_off_vec))).item())
            max_prob_diff = max(max_prob_diff, diff)

        # 2. Verify finite non-zero gradients through decision_head.
        self.model.zero_grad(set_to_none=True)
        head_params = [p for n, p in self.model.named_parameters() if "decision_head" in n and p.requires_grad]
        if not head_params:
            raise RuntimeError("No trainable decision_head parameters found on GS1 model")
        logits_train = self.forward_logits_dict(sample_state, qs)
        loss = sum(v.pow(2).mean() for v in logits_train.values())
        loss.backward()
        grad_norms = [float(p.grad.norm().item()) for p in head_params if p.grad is not None]
        has_nan = any(not torch.isfinite(p.grad).all().item() for p in head_params if p.grad is not None)
        self.model.zero_grad(set_to_none=True)

        return {
            "model": self.model_name_or_path,
            "max_prob_diff_vs_official_decide": max_prob_diff,
            "decision_head_grad_tensors": len(grad_norms),
            "decision_head_max_grad_norm": max(grad_norms) if grad_norms else 0.0,
            "grad_has_nan": has_nan,
            "passed": (max_prob_diff < 5e-3) and (len(grad_norms) > 0) and (not has_nan) and (max(grad_norms) > 0.0),
        }

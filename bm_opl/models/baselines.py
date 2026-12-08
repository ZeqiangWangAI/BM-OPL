"""Controlled same-backbone and classical baselines for Rung 5 matrix comparison.

1. Same-backbone generative/logit SFT baseline on Qwen/Qwen3.5-4B & 9B (same data & budget,
   first-token / structured JSON probability readout without Jev native decision head).
2. Classical fixed-head multilingual encoder baseline (BAAI/bge-m3 or ModernBERT-large + 150-dim head),
   demonstrating inability to generalize to unseen Tier-Z concepts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from bm_opl.config import BREGMAN_ETA, COMPILED_DATA_DIR, CRISIS_CONCEPT_IRIS, DEFAULT_SEED, DEV_HOLDOUT_8_IRIS
from bm_opl.eval.calibration_dca import decision_curve_analysis, evaluate_binary_predictions
from bm_opl.eval.run_dev_eval import load_jsonl
from bm_opl.models.gs1_adapter import _resolve_cached_snapshot, format_dialogue_state
from bm_opl.registry.whitelist import load_sys1_registry


def _summarize_baseline_eval(
    model_name: str,
    baseline_type: str,
    per_c: dict[str, tuple[list[int], list[float]]],
    all_y: list[int],
    all_p: list[float],
    real_y: list[int],
    real_p: list[float],
    crisis_y: list[int],
    crisis_p: list[float],
    elapsed_ms: float,
    extra: dict[str, Any],
) -> dict[str, Any]:
    per_metrics = {}
    f1s, eces, briers, seen40_f1s, hold8_f1s = [], [], [], [], []
    for iri, (ys, ps) in sorted(per_c.items()):
        m = evaluate_binary_predictions(np.asarray(ys), np.asarray(ps))
        per_metrics[iri] = m
        f1s.append(m["f1"])
        eces.append(m["ece"])
        briers.append(m["brier"])
        if iri in DEV_HOLDOUT_8_IRIS:
            hold8_f1s.append(m["f1"])
        else:
            seen40_f1s.append(m["f1"])
    overall = evaluate_binary_predictions(np.asarray(all_y), np.asarray(all_p)) if all_y else {}
    real_m = evaluate_binary_predictions(np.asarray(real_y), np.asarray(real_p)) if real_y else {}
    crisis_m = evaluate_binary_predictions(np.asarray(crisis_y), np.asarray(crisis_p)) if crisis_y else {}
    crisis_dca = decision_curve_analysis(np.asarray(crisis_y), np.asarray(crisis_p)) if crisis_y else {}
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    out = {
        "model": model_name,
        "type": baseline_type,
        "macro_f1": round(float(np.mean(f1s)), 5) if f1s else 0.0,
        "seen40_macro_f1": round(float(np.mean(seen40_f1s)), 5) if seen40_f1s else 0.0,
        "holdout8_macro_f1": round(float(np.mean(hold8_f1s)), 5) if hold8_f1s else 0.0,
        "macro_ece": round(float(np.mean(eces)), 5) if eces else 0.0,
        "macro_brier": round(float(np.mean(briers)), 5) if briers else 0.0,
        "overall_binary": overall,
        "real_human_binary": real_m,
        "crisis_metrics": crisis_m,
        "crisis_dca_mean_gain": round(float(crisis_dca.get("mean_nb_gain_over_treat_all", 0.0)), 5),
        "latency_ms_per_dialogue": round(elapsed_ms, 3),
        "peak_vram_gb": round(peak_gb, 3),
        **extra,
        "per_concept": per_metrics,
    }
    return out


class FixedHeadEncoderClassifier(nn.Module):
    """Traditional encoder + fixed 150-concept binary presence head."""

    def __init__(self, model_name_or_path: str, num_concepts: int = 150) -> None:
        super().__init__()
        resolved, is_cached = _resolve_cached_snapshot(model_name_or_path)
        self.encoder = AutoModel.from_pretrained(resolved, trust_remote_code=True, local_files_only=is_cached)
        hidden = int(self.encoder.config.hidden_size)
        self.head = nn.Linear(hidden, num_concepts)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled.float())


def train_and_eval_fixed_encoder(
    model_name: str,
    compiled_dir: Path,
    out_dir: Path,
    max_steps: int = 400,
    batch_size: int = 16,
    lr: float = 2e-5,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = load_sys1_registry()
    iris = sorted(reg.ontology.operational_iris)
    iri_to_idx = {iri: i for i, iri in enumerate(iris)}

    train_recs = load_jsonl(compiled_dir / "bucket_a_train.jsonl")
    dev_recs = load_jsonl(compiled_dir / "dev_calib.jsonl")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved, is_cached = _resolve_cached_snapshot(model_name)
    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True, local_files_only=is_cached)
    model = FixedHeadEncoderClassifier(model_name, num_concepts=len(iris)).to(device)
    if device == "cuda":
        model.encoder = model.encoder.to(torch.bfloat16)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    from collections import defaultdict
    train_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        train_by_ds[r["dataset_id"]].append(r)
    ds_names = sorted(train_by_ds.keys())
    ds_weights = [float(len(train_by_ds[d]) ** 0.35) for d in ds_names]

    for step in range(1, max_steps + 1):
        picked_ds = random.choices(ds_names, weights=ds_weights, k=batch_size)
        batch = [random.choice(train_by_ds[d]) for d in picked_ds]
        texts = [format_dialogue_state(r["turns"], max_chars=4800) for r in batch]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=2048, return_tensors="pt").to(device)
        logits = model(enc["input_ids"], enc["attention_mask"])

        targets = torch.zeros_like(logits)
        mask = torch.zeros_like(logits)
        for bi, rec in enumerate(batch):
            for o in rec["observations"]:
                if o["match_type"] == "exactMatch" and o.get("status") in ("present", "absent"):
                    idx = iri_to_idx.get(o["concept_iri"])
                    if idx is not None:
                        targets[bi, idx] = 1.0 if o["status"] == "present" else 0.0
                        mask[bi, idx] = 1.0

        if float(mask.sum().item()) == 0.0:
            continue
        loss = (F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * mask).sum() / mask.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "fixed_encoder.pt")

    per_c: dict[str, tuple[list[int], list[float]]] = {}
    all_y, all_p, real_y, real_p, crisis_y, crisis_p = [], [], [], [], [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(dev_recs), batch_size):
            batch = dev_recs[start : start + batch_size]
            texts = [format_dialogue_state(r["turns"], max_chars=4800) for r in batch]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=2048, return_tensors="pt").to(device)
            probs = torch.sigmoid(model(enc["input_ids"], enc["attention_mask"])).cpu().numpy()
            for bi, rec in enumerate(batch):
                is_real = rec.get("authenticity") == "real_human"
                for o in rec["observations"]:
                    if o["match_type"] == "exactMatch" and o.get("status") in ("present", "absent"):
                        iri = o["concept_iri"]
                        idx = iri_to_idx.get(iri)
                        if idx is not None:
                            yv = 1 if o["status"] == "present" else 0
                            pv = float(probs[bi, idx])
                            ys, ps = per_c.setdefault(iri, ([], []))
                            ys.append(yv)
                            ps.append(pv)
                            all_y.append(yv)
                            all_p.append(pv)
                            if is_real:
                                real_y.append(yv)
                                real_p.append(pv)
                            if iri in CRISIS_CONCEPT_IRIS:
                                crisis_y.append(yv)
                                crisis_p.append(pv)

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(dev_recs))
    res = _summarize_baseline_eval(
        model_name, "fixed_head_encoder", per_c, all_y, all_p, real_y, real_p, crisis_y, crisis_p,
        elapsed_ms, {"tier_z_supported": False, "records_evaluated": len(dev_recs)},
    )
    (out_dir / "dev_calib_eval.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def train_and_eval_autoregressive_logit_sft(
    model_name: str,
    compiled_dir: Path,
    out_dir: Path,
    max_steps: int = 400,
    grad_accum: int = 8,
    lr: float = 1e-4,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Same-backbone Qwen3.5-4B/9B autoregressive first-token Yes/No/Unknown SFT baseline."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = load_sys1_registry()
    ont = reg.ontology
    train_recs = load_jsonl(compiled_dir / "bucket_a_train.jsonl")
    dev_recs = load_jsonl(compiled_dir / "dev_calib.jsonl")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved, is_cached = _resolve_cached_snapshot(model_name)
    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True, local_files_only=is_cached)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        resolved,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
        local_files_only=is_cached,
    ).to(device)
    candidate_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"}
    present_targets = sorted(
        {
            name.rsplit(".", 1)[-1]
            for name, mod in base.named_modules()
            if name.rsplit(".", 1)[-1] in candidate_targets and isinstance(mod, nn.Linear)
        }
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=present_targets or ["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    tok_yes = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    tok_no = tokenizer.encode(" No", add_special_tokens=False)[0]
    tok_unk = tokenizer.encode(" Unknown", add_special_tokens=False)[0]
    cand_ids = torch.tensor([tok_yes, tok_no, tok_unk], device=device, dtype=torch.long)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    def _build_prompt(turns: list[dict[str, Any]], iri: str) -> str:
        c = ont.concepts[iri]
        st = format_dialogue_state(turns, max_chars=4800)
        return (
            f"Dialogue:\n{st}\n\n"
            f"Clinical Concept: {c.label}\nDefinition: {c.definition}\n"
            f"Answer with exactly one word (Yes, No, or Unknown):"
        )

    from collections import defaultdict
    train_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        train_by_ds[r["dataset_id"]].append(r)
    ds_names = sorted(train_by_ds.keys())
    ds_weights = [float(len(train_by_ds[d]) ** 0.35) for d in ds_names]

    step = 0
    acc = 0
    while step < max_steps:
        d_pick = random.choices(ds_names, weights=ds_weights, k=1)[0]
        rec = random.choice(train_by_ds[d_pick])
        exacts = [o for o in rec["observations"] if o["match_type"] == "exactMatch" and o.get("status") in ("present", "absent")]
        if not exacts:
            continue
        obs = random.choice(exacts)
        prompt = _build_prompt(rec["turns"], obs["concept_iri"])
        enc = tokenizer(prompt, truncation=True, max_length=4096, return_tensors="pt").to(device)
        out = model(**enc)
        last_logits = out.logits[0, -1, cand_ids].float()
        target = torch.tensor(0 if obs["status"] == "present" else 1, device=device, dtype=torch.long)
        loss = F.cross_entropy(last_logits.unsqueeze(0), target.unsqueeze(0))
        (loss / float(grad_accum)).backward()
        acc += 1
        if acc >= grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            acc = 0

    model.eval()
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir / "lora_ar")

    per_c: dict[str, tuple[list[int], list[float]]] = {}
    all_y, all_p, real_y, real_p, crisis_y, crisis_p = [], [], [], [], [], []
    t0 = time.perf_counter()
    n_queries = 0
    with torch.inference_mode():
        for rec in dev_recs:
            is_real = rec.get("authenticity") == "real_human"
            for obs in rec["observations"]:
                if obs["match_type"] != "exactMatch" or obs.get("status") not in ("present", "absent"):
                    continue
                iri = obs["concept_iri"]
                prompt = _build_prompt(rec["turns"], iri)
                enc = tokenizer(prompt, truncation=True, max_length=4096, return_tensors="pt").to(device)
                logits = model(**enc).logits[0, -1, cand_ids[:2]].float()
                prob_yes = float(F.softmax(logits, dim=-1)[0].item())
                yv = 1 if obs["status"] == "present" else 0
                ys, ps = per_c.setdefault(iri, ([], []))
                ys.append(yv)
                ps.append(prob_yes)
                all_y.append(yv)
                all_p.append(prob_yes)
                if is_real:
                    real_y.append(yv)
                    real_p.append(prob_yes)
                if iri in CRISIS_CONCEPT_IRIS:
                    crisis_y.append(yv)
                    crisis_p.append(prob_yes)
                n_queries += 1

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(dev_recs))
    res = _summarize_baseline_eval(
        model_name, "same_backbone_autoregressive_logit_sft", per_c, all_y, all_p, real_y, real_p, crisis_y, crisis_p,
        elapsed_ms, {"queries_evaluated": n_queries, "records_evaluated": len(dev_recs)},
    )
    (out_dir / "dev_calib_eval.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Rung 5 baseline models.")
    parser.add_argument("--kind", choices=("fixed_encoder", "ar_logit_sft"), required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--compiled-dir", type=Path, default=COMPILED_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()
    if args.kind == "fixed_encoder":
        res = train_and_eval_fixed_encoder(args.model, args.compiled_dir, args.out_dir, max_steps=args.max_steps)
    else:
        res = train_and_eval_autoregressive_logit_sft(args.model, args.compiled_dir, args.out_dir, max_steps=args.max_steps)
    print(json.dumps({k: v for k, v in res.items() if k != "per_concept"}, indent=2))

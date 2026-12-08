"""Rung 5 post-hoc temperature calibration, Split Conformal Risk Control, and edge latency benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel

from bm_opl.config import CONFORMAL_ALPHA, CRISIS_CONCEPT_IRIS
from bm_opl.eval.probes import fit_temperature_and_conformal_crisis
from bm_opl.eval.run_dev_eval import load_jsonl
from bm_opl.models.gs1_adapter import (
    GS1SystemOneAdapter,
    build_concept_question,
    format_dialogue_state,
)
from bm_opl.registry.whitelist import load_sys1_registry


def load_trained_gs1_checkpoint(base_model: str, ckpt_dir: Path, device: str = "cuda") -> GS1SystemOneAdapter:
    adapter = GS1SystemOneAdapter(base_model, device=device)
    lora_dir = ckpt_dir / "lora_lm"
    head_path = ckpt_dir / "decision_head.pt"
    if lora_dir.exists():
        adapter.model.language_model = PeftModel.from_pretrained(adapter.model.language_model, str(lora_dir))
    if head_path.exists():
        blob = torch.load(head_path, map_location=device, weights_only=False)
        adapter.model.decision_head.load_state_dict(blob["decision_head"])
        if blob.get("calibrator") is not None and hasattr(adapter.model, "calibrator"):
            adapter.model.calibrator.load_state_dict(blob["calibrator"])
    adapter.model.eval()
    return adapter


@torch.inference_mode()
def collect_crisis_logits(
    adapter: GS1SystemOneAdapter,
    records: list[dict[str, Any]],
    ont,
) -> tuple[np.ndarray, np.ndarray]:
    zs, ys = [], []
    for rec in records:
        crisis_obs = [
            o for o in rec["observations"]
            if o["concept_iri"] in CRISIS_CONCEPT_IRIS
            and o["match_type"] == "exactMatch"
            and o.get("status") in ("present", "absent")
        ]
        if not crisis_obs:
            continue
        state = format_dialogue_state(rec["turns"], max_chars=4800)
        qs = [build_concept_question(ont.concepts[o["concept_iri"]], o["primitive"], question_id=o["concept_iri"]) for o in crisis_obs]
        lmap = adapter.forward_logits_dict(state, qs, chunk_size=4, max_batch_tokens=6144)
        for o in crisis_obs:
            raw = lmap[o["concept_iri"]].float()
            if o["primitive"] == "noul":
                z = float((raw[1] - raw[0]).item()) if raw.numel() >= 2 else float(raw.item())
            else:
                z = float((raw[0] - raw[1]).item())
            zs.append(z)
            ys.append(1 if o["status"] == "present" else 0)
    return np.asarray(zs, dtype=np.float64), np.asarray(ys, dtype=np.int64)


@torch.inference_mode()
def benchmark_latency_and_vram(
    adapter: GS1SystemOneAdapter,
    sample_rec: dict[str, Any],
    ont,
    num_concepts: int = 16,
    repeats: int = 20,
) -> dict[str, float]:
    iris = sorted(ont.operational_iris)[:num_concepts]
    state = format_dialogue_state(sample_rec["turns"], max_chars=4800)
    qs = [
        build_concept_question(
            ont.concepts[iri],
            primitive="choice3" if ont.concepts[iri].facet in ("F1", "F2", "F6") else "noul",
            question_id=iri,
        )
        for iri in iris
    ]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    # Warmup
    c_sz = min(8, num_concepts)
    adapter.forward_logits_dict(state, qs, chunk_size=c_sz, max_batch_tokens=6144)
    times_ms = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        adapter.forward_logits_dict(state, qs, chunk_size=c_sz, max_batch_tokens=6144)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    arr = np.asarray(times_ms)
    return {
        "num_concepts_packed": num_concepts,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "dialogues_per_sec": round(1000.0 / max(1e-3, float(np.mean(arr))), 2),
        "peak_vram_gb": round(peak_gb, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Conformal crisis calibration + benchmark latency.")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=CONFORMAL_ALPHA)
    args = parser.parse_args()

    reg = load_sys1_registry()
    ont = reg.ontology
    adapter = load_trained_gs1_checkpoint(args.base_model, args.ckpt_dir)

    dev_tune = load_jsonl(args.compiled_dir / "dev_tune.jsonl")
    dev_calib = load_jsonl(args.compiled_dir / "dev_calib.jsonl")

    tune_zy = collect_crisis_logits(adapter, dev_tune, ont)
    calib_zy = collect_crisis_logits(adapter, dev_calib, ont)
    conf_res = fit_temperature_and_conformal_crisis(tune_zy, calib_zy, alpha=args.alpha)

    # Pick a typical 15-turn dialogue for latency benchmark.
    sample = max(dev_calib[:50], key=lambda r: min(15, len(r["turns"])))
    lat16 = benchmark_latency_and_vram(adapter, sample, ont, num_concepts=16)

    out = {
        "base_model": args.base_model,
        "ckpt_dir": str(args.ckpt_dir),
        "conformal_crisis": conf_res,
        "latency_16_concepts": lat16,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

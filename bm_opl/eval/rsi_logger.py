"""Append-only RSI ledger logger and automated Keep Gate checker."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from bm_opl.config import KEEP_GATES, RSI_LEDGER_PATH


def append_rsi_record(
    rung: str,
    model: str,
    status: str,
    metrics: dict[str, Any],
    gate_results: dict[str, bool],
    job_id: str | None = None,
    notes: str = "",
    ledger_path: Path = RSI_LEDGER_PATH,
) -> dict[str, Any]:
    record = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rung": rung,
        "model": model,
        "job_id": job_id,
        "status": status,
        "all_gates_passed": all(gate_results.values()) if gate_results else False,
        "gate_results": gate_results,
        "metrics": metrics,
        "notes": notes,
    }
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def check_rung_gates(rung: str, metrics: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, bool]:
    """Evaluate machine-checkable Keep Gates defined in SPEC §4."""
    gates = KEEP_GATES.get(rung, {})
    results: dict[str, bool] = {}

    if rung == "Rung1":
        narrower = metrics.get("narrower_pos_rates") or {}
        max_nar = max(narrower.values()) if narrower else 0.0
        results["narrower_no_all_pos_collapse"] = max_nar <= gates["narrower_match_max_pos_rate"]
        if "companion_mean_drift" in metrics:
            results["companion_drift_ok"] = metrics["companion_mean_drift"] <= gates["companion_query_max_mean_drift"]
        if baseline is not None:
            results["macro_f1_beats_r0"] = metrics["macro_f1"] > baseline["macro_f1"]
            results["ece_beats_r0"] = metrics["macro_ece"] < baseline["macro_ece"]

    elif rung == "Rung2":
        results["zero_ontology_conflict"] = metrics["ontology_conflict_rate"] <= gates["ontology_conflict_rate_max"]
        results["pythagorean_positive"] = metrics.get("pythagorean_mean_risk_reduction", 0.0) >= 0.0
        results["projection_overhead_ok"] = metrics.get("projection_mean_ms", 0.0) <= gates["projection_overhead_ms_max"]
        if baseline is not None:
            results["brier_improves_over_r1"] = metrics["macro_brier"] <= baseline["macro_brier"]

    elif rung == "Rung3":
        results["ece_under_035"] = metrics["macro_ece"] <= gates["dev_calib_ece_max"]
        results["early_insuff_no_collapse"] = (
            metrics.get("early_prefix_insuff_recall", 0.0) >= gates["early_prefix_insuff_recall_min"]
        )
        if "option_flip_rate" in metrics:
            results["option_flip_under_1pct"] = metrics["option_flip_rate"] <= gates["option_flip_rate_max"]
        if baseline is not None:
            results["ece_improves_over_r2"] = metrics["macro_ece"] <= baseline["macro_ece"]

    elif rung == "Rung4":
        if "holdout8_f1_gain" in metrics:
            results["holdout8_gain_ok"] = metrics["holdout8_f1_gain"] >= gates["holdout8_f1_gain_min"]
        if "seen40_f1_drop" in metrics:
            results["seen40_no_drop"] = metrics["seen40_f1_drop"] <= gates["seen40_f1_drop_max"]

    elif rung == "Rung5":
        if "conformal_empirical_fnr" in metrics:
            results["conformal_fnr_under_2pct"] = metrics["conformal_empirical_fnr"] <= gates["conformal_fnr_max"]

    return results

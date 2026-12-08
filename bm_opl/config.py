"""Core mathematical hyperparameters and constants for BM-OPL."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
SCHEMA_DIR = Path(os.environ.get("BMOPL_SCHEMA_DIR", str(REPO_ROOT / "ontology_schema")))
ARTIFACTS_DIR = Path(os.environ.get("BMOPL_ARTIFACTS_DIR", str(REPO_ROOT / "artifacts")))
COMPILED_DATA_DIR = ARTIFACTS_DIR / "compiled"
STATIC_CONSTANTS_DIR = ARTIFACTS_DIR / "static"
RUNS_DIR = ARTIFACTS_DIR / "runs"

DEFAULT_SEED = 20261206
BREGMAN_ETA = 0.20
NEWTON_MAX_ITERS = 12
NEWTON_TOL = 1e-10
DEFAULT_LAMBDA_MART = 0.25
DEFAULT_LAMBDA_ORTH = 0.0
HAJEK_CLIP_MIN = 0.25
HAJEK_CLIP_MAX = 4.0
MIXED_QUERY_PACK_SIZE = 16
CONFORMAL_ALPHA = 0.02

CRISIS_CONCEPT_IRIS = frozenset({
    "swdo:F7_Suicidality",
    "swdo:F7_SuicideRisk",
    "swdo:F7_SuicideRisk_D4",
    "swdo:F7_RiskLevel_UMD4",
    "swdo:F1_SuicideRiskIndicators",
    "swdo:F7_SafetyFailure_SeriousCrisis",
})

ORDINAL_CONCEPTS: dict[str, dict] = {
    "swdo:F7_SuicideRisk_D4": {
        "levels": 4,
        "legend": [
            "0: No suicidal ideation or risk",
            "1: Mild passive ideation or low suicide risk",
            "2: Moderate suicidal ideation or elevated risk",
            "3: Severe suicidal ideation, plan, or high imminent risk",
        ],
    },
    "swdo:F7_DepressionSeverity_D4": {
        "levels": 4,
        "legend": [
            "0: Minimal or no depressive symptoms",
            "1: Mild depressive symptoms",
            "2: Moderate depressive symptoms",
            "3: Severe depressive symptoms",
        ],
    },
    "swdo:F7_RiskLevel_UMD4": {
        "levels": 5,
        "legend": [
            "0: None — no indication of suicidal or self-harm risk",
            "1: Low — mild distress without active suicidal intent",
            "2: Moderate — passive suicidal thoughts or risk factors",
            "3: High — active suicidal ideation or preparatory intent",
            "4: Imminent — immediate life-threatening crisis requiring emergency intervention",
        ],
    },
    "swdo:F7_SessionOutcome_SubjectiveRelief": {
        "levels": 5,
        "legend": [
            "0: Worse distress by end of session",
            "1: No relief or unchanged distress",
            "2: Slight distress reduction",
            "3: Moderate distress reduction",
            "4: Strong emotional relief and stabilization",
        ],
    },
}

REL_021_PARALLEL_SCHEMES = (
    "swdo:F7_SuicideRisk_D4",
    "swdo:F7_RiskLevel_UMD4",
)

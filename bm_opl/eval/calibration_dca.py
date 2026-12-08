"""Calibration (ECE/ACE/Brier/RPS), clinical Decision Curve Analysis (DCA), and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width bin Expected Calibration Error (ECE) for binary probabilities."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def adaptive_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass (quantile) Adaptive Calibration Error (ACE) for imbalanced clinical risks."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    order = np.argsort(p)
    y_s = y[order]
    p_s = p[order]
    splits = np.array_split(np.arange(y.size), min(n_bins, y.size))
    ace = 0.0
    n = float(y.size)
    for idx in splits:
        if idx.size > 0:
            ace += (idx.size / n) * abs(float(np.mean(y_s[idx])) - float(np.mean(p_s[idx])))
    return float(ace)


def brier_score_binary(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2)) if y.size else 0.0


def ranked_probability_score(y_level: np.ndarray, p_dist: np.ndarray) -> float:
    """Mean ordinal Ranked Probability Score (RPS) over K ordered levels."""
    y = np.asarray(y_level, dtype=np.int64)
    p = np.asarray(p_dist, dtype=np.float64)
    if y.size == 0:
        return 0.0
    K = p.shape[1]
    y_oh = np.eye(K, dtype=np.float64)[y]
    cdf_p = np.cumsum(p[:, :-1], axis=1)
    cdf_y = np.cumsum(y_oh[:, :-1], axis=1)
    return float(np.mean(np.mean((cdf_p - cdf_y) ** 2, axis=1)))


def decision_curve_analysis(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Vickers-Elkin clinical Net Benefit across threshold probabilities p_t in [0.02, 0.50]."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.50, 25)
    n = float(y.size)
    prevalence = float(np.mean(y)) if n > 0 else 0.0
    nb_model: list[float] = []
    nb_treat_all: list[float] = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = float(np.sum(pred_pos & (y == 1)))
        fp = float(np.sum(pred_pos & (y == 0)))
        nb_model.append((tp / n) - (fp / n) * odds if n > 0 else 0.0)
        nb_treat_all.append(prevalence - (1.0 - prevalence) * odds)
    return {
        "thresholds": [round(float(t), 4) for t in thresholds],
        "net_benefit_model": [round(float(v), 5) for v in nb_model],
        "net_benefit_treat_all": [round(float(v), 5) for v in nb_treat_all],
        "mean_nb_gain_over_treat_all": float(np.mean(np.array(nb_model) - np.array(nb_treat_all))),
        "prevalence": prevalence,
    }


def split_conformal_fnr_threshold(
    y_tune: np.ndarray,
    p_tune: np.ndarray,
    alpha: float = 0.02,
) -> float:
    """Closed-form Split Conformal Risk Control threshold locking crisis FNR <= alpha.

    Finds the highest decision threshold tau in [0, 1] such that the finite-sample upper
    bound (sum(1[y_i=1, p_i < tau]) + 1) / (N_pos + 1) <= alpha.
    """
    y = np.asarray(y_tune, dtype=np.int64)
    p = np.clip(np.asarray(p_tune, dtype=np.float64), 0.0, 1.0)
    pos_scores = np.sort(p[y == 1])
    n_pos = pos_scores.size
    if n_pos == 0:
        return 0.0
    # Allow at most k missed positives such that (k + 1) / (n_pos + 1) <= alpha.
    max_misses = int(np.floor(alpha * (n_pos + 1) - 1.0))
    if max_misses < 0:
        return 0.0
    if max_misses >= n_pos:
        return 1.0
    # Threshold strictly below the (max_misses)-th smallest positive ensures <= max_misses misses.
    return float(max(0.0, pos_scores[max_misses] - 1e-6))


def evaluate_binary_predictions(y_true: np.ndarray, p_pred: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    out = {
        "n": int(y.size),
        "n_pos": int(np.sum(y == 1)),
        "brier": brier_score_binary(y, p),
        "ece": expected_calibration_error(y, p),
        "ace": adaptive_calibration_error(y, p),
        "f1": float(f1_score(y, (p >= threshold).astype(np.int64), zero_division=0)) if y.size else 0.0,
    }
    if y.size > 0 and np.unique(y).size == 2:
        out["auprc"] = float(average_precision_score(y, p))
        out["auroc"] = float(roc_auc_score(y, p))
    else:
        out["auprc"] = float("nan")
        out["auroc"] = float("nan")
    return out


ordinal_rps = ranked_probability_score


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Quadratic Weighted Kappa (QWK) for K-level ordinal clinical scales."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.size == 0 or num_classes < 2:
        return 0.0
    conf = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_t, y_p):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            conf[t, p] += 1.0
    n = conf.sum()
    if n == 0:
        return 0.0
    i_idx, j_idx = np.meshgrid(np.arange(num_classes), np.arange(num_classes), indexing="ij")
    weights = ((i_idx - j_idx) ** 2) / float((num_classes - 1) ** 2)
    hist_t = conf.sum(axis=1)
    hist_p = conf.sum(axis=0)
    expected = np.outer(hist_t, hist_p) / n
    denom = float(np.sum(weights * expected))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - float(np.sum(weights * conf)) / denom)


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    clusters: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict[str, float]:
    """Dialogue-level cluster bootstrap 95% confidence interval."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(p_pred, dtype=np.float64)
    c = np.asarray(clusters)
    point = float(metric_fn(y, p))
    if y.size == 0 or np.unique(c).size < 2:
        return {"point": round(point, 5), "ci_low": round(point, 5), "ci_high": round(point, 5)}

    uniq_c, inv = np.unique(c, return_inverse=True)
    n_c = uniq_c.size
    grouped_y = [y[inv == i] for i in range(n_c)]
    grouped_p = [p[inv == i] for i in range(n_c)]

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        yb = np.concatenate([grouped_y[i] for i in draw])
        if np.unique(yb).size < 2:
            continue
        pb = np.concatenate([grouped_p[i] for i in draw])
        v = float(metric_fn(yb, pb))
        if np.isfinite(v):
            vals.append(v)

    if not vals:
        return {"point": round(point, 5), "ci_low": round(point, 5), "ci_high": round(point, 5)}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": round(point, 5), "ci_low": round(float(lo), 5), "ci_high": round(float(hi), 5)}

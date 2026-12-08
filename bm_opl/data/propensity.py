"""Offline static estimation of BM-OPL constants via frozen Qwen3-Embedding-4B.

Computes once on Isambard GPU (never touches Bucket C or Tier-Z concepts):
  1. 5-fold group-disjoint OOF observation propensities e_hat_c(x) = P(c in S_D | phi(x))
     and clipped Hajek inverse propensity weights w_tilde_c(x) in [0.25, 4.0].
  2. Dataset-local Elkan-Noto capture rates c_hat_{d,c} (0.95 OOF quantile, floored at 0.25)
     for every narrowerMatch-only (dataset, concept) pair.
  3. Orthogonal projection matrix Pi_{U_S} spanned by the frozen embeddings of the 48
     Tier-S concept definitions (used in Rung 4 orthogonal null-space protection).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

from bm_opl.config import (
    COMPILED_DATA_DIR,
    HAJEK_CLIP_MAX,
    HAJEK_CLIP_MIN,
    PU_CAPTURE_FLOOR,
    STATIC_CONSTANTS_DIR,
)
from bm_opl.registry.whitelist import load_sys1_registry


def _dialogue_summary_text(turns: list[dict[str, Any]], max_chars: int = 2400) -> str:
    parts = [f"{t['role']}: {t['text']}" for t in turns]
    joined = "\n".join(parts)
    if len(joined) <= max_chars:
        return joined
    head = joined[: max_chars // 2]
    tail = joined[-(max_chars // 2) :]
    return head + "\n...\n" + tail


@torch.inference_mode()
def encode_texts_frozen(
    texts: list[str],
    model_name_or_path: str,
    batch_size: int = 64,
    max_length: int = 512,
    device: str = "cuda",
) -> np.ndarray:
    """Extract L2-normalized frozen embeddings using Qwen3-Embedding-4B (last-token pooling)."""
    tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(
        model_name_or_path, dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc)
        # Qwen3-Embedding uses last token pooling with left padding.
        emb = out.last_hidden_state[:, -1, :].float()
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        chunks.append(emb.cpu().numpy())

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.vstack(chunks).astype(np.float32)


def compute_tier_s_subspace_projector(
    concept_embeddings: np.ndarray,
    rank_tol: float = 1e-4,
) -> np.ndarray:
    """Compute orthonormal projector Pi_{U_S} = Q Q^T onto span of Tier-S definition embeddings."""
    # Center-free span preserves both direction and mean semantic offset of Tier-S queries.
    U, S, Vt = np.linalg.svd(concept_embeddings.astype(np.float64), full_matrices=False)
    keep = S > (rank_tol * S[0])
    Q = Vt[keep].T  # shape (D, r)
    proj = (Q @ Q.T).astype(np.float32)
    return proj


def fit_oof_propensities_and_capture_rates(
    compiled_dir: Path | None = None,
    output_dir: Path | None = None,
    embedding_model: str = "Qwen/Qwen3-Embedding-4B",
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    comp_dir = Path(compiled_dir or COMPILED_DATA_DIR)
    out_dir = Path(output_dir or STATIC_CONSTANTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = load_sys1_registry()
    ont = reg.ontology
    tier_s = sorted(reg.tier_s_iris)
    tier_s_idx = {iri: i for i, iri in enumerate(tier_s)}

    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    bucket_a = _load_jsonl(comp_dir / "bucket_a_train.jsonl")
    bucket_b = _load_jsonl(comp_dir / "bucket_b_train.jsonl")
    all_train = bucket_a + bucket_b
    n_total = len(all_train)
    n_a = len(bucket_a)

    texts = [_dialogue_summary_text(r["turns"]) for r in all_train]
    X_emb = encode_texts_frozen(texts, embedding_model, batch_size=batch_size, device=device)

    # 1. Fit 5-fold GroupKFold OOF observation propensity e_hat_c(x) = P(c in S_D | phi(x)).
    groups = np.array([r["group_id"] for r in all_train])
    R_obs = np.zeros((n_total, len(tier_s)), dtype=np.int8)
    for row_idx, r in enumerate(bucket_a):
        for iri in r["observed_scope_iris"]:
            if iri in tier_s_idx:
                R_obs[row_idx, tier_s_idx[iri]] = 1

    e_hat = np.full((n_total, len(tier_s)), 0.5, dtype=np.float32)
    hajek_w = np.ones((n_a, len(tier_s)), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)

    for c_idx, iri in enumerate(tier_s):
        y_obs = R_obs[:, c_idx]
        pos_rate = float(np.mean(y_obs))
        if pos_rate <= 1e-5 or pos_rate >= 1.0 - 1e-5:
            e_hat[:, c_idx] = np.clip(pos_rate, 1e-3, 1.0 - 1e-3)
            continue
        oof_pred = np.zeros(n_total, dtype=np.float32)
        for tr_idx, va_idx in gkf.split(X_emb, y_obs, groups=groups):
            if np.unique(y_obs[tr_idx]).size < 2:
                oof_pred[va_idx] = pos_rate
                continue
            clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")
            clf.fit(X_emb[tr_idx], y_obs[tr_idx])
            oof_pred[va_idx] = clf.predict_proba(X_emb[va_idx])[:, 1].astype(np.float32)
        e_hat[:, c_idx] = np.clip(oof_pred, 1e-3, 1.0 - 1e-3)
        raw_w = pos_rate / e_hat[:n_a, c_idx]
        clipped = np.clip(raw_w, HAJEK_CLIP_MIN, HAJEK_CLIP_MAX)
        # Hajek self-normalization over observed rows for concept c.
        obs_mask = R_obs[:n_a, c_idx] == 1
        if np.any(obs_mask):
            mean_w = float(np.mean(clipped[obs_mask]))
            if mean_w > 0:
                clipped = clipped / mean_w
        hajek_w[:, c_idx] = np.clip(clipped, HAJEK_CLIP_MIN, HAJEK_CLIP_MAX)

    # 2. Dataset-local Elkan-Noto capture rates c_hat_{d,c} for narrowerMatch pairs.
    ds_rows: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(bucket_a):
        ds_rows[r["dataset_id"]].append(idx)

    capture_rates: dict[str, dict[str, float]] = defaultdict(dict)
    for ds_id, row_indices in sorted(ds_rows.items()):
        narrower_concepts: dict[str, list[int]] = defaultdict(list)
        for local_pos, g_idx in enumerate(row_indices):
            for obs in bucket_a[g_idx]["observations"]:
                if obs["match_type"] == "narrowerMatch":
                    narrower_concepts[obs["concept_iri"]].append((local_pos, int(obs["s_observed"])))

        if not narrower_concepts:
            continue
        X_ds = X_emb[row_indices]
        g_ds = np.array([bucket_a[g_idx]["group_id"] for g_idx in row_indices])
        unique_g = np.unique(g_ds).size

        for iri, pairs in sorted(narrower_concepts.items()):
            y_s = np.zeros(len(row_indices), dtype=np.int8)
            for lpos, flag in pairs:
                y_s[lpos] = flag
            n_pos = int(np.sum(y_s == 1))
            n_neg = int(np.sum(y_s == 0))
            if n_pos < 10 or n_neg < 10 or unique_g < 3:
                # Conservative empirical fallback when dataset lacks split diversity.
                c_est = max(PU_CAPTURE_FLOOR, min(0.95, float(n_pos) / max(1.0, float(n_pos + n_neg))))
                capture_rates[ds_id][iri] = round(float(c_est), 4)
                continue
            n_splits = min(5, unique_g)
            sub_gkf = GroupKFold(n_splits=n_splits)
            oof_s = np.zeros(len(row_indices), dtype=np.float32)
            for tr_i, va_i in sub_gkf.split(X_ds, y_s, groups=g_ds):
                if np.unique(y_s[tr_i]).size < 2:
                    oof_s[va_i] = float(np.mean(y_s[tr_i]))
                    continue
                clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")
                clf.fit(X_ds[tr_i], y_s[tr_i])
                oof_s[va_i] = clf.predict_proba(X_ds[va_i])[:, 1].astype(np.float32)
            pos_scores = oof_s[y_s == 1]
            c_est = float(np.quantile(pos_scores, 0.95))
            c_est = float(np.clip(c_est, PU_CAPTURE_FLOOR, 1.0))
            capture_rates[ds_id][iri] = round(c_est, 4)

    # 3. Frozen Tier-S concept definition subspace projector Pi_{U_S} (strictly zero Tier-Z).
    tier_s_def_texts = [
        f"{ont.concepts[iri].definition} {ont.concepts[iri].boundary_rules}".strip()
        for iri in tier_s
    ]
    def_embs = encode_texts_frozen(tier_s_def_texts, embedding_model, batch_size=48, device=device)
    proj_U_S = compute_tier_s_subspace_projector(def_embs)

    # Save compact static artifacts.
    record_ids = [r["record_id"] for r in all_train]
    np.savez_compressed(
        out_dir / "propensity_and_hajek.npz",
        tier_s_iris=np.array(tier_s),
        record_ids=np.array(record_ids),
        n_bucket_a=np.array(n_a, dtype=np.int64),
        e_hat=e_hat,
        hajek_w=hajek_w,
    )
    np.save(out_dir / "tier_s_def_embeddings.npy", def_embs)
    np.save(out_dir / "tier_s_subspace_proj.npy", proj_U_S)
    (out_dir / "pu_capture_rates.json").write_text(
        json.dumps(capture_rates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stats = {
        "n_bucket_a": n_a,
        "n_bucket_b": len(bucket_b),
        "embedding_dim": int(X_emb.shape[1]),
        "tier_s_count": len(tier_s),
        "subspace_rank": int(round(float(np.trace(proj_U_S)))),
        "hajek_min": float(np.min(hajek_w)),
        "hajek_max": float(np.max(hajek_w)),
        "pu_pairs_estimated": sum(len(v) for v in capture_rates.values()),
    }
    (out_dir / "static_constants_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute offline BM-OPL static constants.")
    parser.add_argument("--compiled-dir", type=Path, default=COMPILED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=STATIC_CONSTANTS_DIR)
    parser.add_argument("--embedding-model", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    res = fit_oof_propensities_and_capture_rates(
        compiled_dir=args.compiled_dir,
        output_dir=args.output_dir,
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))

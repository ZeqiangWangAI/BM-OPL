"""Adapter for Cloudflare/clef-flash (9.4B, 4-layer cross-field Joint Schema Head).

Implements the exact same interface as GS1SystemOneAdapter so BM-OPL training,
SWDO Bregman projection, Dev-Calib evaluation, and robustness probes run
identically across distinct System One architectures.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from bm_opl.models.gs1_adapter import (
    BuiltQuestion,
    _resolve_cached_snapshot,
)


def _import_clef_module(snapshot_dir: Path) -> Any:
    mod_name = "swdo_sys1_clef_joint_schema_model"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    script_path = snapshot_dir / "joint_schema_model.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing joint_schema_model.py in {snapshot_dir}")
    spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class ClefSystemOneAdapter:
    """Thin differentiable wrapper around Cloudflare/clef-flash matching GS1SystemOneAdapter."""

    def __init__(
        self,
        model_id_or_path: str = "Cloudflare/clef-flash",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_id = model_id_or_path
        self.model_name_or_path = model_id_or_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if self.device.type == "cuda" else torch.float32

        resolved, is_cached = _resolve_cached_snapshot(model_id_or_path)
        self.snapshot_dir = Path(resolved)
        self._clef = _import_clef_module(self.snapshot_dir)

        self.model, self.processor = self._clef.load_release_model(
            self.snapshot_dir,
            device=self.device,
            dtype=self.dtype,
            local_files_only=is_cached,
        )
        self.tokenizer = self.processor.tokenizer
        self.pad_token_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else int(self.tokenizer.eos_token_id)
        )

    def _convert_question_spec(self, q: BuiltQuestion) -> dict[str, Any]:
        spec = q.spec
        if q.primitive == "noul":
            return {"type": "noul", "instructions": spec["instructions"]}
        if q.primitive == "choice3":
            # Respect presented_order by tagging keys so Clef's alphabetical sort preserves requested order,
            # while option_ids let us map cleanly back to canonical order.
            # Prefix with '0_', '1_', '2_' in presented order so option permutation truly permutes token order.
            criteria = {
                f"{idx}_{key}": spec["criteria"][key]
                for idx, key in enumerate(q.presented_order)
            }
            return {"type": "choice", "instructions": spec["instructions"], "criteria": criteria}
        if q.primitive == "score":
            # Convert legend dict {"0": "...", "1": "..."} -> list ordered by level index.
            crit = spec["criteria"]
            if isinstance(crit, dict):
                ordered = [crit[str(i)] for i in range(len(crit))]
            else:
                ordered = list(crit)
            return {"type": "score", "instructions": spec["instructions"], "criteria": ordered}
        raise ValueError(f"Unsupported primitive: {q.primitive}")

    def forward_logits_dict(
        self,
        state: str,
        questions: list[BuiltQuestion],
        chunk_size: int = 8,
        max_batch_tokens: int = 8192,
    ) -> dict[str, torch.Tensor]:
        """Single-pass joint cross-field forward returning differentiable FP32 logits in canonical order."""
        q_map = {q.question_id: self._convert_question_spec(q) for q in questions}
        by_id = {q.question_id: q for q in questions}
        record = {"id": "sys1", "model": self.model_id, "state": state, "questions": q_map}
        encoded = self._clef.encode_record(
            self.tokenizer,
            record,
            max_length=8192,
            processor=self.processor,
        )
        batch = self._clef.collate_records([encoded], self.pad_token_id, self.device)
        logits_list = self.model(batch)[0]

        out: dict[str, torch.Tensor] = {}
        for eq, raw_logits in zip(encoded.questions, logits_list):
            q = by_id[eq.question_id]
            logits = raw_logits.float()
            if q.primitive == "noul":
                # Clef noul option_ids are ("true", "false"); scalar logit = z_true - z_false
                out[q.question_id] = logits[0] - logits[1]
            elif q.primitive == "choice3":
                # Strip '0_'/'1_'/'2_' prefix to recover canonical ("present", "absent", "insufficient_information") order
                stripped = [oid.split("_", 1)[1] for oid in eq.option_ids]
                idx = [stripped.index(k) for k in q.canonical_order]
                out[q.question_id] = logits[idx]
            else:
                out[q.question_id] = logits
        return out

    def logits_to_probs(self, logits: torch.Tensor, primitive: str) -> torch.Tensor:
        if primitive == "noul":
            return torch.sigmoid(logits.float())
        return F.softmax(logits.float(), dim=-1)

    def attach_lora_and_unfreeze_head(
        self, lora_r: int = 16, lora_alpha: int = 32
    ) -> tuple[list[tuple[str, nn.Module]], list[nn.Parameter]]:
        for p in self.model.parameters():
            p.requires_grad = False

        lm = self.model.language_model
        candidate_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"}
        present_targets = sorted(
            {
                name.rsplit(".", 1)[-1]
                for name, mod in lm.named_modules()
                if name.rsplit(".", 1)[-1] in candidate_targets and isinstance(mod, nn.Linear)
            }
        )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=present_targets or ["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        )
        self.model.language_model = get_peft_model(lm, lora_cfg)
        self.model.language_model.enable_input_require_grads()
        self.model.language_model.gradient_checkpointing_enable()

        # Unfreeze the 4-layer cross-field Joint Schema Head cleanly.
        for p in self.model.head.parameters():
            p.requires_grad = True

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        return [], trainable

    def save_checkpoint(self, ckpt_dir: Path, meta: dict[str, Any]) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.language_model.save_pretrained(ckpt_dir / "lora_lm")
        torch.save({"head": self.model.head.state_dict(), **meta}, ckpt_dir / "clef_head.pt")

    def load_checkpoint(self, ckpt_dir: Path) -> None:
        self.model.language_model = PeftModel.from_pretrained(
            self.model.language_model, str(ckpt_dir / "lora_lm")
        )
        head_ckpt = torch.load(ckpt_dir / "clef_head.pt", map_location=self.device, weights_only=False)
        self.model.head.load_state_dict(head_ckpt["head"])
        self.model.eval()

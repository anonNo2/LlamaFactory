#!/usr/bin/env python
# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""Unify the heterogeneous ``sft_v1`` sources into a single ShareGPT schema.

Every source is normalized to one ready-to-use record shape::

    {"conversations": [{"from": "human", "value": ...}, {"from": "gpt", "value": ...}], "system": ...}

so that LlamaFactory can load all of them with one uniform ``dataset_info.json`` entry
(``formatting: sharegpt``, ``columns: {messages: conversations, system: system}``).

Only two sources actually need shape conversion:
  * ``special_eq``  -- custom ``{q, a, l}`` (question / answer / regulation reference)
  * ``minimind``    -- ``role/content`` messages -> ``from/value``
The rest are already ShareGPT-shaped and are only cleaned + capped.

Usage::

    python scripts/unify_sft_v1.py \
        --src /home/sribd/train_demo/datasets/sft_v1 \
        --out data/sft_v1 \
        --max-per-dataset 50000
"""

import argparse
import json
import os
import random
from typing import Any, Optional

import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# normalization helpers
# ---------------------------------------------------------------------------

_ROLE_MAP = {
    "human": "human",
    "user": "human",
    "gpt": "gpt",
    "assistant": "gpt",
    "bot": "gpt",
    "system": "system",
}


def _norm_turns(raw_turns: list[dict], role_key: str, content_key: str, system: str = "") -> Optional[dict]:
    """Normalize a list of raw turns into a clean ShareGPT record, or None if unusable.

    - leading ``system`` turn is hoisted into the top-level ``system`` field;
    - roles are mapped to ``human`` / ``gpt``;
    - the conversation must be a non-empty, strictly alternating human->gpt sequence
      that starts with ``human`` and ends with ``gpt``.
    """
    turns: list[dict] = []
    for t in raw_turns:
        role = _ROLE_MAP.get(str(t.get(role_key, "")).lower())
        value = t.get(content_key)
        if value is None:
            continue
        value = str(value).strip()
        if role is None or value == "":
            continue
        if role == "system":
            # hoist the first system message; ignore later stray system turns
            if not system:
                system = value
            continue
        turns.append({"from": role, "value": value})

    # enforce strict human/gpt alternation starting at human, ending at gpt
    cleaned: list[dict] = []
    expected = "human"
    for t in turns:
        if t["from"] != expected:
            # drop a leading gpt or any out-of-order turn
            if not cleaned and t["from"] == "gpt":
                continue
            break
        cleaned.append(t)
        expected = "gpt" if expected == "human" else "human"

    if len(cleaned) >= 2 and cleaned[-1]["from"] == "gpt":
        if len(cleaned) % 2 == 1:  # trailing unanswered human turn
            cleaned = cleaned[:-1]
        return {"conversations": cleaned, "system": system}
    return None


def _write(out_dir: str, name: str, records: list[dict]) -> None:
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"  [write] {name:14s} -> {path}  ({len(records)} records)")


# ---------------------------------------------------------------------------
# per-source loaders (each yields normalized records, capped at `cap`)
# ---------------------------------------------------------------------------

def _iter_parquet_rows(path: str, cap: int):
    pf = pq.ParquetFile(path)
    seen = 0
    for batch in pf.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            yield row
            seen += 1
            if seen >= cap:
                return


def load_special_eq(src: str, cap: int) -> list[dict]:
    """Custom {q, a, l} -> ShareGPT; the regulation reference `l` becomes the system prompt."""
    out: list[dict] = []
    path = os.path.join(src, "SE_SFT_data_final_merged.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q, a, l = obj.get("q"), obj.get("a"), obj.get("l")
            if not q or not a:
                continue
            system = ""
            if l and str(l).strip():
                system = "你是特种设备领域的专业助手。以下是相关规范条文，请据此严谨作答：\n" + str(l).strip()
            out.append({"conversations": [{"from": "human", "value": str(q).strip()},
                                          {"from": "gpt", "value": str(a).strip()}],
                        "system": system})
            if len(out) >= cap:
                break
    return out


def load_sharegpt_parquet(path: str, cap: int) -> list[dict]:
    out: list[dict] = []
    for row in _iter_parquet_rows(path, cap * 2):  # over-read to survive dropped rows
        rec = _norm_turns(row.get("conversations") or [], "from", "value", system=str(row.get("system") or ""))
        if rec is not None:
            out.append(rec)
            if len(out) >= cap:
                break
    return out


def load_coig(src: str, cap: int) -> list[dict]:
    import glob

    out: list[dict] = []
    for p in sorted(glob.glob(os.path.join(src, "datasets--m-a-p--COIG-CQIA/data/*/train.parquet"))):
        for row in _iter_parquet_rows(p, cap):
            rec = _norm_turns(row.get("conversations") or [], "from", "value", system=str(row.get("system") or ""))
            if rec is not None:
                out.append(rec)
        if len(out) >= cap:
            break
    return out[:cap]


def load_minimind(src: str, cap: int) -> list[dict]:
    out: list[dict] = []
    path = os.path.join(src, "minimind_dataset/sft_mini_512.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec = _norm_turns(obj.get("conversations") or [], "role", "content")
            if rec is not None:
                out.append(rec)
                if len(out) >= cap:
                    break
    return out


def load_redgpt(src: str, cap: int) -> list[dict]:
    """RedGPT-Formatted.json is JSONL with a leading system turn carrying the reference."""
    out: list[dict] = []
    path = os.path.join(src, "RedGPT/RedGPT-Formatted.json")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec = _norm_turns(obj.get("conversations") or [], "from", "value", system=str(obj.get("system") or ""))
            if rec is not None:
                out.append(rec)
                if len(out) >= cap:
                    break
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="/home/sribd/train_demo/datasets/sft_v1")
    parser.add_argument("--out", default="data/sft_v1", help="output dir, relative to repo root")
    parser.add_argument("--max-per-dataset", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cap = args.max_per_dataset
    src = args.src

    builders: dict[str, Any] = {
        "special_eq": lambda: load_special_eq(src, cap),
        "openhermes": lambda: load_sharegpt_parquet(
            os.path.join(src, "datasets--teknium--OpenHermes/data/version2.5/data.parquet"), cap),
        "wizard_zh": lambda: load_sharegpt_parquet(
            os.path.join(src, "datasets--FreedomAI--WizardGPT4Distill/data/zh/wizard_distill_zh.parquet"), cap),
        "wizard_en": lambda: load_sharegpt_parquet(
            os.path.join(src, "datasets--FreedomAI--WizardGPT4Distill/data/en/wizard_distill_en.parquet"), cap),
        "coig_cqia": lambda: load_coig(src, cap),
        "minimind": lambda: load_minimind(src, cap),
        "redgpt": lambda: load_redgpt(src, cap),
    }

    print(f"Unifying sft_v1 -> {args.out}  (cap={cap}/dataset, seed={args.seed})")
    summary: dict[str, int] = {}
    for name, fn in builders.items():
        print(f"[load] {name} ...")
        records = fn()
        random.shuffle(records)  # intra-dataset shuffle; curriculum ordering is applied at train time
        _write(args.out, name, records)
        summary[name] = len(records)

    print("\n==== summary ====")
    for name, n in summary.items():
        print(f"  {name:14s} {n}")
    print(f"  TOTAL          {sum(summary.values())}")


if __name__ == "__main__":
    main()

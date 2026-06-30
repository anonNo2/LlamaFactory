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
r"""Render the curriculum dataset distribution and log it to SwanLab.

It reuses LlamaFactory's own ``_curriculum_bucket_quota`` so the chart reflects
exactly what training will see: per-dataset sample counts across the training
timeline (progress buckets), given each dataset's ``epoch`` / ``priority`` and the
global ``curriculum_strength`` / ``curriculum_num_buckets``.

Outputs:
  * native SwanLab line charts ``dist/<dataset>`` over progress buckets (interactive);
  * a stacked-area PNG (absolute counts) and a 100%-normalized composition PNG;
  * a per-dataset totals bar PNG;
  * a summary config table.

Usage::

    python scripts/log_curriculum_distribution.py \
        --max-samples 10000 --strength 0.8 --buckets 20 \
        --project qwen2.5-0.5b-sft-v1 --experiment curriculum-dataset-distribution
"""

import argparse
import json
import os

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llamafactory.data.data_utils import _curriculum_bucket_quota


# the 7 sft_v1 datasets, in the same order as the training `dataset:` list.
# epoch / priority here are only fallback defaults; the source of truth is the run
# YAML's `curriculum:` block, loaded via --config so this chart matches the actual run.
DATASETS = [
    # name,             file,                     epoch, priority
    ("sftv1_special_eq", "data/sft_v1/special_eq.json", 4, 1),
    ("sftv1_openhermes", "data/sft_v1/openhermes.json", 1, 4),
    ("sftv1_wizard_zh", "data/sft_v1/wizard_zh.json", 1, 3),
    ("sftv1_wizard_en", "data/sft_v1/wizard_en.json", 1, 3),
    ("sftv1_coig_cqia", "data/sft_v1/coig_cqia.json", 1, 1),
    ("sftv1_minimind", "data/sft_v1/minimind.json", 1, 3),
    ("sftv1_redgpt", "data/sft_v1/redgpt.json", 1, 2),
]


def _count(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        return len(json.load(f))


def _curriculum_from_yaml(config_path: str) -> dict[str, dict]:
    r"""Read the per-dataset `curriculum` block from a training YAML (source of truth)."""
    import yaml

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    return cfg.get("curriculum") or {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-samples", type=int, default=10000, help="per-dataset cap, matching training")
    ap.add_argument("--strength", type=float, default=0.8)
    ap.add_argument("--buckets", type=int, default=20)
    ap.add_argument("--project", default="qwen2.5-0.5b-sft-v1")
    ap.add_argument("--experiment", default="curriculum-dataset-distribution")
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--mode", default="cloud", choices=["cloud", "local"])
    ap.add_argument("--outdir", default="llamafactory_runs/qwen2.5-0.5b_full_20260630_1120")
    ap.add_argument(
        "--config",
        default="llamafactory_runs/qwen2.5-0.5b_full_20260630_1120/sft.yaml",
        help="training YAML whose `curriculum` block defines epoch/priority (source of truth)",
    )
    args = ap.parse_args()

    names = [d[0] for d in DATASETS]
    short = [n.replace("sftv1_", "") for n in names]
    # epoch/priority come from the run YAML's `curriculum` block when available,
    # falling back to the defaults declared in DATASETS above.
    curriculum = _curriculum_from_yaml(args.config) if args.config and os.path.exists(args.config) else {}
    epochs = [int(curriculum.get(d[0], {}).get("epoch", d[2])) for d in DATASETS]
    priorities = [float(curriculum.get(d[0], {}).get("priority", d[3])) for d in DATASETS]
    raw_counts = [_count(d[1]) for d in DATASETS]
    sizes = [min(c, args.max_samples) for c in raw_counts]  # effective rows after max_samples
    totals = [sizes[i] * epochs[i] for i in range(len(sizes))]

    quota = _curriculum_bucket_quota(sizes, epochs, priorities, args.strength, args.buckets)
    B = args.buckets
    progress = [(b + 0.5) / B for b in range(B)]  # bucket center as training progress in [0,1]

    os.makedirs(args.outdir, exist_ok=True)
    colors = plt.get_cmap("tab10").colors

    # ---- Fig 1: stacked area, absolute counts per bucket ----
    fig1, ax1 = plt.subplots(figsize=(11, 6))
    series = [[quota[i][b] for b in range(B)] for i in range(len(names))]
    ax1.stackplot(progress, *series, labels=short, colors=colors[: len(names)], alpha=0.85)
    ax1.set_xlabel("training progress  (0 = start, 1 = end)")
    ax1.set_ylabel("samples per bucket")
    ax1.set_title(f"Curriculum composition over training (strength={args.strength}, buckets={B})")
    ax1.legend(loc="upper center", ncol=4, fontsize=8)
    ax1.set_xlim(0, 1)
    p1 = os.path.join(args.outdir, "dist_stacked_abs.png")
    fig1.tight_layout()
    fig1.savefig(p1, dpi=130)

    # ---- Fig 2: 100% normalized composition per bucket ----
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    bucket_tot = [sum(quota[i][b] for i in range(len(names))) or 1 for b in range(B)]
    norm = [[quota[i][b] / bucket_tot[b] * 100 for b in range(B)] for i in range(len(names))]
    ax2.stackplot(progress, *norm, labels=short, colors=colors[: len(names)], alpha=0.85)
    ax2.set_xlabel("training progress  (0 = start, 1 = end)")
    ax2.set_ylabel("composition  (%)")
    ax2.set_title("Curriculum composition (100% normalized) — who dominates each phase")
    ax2.legend(loc="upper center", ncol=4, fontsize=8)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 100)
    p2 = os.path.join(args.outdir, "dist_stacked_pct.png")
    fig2.tight_layout()
    fig2.savefig(p2, dpi=130)

    # ---- Fig 3: per-dataset totals (after epoch replication) ----
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    bars = ax3.bar(short, totals, color=colors[: len(names)])
    for rect, e, p in zip(bars, epochs, priorities):
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                 f"e{e}/p{int(p)}", ha="center", va="bottom", fontsize=8)
    ax3.set_ylabel("total samples (size × epoch)")
    ax3.set_title("Per-dataset total contribution (label = epoch/priority)")
    plt.setp(ax3.get_xticklabels(), rotation=20, ha="right")
    p3 = os.path.join(args.outdir, "dist_totals.png")
    fig3.tight_layout()
    fig3.savefig(p3, dpi=130)

    # ---- log to SwanLab ----
    import swanlab

    run = swanlab.init(
        project=args.project,
        workspace=args.workspace,
        experiment_name=args.experiment,
        mode=args.mode,
        config={
            "curriculum_strength": args.strength,
            "curriculum_num_buckets": B,
            "max_samples": args.max_samples,
            "total_rows": sum(totals),
            "datasets": {short[i]: {"raw": raw_counts[i], "size": sizes[i],
                                    "epoch": epochs[i], "priority": int(priorities[i]),
                                    "total": totals[i]} for i in range(len(names))},
        },
        tags=["data-distribution", "curriculum"],
    )

    # native interactive line charts: per-dataset count across progress buckets
    for b in range(B):
        swanlab.log({f"dist/{short[i]}": quota[i][b] for i in range(len(names))}, step=b)

    swanlab.log({
        "charts/stacked_absolute": swanlab.Image(p1),
        "charts/stacked_pct": swanlab.Image(p2),
        "charts/totals": swanlab.Image(p3),
    })

    print("Per-dataset totals:")
    for i in range(len(names)):
        print(f"  {short[i]:12s} raw={raw_counts[i]:6d} size={sizes[i]:6d} "
              f"epoch={epochs[i]} priority={int(priorities[i])} total={totals[i]:6d}")
    print(f"  TOTAL rows = {sum(totals)}")
    print(f"SwanLab experiment: {getattr(run, 'public', None) or args.experiment}")
    swanlab.finish()


if __name__ == "__main__":
    main()

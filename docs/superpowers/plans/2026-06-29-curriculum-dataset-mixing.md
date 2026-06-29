# Curriculum Dataset Mixing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `curriculum` data-mixing mode to LlamaFactory SFT so each source dataset can declare `epoch` (replication) and `priority` (relative ordering), producing a deterministic batch order where high-priority data is denser early in training and low-priority data denser late, while preserving exact per-dataset sample counts.

**Architecture:** A new branch in the data-merge layer (`data/data_utils.py`) builds a fixed, deterministic global ordering via a mass-preserving bucketed-quota algorithm, then materializes it with `Dataset.select`. The HF Trainer is forced onto `SequentialSampler` (via existing `finetuning_args.disable_shuffling`) so the constructed order survives to batching. Per-dataset config lives in `dataset_info.json` (`DatasetAttr`); mode + global strength live in YAML (`DataArguments`).

**Tech Stack:** Python 3.11, HuggingFace `datasets`, pytest (`WANDB_DISABLED=true`), ruff (`make style`/`make quality`).

**Reference spec:** `docs/superpowers/specs/2026-06-26-curriculum-dataset-mixing-design.md`

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/llamafactory/data/parser.py` | `DatasetAttr` per-dataset config | Add `epoch`, `priority` fields + read in `join()` |
| `src/llamafactory/hparams/data_args.py` | YAML data hyperparams + validation | Add `curriculum_strength`, `curriculum_num_buckets`; extend `mix_strategy`; validate |
| `src/llamafactory/data/data_utils.py` | Dataset merging + curriculum algorithm | Add `_curriculum_bucket_quota` (pure) + `build_curriculum_dataset` + dispatch in `merge_dataset` |
| `src/llamafactory/data/loader.py` | Wires loaded datasets into merge | Pass `epochs`/`priorities` to `merge_dataset` |
| `src/llamafactory/hparams/parser.py` | Cross-arg coupling | Force `disable_shuffling`, reject `group_by_length` under curriculum |
| `tests/data/test_data_utils.py` | Unit tests for pure algorithm + builder | New file |
| `tests/data/test_loader.py` | Integration + validation tests | Append tests |

---

## Task 1: Add `epoch` and `priority` to `DatasetAttr`

**Files:**
- Modify: `src/llamafactory/data/parser.py` (DatasetAttr fields ~line 35-39; `join()` ~line 72-78)
- Test: `tests/data/test_data_utils.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_data_utils.py` with the Apache license header (copy the 13-line header verbatim from the top of `src/llamafactory/data/data_utils.py`), then:

```python
from llamafactory.data.parser import DatasetAttr


def test_dataset_attr_curriculum_defaults():
    attr = DatasetAttr(load_from="file", dataset_name="demo")
    attr.join({"file_name": "demo.json"})
    assert attr.epoch == 1
    assert attr.priority == 0.0


def test_dataset_attr_curriculum_join():
    attr = DatasetAttr(load_from="file", dataset_name="demo")
    attr.join({"file_name": "demo.json", "epoch": 3, "priority": 2.5})
    assert attr.epoch == 3
    assert attr.priority == 2.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py -k curriculum_defaults`
Expected: FAIL with `AttributeError: 'DatasetAttr' object has no attribute 'epoch'`

- [ ] **Step 3: Add the fields**

In `src/llamafactory/data/parser.py`, in the `# extra configs` block (right after `num_samples: int | None = None` at line 39), add:

```python
    epoch: int = 1
    priority: float = 0.0
```

- [ ] **Step 4: Read them in `join()`**

In `join()` (after `self.set_attr("num_samples", attr)` at line 78), add:

```python
        self.set_attr("epoch", attr, default=1)
        self.set_attr("priority", attr, default=0.0)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py -k curriculum`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add src/llamafactory/data/parser.py tests/data/test_data_utils.py
git commit -m "feat(data): add epoch and priority fields to DatasetAttr"
```

---

## Task 2: Add curriculum hyperparams + validation to `DataArguments`

**Files:**
- Modify: `src/llamafactory/hparams/data_args.py` (`mix_strategy` ~line 66; new fields after it; `__post_init__` ~line 165)
- Test: `tests/data/test_loader.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/data/test_loader.py`:

```python
import pytest

from llamafactory.hparams.data_args import DataArguments


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_streaming_rejected():
    with pytest.raises(ValueError, match="curriculum"):
        DataArguments(dataset="x", mix_strategy="curriculum", streaming=True)


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_val_size_rejected():
    with pytest.raises(ValueError, match="curriculum"):
        DataArguments(dataset="x", mix_strategy="curriculum", val_size=0.1)


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_strength_range():
    with pytest.raises(ValueError, match="curriculum_strength"):
        DataArguments(dataset="x", mix_strategy="curriculum", curriculum_strength=1.5)


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_defaults_ok():
    args = DataArguments(dataset="x", mix_strategy="curriculum")
    assert args.curriculum_strength == 1.0
    assert args.curriculum_num_buckets == 100
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k curriculum`
Expected: FAIL (e.g. `TypeError: __init__() got an unexpected keyword argument 'curriculum_strength'`, or no ValueError raised)

- [ ] **Step 3: Extend `mix_strategy` and add fields**

In `src/llamafactory/hparams/data_args.py`, change the `mix_strategy` field (line 66) type to include `"curriculum"`:

```python
    mix_strategy: Literal["concat", "interleave_under", "interleave_over", "interleave_once", "curriculum"] = field(
        default="concat",
        metadata={
            "help": "Strategy to use in dataset mixing (concat/interleave/curriculum)."
        },
    )
```

Immediately after the `interleave_probs` field (after line 75), add:

```python
    curriculum_strength: float = field(
        default=1.0,
        metadata={"help": "Global tilt strength s in [0,1] for curriculum mixing (0 = no curriculum)."},
    )
    curriculum_num_buckets: int = field(
        default=100,
        metadata={"help": "Number of progress buckets for curriculum mixing; higher is smoother."},
    )
```

- [ ] **Step 4: Add validation in `__post_init__`**

In `src/llamafactory/hparams/data_args.py`, inside `__post_init__`, immediately after the `if self.interleave_probs is not None:` block (after line 176), add:

```python
        if self.mix_strategy == "curriculum":
            if self.streaming:
                raise ValueError("`mix_strategy=curriculum` is incompatible with streaming.")

            if self.interleave_probs is not None:
                raise ValueError("`interleave_probs` is not valid for curriculum mixing.")

            if self.val_size > 1e-6:
                raise ValueError(
                    "`val_size` split shuffles data and breaks curriculum order; use `eval_dataset` instead."
                )

            if not 0.0 <= self.curriculum_strength <= 1.0:
                raise ValueError("`curriculum_strength` must be in the range [0, 1].")

            if self.curriculum_num_buckets < 1:
                raise ValueError("`curriculum_num_buckets` must be >= 1.")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k curriculum`
Expected: PASS (4 passed)

- [ ] **Step 6: Commit**

```bash
git add src/llamafactory/hparams/data_args.py tests/data/test_loader.py
git commit -m "feat(data): add curriculum mixing hyperparams and validation"
```

---

## Task 3: Implement the pure bucketed-quota algorithm

**Files:**
- Modify: `src/llamafactory/data/data_utils.py` (add function; add `import math` at top)
- Test: `tests/data/test_data_utils.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/data/test_data_utils.py`:

```python
from llamafactory.data.data_utils import _curriculum_bucket_quota


def test_quota_count_preserved():
    quota = _curriculum_bucket_quota([100, 50], [2, 1], [3.0, 1.0], strength=0.8, num_buckets=10)
    assert sum(quota[0]) == 200  # 100 * epoch 2
    assert sum(quota[1]) == 50  # 50 * epoch 1


def test_quota_priority_monotonic_trend():
    quota = _curriculum_bucket_quota([100, 100], [1, 1], [1.0, 0.0], strength=1.0, num_buckets=10)
    assert quota[0][0] > quota[0][-1]  # high priority: front-loaded
    assert quota[1][-1] > quota[1][0]  # low priority: back-loaded


def test_quota_strength_zero_is_uniform():
    quota = _curriculum_bucket_quota([100, 100], [1, 1], [5.0, 0.0], strength=0.0, num_buckets=10)
    for row in quota:
        assert max(row) - min(row) <= 1  # uniform up to rounding


def test_quota_single_dataset_epoch_only():
    quota = _curriculum_bucket_quota([10], [3], [0.0], strength=1.0, num_buckets=5)
    assert sum(quota[0]) == 30
    assert len(quota[0]) == 5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py -k quota`
Expected: FAIL with `ImportError: cannot import name '_curriculum_bucket_quota'`

- [ ] **Step 3: Add `import math`**

In `src/llamafactory/data/data_utils.py`, add to the imports near the top (after `import json` at line 15):

```python
import math
import random
```

(`random` is used in Task 4; add both now.)

- [ ] **Step 4: Implement the algorithm**

In `src/llamafactory/data/data_utils.py`, add this function above `merge_dataset` (before line 51):

```python
def _curriculum_bucket_quota(
    sizes: list[int],
    epochs: list[int],
    priorities: list[float],
    strength: float,
    num_buckets: int,
) -> list[list[int]]:
    r"""Compute per-dataset, per-bucket sample quotas for curriculum mixing.

    Returns a matrix `quota[i][b]` = number of samples from dataset i in bucket b,
    such that `sum_b quota[i][b] == sizes[i] * epochs[i]` exactly (mass preserving).
    Higher-priority datasets are front-loaded (more in early buckets); lower-priority
    datasets are back-loaded. `strength=0` yields a uniform (proportional) distribution.
    """
    num_datasets = len(sizes)
    totals = [sizes[i] * epochs[i] for i in range(num_datasets)]

    rmin, rmax = min(priorities), max(priorities)
    if rmax > rmin:
        pnorm = [2.0 * (r - rmin) / (rmax - rmin) - 1.0 for r in priorities]
    else:
        pnorm = [0.0 for _ in priorities]

    def cdf(x: float, pn: float) -> float:  # G_i(x) = x + s*pn*x*(1-x), G(0)=0, G(1)=1
        return x + strength * pn * x * (1.0 - x)

    quota: list[list[int]] = []
    for i in range(num_datasets):
        fracs = [
            (cdf((b + 1) / num_buckets, pnorm[i]) - cdf(b / num_buckets, pnorm[i])) * totals[i]
            for b in range(num_buckets)
        ]
        floors = [int(math.floor(f)) for f in fracs]
        remainder = totals[i] - sum(floors)  # >= 0 since sum(fracs) == totals[i]
        # largest-remainder: give the leftover counts to buckets with the largest fractional parts
        order = sorted(range(num_buckets), key=lambda b: fracs[b] - floors[b], reverse=True)
        for b in order[:remainder]:
            floors[b] += 1

        quota.append(floors)

    return quota
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py -k quota`
Expected: PASS (4 passed)

- [ ] **Step 6: Commit**

```bash
git add src/llamafactory/data/data_utils.py tests/data/test_data_utils.py
git commit -m "feat(data): add curriculum bucket-quota algorithm"
```

---

## Task 4: Implement `build_curriculum_dataset` + dispatch in `merge_dataset`

**Files:**
- Modify: `src/llamafactory/data/data_utils.py` (`merge_dataset` ~line 51-82; new builder function)
- Test: `tests/data/test_data_utils.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/data/test_data_utils.py`:

```python
from types import SimpleNamespace

from datasets import Dataset

from llamafactory.data.data_utils import build_curriculum_dataset, merge_dataset


def _curriculum_args():
    return SimpleNamespace(mix_strategy="curriculum", curriculum_strength=1.0, curriculum_num_buckets=10)


def test_build_curriculum_counts_and_determinism():
    d0 = Dataset.from_dict({"text": [f"a{i}" for i in range(20)]})
    d1 = Dataset.from_dict({"text": [f"b{i}" for i in range(10)]})
    out = build_curriculum_dataset([d0, d1], [2, 1], [1.0, 0.0], _curriculum_args(), seed=42)
    assert len(out) == 20 * 2 + 10 * 1
    out2 = build_curriculum_dataset([d0, d1], [2, 1], [1.0, 0.0], _curriculum_args(), seed=42)
    assert out["text"] == out2["text"]  # deterministic given seed


def test_build_curriculum_front_loads_high_priority():
    d0 = Dataset.from_dict({"text": [f"hi{i}" for i in range(100)]})
    d1 = Dataset.from_dict({"text": [f"lo{i}" for i in range(100)]})
    out = build_curriculum_dataset([d0, d1], [1, 1], [1.0, 0.0], _curriculum_args(), seed=0)
    texts = out["text"]
    first_quarter = texts[: len(texts) // 4]
    last_quarter = texts[-len(texts) // 4 :]
    hi_first = sum(t.startswith("hi") for t in first_quarter)
    hi_last = sum(t.startswith("hi") for t in last_quarter)
    assert hi_first > hi_last  # high-priority denser early


def test_merge_dataset_dispatches_to_curriculum():
    d0 = Dataset.from_dict({"text": ["x"] * 5})
    out = merge_dataset([d0], _curriculum_args(), seed=1, epochs=[2], priorities=[0.0])
    assert len(out) == 10  # single dataset still gets epoch replication
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py -k build_curriculum`
Expected: FAIL with `ImportError: cannot import name 'build_curriculum_dataset'`

- [ ] **Step 3: Implement `build_curriculum_dataset`**

In `src/llamafactory/data/data_utils.py`, add below `_curriculum_bucket_quota`:

```python
def build_curriculum_dataset(
    datasets: list[Union["Dataset", "IterableDataset"]],
    epochs: list[int],
    priorities: list[float],
    data_args: "DataArguments",
    seed: int,
) -> "Dataset":
    r"""Build a deterministically ordered dataset for curriculum mixing.

    Each dataset i contributes `len(i) * epochs[i]` rows (epoch replication). Rows are
    placed into progress buckets per `_curriculum_bucket_quota`, shuffled within each
    bucket (seeded), and concatenated in bucket order. The resulting fixed order must be
    consumed by a sequential sampler to preserve the curriculum.
    """
    if any(e < 1 for e in epochs):
        raise ValueError("Each dataset `epoch` must be a positive integer for curriculum mixing.")

    if getattr(data_args, "packing", False):
        logger.warning_rank0_once(
            "Curriculum mixing with packing blends samples within preprocessing batches, "
            "which softens fine-grained ordering. Keep `curriculum_num_buckets` small if using packing."
        )

    sizes = [len(d) for d in datasets]
    quota = _curriculum_bucket_quota(
        sizes, epochs, priorities, data_args.curriculum_strength, data_args.curriculum_num_buckets
    )

    concatenated = concatenate_datasets(datasets)
    offsets, acc = [], 0
    for size in sizes:
        offsets.append(acc)
        acc += size

    rng = random.Random(seed)
    cursors = [0] * len(datasets)
    order: list[int] = []
    for b in range(data_args.curriculum_num_buckets):
        bucket: list[int] = []
        for i in range(len(datasets)):
            for _ in range(quota[i][b]):
                local = cursors[i] % sizes[i]  # cycle to realize epoch replication
                cursors[i] += 1
                bucket.append(offsets[i] + local)

        rng.shuffle(bucket)
        order.extend(bucket)

    return concatenated.select(order)
```

- [ ] **Step 4: Dispatch from `merge_dataset`**

In `src/llamafactory/data/data_utils.py`, change the `merge_dataset` signature and add the curriculum branch as the FIRST check (before the `len(all_datasets) == 1` early return). Replace lines 51-56:

```python
def merge_dataset(
    all_datasets: list[Union["Dataset", "IterableDataset"]],
    data_args: "DataArguments",
    seed: int,
    epochs: Optional[list[int]] = None,
    priorities: Optional[list[float]] = None,
) -> Union["Dataset", "IterableDataset"]:
    r"""Merge multiple datasets to a unified dataset."""
    if data_args.mix_strategy == "curriculum":
        if epochs is None:
            epochs = [1] * len(all_datasets)

        if priorities is None:
            priorities = [0.0] * len(all_datasets)

        return build_curriculum_dataset(all_datasets, epochs, priorities, data_args, seed)

    if len(all_datasets) == 1:
        return all_datasets[0]
```

(`Optional` is already imported at line 17. The rest of `merge_dataset` — the `concat`/`interleave` branches — stays unchanged.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py`
Expected: PASS (all tests in file pass)

- [ ] **Step 6: Commit**

```bash
git add src/llamafactory/data/data_utils.py tests/data/test_data_utils.py
git commit -m "feat(data): build deterministic curriculum-ordered dataset in merge_dataset"
```

---

## Task 5: Wire `epochs`/`priorities` through the loader

**Files:**
- Modify: `src/llamafactory/data/loader.py` (`_get_merged_dataset` ~line 164-186)

- [ ] **Step 1: Pass dataset attrs into `merge_dataset`**

In `src/llamafactory/data/loader.py`, in `_get_merged_dataset`, update the loop and the merge call. Replace the body from the `datasets = {}` loop (lines 176-186) with:

```python
    datasets = {}
    dataset_attrs = []
    for dataset_name, dataset_attr in zip(dataset_names, get_dataset_list(dataset_names, data_args.dataset_dir)):
        if (stage == "rm" and dataset_attr.ranking is False) or (stage != "rm" and dataset_attr.ranking is True):
            raise ValueError("The dataset is not applicable in the current training stage.")

        datasets[dataset_name] = _load_single_dataset(dataset_attr, model_args, data_args, training_args)
        dataset_attrs.append(dataset_attr)

    if return_dict:
        return datasets
    else:
        epochs = [attr.epoch for attr in dataset_attrs]
        priorities = [attr.priority for attr in dataset_attrs]
        return merge_dataset(
            list(datasets.values()), data_args, seed=training_args.seed, epochs=epochs, priorities=priorities
        )
```

- [ ] **Step 2: Verify nothing breaks for existing strategies**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k "train_only or val_size or eval_data"`
Expected: PASS (existing loader tests still pass — `epochs`/`priorities` are ignored by non-curriculum branches)

- [ ] **Step 3: Commit**

```bash
git add src/llamafactory/data/loader.py
git commit -m "feat(data): pass per-dataset epoch and priority into merge_dataset"
```

---

## Task 6: Force sequential sampling + reject `group_by_length` under curriculum

**Files:**
- Modify: `src/llamafactory/hparams/parser.py` (`get_train_args`, after `_verify_model_args(...)` ~line 416)

- [ ] **Step 1: Write the failing tests**

Append to `tests/data/test_loader.py`:

```python
from llamafactory.hparams import get_train_args


CURRICULUM_TRAIN_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "full",
    "template": "llama3",
    "dataset": TINY_DATA,
    "dataset_dir": "ONLINE",
    "cutoff_len": 8192,
    "output_dir": "dummy_dir",
    "overwrite_output_dir": True,
    "fp16": True,
    "mix_strategy": "curriculum",
}


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_forces_disable_shuffling():
    _, _, _, finetuning_args, _ = get_train_args(dict(CURRICULUM_TRAIN_ARGS))
    assert finetuning_args.disable_shuffling is True


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_rejects_group_by_length():
    with pytest.raises(ValueError, match="group_by_length"):
        get_train_args(dict(CURRICULUM_TRAIN_ARGS, group_by_length=True))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k "forces_disable_shuffling or rejects_group_by_length"`
Expected: FAIL (`disable_shuffling` is False; no ValueError raised)

- [ ] **Step 3: Add the coupling**

In `src/llamafactory/hparams/parser.py`, in `get_train_args`, immediately after the line `_verify_model_args(model_args, data_args, finetuning_args)` (line 416), add:

```python
    if data_args.mix_strategy == "curriculum":
        if training_args.group_by_length:
            raise ValueError("`group_by_length` reorders samples and is incompatible with curriculum mixing.")

        if not finetuning_args.disable_shuffling:
            finetuning_args.disable_shuffling = True
            logger.info_rank0("Curriculum mixing enabled: forcing `disable_shuffling=True` to preserve order.")
```

(`logger` is already defined at module scope in `parser.py`.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k "forces_disable_shuffling or rejects_group_by_length"`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/llamafactory/hparams/parser.py tests/data/test_loader.py
git commit -m "feat(train): force sequential sampling under curriculum mixing"
```

---

## Task 7: End-to-end integration test (full load with epoch replication)

**Files:**
- Test: `tests/data/test_loader.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/data/test_loader.py`:

```python
import json

from llamafactory.train.test_utils import load_dataset_module


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_end_to_end_counts(tmp_path):
    samples_a = [{"instruction": "q", "input": "", "output": "a"} for _ in range(20)]
    samples_b = [{"instruction": "q", "input": "", "output": "b"} for _ in range(10)]
    (tmp_path / "a.json").write_text(json.dumps(samples_a))
    (tmp_path / "b.json").write_text(json.dumps(samples_b))
    info = {
        "a": {"file_name": "a.json", "epoch": 2, "priority": 3},
        "b": {"file_name": "b.json", "epoch": 1, "priority": 0},
    }
    (tmp_path / "dataset_info.json").write_text(json.dumps(info))

    dataset_module = load_dataset_module(
        model_name_or_path=TINY_LLAMA3,
        stage="sft",
        do_train=True,
        finetuning_type="full",
        template="llama3",
        dataset="a,b",
        dataset_dir=str(tmp_path),
        cutoff_len=512,
        output_dir="dummy_dir",
        overwrite_output_dir=True,
        fp16=True,
        mix_strategy="curriculum",
        curriculum_strength=0.8,
        curriculum_num_buckets=10,
        overwrite_cache=True,
    )
    assert len(dataset_module["train_dataset"]) == 20 * 2 + 10 * 1
```

- [ ] **Step 2: Run the test**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k end_to_end_counts`
Expected: PASS (downloads tiny tokenizer; merged length == 50)

- [ ] **Step 3: Commit**

```bash
git add tests/data/test_loader.py
git commit -m "test(data): end-to-end curriculum mixing count assertion"
```

---

## Task 8: Style, license, and full data-test sweep

**Files:** none new (cleanup only)

- [ ] **Step 1: License header check**

Run: `make license`
Expected: passes. If it reports `tests/data/test_data_utils.py`, ensure the 13-line Apache header (copied from `data_utils.py`) is present at the top, then re-run.

- [ ] **Step 2: Auto-format**

Run: `make style`
Expected: completes; review any reformatting with `git diff`.

- [ ] **Step 3: Quality check**

Run: `make quality`
Expected: no lint errors.

- [ ] **Step 4: Run the full data test files**

Run: `WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_data_utils.py tests/data/test_loader.py`
Expected: all PASS.

- [ ] **Step 5: Commit any style fixes**

```bash
git add -A
git commit -m "chore(data): apply style and license fixes for curriculum mixing"
```

---

## Notes for the implementer

- **Mass preservation invariant:** `sum_b quota[i][b]` must equal `sizes[i] * epochs[i]`. If a test ever shows drift, the largest-remainder step in Task 3 is the place to look.
- **Curriculum requires sequential consumption.** Task 6 is what makes the constructed order actually reach the batches; without it the HF `RandomSampler` reshuffles every epoch and the curriculum is destroyed. Do not skip it.
- **`val_size` is rejected** under curriculum (Task 2); use a separate `eval_dataset` for validation — the eval set is not curriculum-ordered.
- **Caching:** the curriculum order is baked into the `.map`/`tokenized_path` cache. When changing `seed`, `curriculum_strength`, or `priority`, pass `overwrite_cache: true` (the e2e test in Task 7 does this).
- **packing** blends samples within `preprocessing_batch_size` windows; keep `curriculum_num_buckets` small enough that bucket size ≫ pack window if using packing.

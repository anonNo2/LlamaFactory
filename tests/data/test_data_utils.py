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

from types import SimpleNamespace

import pytest
from datasets import Dataset

from llamafactory.data.data_utils import _curriculum_bucket_quota, build_curriculum_dataset, merge_dataset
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


def test_quota_count_preserved():
    quota = _curriculum_bucket_quota([100, 50], [2, 1], [3.0, 1.0], strength=0.8, num_buckets=10)
    assert sum(quota[0]) == 200  # 100 * epoch 2
    assert sum(quota[1]) == 50  # 50 * epoch 1


def test_quota_priority_monotonic_trend():
    # checks first-bucket vs last-bucket trend, not strict per-bucket monotonicity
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


def test_quota_equal_priorities_uniform():
    quota = _curriculum_bucket_quota([50, 50], [1, 1], [2.0, 2.0], strength=0.8, num_buckets=5)
    for row in quota:
        assert sum(row) == 50
        assert max(row) - min(row) <= 1  # equal priorities -> uniform, no tilt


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


def test_build_curriculum_rejects_non_integer_epoch():
    d0 = Dataset.from_dict({"text": ["x"] * 5})
    with pytest.raises(ValueError, match="epoch"):
        build_curriculum_dataset([d0], [1.5], [0.0], _curriculum_args(), seed=0)

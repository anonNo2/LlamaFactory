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

import json
import os

import pytest

from llamafactory.hparams import get_train_args
from llamafactory.hparams.data_args import DataArguments
from llamafactory.train.test_utils import load_dataset_module


DEMO_DATA = os.getenv("DEMO_DATA", "llamafactory/demo_data")

TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TINY_DATA = os.getenv("TINY_DATA", "llamafactory/tiny-supervised-dataset")

TRAIN_ARGS = {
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
}


@pytest.mark.runs_on(["cpu", "mps"])
def test_load_train_only():
    dataset_module = load_dataset_module(**TRAIN_ARGS)
    assert dataset_module.get("train_dataset") is not None
    assert dataset_module.get("eval_dataset") is None


@pytest.mark.runs_on(["cpu", "mps"])
def test_load_val_size():
    dataset_module = load_dataset_module(val_size=0.1, **TRAIN_ARGS)
    assert dataset_module.get("train_dataset") is not None
    assert dataset_module.get("eval_dataset") is not None


@pytest.mark.runs_on(["cpu", "mps"])
def test_load_eval_data():
    dataset_module = load_dataset_module(eval_dataset=TINY_DATA, **TRAIN_ARGS)
    assert dataset_module.get("train_dataset") is not None
    assert dataset_module.get("eval_dataset") is not None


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


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_rejects_interleave_probs():
    with pytest.raises(ValueError, match="curriculum"):
        DataArguments(
            dataset="x,y",
            mix_strategy="curriculum",
            interleave_probs="0.5,0.4,0.1",
        )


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


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_mapping_requires_curriculum_strategy():
    with pytest.raises(ValueError, match="mix_strategy=curriculum"):
        DataArguments(dataset="a,b", curriculum={"a": {"epoch": 2}})


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_mapping_rejects_unknown_dataset():
    with pytest.raises(ValueError, match="not listed in `dataset`"):
        DataArguments(dataset="a,b", mix_strategy="curriculum", curriculum={"c": {"epoch": 2}})


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_mapping_rejects_non_positive_epoch():
    with pytest.raises(ValueError, match="epoch"):
        DataArguments(dataset="a", mix_strategy="curriculum", curriculum={"a": {"epoch": 0}})


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_mapping_rejects_non_numeric_priority():
    with pytest.raises(ValueError, match="priority"):
        DataArguments(dataset="a", mix_strategy="curriculum", curriculum={"a": {"priority": "high"}})


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_mapping_parses_json_string():
    args = DataArguments(
        dataset="a,b",
        mix_strategy="curriculum",
        curriculum='{"a": {"epoch": 2, "priority": 3}, "b": {"priority": 1}}',
    )
    assert args.curriculum == {"a": {"epoch": 2, "priority": 3}, "b": {"priority": 1}}


@pytest.mark.runs_on(["cpu", "mps"])
def test_curriculum_yaml_overrides_dataset_info(tmp_path):
    samples_a = [{"instruction": "q", "input": "", "output": "a"} for _ in range(20)]
    samples_b = [{"instruction": "q", "input": "", "output": "b"} for _ in range(10)]
    (tmp_path / "a.json").write_text(json.dumps(samples_a))
    (tmp_path / "b.json").write_text(json.dumps(samples_b))
    # dataset_info.json declares a stale epoch for `a`; the YAML curriculum block must win.
    info = {
        "a": {"file_name": "a.json", "epoch": 5, "priority": 0},
        "b": {"file_name": "b.json"},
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
        curriculum={"a": {"epoch": 2, "priority": 3}, "b": {"epoch": 1, "priority": 0}},
        overwrite_cache=True,
    )
    # epoch for `a` comes from the YAML (2), not dataset_info.json (5).
    assert len(dataset_module["train_dataset"]) == 20 * 2 + 10 * 1

# 课程式数据集混合（Curriculum Dataset Mixing）

> 适用阶段：SFT（监督微调）及其它非 streaming 的 map-style 训练阶段
> 相关提交：`feat(data): add curriculum dataset mixing for SFT`
> 设计文档：`docs/superpowers/specs/2026-06-26-curriculum-dataset-mixing-design.md`

## 1. 这是什么 / 解决什么问题

LlamaFactory 原有的多数据集混合（`mix_strategy`）只能控制**静态的全局比例**：

- `concat`：把多个数据集首尾拼接，比例 = 各自样本数，全程不变。
- `interleave_*`：按固定概率 `interleave_probs` 采样，比例全程不变（主要用于 streaming）。

而真正决定“某个数据集出现在第几个 batch”的，是 **Trainer 的 sampler**——默认 HuggingFace `RandomSampler` 每个 epoch 全局随机打散，所以各数据集在 batch 序列里是**均匀随机**分布的，无法控制训练前期 / 后期的成分。

**课程式混合**新增一种模式，让你在“源头”为每个数据集指定：

- **`epoch`**：复制几份（决定该数据集的**总量**）；
- **`priority`**：相对优先级（决定该数据集在训练时间轴上的**分布时机**）——**优先级高 → 训练前期的 batch 里出现得多；优先级低 → 训练末期出现得多**。

核心保证是**质量守恒（mass-preserving）**：每条样本在整个训练中**恰好出现 `epoch` 次**，`priority` 只改变“何时出现”，不改变“出现多少”。这正对应“先把数据集复制 n 份，再参与优先级混合”的语义。

典型用途：课程学习（先易后难、先通用后专精）、让安全/对齐类数据集集中在训练末期收尾、让高质量核心数据在前期建立基础等。

## 2. 快速上手

`epoch` / `priority` 是**训练/策略属性**（这一次实验“怎么用”数据），不是数据本身的定义，因此在**训练 YAML 的 `curriculum:` 块**里声明，而不是写进 `dataset_info.json`。这样一份 YAML 就是一次实验的完整快照，同一批数据可被不同实验以不同课程复用而无需改动共享的 `dataset_info.json`。

### 2.1 在 `dataset_info.json` 里只描述数据本身

```json
{
  "math_hard":    { "file_name": "math.json",   "formatting": "sharegpt" },
  "general_chat": { "file_name": "chat.json",   "formatting": "sharegpt" },
  "safety_tail":  { "file_name": "safety.json", "formatting": "sharegpt" }
}
```

### 2.2 在训练 YAML 里开启模式、设全局参数并声明每数据集课程

```yaml
### 数据
dataset: math_hard,general_chat,safety_tail
mix_strategy: curriculum        # 开启课程式混合
curriculum_strength: 0.8        # 全局倾斜强度 s ∈ [0,1]
curriculum_num_buckets: 100     # 进度分桶数（平滑度）
curriculum:                     # 每数据集课程（epoch / priority）
  math_hard:    { epoch: 2, priority: 3 }   # 复制 2 份、优先级最高 → 前期最密集
  general_chat: { epoch: 1, priority: 1 }   # 居中
  safety_tail:  { epoch: 1, priority: 0 }   # 优先级最低 → 末期最密集

### 训练
num_train_epochs: 1             # 重复请用 per-dataset epoch 表达，见 §6
```

`curriculum` 的 key 必须出现在 `dataset` 列表里；`epoch` / `priority` 可各自省略（缺省 `epoch=1`、`priority=0.0`）。CLI 传参时也可写成 JSON 字符串（如 `--curriculum '{"math_hard": {"epoch": 2}}'`）。

> **兼容性**：若 `dataset_info.json` 里仍写了 `epoch` / `priority`，它们会作为**默认值**被 YAML 的 `curriculum` 块覆盖；推荐把这两项迁移到 YAML。

就这样。框架会自动构造一个确定性的课程顺序，并强制使用顺序采样让该顺序真正到达 batch（见 §5）。

## 3. 配置参数详解

### 3.1 每数据集字段（训练 YAML 的 `curriculum` 块）

每个 key 为 `dataset` 列表中的数据集名，value 为下表字段组成的映射：

| 字段 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `epoch` | 正整数 | `1` | 该数据集复制份数。总量 `N_i = 原始条数 × epoch`。 |
| `priority` | 浮点数 | `0.0` | 相对优先级。**只看相对大小**，会被归一化到 `[-1, 1]`；最高者 → 前倾，最低者 → 后倾，相等则无倾斜。 |

> 也可在 `dataset_info.json` 写同名字段作为默认值，但会被 YAML `curriculum` 块覆盖（见 §2）。

> `priority` 用相对序即可，例如 `0/1/2/3` 或 `-1/0/1`，数值本身的绝对大小不重要——倾斜的“陡峭程度”由全局 `curriculum_strength` 控制。

### 3.2 全局字段（训练 YAML / `DataArguments`）

| 参数 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `mix_strategy` | 枚举 | `concat` | 设为 `curriculum` 开启本模式。 |
| `curriculum_strength` | float ∈ [0,1] | `1.0` | 全局倾斜强度 `s`。`s=0` 退化为普通按量混合（无课程效果）；`s` 越大，前/后倾斜越陡。 |
| `curriculum_num_buckets` | int ≥ 1 | `100` | 把训练进度切成多少个桶。桶内随机打散；桶越多，课程过渡越平滑、粒度越细。 |
| `curriculum` | mapping / JSON str | `None` | 每数据集 `{epoch, priority}` 映射（见 §3.1）。仅在 `mix_strategy=curriculum` 下有效。 |

## 4. 算法原理

设有数据集 `i`，原始条数 `L_i`、复制份数 `e_i`、原始优先级 `r_i`。令总量 `N_i = L_i · e_i`，全局强度 `s = curriculum_strength`，桶数 `B = curriculum_num_buckets`。

**① 优先级归一化** 到 `[-1, 1]`：

- 若所有 `r_i` 相等：`pn_i = 0`（自动退化为均匀，无倾斜）；
- 否则：`pn_i = 2·(r_i − r_min)/(r_max − r_min) − 1`（最高 → `+1`，最低 → `−1`）。

**② 每数据集的进度密度与 CDF**。密度 `g_i(p) = 1 + s·pn_i·(1 − 2p)`，`p ∈ [0,1]` 为训练进度。其积分（已天然归一化到 1）为：

```
G_i(x) = x + s · pn_i · x · (1 − x),   G_i(0) = 0,  G_i(1) = 1
```

在 `s ≤ 1` 时 `G_i` 单调递增、密度恒非负。直观理解：`p=0`（训练初）时高优先级密度被抬高 `(1+s)`、低优先级被压低；`p=1`（训练末）时反过来。

**③ 分桶配额**。数据集 `i` 落入第 `b` 个桶 `[b/B, (b+1)/B]` 的份额 = `G_i((b+1)/B) − G_i(b/B)`；乘以 `N_i` 得分数配额，再沿**桶维度用最大余数法（largest-remainder）取整**，使得：

```
Σ_b quota[i][b] = N_i   （精确，质量守恒）
```

**④ 建序与物化**。对 `b = 0 … B−1`，每个桶按 `quota[i][b]` 收集各数据集的样本索引（行内轮转选取以实现 `epoch` 复制），桶内用 `seed` 打散，再按桶顺序拼成一个全局索引序列，最后对拼接后的数据集做 `Dataset.select(order)` 得到课程顺序的数据集（`select` 支持重复索引，按索引引用、不复制底层数据）。

**关键性质**

- `s = 0` ⇒ `G_i(x) = x` ⇒ 各桶配额均匀 ⇒ 退化为普通按量 + 打散；
- `s > 0` ⇒ 高优先级 `quota[i][0]/N_i > quota[i][B−1]/N_i`（前倾），低优先级相反；
- 同 `seed`/`strength`/`priority`/`buckets` ⇒ 顺序**确定可复现**。

## 5. 顺序如何到达 batch（采样器耦合）

构造出的课程是一个**固定顺序**。要让它真正按这个顺序进入 batch，DataLoader 必须**顺序消费**，否则 HuggingFace 默认每个 epoch 重新随机打散会摧毁课程。

因此当 `mix_strategy == "curriculum"` 时，`get_train_args`（`hparams/parser.py`）会**自动**：

- 置 `finetuning_args.disable_shuffling = True`，并打印一条 info 日志；
  - SFT trainer 的 `_get_train_sampler` 在该标志下返回 `torch.utils.data.SequentialSampler`，从而保留构造好的顺序；
- 若检测到 `group_by_length`（长度分组会重排样本）则**直接报错**，因为它与课程顺序互斥；
- 若 `num_train_epochs > 1` 则打印一条 warning（见 §6）。

**分布式**：`SequentialSampler` 配合 accelerate 按 step 连续切分，每个 global step 消费 `world_size × batch_size` 个连续样本，因此在 step 粒度上课程顺序得以保持。

## 6. 行为约定与限制

| 场景 | 行为 |
|---|---|
| **`num_train_epochs`** | 课程是**单遍**设计：进度 `p` 映射到这一遍。建议 `num_train_epochs=1`，所有重复都用 per-dataset `epoch` 表达。若 `>1`，会顺序重放同一课程（每轮又从高优先级开始），框架会发出 warning。 |
| **`val_size`** | 与 curriculum **互斥**（`train_test_split` 会打乱顺序）。如需验证集请用独立的 `eval_dataset`（eval 不参与课程排序）。设置 `val_size>0` 会报错。 |
| **`streaming`** | 不支持（课程需要固定长度的 map-style 数据集）。设置 `streaming=true` 会报错。 |
| **`interleave_probs`** | 与 curriculum 互斥，会报错。 |
| **`group_by_length`** | 与 curriculum 互斥（会重排），会报错。 |
| **`epoch` 取值** | 必须为正整数；写成小数（如 `1.5`）会报错。 |
| **`packing`** | 兼容，但 packing 会在 `preprocessing_batch_size`（默认 1000）窗口内合并样本，轻微模糊细粒度课程。当桶容量 ≫ pack 窗口时影响可忽略；开启时会给出 warning 提示。 |
| **缓存** | 课程顺序会烘焙进 `.map` 缓存 / `tokenized_path`。修改 `seed`/`curriculum_strength`/`priority`/`epoch` 后，需要 `overwrite_cache: true` 才会重新生效。 |
| **单数据集** | 仍会执行 `epoch` 复制（curriculum 分支在“单数据集直接返回”之前），单数据集时 `priority` 无意义。 |
| **eval 数据集** | eval 也经过同一合并入口；默认 `epoch=1` 时只是桶内重排（对 eval 指标无影响）。注意不要在 eval 条目里误写 `epoch>1`，否则验证集会被复制。 |

## 7. 代码改动一览

| 文件 | 改动 |
|---|---|
| `src/llamafactory/data/parser.py` | `DatasetAttr` 新增 `epoch`、`priority` 字段，并在 `join()` 中从 `dataset_info.json` 读取。 |
| `src/llamafactory/hparams/data_args.py` | `mix_strategy` 增加 `"curriculum"`；新增 `curriculum_strength`、`curriculum_num_buckets`、`curriculum`（每数据集 `{epoch, priority}` 映射，支持 YAML dict / JSON 字符串）；`__post_init__` 增加 streaming / interleave_probs / val_size / 取值范围 / `curriculum` 映射结构等校验。 |
| `src/llamafactory/data/data_utils.py` | 新增纯函数 `_curriculum_bucket_quota(...)`（CDF + 最大余数分桶配额，质量守恒）；新增 `build_curriculum_dataset(...)`（epoch 复制 + 桶内 seeded 打散 + `Dataset.select` 物化）；`merge_dataset` 新增 `curriculum` 分支（在单数据集快捷返回之前）及可选 `epochs`/`priorities` 参数。 |
| `src/llamafactory/data/loader.py` | `_get_merged_dataset` 用 YAML `curriculum` 块覆盖每数据集的 `epoch`/`priority`（覆盖 `dataset_info.json` 默认值），再透传到 `merge_dataset`。 |
| `src/llamafactory/hparams/parser.py` | `get_train_args` 中：curriculum 模式自动置 `disable_shuffling=True`、拒绝 `group_by_length`、`num_train_epochs>1` 告警。 |

关键函数签名：

```python
# data_utils.py —— 纯算法，便于单测
def _curriculum_bucket_quota(
    sizes: list[int], epochs: list[int], priorities: list[float],
    strength: float, num_buckets: int,
) -> list[list[int]]:
    """返回 quota[i][b]，且 Σ_b quota[i][b] == sizes[i] * epochs[i]（质量守恒）。"""

# data_utils.py —— 物化课程顺序数据集
def build_curriculum_dataset(
    datasets: list["Dataset"], epochs: list[int], priorities: list[float],
    data_args: "DataArguments", seed: int,
) -> "Dataset":
    ...
```

## 8. 测试

- 单元测试 `tests/data/test_data_utils.py`（纯 Python，无需 GPU）：
  - 质量守恒：各数据集配额求和 == `L_i · e_i`；
  - 单调趋势：高优先级首桶占比 > 末桶，低优先级相反；
  - 退化：`strength=0` 时各桶近似均匀；
  - 确定性：同 seed 同顺序；
  - 边界：单数据集只做 epoch 复制；`epoch=1.5` 被拒绝；多数据集等优先级退化为均匀。
- 集成 / 校验测试 `tests/data/test_loader.py`：
  - 端到端：两个小数据集 + `mix_strategy=curriculum`，断言 `train_dataset` 长度 == `Σ L_i · e_i`，且 `disable_shuffling` 被置真；
  - 校验分支：`val_size>0` / `streaming` / `interleave_probs` / `group_by_length` 各自抛出预期错误。

运行（务必带 `WANDB_DISABLED=true`）：

```bash
# 纯算法单测
WANDB_DISABLED=true pytest -vv --import-mode=importlib --noconftest tests/data/test_data_utils.py

# 校验 / 端到端（标记为 runs_on cpu/mps，在纯 GPU 机上会 skip，按仓库惯例在 CPU CI 运行）
WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/data/test_loader.py -k curriculum
```

## 9. 调参建议

- 想要“强课程”：`curriculum_strength` 接近 `1.0`，并拉开 `priority` 的相对差距。
- 想要“温和倾斜”：`curriculum_strength` 取 `0.3 ~ 0.6`。
- 想关闭课程效果做对照实验：`curriculum_strength: 0`（等价于按量混合 + 打散，但仍享受 `epoch` 复制）。
- 课程过渡不够平滑：增大 `curriculum_num_buckets`（如 200）。
- 数据集很大且 `epoch` 较大时，注意 `Dataset.select` 的索引表内存（与总行数成正比，但不复制底层数据）。

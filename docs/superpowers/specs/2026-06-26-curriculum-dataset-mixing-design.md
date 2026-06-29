# 课程式数据集混合（Curriculum Dataset Mixing）设计文档

- 日期：2026-06-26
- 范围：LlamaFactory v0 SFT（及其它非 streaming map-style 训练阶段）的数据混合
- 状态：已与用户确认设计，待写实现计划

## 1. 背景与目标

### 问题
当前 LlamaFactory 的多数据集混合只能控制**静态全局比例**，无法控制某个源数据集在训练**不同时间段（batch 顺序）**里的出现密度。

现有机制（定位）：
- `data/data_utils.py:merge_dataset` —— `concat`（首尾拼接，无比例）/ `interleave_*`（按 `interleave_probs` 概率采样，但全程恒定，主要给 streaming）。
- `hparams/data_args.py` —— `mix_strategy`、`interleave_probs`。
- `train/sft/trainer.py:_get_train_sampler` —— 真正决定 batch 顺序的是 sampler：默认 HF `RandomSampler` 每个 epoch 全局随机打散；仅当 `finetuning_args.disable_shuffling=True` 时返回 `SequentialSampler` 保持原顺序。
- `data/parser.py:DatasetAttr` —— 每数据集属性，现有 `num_samples`，无 `epoch`/`priority`。

### 目标
新增一种课程式（curriculum）混合模式，用一个与现有混合方式区分的超参开启。能力：
- 每个源数据集可指定 `epoch`（复制份数，决定总量）与 `priority`（相对优先级，决定时机）。
- **高 priority → 训练前期 batch 里出现更密集；低 priority → 训练末期更密集**，且过渡平滑。
- **总量守恒**：每条样本恰好出现 `epoch` 次，priority 只改变“何时出现”，不改变“出现多少”——对应用户原话“复制 n 份后再参与优先级混合”。

## 2. 关键设计决策（已确认）

1. **映射语义**：平滑加权调度（mass-preserving 密度），非硬分段。
2. **配置位置**：`epoch`/`priority` 写在 `dataset_info.json` 每数据集条目（与 `num_samples` 一致）；模式开关 `mix_strategy` 与强度写在 YAML（data_args）。
3. **强度控制**：全局 `curriculum_strength` 旋钮 + `priority` 只定相对顺序（归一化到 [-1,1]）。
4. **epoch 语义**：单遍课程；`num_train_epochs=1`，所有重复由 per-dataset `epoch` 表达。
5. **实现路径**：方案 A —— 在数据合并阶段构造**确定性固定顺序**，trainer 端自动走 `SequentialSampler`（复用现有 `disable_shuffling`）。顺序的实现采用**分桶配额法**。

## 3. 配置接口（用户契约）

### 3.1 YAML（DataArguments）新增
| 参数 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `mix_strategy` | 增加枚举值 `"curriculum"` | `concat` | 课程式混合模式总开关 |
| `curriculum_strength` | float | `1.0` | 全局倾斜强度 s∈[0,1]；0=退化为普通按量混合，越大前/后倾斜越陡 |
| `curriculum_num_buckets` | int | `100` | 进度分桶数 B；桶内随机打散，桶越多课程越平滑 |

### 3.2 dataset_info.json 每数据集新增（DatasetAttr 新字段）
| 字段 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `epoch` | int ≥1 | `1` | 该数据集复制份数（决定总量 N_i = L_i·epoch） |
| `priority` | float | `0.0` | 相对优先级；高=前期密集，低=后期密集。归一化到 [-1,1]，只看相对大小 |

### 3.3 示例
`dataset_info.json`：
```json
{
  "math_hard":    { "file_name": "math.json",   "epoch": 2, "priority": 3 },
  "general_chat": { "file_name": "chat.json",   "epoch": 1, "priority": 1 },
  "safety_tail":  { "file_name": "safety.json", "epoch": 1, "priority": 0 }
}
```
YAML：
```yaml
mix_strategy: curriculum
curriculum_strength: 0.8
curriculum_num_buckets: 100
dataset: math_hard,general_chat,safety_tail
```

## 4. 核心算法：分桶配额（纯函数，可单测）

记数据集 i：原始大小 `L_i`、复制份数 `e_i`、原始优先级 `r_i`；总量 `N_i = L_i·e_i`，全局总量 `N = Σ N_i`；全局强度 `s = curriculum_strength`；桶数 `B = curriculum_num_buckets`。

1. **归一化优先级** `pn_i ∈ [-1, 1]`：
   - 若 `max(r) == min(r)`（全相等）：`pn_i = 0`（自动退化为均匀，无课程效果）。
   - 否则：`pn_i = 2·(r_i − rmin)/(rmax − rmin) − 1`（最高优先级 → +1，最低 → −1）。
2. **每数据集密度与 CDF**：密度 `g_i(p) = 1 + s·pn_i·(1 − 2p)`，p∈[0,1]。
   - 积分得 `G_i(x) = x + s·pn_i·x·(1 − x)`，满足 `G_i(0)=0`、`G_i(1)=1`。
   - 在 `s ≤ 1` 时 `g_i(p) = G_i'(x) = 1 + s·pn_i·(1−2x) ≥ 1 − s ≥ 0`，故 `G_i` 单调增、密度非负。
3. **桶配额**：数据集 i 落在第 b 桶 `[b/B, (b+1)/B]` 的份额 = `G_i((b+1)/B) − G_i(b/B)`；乘以 `N_i` 得分数配额，**沿桶维度（b 方向）用最大余数法取整**，保证 `Σ_b q_{i,b} = N_i` 精确 ⇒ 总量守恒。
4. **建序**：b 从 0→B−1：每桶从各数据集取 `q_{i,b}` 个样本索引（在该数据集 `L_i` 行内轮转选取，允许 epoch 重复），桶内用 `seed` 打散，依次拼成全局索引顺序。
5. **物化**：对原始 `concatenate_datasets(originals)`（每数据集各一次、记录偏移）做 `select(global_index_order)`，索引含重复（epoch）和课程排序。`Dataset.select` 支持重复索引，内存友好，不物理复制行。

### 性质 / 可断言
- `s = 0` ⇒ `G_i(x) = x` ⇒ 各桶配额近似均匀 ⇒ 退化为普通按量 shuffle（仍尊重 epoch）。
- `s > 0` ⇒ 高优先级 CDF 前段陡（前桶配额多），低优先级后段陡。可断言：高优先级 `q_{i,0}/N_i > q_{i,B−1}/N_i`，低优先级相反。
- 同 `seed`/`strength`/`priority`/`buckets` ⇒ 顺序确定可复现。

## 5. 代码改动点（集中在数据层）

| 文件 | 改动 |
|---|---|
| `src/llamafactory/data/parser.py` | `DatasetAttr` 新增 `epoch: int = 1`、`priority: float = 0.0`；`join()` 中 `set_attr("epoch", attr, default=1)`、`set_attr("priority", attr, default=0.0)` |
| `src/llamafactory/hparams/data_args.py` | 新增 `curriculum_strength: float = 1.0`、`curriculum_num_buckets: int = 100`；`mix_strategy` 枚举增加 `"curriculum"`；`__post_init__` 增加校验（见第 6 节） |
| `src/llamafactory/data/data_utils.py` | `merge_dataset` 增加 `curriculum` 分支，调用新函数 `build_curriculum_dataset(datasets, epochs, priorities, data_args, seed)`；新增纯算法辅助 `_curriculum_bucket_quota(sizes, epochs, priorities, strength, num_buckets) -> list[list[int]]`（返回 `q[i][b]`），便于单测 |
| `src/llamafactory/data/loader.py` | `_get_merged_dataset` 在 curriculum 模式下，将 `(dataset, epoch, priority)` 并行列表透传给 `merge_dataset`（当前只传 `list[dataset]`，丢失 attr）；其余分支保持不变 |
| `src/llamafactory/hparams/parser.py` | 解析后处理：若 `data_args.mix_strategy == "curriculum"`，自动置 `finetuning_args.disable_shuffling = True` 并 `logger.info` 告知。复用现有 `SequentialSampler` 路径，trainer 零改动 |

### 数据流
`_load_single_dataset`（num_samples / max_samples / align，各数据集一次）
→ `merge_dataset` 的 curriculum 分支构造课程顺序（含 epoch 复制）
→ `split_dataset`
→ `.map` 分词（batched map 保序）
→ 训练时 `SequentialSampler` 顺序消费。

## 6. 边界与校验

- **单数据集**：`merge_dataset` 现有 `len(all_datasets) == 1` 提前返回会跳过 epoch 复制 ⇒ curriculum 分支需在 `M ≥ 1` 时都执行（单数据集时 priority 无意义，仅做 epoch 复制 + 分桶打散）。
- **val_size 冲突**：当前 `split_dataset` 用 `train_test_split`（默认 shuffle）会打乱课程顺序 ⇒ curriculum 模式下 `val_size > 0` 报错，提示改用独立 `eval_dataset`（eval 不参与课程排序）。
- **streaming 冲突**：curriculum 仅支持 map-style ⇒ `streaming=True` 报错。
- **interleave_probs 冲突**：与 curriculum 互斥 ⇒ 报错（类比现有 concat 校验）。
- **group_by_length 冲突**：长度分组会重排，摧毁课程 ⇒ `group_by_length=True` 时报错（提示与 curriculum 互斥），不静默关闭用户设置。
- **epoch 校验**：必须正整数，否则报错。
- **packing 警告**：packing 在 `preprocessing_batch_size`（默认 1000）窗口内合并样本，会在该窗口内轻微模糊细粒度课程；当桶容量 ≫ pack 窗口时影响可忽略 ⇒ `logger.warning` 提示。
- **缓存**：课程顺序烘焙进 `.map` 缓存 / `tokenized_path`；改 `seed`/`strength`/`priority` 需 `overwrite_cache: true` 才生效 ⇒ 文档注明。
- **分布式**：`SequentialSampler` + accelerate 按 step 连续切分，每个 global step 消费 `world_size × batch_size` 连续样本 ⇒ step 粒度上课程保持。记为已知性质。

## 7. 测试

### 单元测试（纯函数 `_curriculum_bucket_quota`，无需 GPU）
- 总量守恒：每数据集配额求和 == `L_i · e_i`。
- 单调趋势：高优先级 `q[i][0]/N_i > q[i][-1]/N_i`，低优先级反之。
- 退化：`strength = 0` 时各桶配额近似均匀（误差 ≤ 最大余数舍入）。
- 确定性：同 seed ⇒ 同顺序。
- 边界：单数据集只做 epoch 复制；`epoch = 2` 时总量翻倍。

### 集成测试（小型 fixture，沿用 `tests/` 风格，`WANDB_DISABLED=true`）
- 2 个小数据集 + `mix_strategy=curriculum`：跑 `get_dataset`，断言 `train_dataset` 长度 == `Σ L_i · e_i`，且 `finetuning_args.disable_shuffling` 被置真。
- 校验分支：`val_size>0` / `streaming` / `interleave_probs` 各自抛出预期错误。

## 8. 不做（YAGNI）
- 不做硬分段排序、位置偏置抽样（已选平滑加权调度）。
- 不做跨整个 run 拉伸的课程 / 自定义 step 感知 sampler（已选单遍课程）。
- 不支持 streaming / IterableDataset 的时变概率。
- 不在 YAML 里重复提供 per-dataset epoch/priority 覆盖（只在 dataset_info.json）。

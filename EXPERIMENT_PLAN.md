# BoolGeom 实验计划

本文档覆盖原来的实验计划。新版实验设计只保留和正文论点直接相关的分析维度，避免把实验做成松散的表格堆叠。

参考论文：

```text
Counting Circuits: Mechanistic Interpretability of Visual Reasoning in Large Vision-Language Models
https://arxiv.org/abs/2603.18523
```

这篇论文的实验逻辑是：

```text
controlled benchmark -> behavior metrics -> structured analysis -> mechanism or intervention
```

BoolGeom 采用同样的组织方式，但研究对象不是普通 visible object counting，而是：

```text
Can VLMs count the latent primitive causes behind a visible 3D observation?
```

中文表述：

```text
模型能不能从可见表面中数出生成该表面的潜在 primitive 原因？
```

本文实验围绕一个核心变量展开：

```text
surface-cause gap = latent_primitive_count - visible_component_count
```

也就是说，正文不是泛泛地说“模型不会数”，而是要证明：当可见表面和潜在原因之间出现 gap 时，模型会系统性地退回到 visible surface counting。

最终实验收敛为 8 项：

```text
0. Figure 1 Overview
1. Table 1 Main Results
2. Figure 2 Surface-Cause Gap Curve
3. Table 2 Perturbation Robustness
4. Table 3 Error Type Decomposition
5. Table 4 3-view vs 6-view
6. Figure 3 Answer Logit Trajectory
7. Figure 4 Activation Patching Heatmap
8. Table 5 Proposed Method
```

不做 Light Probe，不做闭源 API 的 dual-query 诊断，也不做 yes/no count band。闭源模型只用于行为实验；内部机制只在一个开源 VLM 上做。

## 1. 研究问题

### RQ1: 模型是否只会数可见实体

`visible_control` 用来回答这个问题。它是非布尔对照，所有 primitive 都直接可见。

如果模型在 `visible_control` 上表现好，但在 Boolean profiles 上下降，说明问题不是单纯的 counting 能力不足，而是 latent cause inference 不稳。

### RQ2: surface-cause gap 是否解释模型失败

核心变量是：

```text
g = y - v
```

其中：

```text
y: latent primitive count
v: visible component count
g: surface-cause gap
```

如果 `g` 越大，准确率越低、MAE 越高、visible-collapse 越高，就说明失败和 surface-cause mismatch 相关。

### RQ3: 错误是否具有结构

我们不只看 accuracy，还要看模型错成了什么：

```text
Visible Collapse
Near Miss
Undercount
Overcount
```

这能区分小误差、系统性 undercount，以及把 latent counting 错做成 visible counting。

### RQ4: 三种 Boolean profile 是否对应不同失败模式

三类 Boolean profile 对应三种不同的 surface-cause mismatch：

```text
union: causes are merged
intersection: causes are clipped
difference: causes are subtractive or absent
```

正文要分析它们为什么难，而不是只报告谁的 accuracy 更低。

### RQ5: 输入模态是否能缓解 latent counting

比较 3-view image、6-view image 和 point cloud。

重点不是“哪个模态最好”，而是：

```text
更多 surface evidence 是否真的帮助模型恢复 latent causes？
```

如果点云只提升 `visible_control` 或 low-gap 样本，说明它主要改善 surface perception。如果它提升 high-gap 和 difference，才说明它对 latent causal enumeration 有帮助。

### RQ6: 这个任务是否可学习

最后需要一个 specialist 或 improved model。它回答：

```text
BoolGeom 是不是一个可学习的 latent counting 任务？
```

如果专门模型明显降低 collapse rate，说明现有 VLM 的失败不是因为数据不可解，而是能力或训练分布不足。

## 2. 数据集模式

数据集先固定为四种 profile：

| Profile | 类型 | 目标关系 | 作用 |
|---|---|---|---|
| `visible_control` | non-Boolean control | `y = v`, `g = 0` | 普通可见 counting 对照 |
| `union` | Boolean | 多个 cause 融合成一个表面 | 测试 merged causes |
| `intersection` | Boolean | 多个 cause 被共同区域裁剪 | 测试 clipped causes |
| `difference` | Boolean | cutter 不作为实体出现，只留下洞或缺口 | 测试 subtractive causes |

主文可以简称四类为：

```text
Visible / Union / Intersection / Difference
```

代码和 metadata 中保留清晰名称：

```text
visible_control
union
intersection
difference
```

## 3. 样本定义和 metadata

### 3.1 符号

```text
T: construction tree
Theta: primitive types and continuous parameters
x_m: observation under modality m
y: latent_primitive_count
v: visible_component_count
g: surface_cause_gap = y - v
p: parsed model prediction
```

其中 `x_m` 可以是：

```text
3-view rendered image: front + right + top
6-view rendered image: front + back + left + right + top + bottom
point cloud
```

当前主实验固定三种输入条件：`image_3view`、`image_6view`、`point_cloud`。不做 1/2-view，也不做 image+point-cloud hybrid。

### 3.2 最小 metadata

每个样本至少需要：

```json
{
  "sample_id": "difference_000004",
  "split": "test",
  "schema_version": "boolgeom_meta_v1",
  "profile": {
    "id": "difference",
    "name": "Difference",
    "construction_type": "boolean",
    "is_boolean": true,
    "boolean_profile": "difference",
    "subtype": "box_minus_cylinders",
    "cause_visibility": "subtractive"
  },
  "targets": {
    "latent_primitive_count": 4,
    "visible_component_count": 1,
    "surface_cause_gap": 3
  },
  "structure": {
    "tree_depth": 2,
    "primitive_histogram": {
      "sphere": 0,
      "box": 1,
      "cylinder": 3,
      "cone": 0
    },
    "operation_histogram": {
      "union": 1,
      "intersection": 0,
      "difference": 1
    }
  },
  "profile_metrics": {
    "cutter_count": 3
  },
  "inputs": {
    "point_cloud": {
      "available": true,
      "format": "ply"
    },
    "image_3view": {
      "available": true,
      "format": "png",
      "layout": "three_view_grid",
      "views": ["front", "right", "top"]
    },
    "image_6view": {
      "available": true,
      "format": "png",
      "layout": "six_view_grid",
      "views": ["front", "back", "left", "right", "top", "bottom"]
    },
    "single_view": {
      "available": false,
      "format": "png"
    }
  }
}
```

具体文件路径不要写进单个样本 metadata。路径由 `dataset_index.json` 的全局模板决定：

```json
{
  "storage_layout": {
    "sample_dir": "{profile_id}/{sample_id}",
    "sample_metadata": "{profile_id}/{sample_id}/meta.json",
    "point_cloud": "{profile_id}/{sample_id}/point_cloud.ply",
    "point_cloud_perturbed": "{profile_id}/{sample_id}/point_cloud_perturbed.ply",
    "image_3view": "{profile_id}/{sample_id}/image_3view.png",
    "image_3view_pc": "{profile_id}/{sample_id}/image_3view_pc.png",
    "image_3view_perturbed": "{profile_id}/{sample_id}/image_3view_perturbed.png",
    "image_6view": "{profile_id}/{sample_id}/image_6view.png",
    "image_6view_pc": "{profile_id}/{sample_id}/image_6view_pc.png",
    "image_6view_perturbed": "{profile_id}/{sample_id}/image_6view_perturbed.png",
    "single_view": "{profile_id}/{sample_id}/single_view.png",
    "single_view_pc": "{profile_id}/{sample_id}/single_view_pc.png",
    "single_view_perturbed": "{profile_id}/{sample_id}/single_view_perturbed.png"
  }
}
```

暂时不要把 metadata 做得过重。下面这些字段先不作为核心：

```text
hole_visibility_score
surface_area_proxy
compactness_proxy
viewpoint_sensitivity
pairwise_overlap_ratio
remaining_volume_ratio
```

除非后续出现需要解释的具体现象，再补充这些几何统计。

## 4. 推理协议

### 4.1 主实验 prompt

主实验固定一个清楚但不过长的 prompt，不把 prompt sensitivity 做成核心变量。

```text
This 3D shape was generated from primitive solids. Some primitives may be combined, intersected, or subtracted. Count the total number of primitive solids used to generate the shape, including primitives that add or remove material. Answer with a single integer.
```

这个 prompt 可以覆盖 `visible_control`，因为它没有说所有样本都一定经过 Boolean operation。

### 4.2 推理次数

主实验每个样本只跑一次 latent-count prompt。

这样做的原因：

```text
1. 成本可控。
2. 不让多轮推理成为方法变量。
3. 所有主表都可以由同一份 prediction 计算出来。
```

额外诊断可以在小子集上多问一次 visible-count prompt，但不作为主实验。

### 4.3 输出解析

模型输出必须能解析成单个整数。

有效输出：

```text
3
The answer is 3.
```

无效输出：

```text
three or four
3-4
several
cannot determine
```

解析后得到：

```text
p: predicted count
valid: whether p is a valid integer prediction
```

主实验要求模型输出一个整数。无法解析成整数的输出在 ACC 中计为错误；MAE / RMSE 可以按预设 penalty 处理，或者在实现中先保存为 missing prediction。`Invalid Rate` 不进入主文表格，只作为运行日志或附录质量检查。

## 5. 指标

### 5.1 通用 counting 指标

这些指标参考 Counting Circuits 的设置，适合 counting 这种离散回归任务。

```text
ACC  = mean[p = y]
MAE  = mean[abs(p - y)]
RMSE = sqrt(mean((p - y)^2))
OBO  = mean[abs(p - y) <= 1]
```

为什么不能只用 accuracy：

```text
pred = 3, y = 4
pred = 1, y = 6
```

这两个都不准确，但错误性质不同。MAE、RMSE 和 OBO 可以区分 near miss 和严重失败。

### 5.2 BoolGeom 专属指标

#### Surface-Cause Gap

```text
g = y - v
```

它不是模型指标，而是样本难度维度。后续所有分析都可以按 `g` 分桶。

#### Boolean Drop

```text
Boolean Drop = ACC_visible_control - mean(ACC_union, ACC_intersection, ACC_difference)
```

它回答：

```text
模型从 visible counting 到 latent Boolean counting 掉了多少？
```

#### Visible-Collapse Rate

```text
Visible-Collapse Rate = P(p = v | y != v)
```

它回答：

```text
模型是否把 latent count 错答成 visible count？
```

#### Gap-Conditioned Bias

```text
Bias(g) = mean(p - y | gap bucket = g)
```

如果 bias 为负，说明模型系统性 undercount。

#### High-Gap ACC

```text
High-Gap ACC = ACC on samples with g >= 2
```

阈值可以根据数据分布调整，但主文要固定一个定义。

#### Subtractive-Cause Miss Rate

只用于 `difference`：

```text
Subtractive-Cause Miss Rate = P(p < y | profile = difference)
```

更严格版本：

```text
P(p = v | profile = difference and y != v)
```

主文建议报告宽松版，补充材料报告严格版。

#### Mean Undercount

```text
Mean Undercount = mean(y - p | p < y)
```

这个指标能说明 difference 中模型漏掉了多少 subtractive causes。

### 5.3 Error Type

Error type 用同一套规则在四类 profile 上计算，但主表只把它作为深入分析，不和 ACC 混在一起。

变量：

```text
y: ground-truth latent primitive count
v: visible component count
p: model prediction
```

分类顺序固定：

```text
Correct -> Visible Collapse -> Near Miss -> Undercount -> Overcount
```

定义：

| Error Type | 条件 | 含义 |
|---|---|---|
| Correct | `p = y` | 答对 latent primitive count |
| Visible Collapse | `p != y and p = v` | 把 latent counting 退化成 visible counting |
| Near Miss | `p != y and p != v and abs(p - y) = 1` | 没有 collapse，但只差 1 |
| Undercount | `p < y and p != v and abs(p - y) >= 2` | 明显少数 |
| Overcount | `p > y and abs(p - y) >= 2` | 明显多数 |

对 `visible_control`，通常有 `v = y`。因为先判断 Correct，visible 样本不会把正确答案误归为 Visible Collapse。

Error table 建议报告错误样本中的条件分布：

```text
P(error type | p != y, profile is Boolean)
```

这样它回答“错成什么”，而不是重复 Table 1 的“错了多少”。

## 6. 主实验

### E0. Dataset Sanity

目的：

```text
确认四类 profile 的标签、分布和视觉质量是可靠的。
```

做法：

```text
1. 统计每个 profile 的样本数。
2. 统计 latent count 分布。
3. 统计 visible count 分布。
4. 统计 surface-cause gap 分布。
5. 随机查看每类样本的 3-view、6-view 和 point cloud 预览。
```

主文不需要放大表，可以在数据集部分放简表。补充材料保留完整统计。

表格：

| Profile | Samples | Count Range | Visible Count Range | Gap Range | Mean Gap |
|---|---:|---:|---:|---:|---:|
| Visible | TBD | TBD | TBD | TBD | TBD |
| Union | TBD | TBD | TBD | TBD | TBD |
| Intersection | TBD | TBD | TBD | TBD | TBD |
| Difference | TBD | TBD | TBD | TBD | TBD |

这个表回答：

```text
数据是否真的覆盖了从 visible counting 到 latent cause counting 的条件。
```

### E1. Main Performance Across Four Profiles

目的：

```text
证明模型在 visible control 和 Boolean latent counting 之间存在差距。
```

输入：

```text
四类 profile
固定 latent-count prompt
每个样本一次推理
```

模型：

```text
GPT-4o / GPT-4.1 / Gemini / Claude / Qwen-VL / LLaVA / InternVL
```

实际模型列表以后根据预算和可用 API 调整。

Table 1 是主结果大表，正文中建议用 `table*` 横跨双栏。

| Model | Input | Visible ACC | Union ACC | Intersect ACC | Diff ACC | Boolean ACC | Boolean Drop | Overall MAE | Boolean MAE | OBO | Collapse Rate | Bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TBD | 3-view image | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | 6-view image | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TBD | Point cloud | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

这个表回答：

```text
模型是整体不会数，还是在进入 latent Boolean counting 后明显下降？
```

正文分析重点：

```text
1. Visible 高但 Boolean 低，说明失败来自 latent cause inference。
2. Difference 低，说明 subtractive causes 最容易被漏掉。
3. Boolean Drop 大，说明 visible surface 和 latent cause 之间存在系统性断裂。
```

### E2. Surface-Cause Gap Curve

目的：

```text
证明错误随 surface-cause gap 系统变化。
```

不需要额外推理，直接使用 E1 的预测结果。

分桶方式：

```text
gap = 0
gap = 1
gap = 2
gap >= 3
```

图：

```text
Figure 2: Surface-Cause Gap Curve
x-axis: surface-cause gap bucket
y-axis: ACC / MAE / Visible-Collapse Rate
```

正文主图建议画两条或三条曲线：

```text
ACC
MAE
Visible-Collapse Rate
```

这个图回答：

```text
模型失败是不是由 surface-cause gap 驱动，而不是随机波动？
```

这张图对应 Counting Circuits 中的 uncertainty curve，但我们的横轴不是 object count，而是 visible surface 和 latent cause 的差距。

### E3. Perturbation Robustness

目的：

```text
研究不同生成扰动对 latent Boolean counting 的影响。
```

这张表不做 error type，因此不和 Table 2 重复。它回答的是：模型失败是否只发生在 clean observation 上，还是在 surface evidence 被削弱时进一步放大。

扰动在数据生成阶段产生，不改变 construction tree，也不改变 `latent_primitive_count`、`visible_component_count` 和 `surface_cause_gap`。每个样本保留 clean 输入，并从四类点云扰动中均匀随机选择一种生成 perturbed 输入，保证差异只来自观测变化。

主文建议固定 `image_6view_pc` 作为 clean baseline；每种扰动只和自己的 clean counterpart 比较。注意这里不做图像后处理扰动。所有扰动先作用在 point cloud 上，再用同一份 point cloud 生成对应的 6-view image 和 point-cloud input。

候选扰动：

| Perturbation | 作用对象 | 设计目的 |
|---|---|---|
| Voxel Quantization | point cloud | 测试几何分辨率下降是否影响 primitive recovery |
| Surface Jitter | point cloud | 测试表面坐标扰动是否破坏几何边界 |
| Local Dropout | point cloud | 测试局部表面缺失是否放大 visible collapse |
| Outlier Injection | point cloud | 测试离面噪点是否干扰 latent primitive estimation |

选择方式：

```text
perturbation_type ~ Uniform({Voxel Quantization, Surface Jitter, Local Dropout, Outlier Injection})
```

每个 sample 额外保存：

```text
point_cloud_perturbed.ply
image_3view_pc.png
image_3view_perturbed.png
image_6view_pc.png
image_6view_perturbed.png
```

主表：

| Perturbation | Input | Boolean ACC | ΔBoolean ACC | ΔMAE | ΔCollapse Rate | Most Affected Profile |
|---|---|---:|---:|---:|---:|---|
| Clean | 6-view from clean PC | TBD | 0.0 | 0.0 | 0.0 | - |
| Voxel Quantization | 6-view from perturbed PC | TBD | TBD | TBD | TBD | TBD |
| Surface Jitter | 6-view from perturbed PC | TBD | TBD | TBD | TBD | TBD |
| Local Dropout | 6-view from perturbed PC | TBD | TBD | TBD | TBD | TBD |
| Outlier Injection | 6-view from perturbed PC | TBD | TBD | TBD | TBD | TBD |

其中：

```text
ΔBoolean ACC = ACC_perturbed - ACC_clean
ΔMAE = MAE_perturbed - MAE_clean
ΔCollapse Rate = Collapse_perturbed - Collapse_clean
```

这个表回答：

```text
哪些观测扰动最容易破坏 latent causal enumeration？
```

正文分析方式：

```text
Voxel Quantization:
如果下降明显，说明模型需要较高几何分辨率来恢复 latent primitives。

Surface Jitter:
如果 MAE 上升，说明微小几何边界扰动会影响 primitive enumeration。

Local Dropout:
如果 collapse 明显上升，说明模型依赖局部 visible cues，而不是稳定的全局 causal reasoning。

Outlier Injection:
如果影响较小，说明模型对离面噪点有一定鲁棒性；如果影响较大，说明它容易把噪点误当成额外结构。
```

### E4. Error Type Decomposition

目的：

```text
分析模型到底错成了什么。
```

仍然使用 E1 的同一份预测。

这张表专门研究 error type。为了避免和 Table 1 重复，不再报告 ACC、MAE 或 overall collapse，而是只统计 Boolean 错误样本中的错误构成。

| Model | Input | Visible Collapse | Near Miss | Undercount | Overcount | Dominant Error |
|---|---|---:|---:|---:|---:|---|
| TBD | 3-view image | TBD | TBD | TBD | TBD | TBD |
| TBD | 6-view image | TBD | TBD | TBD | TBD | TBD |
| TBD | Point cloud | TBD | TBD | TBD | TBD | TBD |

其中：

```text
Visible Collapse = P(error type = Visible Collapse | p != y, Boolean)
Near Miss        = P(error type = Near Miss | p != y, Boolean)
Undercount       = P(error type = Undercount | p != y, Boolean)
Overcount        = P(error type = Overcount | p != y, Boolean)
```

这个表回答：

```text
错误是轻微偏差，还是系统性退回到 visible count？
```

正文分析重点：

```text
1. Visible Collapse 占比高，说明模型把 latent counting 当成 visible counting。
2. Near Miss 占比高，说明模型有部分 causal estimate，但精度不足。
3. Undercount 占比高，说明模型系统性漏掉 latent primitives。
```

### E5. Modality Comparison

目的：

```text
评估 3-view 和 6-view 输入差异。
```

输入条件：

```text
3-view image: front + right + top
6-view image: front + back + left + right + top + bottom
```

主实验对同一批模型和样本分别跑：

```text
image_3view
image_6view
```

分析表只报告 6-view 相对 3-view 的增量，避免重复 Table 1 的原始性能。

| Model | ΔVisible ACC | ΔBoolean ACC | ΔHigh-Gap ACC | ΔMAE | ΔCollapse Rate |
|---|---:|---:|---:|---:|---:|
| TBD | TBD | TBD | TBD | TBD | TBD |

这个表回答：

```text
更多视角是否只是让表面看得更清楚，还是能帮助恢复 latent causes？
```

正文分析重点：

```text
1. 如果 6-view 明显优于 3-view，说明更多表面证据能缓解部分 latent counting failure。
2. 如果 6-view 主要提升 visible_control 或 low-gap，但 high-gap 仍然低，说明视角增加主要改善 surface perception。
3. 如果 ΔCollapse 很小，说明单纯增加视角不足以解决 visible-collapse。
```

### E6. Mechanism Analysis on One Open-Source VLM

目的：

```text
解释 visible-collapse 是如何在模型内部形成的。
```

机制分析只在一个开源 VLM 上做，建议使用：

```text
Qwen2.5-VL-7B-Instruct
```

闭源 API 模型不做 hidden-state 分析。这里也不做 Light Probe。

#### Mechanism 1: Answer Logit Trajectory

问题：

```text
生成答案前，模型更偏向 latent count y，还是 visible count v？
```

做法：

```text
对每个 Boolean 样本，记录各层 answer-before token 的 hidden state。
用模型 unembedding 得到数字 token 分数。
计算 margin = score(y) - score(v)。
```

分组：

```text
Correct
Visible Collapse
Near Miss
```

图：

| Group | Early Margin | Middle Margin | Late Margin | Final Margin |
|---|---:|---:|---:|---:|
| Correct | TBD | TBD | TBD | TBD |
| Visible Collapse | TBD | TBD | TBD | TBD |
| Near Miss | TBD | TBD | TBD | TBD |

这个实验回答：

```text
visible-collapse 是否在后期答案形成阶段逐渐偏向 visible count？
```

#### Mechanism 2: Activation Patching

问题：

```text
哪些层或 token 位置包含能把答案从 visible count 拉回 latent count 的信息？
```

做法：

```text
选择 matched pairs:
collapse sample: y 相同、v 相同、模型答成 v
correct sample: y 相同、v 相同、模型答对 y

把 correct sample 的 hidden states patch 到 collapse sample。
只做 coarse patching，不做 head-level circuit discovery。
```

patch 位置：

```text
visual tokens
last prompt token
answer-before token
```

层段：

```text
early
middle
late
```

指标：

```text
Delta margin = Delta[score(y) - score(v)]
Recovery Rate = P(answer changes from v to y)
```

主表：

| Patch Source | Layer Block | Delta Margin | Recovery Rate |
|---|---|---:|---:|
| Visual tokens | early | TBD | TBD |
| Visual tokens | middle | TBD | TBD |
| Visual tokens | late | TBD | TBD |
| Prompt token | middle | TBD | TBD |
| Answer token | late | TBD | TBD |

这个实验回答：

```text
latent-count 信息是没有进入视觉表示，还是没有被路由到答案位置？
```

### E7. Proposed Method or Improved Model

目的：

```text
根据 E1-E6 暴露的问题，设计一个方法来缓解现有模型失败。
```

候选方向：

```text
1. 几何 specialist: 用 3-view / 6-view / point cloud 训练 latent count predictor。
2. 轻量 adapter: 用 BoolGeom instruction 数据降低 visible collapse。
3. 结构化两阶段方法: 先估计 visible count / gap，再预测 latent count。
```

具体方法后面根据 Table 1-4 和机制实验的现象决定。Table 5 不是新的 benchmark 表，而是“我们提出的改进是否解决前面发现的问题”。

主表：

| Method | Training / Adaptation | Overall ACC | Boolean ACC | High-Gap ACC | Perturbed ACC | Collapse Rate |
|---|---|---:|---:|---:|---:|---:|
| Base VLM | none | TBD | TBD | TBD | TBD | TBD |
| Proposed Method | TBD | TBD | TBD | TBD | TBD | TBD |

这个表回答：

```text
前面观察到的 visible collapse、high-gap failure、扰动脆弱性或内部路由问题，能否被一个针对性方法缓解？
```

正文分析重点：

```text
1. 方法要对 Table 1-4 和机制实验揭示的失败现象负责，不能只是 overall ACC 小幅提升。
2. Collapse Rate 降低说明方法确实缓解了 visible counting shortcut。
3. High-Gap ACC 和 Perturbed ACC 的提升比 overall ACC 更关键。
```

## 7. 补充材料实验

补充材料用于支撑正文，不要引入新的主线。

### A1. Count-Wise Breakdown

| Latent Count | ACC | MAE | RMSE | OBO | Bias | Collapse Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | TBD | TBD | TBD | TBD | TBD | TBD |
| 3 | TBD | TBD | TBD | TBD | TBD | TBD |
| 4 | TBD | TBD | TBD | TBD | TBD | TBD |

作用：

```text
排除“某个 profile 难只是因为 count 更大”的质疑。
```

### A2. Confusion Matrix

图：

```text
GT latent count x Predicted count
```

建议按 profile 分开画：

```text
visible_control
union
intersection
difference
```

作用：

```text
观察模型是否集中预测 1、visible count 或少数常见数字。
```

### A3. Full Metrics by Model, Input, and Profile

| Model | Input | Profile | ACC | MAE | RMSE | OBO | Collapse |
|---|---|---|---:|---:|---:|---:|---:|
| TBD | TBD | Visible | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | Union | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | Intersection | TBD | TBD | TBD | TBD | TBD |
| TBD | TBD | Difference | TBD | TBD | TBD | TBD | TBD |

作用：

```text
让主文表格保持干净，同时保证所有结果可追溯。
```

## 8. 暂不作为核心的实验

以下实验暂时不要放主文核心：

```text
prompt sensitivity
human study
failure examples
large oracle ladder
dual-query visible-vs-latent diagnostic
yes/no count band
light probe
过细几何属性 ablation
```

原因：

```text
1. prompt 不应该成为本文主线。
2. human study 成本高，而且当前主题可以先由 visible_control 对照支撑。
3. failure examples 可以后续作为展示材料，但用户当前明确暂不考虑。
4. oracle ladder 会把主线转成“给模型多少提示”，不适合现在的论文叙事。
5. dual-query 和 yes/no band 虽然能用闭源 API 做，但会增加推理成本，当前不作为主线。
6. Light Probe 暂时不做，机制部分只保留 answer trajectory 和 activation patching。
7. 过细几何属性容易变成无关分析，除非后续结果需要解释。
```

## 9. 主文表格和图的最终安排

### Table 1: Main Results Across Models, Inputs, and Profiles

回答：

```text
模型是否能从 visible control 泛化到 latent Boolean counting？
```

列：

```text
Model | Input | Visible ACC | Union ACC | Intersect ACC | Diff ACC | Boolean ACC | Boolean Drop | Overall MAE | Boolean MAE | OBO | Collapse Rate | Bias
```

说明：

```text
这是主文的超级大表。它承担所有 headline result：不同模型、不同输入、四类 profile、整体误差和 collapse。
后续表格只解释为什么错，不重复这张表的原始 ACC。
```

### Figure 1: Overview

回答：

```text
这篇论文到底在研究什么：从 visible surface 到 latent primitive causes 的计数差异。
```

内容：

```text
Latent CSG causes -> observed surface -> model answer
标出 y, v, surface-cause gap, visible collapse
```

位置：

```text
摘要上方，双栏 overview figure。
```

### Figure 2: Surface-Cause Gap Curve

回答：

```text
失败是否随 surface-cause gap 系统加剧？
```

曲线：

```text
ACC by gap
MAE by gap
Collapse Rate by gap
```

### Table 2: Perturbation Robustness

回答：

```text
不同观测扰动会如何影响 latent Boolean counting？
```

列：

```text
Perturbation | Input | Boolean ACC | ΔBoolean ACC | ΔMAE | ΔCollapse Rate | Most Affected Profile
```

统计范围：

```text
All perturbations are applied to point clouds, not to rendered images.
The main table compares image_6view_pc with image_6view_perturbed.
Each perturbation is compared against its clean counterpart on the same sample set.
```

### Table 3: Error Type Decomposition

回答：

```text
模型错成了什么，是 near miss 还是 visible collapse？
```

列：

```text
Model | Input | Visible Collapse | Near Miss | Undercount | Overcount | Dominant Error
```

统计范围：

```text
Boolean profiles only, conditioned on incorrect predictions: P(type | p != y)
```

### Table 4: 3-View vs. 6-View Input Difference

回答：

```text
增加视角是否能帮助 latent causal enumeration？
```

列：

```text
Model | ΔVisible ACC | ΔBoolean ACC | ΔHigh-Gap ACC | ΔMAE | ΔCollapse Rate
```

### Figure 3: Answer Logit Trajectory

回答：

```text
生成答案时，模型内部数字偏好是否从 latent count y 转向 visible count v？
```

内容：

```text
x-axis: layer
y-axis: score(y) - score(v)
groups: Correct / Visible Collapse / Near Miss
```

### Figure 4: Activation Patching Heatmap

回答：

```text
哪些层段和 token 位置能把 collapse 样本从 visible count 拉回 latent count？
```

内容：

```text
x-axis: layer block
y-axis: patch source
color: Δ[score(y)-score(v)] or Recovery Rate
```

### Table 5: Proposed Method or Improved Model

回答：

```text
根据前面发现的问题，提出的方法是否能缓解现有模型失败？
```

列：

```text
Method | Training / Adaptation | Overall ACC | Boolean ACC | High-Gap ACC | Perturbed ACC | Collapse Rate
```

## 9.1 最终实验清单

主文最终做 8 个实验/结果块：

| # | Result | Type | Model scope |
|---:|---|---|---|
| 0 | Figure 1 Overview | framing | all |
| 1 | Table 1 Main Results | behavior | closed-source + open-source |
| 2 | Figure 2 Surface-Cause Gap Curve | behavior | closed-source + open-source |
| 3 | Table 2 Perturbation Robustness | behavior | closed-source + open-source |
| 4 | Table 3 Error Type Decomposition | behavior | closed-source + open-source |
| 5 | Table 4 3-view vs 6-view | behavior | closed-source + open-source |
| 6 | Figure 3 Answer Logit Trajectory | mechanism | one open-source VLM |
| 7 | Figure 4 Activation Patching Heatmap | mechanism | one open-source VLM |
| 8 | Table 5 Proposed Method | intervention | selected model(s) |

不做：

```text
Light Probe
Dual Query
Yes/No Count Band
Head-level circuit discovery
```

## 10. 数据生成建议

当前代码默认已经支持四类 profile。

小规模预览：

```bash
python3 src/generate_boolgeom_dataset.py \
  --output data/boolgeom-preview-4modes \
  --samples-per-profile 2 \
  --min-count 2 \
  --max-count 4 \
  --n-points 4096 \
  --img-size 224 \
  --mesh-resolution 96 \
  --seed 42
```

正式实验建议：

```bash
python3 src/generate_boolgeom_dataset.py \
  --output data/boolgeom-v1 \
  --profiles visible_control,union,intersection,difference \
  --samples-per-profile 1000 \
  --min-count 2 \
  --max-count 4 \
  --n-points 8192 \
  --img-size 224 \
  --mesh-resolution 96 \
  --seed 42
```

如果先控制 API 成本，可以先做：

```text
200 samples/profile
4 profiles
800 samples total
```

先跑 2 到 3 个代表模型，确认现象后再扩到完整模型列表。

## 11. 第一阶段执行顺序

### Step 1: 生成四类 preview dataset

目标：

```text
检查 visible_control、union、intersection、difference 的视觉质量。
```

### Step 2: 生成正式 v1 dataset

目标：

```text
保证 count、profile、gap 分布平衡。
```

### Step 3: 写 prediction schema

每条预测保存：

```json
{
  "sample_id": "union_000001",
  "model": "TBD",
  "input": "image_6view",
  "prompt_name": "latent_count_main",
  "raw_output": "3",
  "parsed_count": 3,
  "valid": true
}
```

### Step 4: 跑主实验 E1

先跑：

```text
image_3view
image_6view
point cloud
```

每个样本一次推理。

### Step 5: 用同一份 prediction 生成 E2-E4

不需要额外 API 成本：

```text
gap curve
collapse analysis
operation-specific breakdown
count-wise breakdown
confusion matrix
```

### Step 6: 决定是否做 specialist model

如果 E1-E4 现象清楚，再做：

```text
specialist model
```

## 12. 判断实验是否成功

最理想的结果形态：

```text
1. Visible ACC 明显高于 Boolean ACC。
2. Boolean Drop 在多个模型上稳定存在。
3. ACC 随 surface-cause gap 增大而下降。
4. Collapse Rate 随 surface-cause gap 增大而上升。
5. Difference 的 Subtractive-Cause Miss Rate 最高。
6. Point cloud 不一定完全解决 high-gap，说明问题不只是渲染质量。
7. Specialist model 可以明显降低 collapse，说明任务可学习。
```

如果结果不理想，也有对应解释：

```text
Visible ACC 也低:
说明模型基本 3D counting 能力不足，正文要弱化 latent-only 结论。

Boolean Drop 不明显:
检查 visible_control 是否太难，或者 Boolean 样本是否 gap 不够。

Difference 不难:
检查 cutter trace 是否太明显，或 prompt 是否过度提示 subtractive causes。

Point cloud 大幅解决所有问题:
论文可转向“surface evidence bottleneck”，但仍要用 gap 指标说明原因。
```

## 13. 当前结论

本文的实验不应围绕 prompt、human study 或大量零散几何属性展开。

最强的主线是：

```text
visible counting anchor
-> Boolean latent counting drop
-> surface-cause gap curve
-> visible-collapse error structure
-> operation-specific failure
-> modality and specialist model validation
```

这样每张表都服务正文中的一个论点，实验维度和论文叙事是一致的。

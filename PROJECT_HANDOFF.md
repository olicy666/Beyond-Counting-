# CountV1 / Boolean Geometry Visual Abduction 项目交接文档

这份文档用于开启新的 Codex 对话时快速恢复上下文。当前项目已经从最初的“VLM 会不会数 3D CSG primitive”逐步升级为一个更有顶会论文气质的研究方向：**以 counting 为切入点，研究视觉语言模型是否能从可见表面推断潜在因果实体**。

## 1. 当前论文主线

当前核心主线不是“恢复 CSG 程序”，而是：

> **Counting beyond visible objects: can VLMs count the latent causes that explain a visual observation?**

中文理解：

> 我们从计数这个视觉推理基本能力出发，追问模型是否只能数“看见的东西”，还是能够数出导致当前视觉证据的潜在原因。

这条主线受到论文 **Counting Circuits** 的启发：

- 参考论文：<https://arxiv.org/abs/2603.18523>
- 该工作将 counting 作为研究 LVLM 视觉推理机制的重要窗口。
- 我们继承 counting 视角，但从 **visible object counting** 推进到 **latent causal counting**。

推荐表述：

> Counting has emerged as a powerful lens for studying visual reasoning. Prior work asks whether LVLMs can count visible entities. We ask a deeper question: can VLMs count the latent causal entities that explain what is observed?

## 2. 推荐论文标题

当前最推荐标题：

> **Counting Beyond What Is Seen: Probing Latent Causal Enumeration in Vision-Language Models**

含义：

- `Counting`：与 Counting Circuits 对齐。
- `Beyond What Is Seen`：强调不是数可见物体。
- `Latent Causal Enumeration`：核心新概念，表示数潜在因果实体。
- `Vision-Language Models`：标题聚焦 VLM，正文中仍可补充 3D-LLM 实验。

如果要更抓人：

> **Counting the Causes, Not the Objects: Latent Causal Enumeration in Vision-Language Models**

但当前更稳的是第一个。

## 3. 核心概念体系

后续写论文时建议统一用这些术语：

- **surface evidence**：模型可见的图像、多视角渲染或点云表面。
- **latent causal structure**：解释当前视觉证据的潜在因果结构。
- **latent causal enumeration**：从可见结果中数出潜在原因实体。
- **visual abduction**：从观察到的结果反推其最合理解释。
- **surface-cause gap**：可见表面与潜在原因之间的差距。

尽量少用：

- hidden program
- recover program
- CSG program reconstruction

如果必须提 CSG program，建议写成：

> CSG programs serve as a controlled operationalization of latent causal structure.

中文：

> CSG 程序只是潜在因果结构的一种可控操作化形式。

## 4. Boolean Geometry 为什么重要

Boolean Geometry / CSG 的价值不在于 CAD 本身，而在于它可以精确分离两层东西：

1. **Observable surface**：最终可见表面，即模型输入。
2. **Latent constructive causes**：生成该表面的 primitive 和 boolean operation，即评测标签。

核心 insight：

> Boolean geometry lets us ask whether VLMs merely perceive surfaces, or infer the latent causal explanations that make those surfaces intelligible.

中文：

> 布尔几何让我们追问：VLM 究竟只是感知表面，还是能够推断使这些表面变得可解释的潜在因果解释？

## 5. 当前数据生成系统

现在已经不再使用 PCRAR/raven3d 源码，而是重新写了一套自包含的 SDF-based Boolean Geometry 生成系统。

关键代码：

- `/Users/nahida/countv1/src/csg_core.py`
  - 定义 primitive SDF 和 CSG tree。
  - 支持 `sphere / box / cylinder / cone`。
  - 支持 `union / intersection / difference`。

- `/Users/nahida/countv1/src/csg_mesh.py`
  - 使用 SDF 网格零交叉采样点云。
  - 支持 jitter 后投影回表面，减少规则网格纹。

- `/Users/nahida/countv1/src/csg_sampling.py`
  - 点云写出。
  - PLY 支持 `x y z + nx ny nz + RGB`。
  - `sklearn` 已改为可选依赖，没有 sklearn 也能生成。

- `/Users/nahida/countv1/src/csg_render.py`
  - SDF 多视角渲染。
  - 支持 shaded / depth / normal / silhouette。

- `/Users/nahida/countv1/src/generate_boolgeom_dataset.py`
  - 当前主数据生成入口。
  - 只保留三类主 profile：`union / intersection / difference`。

- `/Users/nahida/countv1/tools/render_pointcloud_previews.py`
  - 用于将 `.ply` 渲染成 3D scatter 和多视角 point surface preview。

## 6. 当前三类 Boolean Profile

代码已经清理过，旧的 `visible / amodal / latent / non_identifiable / separated_union` 都删除了。

现在正式只保留：

### 6.1 union

当前 `union` 固定为：

```text
overlapping_union
```

含义：

> 多个 primitive 被并集合成一个整体表面。

概念解释：

> Union merges causes.

中文：

> 并集融合原因。

### 6.2 intersection

当前 subtype：

```text
overlapping_intersection
```

含义：

> 多个 primitive 只保留共同重叠区域，很多原始形状信息被裁剪掉。

概念解释：

> Intersection clips causes.

中文：

> 交集裁剪原因。

### 6.3 difference

当前 subtype：

```text
box_minus_cylinders
```

含义：

> 一个 box 被多个 cylinder cutter 挖掉，cutter 本身不可见，只留下洞或缺口。

概念解释：

> Difference hides causes.

中文：

> 差集隐藏原因。

## 7. 当前可用样例数据

最新干净三类样例目录：

```text
/Users/nahida/countv1/data/boolgeom-preview-3ops-clean/
```

其中包含：

```text
union/
intersection/
difference/
renders/
dataset_index.json
```

样例点云：

```text
/Users/nahida/countv1/data/boolgeom-preview-3ops-clean/union/union_000000.ply
/Users/nahida/countv1/data/boolgeom-preview-3ops-clean/intersection/intersection_000002.ply
/Users/nahida/countv1/data/boolgeom-preview-3ops-clean/difference/difference_000004.ply
```

这些 `.ply` 已经包含：

```text
x y z nx ny nz red green blue
```

## 8. 数据生成命令

推荐后续 scaling 使用：

```bash
python3 src/generate_boolgeom_dataset.py \
  --output data/boolgeom-large \
  --profiles union,intersection,difference \
  --samples-per-profile 1000 \
  --min-count 2 \
  --max-count 10 \
  --n-points 30000 \
  --mesh-resolution 128 \
  --surface-jitter 0.45 \
  --sample-method grid \
  --img-size 256 \
  --render-mode sdf_shaded \
  --seed 42
```

小规模测试：

```bash
python3 src/generate_boolgeom_dataset.py \
  --output data/boolgeom-preview-3ops-clean \
  --profiles union,intersection,difference \
  --samples-per-profile 2 \
  --min-count 3 \
  --max-count 4 \
  --n-points 12000 \
  --mesh-resolution 96 \
  --surface-jitter 0.45 \
  --sample-method grid \
  --img-size 224 \
  --render-mode sdf_shaded \
  --seed 21
```

点云预览命令：

```bash
python3 tools/render_pointcloud_previews.py \
  --dataset data/boolgeom-preview-3ops-clean \
  --samples union/union_000000 intersection/intersection_000002 difference/difference_000004 \
  --out-dir data/boolgeom-preview-3ops-clean/preview_images \
  --img-size 256 \
  --point-size 4
```

## 9. 实验设计

实验目标是细粒度回答：

> 模型失败到底是因为看不清表面、不会数、不会识别布尔操作，还是不能从结果反推潜在原因？

建议正文主实验：

### E1. Latent Causal Counting

问题：

```text
How many primitive causes explain this observation?
```

变量：

```text
boolean_profile: union / intersection / difference
primitive_count: 2-10
input_modality: image / multi-view / point cloud
model_family: VLM / 3D-LLM
```

指标：

```text
Accuracy
MAE
one-off accuracy
prediction bias
```

### E2. Boolean Operation Recognition

问题：

```text
Was this shape generated by union, intersection, or difference?
```

用于判断模型是否理解布尔机制。

### E3. Visible Count vs Latent Count Control

分别问：

```text
How many visible components are there?
How many latent primitive causes are there?
```

观察模型是否被 visible component count 牵引。

### E4. Surface-Cause Gap Scaling

定义：

```text
gap = latent_primitive_count - visible_component_count
```

看：

```text
Accuracy vs gap
MAE vs gap
prediction bias vs gap
```

关键预期：

> gap 越大，模型越容易 collapse 到可见表面。

### E5. 2D VLM vs 3D-LLM

输入设置：

```text
single-view image
multi-view image
point cloud
```

问题：

> 几何输入是否自动带来 latent causal counting 能力？

预期发现：

> 3D 输入可能改善几何感知，但不自动解决 latent causal enumeration。

附录实验：

- Oracle information ladder
- Error taxonomy
- Robustness controls
- Rendering / point density / view angle ablation

## 10. 预期论文发现

希望最终实验能支撑：

1. 模型可以描述最终表面，但不能稳定数出潜在原因实体。
2. 错误不是随机的，而是系统性向 visible surface collapse。
3. `difference` 最难，因为 causal primitives are absent from observation。
4. `intersection` 证明模型难以推理被裁剪掉的生成约束。
5. 3D 输入缓解部分感知问题，但不自动带来 CSG-level causal abstraction。
6. surface-cause gap 越大，模型性能越差。
7. 给 oracle operation type 后仍不能完全解决，说明问题不只是分类操作，而是 latent causal counting。

一句话：

> 几何输入不等于几何推理；表面描述不等于原因计数。

## 11. PPT 状态

之前生成过一版顶会风格 PPT。清理项目时已经删除 `outputs/` 下的构建产物，后续如果需要展示稿，应基于当前论文和实验计划重新生成。

旧版 PPT 共 15 页，讲述：

1. 题目与核心问题
2. 从 surface perception 到 visual abduction
3. 现有评测缺口
4. Boolean Geometry 的因果视觉世界
5. Latent Program / Causal Counting 任务定义
6. 三类 Boolean profiles
7. 数据生成 pipeline
8. Scaling 轴
9. Evaluation ladder
10. 主实验矩阵
11. Surface-cause gap
12. 2D VLM vs 3D-LLM
13. Error taxonomy
14. 预期发现
15. Contributions

## 12. 已安装的新 skills

用户从 `Leey21/awesome-ai-research-writing` 指定了几个写作相关 skills，已经安装到：

```text
/Users/nahida/.codex/skills/
```

包括：

```text
ml-paper-writing
humanizer
docx
doc-coauthoring
canvas-design
```

对应文件：

```text
/Users/nahida/.codex/skills/ml-paper-writing/SKILL.md
/Users/nahida/.codex/skills/humanizer/SKILL.md
/Users/nahida/.codex/skills/docx/SKILL.md
/Users/nahida/.codex/skills/doc-coauthoring/SKILL.md
/Users/nahida/.codex/skills/canvas-design/SKILL.md
```

注意：上一个会话里这些 skill 文件存在，但系统 `Available skills` 列表没有自动显示。新会话需要检查它们是否被自动注入。如果没有，也可以手动读取 `SKILL.md` 按 workflow 使用。

## 13. 下一步建议

新的对话可以从下面几件事继续：

1. **用 ml-paper-writing skill 写 Introduction**
   - 重点对齐 Counting Circuits。
   - 主线是 visible counting → latent causal counting。

2. **完善 Related Work**
   - Counting in VLMs / Counting Circuits
   - Visual reasoning and abduction
   - 3D-LLM and point cloud reasoning
   - CSG / constructive solid geometry / program induction

3. **完善实验代码**
   - 为 `dataset_index.json` 增加更明确的 `surface_cause_gap` 字段。
   - 准备 prompts。
   - 准备 VLM / 3D-LLM evaluation scripts。

4. **扩展数据规模**
   - 先生成一个中等规模 sanity set。
   - 检查三类 profile 的视觉质量和标签分布。

5. **写 paper outline**
   - Abstract
   - Introduction
   - Task formulation
   - Boolean Geometry benchmark
   - Experiments
   - Analysis

## 14. 新对话启动提示词

可以把下面这段直接发给新对话：

```text
请阅读 /Users/nahida/countv1/PROJECT_HANDOFF.md，这是当前 CountV1 / Boolean Geometry Visual Abduction 项目的完整交接文档。我们现在的论文主线是：受 Counting Circuits 启发，从 counting 视角出发，将 visible object counting 扩展到 latent causal counting，用 Boolean Geometry 构建可控测试场，评估 VLM/3D-LLM 是否能从 surface evidence 推断 latent causal entities。请先理解这个文档，然后继续帮我写论文或完善实验。
```

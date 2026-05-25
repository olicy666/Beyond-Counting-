# 相近论文中文精读手册：CSG Latent Primitive Counting / VLM Counting / 3D-LLM / 可解释性

> 目标：不是做普通摘要，而是站在顶级会议审稿与领域前沿研究者视角，挖掘每篇论文对领域发展的真实增量，并把它们转化为 CountV1 / Bool3D-Count 论文改造方案。

本文档重点关注四个交叉方向：

1. **VLM 计数与数量幻觉**：模型是否能数可见物体。
2. **机制可解释性**：模型内部是否存在 counting circuit / numerical representation。
3. **3D-LLM / point-cloud LLM**：点云或 3D 表示是否能改善计数。
4. **CSG / CAD / primitive assembly**：从最终几何表面恢复生成程序结构。

---

## 0. 总体判断：这个领域真正的空白在哪里

从前沿研究者视角看，当前文献已经证明三件事：

- **VLM 在 2D 可见物体计数上并不稳**，尤其在组合形状、遮挡、多类别混合、prompt 干扰时会退化。
- **计数不是简单输出数字**，而是涉及视觉 grounding、跨模态路由、内部 numerical representation、attention heads 与 language prior 的竞争。
- **CSG / CAD primitive recovery 是一个结构化 3D program induction 问题**，专门的 CSG parser 可以学习 primitive assembly，但通用 VLM / 3D-LLM 是否具备这种能力仍未被系统研究。

因此 CountV1 最有价值的定位不是：

> VLMs cannot count.

而是：

> **当前 2D VLM 与 3D-LLM 的计数能力主要依赖可见实例边界；当计数目标变成 CSG 布尔生成程序中的 latent primitives 时，模型必须从表面观测反推生成结构，这暴露了 visible counting 与 latent program inference 之间的能力断层。**

这句话是你整篇论文的骨架。

---

# Part I. VLM Counting 与 Counting Mechanisms

## 1. Counting Circuits: Mechanistic Interpretability of Visual Reasoning in Large Vision-Language Models

来源：https://arxiv.org/abs/2603.18523

### 1.1 前沿视角下的领域增量判断

这篇论文的核心增量不是“发现 VLM 计数差”，而是把 **behavioral benchmark -> circuit discovery -> intervention / fine-tuning** 做成了闭环。它把 counting 从一个小 benchmark 提升成了一个能解释更广泛视觉推理能力的基础机制。

我认为它对领域的真正推进有三点：

- 它把 **counting** 从 accuracy table 变成了 **mechanistic object**：可以定位、patch、解码、干预。
- 它提出 **Visual Activation Patching** 和 **HeadLens**，让 VLM 内部的视觉计数路径可以被拆开分析。
- 它证明增强 counting circuit 可能迁移到 general visual reasoning，这让 counting 不再只是“小任务”，而是视觉推理能力的底层构件。

对 CountV1 来说，这篇论文既是灵感来源，也是你必须超越的对象。你不能只复制它的方法，而要回答一个更难的问题：

> **visible-object counting circuits 能不能迁移到 CSG latent primitive counting？**

### 1.2 论文结构拆解

#### Abstract

摘要强调了四个关键信息：

- counting 是 LVLM reasoning 的基础测试。
- 模型表现出类似人类的 numerosity behavior：小数量精确，大数量噪声估计。
- 提出 **Visual Activation Patching** 和 **HeadLens**。
- 通过 counting-specific fine-tuning 提升 OOD counting 与 general visual reasoning。

重要词句：

- **"Counting serves as a simple but powerful test"**：说明 counting 虽简单，但能暴露 reasoning 的核心缺陷。
- **"structured counting circuit"**：说明计数不是随机行为，而是有内部结构。
- **"shared across a variety of visual reasoning tasks"**：这是它的野心所在，counting circuit 可能支撑更广泛推理。

对你论文的启发：

- 你的摘要也要避免只写“模型准确率低”。应该写成：**CSG latent primitive counting reveals a boundary of visible counting circuits**。

#### Introduction

Introduction 的逻辑是：

1. 人类计数有 subitizing 与 estimation 两种行为模式。
2. LVLM 已经能做复杂视觉任务，但简单计数仍失败。
3. 这引出问题：模型内部有没有 counting mechanism？
4. 为回答这个问题，作者构造 controlled benchmarks，并进行 mechanistic analysis。

为什么要这么写：

- 先把 counting 放到 cognitive science 语境里，避免显得任务太小。
- 再用 LVLM 的强能力和计数失败形成反差，制造研究动机。
- 最后引出机制分析，而不是只做 benchmark。

你可以照这个叙事方式，但把 cognitive contrast 改成 geometry/program contrast：

> 人类看到 CSG 形状时可以区分“可见表面”和“生成结构”，但 VLM/3D-LLM 是否能从表面反推 latent primitive count 仍未知。

#### Problem Formulation

该文将 counting 视为从图像和文本 prompt 到数字答案的映射，同时关注模型内部 hidden states / attention heads 对答案的因果贡献。

对你来说，problem formulation 要更强：

- 输入不止 image，还包括 multi-view image、point cloud、oracle CSG program。
- 输出不止 visible count，而是 **latent primitive count**。
- 还应定义 **visible component count** 与 **recoverable primitive count**，避免 reviewer 说任务不可识别。

### 1.3 总 pipeline 框架图解读

该文 Figure 1 是总贡献图，核心 pipeline 可以概括为：

```text
Controlled counting images / real images
        ↓
LVLM forward pass
        ↓
Behavioral analysis
        ↓
Visual Activation Patching + HeadLens
        ↓
Counting circuit discovery
        ↓
Counting-specific intervention / fine-tuning
        ↓
OOD counting + general reasoning improvement
```

这个 pipeline 的关键不是工具多，而是每一步都有因果关系：

- 行为失败说明有问题。
- patching 定位问题在哪里。
- HeadLens 解释哪些 attention heads 承担功能。
- intervention 证明这些机制不是事后解释，而是可以改模型表现。

对 CountV1 的改造建议：

```text
CSG tree generation
        ↓
multi-view render / point cloud / oracle program
        ↓
2D VLM + 3D-LLM + supervised 3D baselines
        ↓
behavioral decomposition
        ↓
visible count vs latent count vs recoverable count
        ↓
activation patching / probing / point attribution
        ↓
CSG latent primitive failure mechanism
        ↓
oracle structure / masks / depth / CSG-aware intervention
```

你的 pipeline 必须比原文多出 **3D input track** 和 **latent program identifiability track**。

### 1.4 公式与方法讲解

#### Visual Activation Patching

该文的核心思想是：构造 clean input 与 corrupted input，在某一层替换 hidden activation，观察输出是否恢复正确。

可以抽象成：

```text
h_l^patched = (1 - m) * h_l^corrupt + m * h_l^clean
```

其中：

- `h_l^clean`：正确计数样本在第 `l` 层的激活。
- `h_l^corrupt`：错误计数样本在第 `l` 层的激活。
- `m`：patch mask，可以选择 token、layer、head 或 region。

为什么要这么做：

- 普通相关性分析只能说明某层“看起来有关”。
- patching 是因果干预：如果替换某层后答案变正确，说明该层携带了恢复任务所需的信息。

对 CountV1 的用法：

- clean/corrupt pair 不应只按 correct/wrong 划分。
- 应该构造以下 pair：
  - visible-identifiable vs boolean-hidden；
  - same visible surface but different latent count；
  - same latent count but different visible complexity；
  - multi-view correct vs point-cloud correct。

这样才能回答：模型到底编码的是 **visible surface complexity** 还是 **latent primitive count**。

#### HeadLens

HeadLens 的思想是把单个 attention head 的输出投影到 vocabulary / answer space，看它倾向支持哪个数字或视觉 reasoning token。

为什么要这么做：

- attention heatmap 只告诉你“看哪里”，不告诉你这个 head 对最终答案贡献什么。
- HeadLens 试图把 head-level representation 解释成语义或答案倾向。

对你来说，HeadLens 应该改造成：

- 数字答案 HeadLens：head 是否支持 `1..10`。
- latent-vs-visible HeadLens：head 的输出更接近 latent count 还是 visible count。
- cross-modal HeadLens：image tokens / point tokens 是否被传递到数字 token。

### 1.5 重要实验信息

该文评估 synthetic counting、real-world counting、OOD counting、general visual reasoning。

关键发现：

- LVLM 小数量更好，大数量更差，呈现类似人类数量感的模式。
- 某些 attention heads 对 counting 重要。
- counting-specific fine-tuning 不只提升 counting，还提升部分 general reasoning。

对你论文的挑战：

- 你必须证明 CSG 不是简单“数量大所以难”。
- 要分解 tree depth、visibility、operation type。
- 如果可能，要证明在 visible subset 上模型仍失败，才有说服力。

### 1.6 对 CountV1 的直接借鉴

你应该借鉴：

- controlled benchmark 设计；
- clean/corrupt patching；
- head-level decomposition；
- intervention closure。

但你必须新增：

- **latent count / visible count 区分**；
- **2D VLM vs 3D-LLM 对比**；
- **CSG identifiability taxonomy**；
- **oracle CSG program track**；
- **point-cloud surface 是否足以恢复 latent primitives 的分析**。

---

## 2. Counting to Four is still a Chore for VLMs

来源：https://arxiv.org/abs/2604.10039

### 2.1 前沿视角下的领域增量判断

这篇论文的价值在于，它把 VLM counting failure 的原因从“视觉看不清”推进到 **视觉证据在跨模态 pipeline 中被削弱或未被充分使用**。

它的重要增量是：

- 构造 **COUNTINGTRICKS**，用简单 shape-based cases 暴露 VLM 在 patchification layout 和 adversarial prompts 下的脆弱性。
- 通过 attention analysis 和 component-wise probing 发现：**count-relevant visual evidence 在 modality projection stage 最强，但在 language layers 中退化**。
- 提出 **Modality Attention Share (MAS)**，强制生成时保留最低视觉注意力预算。

这对你的 CountV1 非常关键，因为你的论文里也有“vision-language interface failure”的说法。你需要用这篇文献作为理论支撑，但进一步说：

> 在 CSG 中，问题不只是视觉证据被 language prior 稀释，而是被计数的 latent primitives 可能本来就不对应稳定可见证据。

### 2.2 论文结构拆解

#### Abstract

摘要的关键逻辑：

- VLM 在复杂任务上强，但在 counting 这种 grounding skill 上弱。
- 现有评测大多只看最终答案，不知道失败发生在哪里。
- 作者构造 controlled evaluation suite，并做 behavioral + mechanistic analysis。
- 发现 visual evidence 在 modality projection 强，后续 language layers 中弱化。
- MAS 作为轻量干预，鼓励 answer generation 时保留视觉注意力。

重要词句：

- **"simple grounding skills such as object counting"**
- **"where these failures arise inside the model"**
- **"underuse of visual evidence during language-stage reasoning"**

这几个短语可以直接启发你的写法：

- **CSG primitive counting is not only a grounding skill, but a latent structure inference skill.**
- **Failures may arise from both insufficient visual evidence and underuse of 3D/visual evidence.**

#### Introduction

Introduction 通过一个反差建立动机：

- VLM 能做 caption、VQA、instruction following。
- 但简单 counting 仍错。
- 文本 prompt 甚至会诱导错误，说明模型被 language prior 干扰。

你可以把这个反差升级为：

- 3D-LLM 能做 3D caption / QA。
- 但能否从 point cloud surface 恢复 latent CSG primitive count？
- 这不仅是 perception，而是 inverse generative modeling。

### 2.3 总 pipeline 框架图解读

该文 Figure 1 传达的核心 pipeline 是：

```text
Simple counting image
        ↓
VLM vision encoder
        ↓
modality projector
        ↓
language model layers
        ↓
answer generation
```

诊断重点：

- 视觉阶段确实可能编码 count evidence。
- 但生成答案时模型可能转向 textual priors。
- MAS 通过约束 visual attention share，试图让模型在生成数字时仍看视觉 tokens。

为什么要这么做：

- 如果只改 prompt，不能保证模型真的使用视觉信息。
- MAS 是对跨模态路由的干预，而不是对最终答案的后处理。

对 CountV1 的启发：

你的框架应同时诊断：

- image tokens 是否携带 visible count；
- point tokens 是否携带 surface complexity；
- language layers 是否把它们压成数字 prior；
- oracle CSG tokens 是否能让语言模型正确计数。

### 2.4 公式与方法讲解

#### Component-wise probing

核心思想：在不同组件输出上训练 probe，预测 count。

可以抽象为：

```text
count_hat_l = probe(h_l)
```

如果某阶段 probe 准确率高，说明该阶段 representation 含有 count 信息。

为什么要这么做：

- 最终答案错不代表中间没有信息。
- probe 可以判断信息是“没被编码”还是“被编码但没被使用”。

对 CountV1：

你应该分别 probe：

- vision encoder / point encoder；
- modality projector；
- LLM early/mid/late layers；
- final answer token。

并设置三个 label：

- latent primitive count；
- visible component count；
- recoverable primitive count。

这样能证明模型到底学到了哪个 count。

#### MAS: Modality Attention Share

MAS 的思想是要求生成答案时对视觉 tokens 的注意力占比不要低于某个预算。

抽象表示：

```text
visual_attention_share = attention_to_visual_tokens / attention_to_all_tokens
```

干预目标：

```text
visual_attention_share >= tau
```

为什么要这么做：

- counting 必须依赖视觉证据。
- 如果模型生成数字时主要看文本 prompt 或先验，就容易 hallucinate。

对 CountV1：

MAS 可以作为一个 intervention baseline，但你需要预测它可能只对 visible subset 有效：

- 对 visible / recoverable primitives：MAS 可能提升。
- 对 boolean-hidden / non-identifiable primitives：MAS 不一定提升，因为视觉证据本身不足。

这会帮你把任务分层讲清楚。

---

## 3. Your Vision-Language Model Can't Even Count to 20: Exposing the Failures of VLMs in Compositional Counting

来源：https://arxiv.org/abs/2510.04401

### 3.1 前沿视角下的领域增量判断

这篇论文的增量在于用极简几何图形证明：VLM 的计数失败不是因为自然图像太复杂，而是在 **compositional counting** 上已经暴露。

它对 CountV1 的意义非常直接：

- 它研究 **2D visible compositional counting**。
- 你的工作可以自然推进到 **3D latent compositional counting**。

换句话说，它证明“组合”会让计数变难；你要证明“布尔组合导致可见表面与 latent program 解耦”，这是更深一层。

### 3.2 论文结构拆解

#### Abstract

摘要主要信息：

- VLM 在复杂任务表现强，但 counting 是否可靠仍是问题。
- 提出 **VLMCountBench**。
- 使用最小化设置：triangles、circles、squares 等基础几何图形。
- 控制 color、size、prompt refinement。
- 结论：单一 shape type 时较可靠，多 shape type 组合时明显失败。

重要词句：

- **"minimalist setting"**
- **"strict independent variable control"**
- **"compositional counting"**

这些是你数据集设计要学习的地方。CSG 数据集也必须有严格变量控制：

- count；
- operation；
- tree depth；
- primitive type；
- visibility ratio；
- viewpoint；
- rendering style。

#### Benchmark

该文 benchmark 的核心是控制变量：

```text
object type count: level 1 / level 2 / level 3 ...
quantity: 1-20
visual perturbation: color / size
prompt: base / refined
```

为什么要这么做：

- 如果自然图像中模型失败，可能是遮挡、背景、语义混淆。
- 极简图形可以排除这些因素，直接测试计数本身。

对 CountV1：

你也要构造“极简 CSG”版本：

- 单一 primitive type；
- 只用 Union；
- 无遮挡 / 高可见；
- fixed camera；
- fixed size。

然后逐步加难：

- 多 primitive type；
- Difference / Intersection；
- nested tree；
- small hidden primitive；
- ambiguous equivalent surfaces。

这会让论文从“模型失败”变成“难度因素可解释地导致失败”。

### 3.3 总 pipeline 框架图解读

该文 Figure 1 主要展示 benchmark 设计：

```text
Choose object types
        ↓
Sample counts
        ↓
Render simple 2D image
        ↓
Ask VLM to count each type / total
        ↓
Compute accuracy and relative error
```

核心不是模型结构，而是 **independent variable control**。

对 CountV1 的 pipeline 转化：

```text
Sample CSG tree variables
        ↓
Generate 3D boolean shape
        ↓
Render multi-view / sample point cloud
        ↓
Ask 2D VLM / 3D-LLM latent primitive count
        ↓
Compare with latent / visible / recoverable counts
        ↓
Analyze by operation, depth, visibility
```

### 3.4 公式与指标讲解

该文使用 accuracy 与 relative error。

常见形式：

```text
Accuracy = 1[pred = gt]
Relative Error = |pred - gt| / gt
```

为什么要用 relative error：

- count range 到 20，绝对误差在小 count 和大 count 上意义不同。
- relative error 能衡量比例偏差。

对 CountV1：

建议指标包括：

- exact ACC；
- MAE；
- relative error；
- off-by-one；
- dominant prediction rate；
- prediction entropy；
- correlation with latent count；
- correlation with visible component count；
- correlation with surface complexity。

### 3.5 对 CountV1 的直接启发

这篇论文给你的最大启发是：

> 不要直接从复杂 CSG 开始。要设计一个从 2D visible composition 到 3D latent composition 的难度阶梯。

你可以在论文中设置：

1. 2D geometric counting sanity check。
2. 3D separated primitives counting。
3. 3D Union counting。
4. 3D Difference / Intersection counting。
5. Same-surface different-program counting。

这样你的 benchmark 会非常有说服力。

---

## 4. CountScope: Understanding Counting Mechanisms in Large Language and Vision-Language Models

来源：https://arxiv.org/abs/2511.17699

### 4.1 前沿视角下的领域增量判断

CountScope 的重要性在于：它不把 counting 当成最终答案，而是研究 **数字信息如何在 token / region / layer 中被逐步表示和更新**。

它的领域增量可以概括为：

- 证明 individual tokens 或 visual features 可以编码 latent positional count。
- 发现 numerical representation 呈现 layerwise emergence。
- 提出 internal counter mechanism：计数信息随 item 更新，并主要存储在 final token 或 region 中。
- 在 LVLM 中，数值信息也可以出现在 visual embeddings 中，并受 foreground/background 空间组合影响。

这对 CountV1 的启发是：

> 你不能只问模型输出几个 primitive；你要问 latent primitive count 在点云 tokens、image tokens、language tokens 中是否逐层出现。

### 4.2 论文结构拆解

#### Abstract

摘要强调：

- counting 是 LLM / LVLM 基础能力。
- 使用 repeated textual and visual items 做 controlled experiments。
- 使用 behavioral、observational、causal mediation analyses。
- 设计 CountScope 工具。
- 发现 counting 是结构化、逐层出现的过程。

重要词句：

- **"latent positional count information"**
- **"progressive emergence of numerical representations"**
- **"internal counter mechanism"**
- **"structural cues such as separators"**

这些词对你尤其重要。CSG 中也有 structural cues：

- tree depth；
- operation symbol；
- primitive boundaries；
- surface discontinuities；
- point cloud connected components。

你可以问：3D-LLM 是不是利用了这些 cues，还是只用表面复杂度 prior？

#### Introduction

Introduction 的逻辑是：

- counting 支撑 reasoning、perception、symbolic understanding。
- 过去研究主要看行为结果。
- 机制层面仍缺乏理解。
- 因此需要工具分析模型如何表示 count。

你的 introduction 可以借鉴：

> Prior work asks whether models count correctly; we ask what they are counting internally: visible components, recoverable primitives, or latent CSG leaves.

### 4.3 CountScope pipeline 解读

CountScope 的 pipeline 可以概括为：

```text
Construct controlled text / visual counting inputs
        ↓
Run LLM / LVLM
        ↓
Extract token / region / layer representations
        ↓
Probe numerical information
        ↓
Causal mediation / representation transfer
        ↓
Identify internal counter mechanism
```

为什么要这么做：

- behavioral accuracy 无法区分“不会数”和“会数但输出错”。
- representation probing 可以看 count 是否存在。
- causal mediation 可以看 count representation 是否真正影响输出。

对 CountV1：

你的 CountScope-like pipeline 应该是：

```text
CSG sample with labels:
latent_count, visible_count, recoverable_count
        ↓
2D VLM / 3D-LLM forward pass
        ↓
extract image/point/language hidden states
        ↓
probe three count labels separately
        ↓
causal patching between labels
        ↓
decide which count the model internally tracks
```

### 4.4 公式与机制讲解

#### Probing numerical representations

典型形式：

```text
y_hat = f_probe(h_l)
```

其中 `h_l` 是第 `l` 层 representation，`y` 是 count label。

关键不是 probe 准确率本身，而是比较：

- lower layer vs higher layer；
- image/point tokens vs answer token；
- latent count probe vs visible count probe。

如果 visible count probe 高、latent count probe 低，就支持你的核心结论：

> 模型编码的是可见表面统计，而非 CSG latent program。

#### Causal mediation

核心思想：

```text
Input -> representation -> output
```

如果改变 representation 中的 count information 能改变输出，就说明该 representation 是 causal mediator。

对 CountV1：

你可以设计：

- patch visible-count representation，看输出是否跟 visible count 走；
- patch latent-count representation，看是否能恢复 leaf count；
- patch CSG oracle text tokens，看 language model 是否具备 symbolic counting ability。

### 4.5 对 CountV1 的直接启发

CountScope 给你一个非常重要的论文问题：

> What count is internally represented by VLMs and 3D-LLMs when observing CSG boolean geometry?

你应该把实验目标从“模型预测错”升级为：

- 模型有没有 latent count representation？
- latent count representation 在哪个 modality 中出现？
- 它是否被传到 final answer token？
- 它是否被 language prior 覆盖？
- 3D input 是否比 2D multi-view 更能编码 latent count？

---

## 5. CAPTURe: Evaluating Spatial Reasoning in VLMs via Occluded Object Counting

来源：https://arxiv.org/abs/2504.15485

### 5.1 前沿视角下的领域增量判断

CAPTURe 把 counting 从 visible objects 推向 **occluded / amodal objects**。这是连接普通图像计数与 CSG latent counting 的桥梁。

它的领域增量是：

- 不再只问“图里看得见几个”，而是问模型能否根据遮挡关系推断不可见对象。
- 通过提供 object locations 等信息测试模型到底缺 grounding 还是缺 counting。
- 说明 VLM 在空间补全和计数结合的任务上仍弱。

对 CountV1：

CSG Difference / Union 可以看成比遮挡更极端的情况：

- 遮挡中 hidden object 往往仍可通过上下文推断。
- CSG 中 hidden primitive 可能被 boolean operation 完全消除，甚至没有唯一视觉证据。

所以你应该提出任务谱系：

```text
visible object counting
        ↓
amodal / occluded object counting
        ↓
latent CSG primitive counting
        ↓
non-identifiable program counting
```

### 5.2 论文结构与方法

CAPTURe 的基本 pipeline：

```text
Construct occluded counting scenes
        ↓
Ask VLM to count objects
        ↓
Optionally provide object location hints
        ↓
Evaluate counting under occlusion
        ↓
Analyze whether grounding helps
```

为什么要提供 location hints：

- 如果 hints 后性能大幅提升，说明模型主要缺 object localization / grounding。
- 如果 hints 后仍差，说明还缺数量聚合或推理。

对 CountV1：

你应该做类似 oracle intervention：

- image only；
- image + view labels；
- image + depth；
- image + visible primitive masks；
- image + primitive boxes；
- image + operation type；
- image + full CSG tree。

这样能定位失败是：

- 可见实例定位失败；
- 多视角融合失败；
- CSG 结构恢复失败；
- 语言侧数叶子失败。

### 5.3 对 CountV1 的直接启发

你的实验应该明确说：

- 在 visible subset 上，模型应该接近普通 counting。
- 在 amodal subset 上，模型需要跨视角/空间补全。
- 在 latent subset 上，模型需要 inverse CSG。
- 在 non-identifiable subset 上，任何 image/point-cloud-only 模型都有理论上限。

这会让你的 benchmark 更公平，也更难被审稿人攻击。

---

## 6. GroundCount: Grounding VLMs with Object Detection for Mitigating Counting Hallucinations

来源：https://arxiv.org/abs/2603.10978

### 6.1 前沿视角下的领域增量判断

GroundCount 的关键增量是把 VLM counting hallucination 归因到 grounding 不足，并用 detector 提供显式对象位置来缓解。

它代表了一种思路：

> 如果计数对象是可检测的，那么 external grounding 可以帮助 VLM 数得更准。

对 CountV1 来说，这篇论文非常适合作为反衬：

> CSG latent primitives 并不总是可检测对象。普通 object detector / connected component grounding 对 latent program count 不够。

### 6.2 Pipeline 解读

GroundCount pipeline 可以抽象为：

```text
Input image
        ↓
Object detector / grounding module
        ↓
Detected boxes or object locations
        ↓
Augmented prompt to VLM
        ↓
Counting answer
```

为什么要这么做：

- VLM 常把数字答案建立在语言先验上。
- detector 提供外部对象实例证据。
- 显式 boxes/locations 让模型更难忽略视觉 grounding。

### 6.3 对 CountV1 的启发

你应该设计 CSG 版 GroundCount：

```text
CSG render / point cloud
        ↓
oracle primitive masks or visible surface segments
        ↓
VLM / 3D-LLM counting
```

但要强调：

- visible masks 只覆盖可见 surface；
- latent primitives 可能没有可见 mask；
- full CSG tree oracle 才是 latent count upper bound。

因此你可以得到一个很有力的结论：

> Grounding helps when the counted entities correspond to visible instances; it is insufficient when the count belongs to hidden generative structure.

---

## 7. Teaching CLIP to Count to Ten

来源：https://arxiv.org/abs/2302.12066

### 7.1 前沿视角下的领域增量判断

这篇论文的重要性在于较早系统指出 CLIP-style image-text models 对数量概念不敏感，并尝试用 counting-aware contrastive learning 修复。

它的领域增量：

- 证明 image-text pretraining 不自动学会数量。
- 提出 CountBench 之类的评测思路。
- 用专门的 count-focused training 改善数量敏感性。

对 CountV1：

它说明通用多模态预训练缺少数量监督。你可以进一步问：

> 即便加入数量监督，模型学到的是 visible count 还是 latent program count？

### 7.2 方法与公式

CLIP 类模型核心是 image-text contrastive learning：

```text
sim(image_embedding, text_embedding)
```

训练目标鼓励正确 image-text pair 相似度高，错误 pair 相似度低。

counting-aware 训练通常会构造 hard negatives：

```text
"three apples" vs "four apples"
```

为什么要这么做：

- 普通 caption negative 可能语义差异很大，模型不用学数字也能区分。
- count hard negatives 强迫模型关注 number token。

对 CountV1：

你可以构造 CSG hard negatives：

- 同一个 render，文本 count 不同。
- 相似 render，latent count 不同。
- 同一 visible count，latent count 不同。

这可用于 fine-tuning 或 representation probing。

---

## 8. TallyQA: Answering Complex Counting Questions

来源：https://arxiv.org/abs/1810.12440

### 8.1 前沿视角下的领域增量判断

TallyQA 是较早强调 counting VQA 不只是 object detection 的数据集。它把 counting question 分成 simple / complex，推动了“复杂问题下计数”的研究。

对 CountV1：

- 它提供历史背景：视觉计数一直不是简单分类。
- 但它仍在 natural image / visible object counting 范式内。

你可以在 related work 中写：

> Earlier VQA counting datasets emphasize complex linguistic and visual conditions, but the counted entities remain visible semantic instances. Bool3D-Count instead counts latent geometric primitives in a constructive program.

---

# Part II. 3D-LLM / Point-Cloud LLM

## 9. 3D-LLM: Injecting the 3D World into Large Language Models

来源：https://arxiv.org/abs/2307.12981

### 9.1 前沿视角下的领域增量判断

3D-LLM 的关键贡献是提出把 3D scene representation 注入 LLM，让语言模型能参与 3D 场景理解和 embodied reasoning。

对你的工作，它不是简单背景，而是评测对象类别的代表：

> 如果 3D-LLM 接收完整点云或 3D features 仍不能数 CSG latent primitives，那么失败不只是 2D projection loss。

### 9.2 Pipeline 解读

3D-LLM 的通用 pipeline 可以概括为：

```text
3D scene / point cloud / multi-view features
        ↓
3D encoder
        ↓
alignment module / projection
        ↓
LLM
        ↓
3D QA / caption / reasoning answer
```

为什么要这么做：

- LLM 本身没有 3D perception。
- 3D encoder 提供空间表征。
- projector 把 3D features 对齐到 language embedding space。

对 CountV1：

你应该把 3D-LLM 放入 **3D-Surface Track**：

```text
CSG point cloud
        ↓
3D encoder
        ↓
LLM
        ↓
latent primitive count
```

关键分析：

- 3D-LLM 是否比 multi-view VLM 更好？
- 它预测更接近 latent count 还是 visible surface complexity？
- point cloud 完整表面是否足以恢复被 boolean 隐藏的 primitive？

---

## 10. PointLLM: Empowering Large Language Models to Understand Point Clouds

来源：https://arxiv.org/abs/2308.16911

### 10.1 前沿视角下的领域增量判断

PointLLM 的价值在于把点云 object understanding 接到 LLM instruction following 上，是 point-cloud LLM 的代表工作。

它对 CountV1 的意义：

- 它可作为最直接的 3D-LLM baseline。
- 但它主要关注 3D object recognition / captioning，而不是 latent CSG program inference。

### 10.2 Pipeline 解读

典型流程：

```text
colored point cloud
        ↓
point cloud encoder
        ↓
projection / adapter
        ↓
LLM
        ↓
text response
```

为什么要这么做：

- 点云不是 LLM 的原生输入。
- 需要 point encoder 把无序点集压成 token/feature。
- adapter 把 3D feature 映射到 LLM token space。

对 CountV1：

你要注意 point-cloud LLM 的输入协议：

- 点数固定，例如 8192 / 16384。
- 坐标归一化。
- 是否给 RGB / normals。
- prompt 中明确问 **original CSG tree leaf primitives**，而不是 visible components。

建议 prompt：

```text
This point cloud is generated from a Constructive Solid Geometry expression.
How many primitive solids were used as leaf nodes in the original CSG tree?
Answer with only one integer.
```

同时设置 visible prompt：

```text
How many visually distinguishable components are present on the final 3D shape?
Answer with only one integer.
```

这两个 prompt 的对比能揭示模型到底理解哪个 count。

---

## 11. ShapeLLM: Universal 3D Object Understanding for Embodied Interaction

来源：https://arxiv.org/abs/2402.17766

### 11.1 前沿视角下的领域增量判断

ShapeLLM 的价值是把 3D object-level understanding 进一步 instruction 化，强调 embodied interaction 场景中的 3D object reasoning。

对 CountV1：

- 它可以作为 3D object-level LLM baseline。
- 但其 benchmark 通常关注 object semantics、affordance、caption，不是 CSG program structure。

### 11.2 对 CountV1 的启发

如果 ShapeLLM / PointLLM 在普通 3D object QA 表现强，但在 CSG latent primitive counting 上弱，你可以写：

> Strong 3D semantic understanding does not imply latent constructive-structure inference.

这是论文的重要 punchline。

---

# Part III. CSG / CAD / Primitive Assembly

## 12. CSGNet: Neural Shape Parser for Constructive Solid Geometry

来源：https://arxiv.org/abs/1712.08290

### 12.1 前沿视角下的领域增量判断

CSGNet 是神经 CSG parsing 的经典工作。它把 2D/3D shape 到 CSG program 的问题视为 **visual program synthesis**。

对 CountV1 来说，它证明：

- CSG structure recovery 不是 trivial counting。
- 专门模型需要被训练来生成 CSG programs。
- 通用 VLM/3D-LLM 如果没有这类训练，很可能只看到表面，不会恢复 program。

### 12.2 Pipeline 解读

CSGNet 的总体 pipeline：

```text
input shape image / voxel
        ↓
CNN encoder
        ↓
RNN program decoder
        ↓
CSG command sequence
        ↓
CSG executor
        ↓
reconstructed shape
        ↓
compare with target shape
```

为什么要这样设计：

- CSG 是程序化表示，不能只输出类别。
- decoder 需要生成操作序列。
- executor 把程序变成 shape，用于监督或 reward。

对 CountV1：

你的任务更轻量：

```text
input shape observation
        ↓
model
        ↓
leaf count
```

但如果 leaf count 都做不好，说明模型没有隐式恢复 CSG program 的粗粒度结构。

### 12.3 公式与训练思想

CSGNet 这类方法通常涉及：

- program likelihood：模型生成正确 CSG command sequence 的概率。
- reconstruction reward/loss：执行 program 后 shape 与目标 shape 的相似度。

抽象形式：

```text
program_hat = decoder(encoder(shape))
shape_hat = executor(program_hat)
loss = distance(shape_hat, shape_target)
```

为什么要加 executor：

- CSG program 的好坏最终取决于生成 shape 是否正确。
- 直接监督 program 很难，因为同一 shape 可能有多个等价 program。

这点对你尤其关键：

> **同一最终形状可能对应多个 CSG programs 和不同 leaf counts。**

因此你的 benchmark 必须处理 identifiability。

---

## 13. CSG-Stump: A Learning Friendly CSG-Like Representation for Interpretable Shape Parsing

来源：https://arxiv.org/abs/2108.11305

### 13.1 前沿视角下的领域增量判断

CSG-Stump 的重要增量是降低 CSG tree 学习难度。传统 CSG tree 结构离散、组合爆炸，不利于神经网络训练；CSG-Stump 用更固定、学习友好的结构表达 primitive composition。

对 CountV1：

- 它可以作为 CSG-aware baseline 的参考。
- 它说明 point cloud -> primitive/operation structure 是可学习的，但需要专门归纳偏置。

### 13.2 Pipeline 解读

典型流程：

```text
point cloud
        ↓
primitive parameter prediction
        ↓
complement / intersection / union style composition
        ↓
reconstructed occupancy / shape
        ↓
interpretable primitive assembly
```

为什么要这么做：

- 直接搜索任意 CSG tree 非常难。
- 固定层级结构更适合 differentiable learning。
- primitive assembly 仍保持一定可解释性。

对 CountV1：

你可以把它作为 upper baseline：

> CSG-aware models with explicit primitive assembly should outperform general 3D-LLMs on latent primitive count.

如果不是，也很有趣，需要解释。

---

## 14. CAPRI-Net: Learning Compact CAD Shapes with Adaptive Primitive Assembly

来源：https://arxiv.org/abs/2104.05652

### 14.1 前沿视角下的领域增量判断

CAPRI-Net 的核心增量是学习 compact CAD shape representation：用 primitives 和 boolean-like operations 组合出 CAD 形状。

这与 CountV1 的关系：

- 它说明 CAD/CSG 的理解需要 primitive-level assembly。
- 你的任务可以看作评估通用模型是否具备这种 assembly awareness。

### 14.2 Pipeline 解读

抽象 pipeline：

```text
point cloud / voxel input
        ↓
predict primitive surfaces / parameters
        ↓
assemble primitives with operations
        ↓
implicit shape reconstruction
        ↓
compact interpretable CAD representation
```

为什么要这样：

- CAD shape 常由少量规则 primitives 组成。
- primitive assembly 比纯 mesh/voxel 表示更 compact、更可解释。
- 对 sharp edges 和 mechanical structures 更友好。

对 CountV1：

你应该在 related work 中明确区别：

- CAPRI-Net / CSGNet：显式训练恢复 program/assembly。
- CountV1：评测通用 2D/3D 多模态大模型是否隐式恢复 **leaf count**。

---

# Part IV. VLM / Point-Cloud 可解释性方法

## 15. Towards Vision-Language Mechanistic Interpretability: A Causal Tracing Tool for BLIP

来源：https://arxiv.org/abs/2308.14179

### 15.1 前沿视角下的领域增量判断

这篇论文把 causal tracing 从纯 LLM 扩展到 BLIP 这类 vision-language model，是 VLM 机制解释的重要早期工作。

对 CountV1：

- 它提供方法论背书：VLM 内部的视觉-语言路由可以做因果追踪。
- 你可以借鉴 clean/corrupt pair、layer intervention、output probability recovery。

### 15.2 Pipeline 解读

```text
clean image-text input
corrupted image-text input
        ↓
run model and record activations
        ↓
patch selected activations
        ↓
measure answer recovery
        ↓
locate causal components
```

为什么要这样：

- VLM 的错误可能来自视觉 encoder、cross-modal module、language decoder。
- causal tracing 能定位哪个阶段的表示对输出负责。

对 CountV1：

你应扩展到：

- image activation patching；
- point activation patching；
- CSG oracle text patching；
- visible-count vs latent-count patching。

---

## 16. Towards Best Practices of Activation Patching

来源：https://arxiv.org/abs/2309.16042

### 16.1 前沿视角下的领域增量判断

这篇论文提醒大家：activation patching 不是随便替换 hidden state 就能得出强结论。patch metric、clean/corrupt 构造、分布外激活、归因解释都要谨慎。

对 CountV1：

你现在如果只做简单 VAP，很容易被 reviewer 质疑。必须规范：

- clean/corrupt pair 如何选；
- patch metric 是 logit diff、answer probability 还是 count recovery；
- 是否 bootstrap；
- 是否跨样本平均；
- 是否做 negative controls。

### 16.2 对 CountV1 的方法规范

建议写：

```text
Metric = logit(predicted_correct_count) - logit(dominant_wrong_count)
```

或者：

```text
Recovery = (patched_score - corrupted_score) / (clean_score - corrupted_score)
```

为什么要归一化 recovery：

- 不同样本 clean/corrupt gap 不同。
- 归一化后可以比较 layer/head 的因果效果。

CountV1 必须加入：

- random patch control；
- same-count different-shape control；
- same-visible different-latent control；
- different-visible same-latent control。

---

## 17. Fast and Simple Explainability for Point Cloud Networks

来源：https://arxiv.org/abs/2403.07706

### 17.1 前沿视角下的领域增量判断

这篇论文代表 point-cloud XAI 方向：解释普通点云网络到底依赖哪些点或局部几何。

它的价值不在于解释 LLM，而在于提供点级 attribution 思路。

对 CountV1：

- 可用于 supervised 3D baseline，例如 PointNet++ / DGCNN / PointNeXt。
- 可以分析模型是否依赖边界点、高曲率点、孔洞边缘，而不是 latent primitive structure。

### 17.2 Pipeline 解读

```text
point cloud
        ↓
point cloud network
        ↓
per-point features
        ↓
feature norm / attribution score
        ↓
point importance visualization
```

为什么要这样：

- 点云网络处理无序点集，传统图像 saliency 不直接适用。
- point-level importance 能解释模型关注的几何区域。

对 CountV1：

你可以做：

- 预测 latent count 的 supervised PointNeXt；
- 可视化重要点；
- 看重要点是否集中在 boolean operation boundary、intersection curve、difference hole edge。

这会让你的 3D baseline 不只是黑盒数字。

---

# Part V. 这些论文共同告诉 CountV1 应该怎么做

## 18. 你的论文应形成的新范式

综合以上文献，CountV1 最适合形成这个范式：

```text
Visible object counting
        ↓
Amodal object counting
        ↓
3D surface counting
        ↓
Latent CSG primitive counting
```

你要证明：

- 2D VLM 可以部分处理 visible object counting。
- multi-view VLM 不等于真正 3D reasoning。
- 3D-LLM 得到完整 surface 后可能更好，但仍不等于 program inference。
- CSG-aware oracle / parser 才能稳定恢复 latent primitive count。

## 19. 论文中最该强调的关键词

建议在论文中反复强化这些概念：

- **latent primitive counting**
- **visible component count**
- **recoverable primitive count**
- **CSG program structure**
- **surface-program ambiguity**
- **identifiability taxonomy**
- **visible counting vs latent program inference**
- **2D/3D multimodal model evaluation**
- **mechanistic diagnosis**
- **oracle structural intervention**

## 20. 你的论文必须补的实验

从这些文献看，顶会版 CountV1 至少要补：

1. **多模型评测**：2D VLM、multi-view VLM、3D-LLM、supervised point-cloud baselines、CSG-aware baselines。
2. **多 label 分析**：latent count、visible count、recoverable count。
3. **identifiability taxonomy**：visible / amodal / latent / non-identifiable。
4. **oracle interventions**：masks、boxes、depth、operation hints、CSG tree text。
5. **机制分析**：VAP、HeadLens、probing、point attribution。
6. **同形异构实验**：same surface but different CSG program。
7. **修复实验**：CSG-aware prompt、MAS-like visual attention、LoRA 或 oracle-guided training。

---

# Part VI. 后续还需逐篇扩展的论文清单

以下论文建议继续补成同等深度的精读条目：

- Quantity Matters: Towards Assessing and Mitigating Number Hallucination in LVLMs
- What Do VLMs NOTICE?
- Circuit Tracing in Vision-Language Models
- LLaVA-3D
- Point-Bind / PointBind-LLM
- Visualizing Global Explanations of Point Cloud DNNs
- Surrogate Model-Based Explainability Methods for Point Cloud NNs
- Explainability-Aware One Point Attack
- UCSG-Net / differentiable CSG 相关工作
- ViewSpatial-Bench

后续扩展时，每篇都应继续采用本文档格式：

1. **前沿视角增量判断**
2. **按论文结构拆解**
3. **pipeline 图解释**
4. **公式 / 指标解释**
5. **为什么这样设计**
6. **对 CountV1 的直接启发**


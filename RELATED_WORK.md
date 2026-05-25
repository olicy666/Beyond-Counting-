# Related Work 调研文档：CSG Latent Primitive Counting 与 2D/3D 多模态模型可解释性

本文档用于整理 CountV1 / Bool3D-Count 相关研究脉络。核心问题是：

> 现有 2D VLM、multi-view VLM、3D-LLM / point-cloud LLM 能否从 CSG 布尔组合体的可见表面或点云中，推断并计数背后的 latent primitive 数量？如果失败，内部机制是什么？

建议把本工作的定位写成：

> Prior work studies visible object counting, CSG shape parsing, 3D-language models, and point-cloud explainability separately. We study their intersection: latent primitive counting in CSG boolean geometry, evaluated across 2D VLMs and 3D-language models, with mechanistic diagnosis of the failure modes.

---

## 1. 总体文献地图

### A. 2D / VLM 计数与数量幻觉

这条线回答：VLM 在普通图像或 2D 合成图中能不能数物体？

代表文献：

- Counting Circuits: Mechanistic Interpretability of Visual Reasoning in Large Vision-Language Models
- Counting to Four is still a Chore for VLMs
- Your Vision-Language Model Can't Even Count to 20
- Quantity Matters: Number Hallucination in LVLMs
- GroundCount
- CAPTURe
- Teaching CLIP to Count to Ten
- TallyQA

与本工作的关系：

- 它们大多研究 visible object counting，即物体边界和实例本身在图像中可见。
- 本工作研究 latent primitive counting：目标 count 是 CSG 生成程序中的 leaf primitives，不一定在最终表面中可见。
- 可以把本工作放在 visible counting -> amodal counting -> latent program counting 的任务谱系中。

### B. 3D-LLM / point-cloud LLM

这条线回答：大语言模型如何接入点云、3D 场景或 3D object representation？

代表文献：

- 3D-LLM: Injecting the 3D World into Large Language Models
- PointLLM
- ShapeLLM
- LLaVA-3D
- Point-Bind / PointBind-LLM
- Chat-3D / ChatScene / 3D-GPT 等

与本工作的关系：

- 这些模型是你的评测对象，不只是背景。
- 它们通常评估 3D captioning、3D object classification、3D QA、spatial reasoning。
- 很少系统评估从 3D surface / point cloud 反推 CSG latent program count。

### C. CSG / CAD / primitive assembly / shape parsing

这条线回答：如何从 2D/3D shape 恢复 CSG program 或 primitive assembly？

代表文献：

- CSGNet
- CSG-Stump
- CAPRI-Net
- UCSG-Net / differentiable CSG / neural CAD reconstruction 相关工作

与本工作的关系：

- 它们证明 CSG parsing 是一个成熟且困难的问题。
- 你的任务不是完整重建 CSG tree，而是更轻量但很诊断性的任务：数 tree leaves。
- 如果连 leaf count 都数不准，说明当前 VLM/3D-LLM 缺少 latent program inference。

### D. 机制可解释性：LLM / VLM / LVLM circuits

这条线回答：模型内部如何编码、路由和生成答案？

代表文献：

- Counting Circuits
- CountScope
- Towards Vision-Language Mechanistic Interpretability
- What Do VLMs NOTICE?
- Circuit Tracing in Vision-Language Models
- Activation Patching / Causal Tracing / Logit Lens / Tuned Lens / AttentionLens

与本工作的关系：

- 给你的 VAP / HeadLens / causal intervention 提供方法论基础。
- 你的新意应当是把机制分析从 2D visible counting 推到 3D / point-cloud / CSG latent counting。

### E. 点云模型可解释性

这条线回答：PointNet、DGCNN、point transformer 等点云模型到底看哪些点、哪些区域？

代表文献：

- Fast and Simple Explainability for Point Cloud Networks
- Surrogate Model-Based Explainability Methods for Point Cloud NNs
- Visualizing Global Explanations of Point Cloud DNNs
- Explainability-Aware One Point Attack
- SMILE for point cloud neural networks

与本工作的关系：

- 这些工作多是 XAI / attribution / saliency，不是 3D-LLM mechanistic interpretability。
- 可借鉴点级 importance、critical points、global explanation 的评估方式。
- 本工作可以提出：从 point-cloud XAI 到 point-cloud LMM mechanistic interpretability 还有明显空白。

---

## 2. 与本工作最接近的论文

### 2.1 Counting Circuits: Mechanistic Interpretability of Visual Reasoning in Large Vision-Language Models

链接：https://arxiv.org/abs/2603.18523

核心问题：

- LVLM 如何实现视觉计数？
- 计数是否是视觉推理的基础 circuit？

主要贡献：

- 构造 controlled synthetic / real-world counting benchmarks。
- 提出 Visual Activation Patching 和 HeadLens。
- 找到跨任务共享的 counting circuit。
- 进一步做 counting-specific fine-tuning，提升 OOD counting 和一般视觉推理。

对你的启发：

- 你的论文不能只“借用 VAP / HeadLens 名字”，要形成 behavior -> mechanism -> intervention 的闭环。
- Counting Circuits 研究 visible objects；你研究 CSG latent primitives。
- 它是你最直接的灵感来源，应在 Introduction 和 Related Work 都明确承认。

你的差异点：

- Counting Circuits 的 counting target 是图像中可见、可 individuation 的对象。
- Bool3D-Count 的 target 是 CSG tree leaves，可能被 Union / Difference / Intersection 隐藏或合并。
- 你的核心是：当 count target 从 visible objects 变成 latent program components，counting circuit 是否仍然存在？

建议在论文中这样写：

> Counting Circuits shows that LVLMs can possess structured circuits for visible-object counting. We ask whether such circuits transfer to latent program counting, where the counted entities are not necessarily visible in the rendered observation.

---

### 2.2 Counting to Four is still a Chore for VLMs

链接：建议检索标题获取最新版 arXiv。

核心问题：

- VLM 是否能稳定数少量简单视觉元素？
- 数量信息在跨模态 pipeline 的哪个阶段丢失？

与本工作的关系：

- 它指出 count-relevant visual evidence 可能在 modality projection 阶段最强，进入 language layers 后被 text prior 稀释。
- 这和你的“vision-language interface failure”叙事高度一致。

你的差异点：

- 它更偏 2D visible shape counting。
- 你研究 3D CSG boolean composition，其中视觉 evidence 可能从一开始就不充分，或者只存在于多视角 / 点云结构中。

可借鉴实验：

- 分析 modality projector 前后 count signal。
- 做 probing：vision encoder、projector、language layers 各自能预测多少 count。
- 比较 visual evidence 与 language prior 的竞争。

---

### 2.3 Your Vision-Language Model Can't Even Count to 20 / VLMCountBench

链接：建议检索标题获取最新版 arXiv。

核心问题：

- VLM 在简单几何图形、混合类别、组合数量上能否准确计数？

与本工作的关系：

- 它把 counting 从自然图像推进到 controlled 2D geometry。
- 你的工作可以被定位为下一步：controlled 3D compositional geometry。

你的差异点：

- 它测试的是 2D visible composition。
- 你测试的是 3D latent program composition。

可借鉴实验：

- 简单到复杂的 controlled difficulty ladder。
- per-count / per-category / mixed-category 分析。
- OOD count range。

---

### 2.4 CountScope: Understanding Counting Mechanisms in LLMs and LVLMs

链接：https://arxiv.org/abs/2511.17699

核心问题：

- 模型内部如何表示数量？
- 是否存在 internal counter / layerwise numerical representation？

与本工作的关系：

- 它支持“计数不是单一输出行为，而是内部表征逐层演化”的观点。
- 你可以借鉴 layerwise probing、hidden-state analysis、counter-like representation 的设计。

你的差异点：

- CountScope 更关注 general LLM/LVLM counting mechanism。
- 你关注 CSG latent primitive count，目标不是普通数字，而是从 geometry/program structure 中推断出来的数字。

---

### 2.5 CAPTURe: Evaluating Spatial Reasoning in VLMs via Occluded Object Counting

链接：https://arxiv.org/abs/2504.15485

核心问题：

- VLM 能不能在遮挡条件下进行 amodal counting？

主要结论：

- GPT-4o、InternVL2、Molmo、Qwen2-VL 等模型在遮挡计数上仍明显困难。
- 提供 occluded object locations 会提升性能，说明错误来自 occlusion reasoning 与 counting 双重瓶颈。

与本工作的关系：

- CAPTURe 是 visible counting 和 latent counting 之间的重要桥梁。
- CSG Difference / Union 可以被理解为更极端的 occlusion：primitive 的视觉证据可能被删除或合并。

你的差异点：

- CAPTURe 的 hidden objects 通常仍可由 pattern continuation 推断。
- CSG latent primitives 可能没有唯一视觉解，甚至存在同形异构问题。

建议引入概念：

- visible counting
- amodal counting
- latent program counting
- non-identifiable latent count

---

### 2.6 GroundCount

链接：https://arxiv.org/abs/2603.10978

核心问题：

- 能否用 object detector 的 grounding 信息缓解 VLM counting hallucination？

主要贡献：

- 用 object detector 输出的位置 / grounding 信息增强 VLM prompt。
- 证明显式空间 grounding 能提升部分 VLM 的计数。

与本工作的关系：

- 可作为强对照：自然图像中 object detector 可以帮忙，但 CSG 中 primitive 不一定有稳定 instance boundary。

你的差异点：

- GroundCount 的 count target 是可检测 object instances。
- CSG primitive 可能在最终表面上不可检测，或者多个 primitives 融成一个表面。

建议实验：

- 给 VLM primitive masks / bounding boxes / visible surface ratios 作为 oracle grounding。
- 比较 image-only、detector-like grounding、CSG-tree oracle 三者。

---

## 3. 3D-LLM / Point-Cloud LLM 相关工作

### 3.1 3D-LLM: Injecting the 3D World into Large Language Models

链接：https://arxiv.org/abs/2307.12981

核心问题：

- 如何让 LLM 接受 3D representations 作为输入？

与本工作的关系：

- 这是 3D-language model 的代表作，应作为你的 3D track 评测对象或背景。
- 它关注 3D scenes / embodied reasoning，而不是 CSG latent primitive count。

建议在你的 benchmark 中设置：

- RGB single-view track
- RGB multi-view track
- point-cloud / 3D-surface track
- oracle CSG program track

---

### 3.2 PointLLM: Empowering Large Language Models to Understand Point Clouds

链接：https://arxiv.org/abs/2308.16911

核心问题：

- 让 LLM 直接理解 colored object point clouds。

主要贡献：

- 点云 encoder + LLM。
- 构建 point-text instruction 数据。
- 评估 3D object classification 和 captioning。

与本工作的关系：

- PointLLM 是你最直接的 3D-LLM/point-cloud LLM 评测候选之一。
- 它如果在 Bool3D-Count 上失败，说明问题不只是 2D projection loss。

你的差异点：

- PointLLM 的 benchmark 偏 object-level recognition/captioning。
- 你的 benchmark 偏 latent program structure inference。

---

### 3.3 ShapeLLM

链接：https://arxiv.org/abs/2402.17766

核心问题：

- 面向 embodied interaction 的 3D object understanding。

与本工作的关系：

- 可作为另一个 point-cloud LLM baseline。
- 对象级 3D 理解不等于能恢复 CSG primitive count。

---

### 3.4 LLaVA-3D / 3D-aware LMMs

链接：建议检索 LLaVA-3D 最新版本。

核心问题：

- 把 3D-awareness 注入大型多模态模型。

与本工作的关系：

- 适合作为 multi-view / 3D representation 模型 baseline。
- 需要注意不同模型输入协议不一致，评测时要清楚说明公平性限制。

---

## 4. CSG / CAD / Primitive Assembly / Shape Parsing

### 4.1 CSGNet: Neural Shape Parser for Constructive Solid Geometry

链接：https://arxiv.org/abs/1712.08290

核心问题：

- 输入 2D 或 3D shape，输出能生成该 shape 的 CSG program。

主要贡献：

- 把 shape parsing 表述为 visual program synthesis。
- 使用 RNN top-down 生成 CSG instructions。
- 输出 compact、interpretable 的 modeling program。

与本工作的关系：

- 这篇是 CSG neural parsing 的经典基础文献。
- 说明 CSG program recovery 本身就是一个困难任务。

你的差异点：

- CSGNet 的目标是完整 program reconstruction。
- 你的目标是更诊断性的 leaf-count inference，并研究 VLM/3D-LLM 的内部失败机制。

建议写法：

> Unlike CSG parsing methods that explicitly learn to reconstruct symbolic CSG programs, we evaluate whether general-purpose 2D and 3D language models implicitly recover even the coarser statistic of the program: the number of leaf primitives.

---

### 4.2 CSG-Stump

链接：https://arxiv.org/abs/2108.11305

核心问题：

- 从点云中学习 compact、interpretable 的 CSG-like representation。

主要贡献：

- 提出 CSG-Stump：complement、intersection、union 三层结构。
- 避免复杂 tree structure，使输出维度更固定、更适合深度学习。
- unsupervised end-to-end 从 point clouds 学习 constituent primitives and operations。

与本工作的关系：

- 很适合作为 CSG-aware baseline 或 related work。
- 它强调 point cloud -> interpretable primitive/operation structure，与本工作的 point-cloud CSG latent count 紧密相关。

你的差异点：

- CSG-Stump 是专门训练的 CSG parser。
- 你研究 general-purpose 3D-LLMs/VLMs 是否自然具备类似能力。

---

### 4.3 CAPRI-Net

链接：https://arxiv.org/abs/2104.05652

核心问题：

- 从 point cloud 或 voxel grid 重建 CAD shape 的 compact primitive assembly。

主要贡献：

- 学习 quadric surface primitives 和 CSG operations。
- 自监督重建，得到 interpretable implicit representations。
- 面向 CAD 数据，强调 sharp edges、compactness、interpretability。

与本工作的关系：

- 可证明 CAD/CSG 的 primitive assembly 是一个结构化 3D understanding 问题。
- 可作为 CSG-aware upper baseline 的候选。

你的差异点：

- CAPRI-Net 解决 reconstruction。
- 你的任务解决 latent count inference + 大模型机制诊断。

---

## 5. 点云模型可解释性

### 5.1 Fast and Simple Explainability for Point Cloud Networks

链接：https://arxiv.org/abs/2403.07706

核心问题：

- 如何快速计算点云网络中每个点的重要性？

主要贡献：

- Feature Based Interpretability (FBI)：用 bottleneck 前的 per-point feature norm 估计 pointwise importance。
- 比若干 XAI 方法快很多，适合大点云或大模型分析。
- 用于分析 rotation invariance、OOD robustness、dataset bias。

与本工作的关系：

- 可借鉴 pointwise importance 分析 3D baselines 到底看哪些点。
- 但它不是 LMM mechanistic interpretability，也不分析 CSG latent program count。

---

### 5.2 Surrogate Model-Based Explainability Methods for Point Cloud NNs

链接：https://arxiv.org/abs/2107.13459

核心问题：

- 如何把 LIME/SHAP-like surrogate explanation 迁移到点云模型？

与本工作的关系：

- 可作为点云 XAI 背景。
- 适合辅助解释 supervised point cloud baseline，但不足以解释 LLM 内部 circuit。

---

### 5.3 Visualizing Global Explanations of Point Cloud DNNs

链接：https://openaccess.thecvf.com/content/WACV2023/html/Tan_Visualizing_Global_Explanations_of_Point_Cloud_DNNs_WACV_2023_paper.html

核心问题：

- 如何得到 point cloud DNN 的 global explanation？

主要贡献：

- 用 activation maximization 生成更可感知的点云全局解释。
- 指出 point cloud 网络可解释性仍相对欠研究。

与本工作的关系：

- 支撑你说 point-cloud model interpretability 仍是开放问题。
- 但它不涉及 3D-LLM 或 CSG。

---

### 5.4 Explainability-Aware One Point Attack

链接：https://arxiv.org/abs/2110.04158

核心问题：

- 点云网络对单点扰动有多敏感？
- attribution / critical point 分布如何影响 robustness？

与本工作的关系：

- 可借鉴 critical point 的概念，分析 3D baselines 是否依赖少数边界点或高曲率点。

---

## 6. 你应该如何组织 Related Work

建议论文 related work 分 4 个小节。

### 6.1 Counting in Vision-Language Models

要点：

- 现有 work 证明 VLM counting 不稳定，尤其在复杂场景、遮挡、组合图形中。
- Counting Circuits 和 CountScope 开始研究内部 counting mechanism。
- 但这些研究主要关注 visible object counting。

可写：

> Existing VLM counting benchmarks focus on visible instances in natural or synthetic 2D images. Even when occlusion is considered, the hidden objects are usually recoverable through visual continuation or explicit object-location hints. In contrast, CSG primitive counting targets latent components of a generative program, which may not correspond to visible instances on the final surface.

### 6.2 3D-Language Models and Point-Cloud Understanding

要点：

- PointLLM、3D-LLM、ShapeLLM 等把 LLM 扩展到点云/3D representation。
- 它们常评估 classification、captioning、spatial QA。
- 很少评估 CSG latent program inference。

可写：

> 3D-language models provide a natural testbed for our task because they receive point clouds or 3D features rather than only 2D projections. However, existing evaluations emphasize semantic recognition and spatial QA, leaving open whether these models can infer latent constructive structure from surface observations.

### 6.3 CSG Parsing and Neural CAD Reconstruction

要点：

- CSGNet、CSG-Stump、CAPRI-Net 等专门学习 shape -> program / primitive assembly。
- 它们是 CSG-aware methods，不是 general-purpose VLM/LLM。

可写：

> Neural CSG parsers explicitly optimize for reconstructing symbolic or interpretable primitive assemblies. Our goal is different: we evaluate whether general-purpose VLMs and 3D-LLMs implicitly recover even a coarse statistic of such programs, the number of leaf primitives, without being trained as CSG parsers.

### 6.4 Mechanistic Interpretability for Multimodal and Point-Cloud Models

要点：

- VLM mechanistic interpretability 正在发展，包含 causal tracing、activation patching、head-level analysis。
- 点云 XAI 关注 attribution / saliency / global explanations。
- 两者交叉到 point-cloud LMM + CSG latent counting 基本空白。

可写：

> Mechanistic interpretability of LVLMs has begun to reveal how visual information is routed through language backbones. In parallel, point-cloud XAI methods explain which points influence conventional 3D networks. To our knowledge, no prior work systematically analyzes the internal mechanisms by which point-cloud or multi-view language models infer latent CSG primitives.

---

## 7. 本工作的 novelty 边界

不要写：

> No one has studied CSG.

因为 CSGNet、CSG-Stump、CAPRI-Net 已经很多。

不要写：

> No one has studied counting.

因为 VLM counting / number hallucination 已经很多。

不要写：

> No one has studied point cloud explainability.

因为点云 XAI 已经有一条线。

建议写：

> To the best of our knowledge, no prior work systematically studies latent primitive counting in CSG boolean geometry across 2D VLMs and 3D-language models, nor explains their failures through causal or mechanistic analyses.

更强一点：

> Our work connects four previously separate lines of research: VLM counting, 3D-language modeling, neural CSG parsing, and point-cloud interpretability.

---

## 8. 建议优先阅读顺序

### 第一优先级：直接决定论文定位

1. Counting Circuits
2. CountScope
3. Counting to Four is still a Chore for VLMs
4. Your VLM Can't Even Count to 20
5. CAPTURe
6. GroundCount

### 第二优先级：3D-LLM 评测对象

1. PointLLM
2. 3D-LLM
3. ShapeLLM
4. LLaVA-3D
5. Point-Bind / PointBind-LLM

### 第三优先级：CSG / CAD 背景

1. CSGNet
2. CSG-Stump
3. CAPRI-Net
4. differentiable CSG / neural CAD reconstruction survey

### 第四优先级：点云可解释性

1. Fast and Simple Explainability for Point Cloud Networks
2. Surrogate Model-Based Explainability Methods for Point Cloud NNs
3. Visualizing Global Explanations of Point Cloud DNNs
4. Explainability-Aware One Point Attack

---

## 9. 调研时每篇论文要记录的问题

建议每读一篇都回答：

1. 输入是什么：single image、multi-view、point cloud、voxel、mesh、CSG program？
2. 输出是什么：count、caption、classification、program、QA？
3. count target 是 visible object、amodal object，还是 latent program component？
4. 是否涉及 boolean composition？
5. 是否评估 3D-LLM 或 point-cloud LLM？
6. 是否做 causal / mechanistic interpretability？
7. 是否有 intervention 或 fine-tuning？
8. 你的工作可以借鉴什么实验？
9. 你的工作和它的最小差异点是什么？
10. 它可能会如何挑战你的 novelty claim？

---

## 10. 对 CountV1 论文改造的直接建议

### 10.1 任务定义

将任务正式定义为：

- input observation：single-view image、multi-view image、point cloud、voxel、oracle program。
- latent primitive count：CSG tree leaf count。
- visible component count：最终几何表面的可分辨组件数。
- recoverable primitive count：可见比例超过阈值的 primitive 数。
- identifiability class：visible / amodal / latent / non-identifiable。

### 10.2 评测模型分组

至少分为：

- 2D VLM：single-image。
- multi-view VLM：6-view / 12-view。
- 3D-LLM：point cloud / 3D representation。
- supervised 3D baselines：PointNet++、DGCNN、PointNeXt、Point Transformer。
- CSG-aware baselines：CSGNet / CSG-Stump / CAPRI-Net 风格。
- oracle baselines：CSG tree text、primitive masks、primitive list。

### 10.3 主实验问题

论文应回答：

1. 2D projection 是否是主要瓶颈？
2. 完整 point cloud 是否足以恢复 latent primitive count？
3. 3D-LLM 是否比 2D VLM 更接近 latent count？
4. 模型预测更接近 latent count、visible count，还是 surface complexity？
5. Boolean operations 如何改变可识别性？
6. Causal patching 是否能定位 count signal 丢失的位置？
7. Oracle structure 能否恢复模型表现？

---

## 11. 可能的论文标题

- Counting What Cannot Be Seen: Diagnosing Latent Program Counting in Vision-Language and 3D-Language Models
- Can 3D Language Models Count CSG Primitives?
- Latent Primitive Counting in Boolean Geometry: A Benchmark for 2D and 3D Multimodal Models
- From Visible Objects to Latent Programs: Counting CSG Primitives with Vision-Language Models

---

## 12. BibTeX / 引用收集待办

后续建议把以下条目的 BibTeX 放入 `paper/references.bib`：

- Counting Circuits, 2026
- CountScope, 2025/2026
- Counting to Four is still a Chore for VLMs
- Your VLM Can't Even Count to 20
- Quantity Matters, 2024
- GroundCount, 2026
- CAPTURe, ICCV 2025
- Teaching CLIP to Count to Ten, ICCV 2023
- TallyQA
- 3D-LLM, NeurIPS 2023
- PointLLM, ECCV 2024
- ShapeLLM, ECCV 2024
- LLaVA-3D
- CSGNet, CVPR 2018
- CSG-Stump, ICCV 2021
- CAPRI-Net, CVPR 2022
- Fast and Simple Explainability for Point Cloud Networks, 2024
- Surrogate Model-Based Explainability Methods for Point Cloud NNs, WACV 2022
- Visualizing Global Explanations of Point Cloud DNNs, WACV 2023
- Explainability-Aware One Point Attack, WACV 2023


# Chapter 9｜视觉推理：Seed1.5-VL 与多模态“看懂再推理”

## 9.1 开篇：从“看图说话”到“视觉思维链”

在多模态大模型（LMM）的早期阶段（如 CLIP、LLaVA-v1.5 时代），模型的主要能力是**对齐（Alignment）**——即把图片中的“猫”和文本中的“cat”对应起来。这解决了**感知（Perception）**问题，但没有解决**推理（Reasoning）**问题。

**视觉推理（Visual Reasoning）**是 Reasoning Model 浪潮中的第二战场。它要求模型不仅能“看见”像素，还能基于像素证据进行多步逻辑推演。

想象一个场景：给模型一张复杂的**物理电路图**，问“如果开关 S1 闭合，灯泡 L2 会亮吗？”
*   **感知层**：识别出线段是导线，圆圈是灯泡，折线是电阻。
*   **推理层**：应用物理定律（基尔霍夫定律），分析串并联关系，判断电流走向。
*   **反思层**：重新检查电路图中是否有“短路”或“断路”的微小细节。

本章将深入探讨如何将 **CoT（思维链）** 引入视觉领域，以及 **Seed1.5-VL** 等模型如何通过混合训练（Interleaved Training）和强化学习（RLVR），实现从“看图说话”到“看图解题”的质变。

### 本章核心议题
1.  **Visual CoT 机制**：De-rendering（去渲染化）与 Evidence Grounding（证据锚定）。
2.  **主动感知（Active Perception）**：为什么推理模型需要“放大镜”和“重看”机制。
3.  **视觉 RLVR**：如何设计奖励函数来“逼”出模型看清细微图表数据的能力。
4.  **Seed1.5-VL 与前沿架构**：混合数据流训练对推理能力的贡献。

---

## 9.2 视觉推理的本质：跨模态的证据链

在纯文本推理中，所有信息都在 Context Window 里；但在视觉推理中，信息被“压缩”在像素里。推理的第一步，往往是**解压（Decompression）**。

### 9.2.1 视觉证据的三种形态

模型在推理时，需要将像素转化为以下三种中间形态之一，CoT 才能继续进行：

1.  **符号化证据 (Symbolic/Textual Evidence)**
    *   *定义*：图片中的文字、数字、公式。
    *   *难点*：OCR 错误会导致推理崩盘（把 `3.5` 看成 `8.5`）。
    *   *RLVR 对策*：强制模型在推理第一步输出“Read out values: ...”。

2.  **结构化证据 (Structural/Spatial Evidence)**
    *   *定义*：物体间的拓扑关系（A 在 B 之上，C 包含 D）。
    *   *例子*：流程图中箭头的指向、UI 界面中按钮的层级。
    *   *难点*：ViT（Vision Transformer）对空间位置的感知往往不如 CNN 精确，容易出现方位幻觉。

3.  **语义证据 (Semantic/Visual Evidence)**
    *   *定义*：颜色、材质、动作状态、情感倾向。
    *   *例子*：“这个苹果看起来腐烂了”（基于颜色的推理）。

### 9.2.2 视觉去渲染化 (Visual De-rendering)

这是视觉推理中最高效的 **Rule of Thumb**：
**不要让模型直接看着图算答案，先让它把图“翻译”成代码或表格。**

```ascii
[原始图片: 柱状图]
      |
      v
(错误路径: 直接推理) -> "最高的柱子大约是 50..." (模糊)
      |
(正确路径: Visual De-rendering)
      |
      +-> Step 1: 生成 Python/Markdown 代码
      |   "Bar A: height=48, color=red"
      |   "Bar B: height=52, color=blue"
      |
      +-> Step 2: 基于代码推理
          "52 > 48, so Blue is highest."
```

这种方法将“视觉推理”转化为了“代码/文本推理”，极大地提高了准确率，且过程**可验证**。

---

## 9.3 视觉思维链 (Visual CoT) 的运作机制

DeepSeek-R1 或 o1 的核心是“更长的思考时间”。在视觉中，这体现为**“看-想-再看”**的循环。

### 9.3.1 Look-Think-Relook 循环

一个理想的视觉推理 Agent 的工作流如下：

1.  **全局扫描 (Global Glance)**
    *   使用低分辨率（如 448x448）快速浏览全图。
    *   *Thought*: "这是一张财务报表，主要数据在右下角的表格里。"
2.  **假设提出 (Hypothesis Generation)**
    *   *Thought*: "用户问利润增长率，我需要找到 2023 和 2024 的 Net Income。"
3.  **主动感知 (Active Perception / Zoom-in)**
    *   **关键动作**：模型输出一个 Crop 操作或坐标 `crop(x1, y1, x2, y2)`。
    *   系统将该区域切片并放大，作为新的高分辨率输入喂给模型。
4.  **精细提取 (Fine-grained Extraction)**
    *   *Thought*: "放大看，2023 是 1,050，2024 是 1,200。"
5.  **逻辑验算 (Verification)**
    *   *Thought*: "计算增长率 (1200-1050)/1050... 等等，我再检查一下单位，是'百万'还是'十亿'？" -> **Back to Step 3**。

### 9.3.2 Seed1.5-VL 与 Interleaved Training 的意义

**Seed1.5-VL** 等前沿模型的一个关键特性是使用了大规模的 **Interleaved Image-Text Data**（图文交错数据）进行预训练。

*   **传统数据**：`(Image, Caption)` 对。模型学到的是静态描述。
*   **交错数据**：`Text -> Image -> Text -> Image`（如包含图片的 PDF、教程网页、幻灯片）。
*   **推理意义**：模型学到了**上下文逻辑**。例如，在看图 2 之前，模型已经读了图 1 和中间的文本，这建立了“多图推理”和“跨模态连贯性”的基础。

> **Rule of Thumb**: 如果你的任务涉及多页文档或视频帧推理，必须选择经过 Interleaved Training 的基座模型，单纯做过 SFT 的 Caption 模型（如早期的 LLaVA）无法处理时序/因果逻辑。

---

## 9.4 视觉任务中的 RLVR 工程实践

如何对视觉任务实施 **Reinforcement Learning with Verifiable Rewards**？视觉不像数学题那样有唯一的 $\LaTeX$ 答案，但我们依然可以构造“可验证的孤岛”。

### 9.4.1 验证器（Verifier）构建指南

| 任务类型 | Verifier 策略 | 具体实现 (Reward Function) |
| :--- | :--- | :--- |
| **视觉数学 (Geometry)** | **Symbolic Solver** | 1. 让模型输出几何参数（边长、角度）。<br>2. 用 Python (SymPy) 验证这些参数是否满足几何定理（如勾股定理）。<br>3. 满足给 Process Reward。 |
| **图表理解 (Charts)** | **Data Reconstruction** | 1. 强制模型先还原数据表 (Markdown Table)。<br>2. 将还原的表与 Ground Truth Table 比对。<br>3. 容忍度：数值误差 < 2% 给满分。 |
| **GUI Agent** | **State Change** | 1. 模型输出点击坐标 $(x,y)$。<br>2. 模拟器执行点击。<br>3. 检查 HTML DOM 树是否发生预期变化（如跳转到新 URL 或弹窗出现）。 |
| **OCR / 文档** | **Consistency Check** | 1. 模型输出提取的文本。<br>2. 调用外部传统 OCR 引擎（Tesseract/Paddle）提取文本。<br>3. 计算 LCS (最长公共子序列) 或 Levenshtein 距离作为奖励信号。 |

### 9.4.2 负向奖励：对抗视觉幻觉

在 RL 训练中，必须加入对幻觉的惩罚（Negative Reward），否则模型会学会“猜答案”。

*   **Object Existence Check**: 如果模型推理中提到了“红色的雨伞”，但 Ground Truth 的 Object Detection 列表中没有雨伞，给予重罚（-1.0）。
*   **Position Check**: 如果模型说“A 在 B 左边”，但 Bounding Box 坐标显示 $x_A > x_B$，给予惩罚。

---

## 9.5 关键基准评测 (Benchmarks) 深度解析

做视觉推理，不要只跑 COCO Caption，那是测感知的。请关注以下 Reasoning 榜单：

1.  **MathVista (Visual Mathematical Reasoning)**
    *   *核心*：包含几何、函数图、拼图、立体图形。
    *   *痛点*：很多模型死在“看不清坐标轴刻度”或“分不清立体图形的遮挡关系”。
2.  **MMMU (Massive Multi-discipline Multimodal Understanding)**
    *   *核心*：大学水平的考试题（医学、艺术、工程）。需要领域知识 + 视觉识别。
    *   *Insight*：这是目前区分“玩具模型”和“生产力模型”的分水岭。
3.  **DocVQA / ChartQA**
    *   *核心*：文档和图表。
    *   *RL 友好度*：极高。因为答案通常是原文中的具体片段或数值，非常适合做 RLVR。
4.  **OmniBench / ScreenAgent**
    *   *核心*：GUI 操作。
    *   *考察点*：不仅看图，还要理解图标的功能语义（汉堡菜单代表“设置”或“列表”）。

---

## 9.6 常见陷阱与调试技巧 (Gotchas)

### 陷阱 1：分辨率灾难 (Resolution Gap)
*   **现象**：人类肉眼能看清的小字，模型死活看不清，开始瞎编。
*   **原因**：大多数 VLM 将图片 Resize 到 336x336 或 448x448。A4 文档缩放到这个尺寸，文字基本是一团糊。
*   **解法**：
    1.  **切片（Slicing）**：将大图切成 4-9 张小图喂进去（这也是 Monkey, LLaVA-Next 等模型的做法）。
    2.  **DeepResearch 策略**：先读文字版（PDF Parse），把图片只作为插图辅助，不要强行只靠像素读字。

### 陷阱 2：先验知识覆盖视觉证据 (Prior Bias)
*   **现象**：给模型看一张“显示 12:00 的钟表”图片，但 prompt 里有一些误导信息，模型可能会忽略图片。或者给一张“绿色的草莓”，模型坚持说是红色的。
*   **调试**：调整 System Prompt，强调“Image evidence overrides world knowledge”（图片证据优先于世界知识）。

### 陷阱 3：坐标空间未对齐 (Coordinate Misalignment)
*   **现象**：模型能画出 Bounding Box，但问它“左上角是什么”时回答错误。
*   **原因**：文本 Tokenizer 和视觉 Encoder 的 Positional Embedding 没对齐。
*   **Trick**：**Set-of-Marks (SoM)**。在输入模型前，用脚本在原图的物体上覆盖半透明的数字标签（1, 2, 3...）。让模型回答“物体 3 是什么”，准确率会飙升。

---

## 9.7 本章小结

1.  **视觉推理是“解压缩”过程**：优秀的视觉推理模型擅长通过 De-rendering 将像素转化为文本或代码证据。
2.  **Seed1.5-VL 范式**：利用图文交错数据和动态分辨率，模拟人类的“浏览-聚焦”过程。
3.  **RLVR 落地视觉**：通过几何一致性、OCR 交叉验证和模拟器反馈，我们可以为视觉任务构建稠密的奖励信号。
4.  **工程化建议**：在实际应用中，务必使用切片技术（Slicing）解决分辨率问题，并尝试 SoM 提示法提升定位精度。

---

## 9.8 习题与参考答案

### 基础题：设计 ChartQA 的 CoT 模板

**题目**：你正在构建一个分析股票 K 线图的 Agent。直接询问“哪天的波动最大？”效果不佳。请设计一个结构化的 CoT Prompt，引导模型正确读取数据并计算。

**要求**：
1.  包含“视觉去渲染化”步骤。
2.  包含“坐标轴校准”步骤。
3.  包含“验算”步骤。

<details>
<summary><b>参考答案（点击展开）</b></summary>

**Prompt 模板示例：**

```markdown
请按照以下步骤分析这张 K 线图，不要直接给出结论：

### Step 1: 坐标轴与图例校准 (Axis Calibration)
- **X 轴范围**：识别 X 轴的起始日期和结束日期，以及刻度间隔（如：每周、每月）。
- **Y 轴刻度**：识别 Y 轴（价格）的最小值、最大值和单位。
- **图例识别**：确认哪种颜色代表“收盘价”，哪种线代表“均线”。

### Step 2: 视觉数据采样 (Visual Sampling)
- 浏览全图，找出看起来实体（Body）或影线（Shadow）最长的 3 根 K 线。
- 对于这 3 个候选对象，估算它们的具体数值：
  - Candidate A (Date: ...): High=..., Low=...
  - Candidate B (Date: ...): High=..., Low=...
  - Candidate C (Date: ...): High=..., Low=...

### Step 3: 差异计算 (Calculation)
- 对于每个候选对象，计算 `Volatility = High - Low`。
- 列出计算过程：
  - A: ...
  - B: ...
  - C: ...

### Step 4: 验证与结论 (Verify & Conclude)
- 再次检查计算出的最大波动值在 Y 轴上的视觉高度是否合理（比如，计算结果是 100，但在图中看起来只有 50 的刻度跨度，那就是读错了）。
- 输出最终答案：波动最大的是 [Date]，波动幅度为 [Value]。
```

</details>

---

### 进阶题：构建几何题的 RLVR 奖励函数

**题目**：你有一个包含 50k 道平面几何题的数据集（图片 + 问题 + 答案数值）。你想微调一个模型，不仅让它做对，还要让它学会**严谨的证明过程**。
请设计一个奖励函数 $R_{total}$，它由哪几部分组成？如何防止模型“猜对答案”但过程胡说八道？

**提示**：利用 Python 的 SymPy 库进行过程验证。

<details>
<summary><b>参考答案（点击展开）</b></summary>

**奖励函数设计方案：**

$$R_{total} = w_1 \cdot R_{parse} + w_2 \cdot R_{logic} + w_3 \cdot R_{ans}$$

1.  **$R_{parse}$ (解析奖励 / 格式奖励)**:
    *   要求模型将图中的几何条件转化为形式化代码（如 GeoGebra 格式或 Python 定义）。
    *   *判定*：如果是三角形，三个角的变量和是否为 180？如果是直角，是否定义了 90 度？
    *   *目的*：确保模型“看对”了图形结构。

2.  **$R_{logic}$ (逻辑一致性奖励 - 核心)**:
    *   要求模型输出推理步骤时，每一步都必须引用定理。
    *   *黑盒验证法*：将模型生成的中间变量值（如“边长 AB = 5”）代入几何约束求解器。如果中间值与已知条件（如“斜边=10”）产生矛盾（$5^2 + x^2 \neq 10^2$），则给予惩罚。
    *   这能防止“幻觉推理”——即过程数字全是编的，只是最后凑出了答案。

3.  **$R_{ans}$ (最终答案奖励)**:
    *   与 Ground Truth 比对数值。
    *   *技巧*：对于无理数（如 $\sqrt{2}$），允许一定的浮点误差，或者要求输出根号表达式。

**防作弊机制**：
*   如果 $R_{ans}$ 正确但 $R_{logic}$ 极低（过程自相矛盾），则将 $R_{total}$ 强制置零。这被称为 **"Reasoning Consistency Gating"**。

</details>

---

### 挑战题：多模态 Agent 的“死锁”解除

**题目**：一个 GUI Agent 正在操作网页订票。它进入了 **"Look-Act loop"** 的死循环：
1.  看页面 -> 觉得该点“提交” -> 点击。
2.  看页面 -> 页面没变（可能是网速慢，也可能是表单填错了） -> 觉得该点“提交” -> 点击。
3.  ...无限循环。

请设计一种基于 **Vision-CoT** 的机制来检测并打破这种死锁。

<details>
<summary><b>参考答案（点击展开）</b></summary>

**解决方案：基于视觉记忆的差异检测 (Visual Memory Difference Check)**

1.  **引入状态记忆 (State Memory)**:
    *   Agent 维护一个最近 $k$ 步的 `(Observation_Image, Action)` 队列。

2.  **CoT 增强：反思步骤 (Reflection Step)**:
    *   在每次生成 Action 之前，强制模型回答：“当前页面状态与上一步的页面状态有什么区别？”
    *   计算当前截图与上一帧截图的 **SSIM (结构相似性)** 或 **Pixel Diff**。

3.  **死锁检测策略**:
    *   如果 `Action == Previous_Action` **且** `Image_Diff < Threshold`（页面没变）：
        *   触发 **Deadlock Detected** 信号。

4.  **打破死锁的行动 (Breakout Policy)**:
    *   强制模型切换策略。
    *   *Prompt 注入*：“你似乎陷入了循环。页面没有响应你的点击。请检查：1. 是否有红色的错误提示文字出现？ 2. 按钮是否处于灰色（不可点）状态？ 3. 尝试刷新页面或点击空白处。”

5.  **视觉关注点转移**:
    *   使用 Crop 机制，强制模型去“看”通常显示错误信息的区域（如输入框下方或顶部 Banner），而不是只盯着“提交”按钮。

</details>

---

## 9.9 延伸阅读

*   **Seed-Bench & Seed-VL**: 深入理解 Interleaved Data 训练对时序推理的重要性。
*   **MMMU Benchmark**: 阅读其 Technical Report，了解专家级多模态任务的分类。
*   **Set-of-Marks (SoM) Prompting**: 必读论文，无需训练即可提升定位能力的低成本方案。
*   **Prismatic VLMs**: 研究如何处理高分辨率图像切片与 Token 效率的平衡。

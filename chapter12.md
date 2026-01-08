# Chapter 12｜推理能力蒸馏：把“会想”变成“更快更稳地会想”

> **本章目标**：深入理解推理模型蒸馏（Reasoning Distillation）的本质——这不仅仅是模型压缩，更是一种将**搜索（Search）转化为直觉（Intuition）**的过程。本章将详解如何构建从 Teacher 到 Student 的高保真数据流水线，剖析 DeepSeek-R1 等前沿工作中的“RL-SFT 闭环”，并掌握处理“伪推理”、“过度啰嗦”和“逻辑坍缩”三大难题的工程策略。

---

## 12.1 引言：为什么我们需要蒸馏？

在 RLVR 和 Test-time Compute 的加持下，我们已经拥有了像 OpenAI o1 或 DeepSeek-R1 这样强大的 Teacher 模型。它们通过漫长的“思维链（CoT）”在巨大的搜索空间中寻找答案。然而，这种“System 2”式的慢思考在实际落地时面临**不可能三角**：

1.  **极高的推理成本**：一个复杂数学题可能消耗 5,000+ tokens 的思考过程，API 成本是普通模型的几十倍。
2.  **不可接受的延迟**：用户无法容忍每次点击都要等待 30-60 秒。
3.  **部署算力受限**：端侧设备（手机、车载）无法运行千亿参数的巨型模型。

**推理能力蒸馏**的核心使命，就是打破这个三角。我们要做的，是将 Teacher 模型在**推理时（Inference-time）**花费大量算力搜索到的“最佳路径”，内化为 Student 模型的**权重（Weights）**。

> **核心直觉**：Teacher 模型是在“走迷宫”（试错、回溯、验证）；蒸馏后的 Student 模型手里应该拿着“地图”，直接走向出口。

---

## 12.2 蒸馏对象的演进：从 Logits 到思维流

传统的知识蒸馏（KD）主要关注输出概率分布（Logits）的对齐，但在推理任务中，这种方法几乎完全失效。我们需要蒸馏的是“解决问题的算法”，而非“问题的答案”。

### 12.2.1 结果蒸馏 (Outcome Distillation) —— 为什么它不够？
*   **定义**：Student 只学习 `Input -> Final Answer`。
*   **局限性**：对于数学、代码或复杂逻辑，结果蒸馏会导致 Student 陷入**死记硬背（Memorization）**。
*   **例子**：
    *   *Teacher*: 计算 `23 * 19` -> `23 * 20 - 23 = 460 - 23 = 437` -> `437`。
    *   *Outcome Distillation*: 学习 `23 * 19` -> `437`。
    *   *后果*：Student 遇到 `23 * 18` 时，因为没学到“分配律”这个算法，依然无法推导。

### 12.2.2 过程蒸馏 (CoT / Process Distillation)
*   **定义**：Student 学习 `Input -> <think> Thinking Process </think> -> Final Answer`。
*   **核心价值**：
    *   **算法迁移**：Student 学会了分解步骤、设立中间变量、自我检查。
    *   **可解释性**：保留了 `<think>` 标签，使得小模型的输出依然可查证。
    *   **计算换参数**：小模型参数不足，无法“直觉”出答案，但可以通过消耗更多的输出 token（时间换空间）来弥补参数的劣势。

### 12.2.3 轨迹与工具蒸馏 (Trajectory & Tool Distillation)
*   **定义**：针对 Agent 任务，学习 Teacher 的 `Thought -> Action (Tool Call) -> Observation -> Thought` 循环。
*   **难点**：环境是动态的。Teacher 昨天搜到的网页今天可能变了。
*   **策略**：
    *   **行为克隆 (Behavior Cloning, BC)**：直接模仿动作序列（容易过拟合）。
    *   **策略蒸馏**：学习“为什么选这个工具”的判断逻辑，而非死板的动作序列。

---

## 12.3 CoT 蒸馏的三大核心难题

将 Teacher 的 CoT 直接喂给 Student 训练，通常会失败。以下是必须解决的三大工程障碍：

### 1. 冗余与废话 (The Verbosity Tax)
经过 RL 训练的 Teacher 模型往往极其啰嗦。它们会反复确认已知条件，或者输出大量的自我安抚语句（"Let's take a deep breath..."）。
*   **工程痛点**：Student 学会了啰嗦，导致推理速度变慢，且有效信息密度低。小模型的上下文窗口宝贵，不能浪费在废话上。
*   **解决思路**：引入“Rewriter”模型或启发式规则，对 Teacher 的 CoT 进行**无损压缩**。

### 2. 伪推理 (Pseudo-Reasoning / Cargo Cult)
这是最危险的现象。Student 模仿了推理的**格式**（比如使用了 "Therefore", "However", "Let $x$ be..."），但逻辑是断裂的。
*   **典型表现**：
    > "为了求解 $2+2$，考虑到黎曼猜想的非平凡零点分布，我们可知答案是 4。"
*   **成因**：Student 只是在做文本补全，没有真正理解逻辑因果。
*   **检测**：很难通过正则检测。通常需要训练一个专门的 **Reward Model** 或 **Critic Model** 来判断 CoT 的逻辑连贯性。

### 3. 模态坍缩 (Taxonomy/Mode Collapse)
Teacher 模型之所以强，是因为它掌握了多种解题策略（代数法、几何法、暴力枚举）。蒸馏后的 Student 往往倾向于收敛到**一种**最常见的解法。
*   **后果**：Student 失去了 Teacher 的灵活性，遇到需要“另辟蹊径”的难题时会卡死。
*   **解决思路**：在数据合成阶段，强制要求 Teacher 生成多种不同风格的解法（Diversity Sampling），并均衡采样喂给 Student。

---

## 12.4 数据合成与筛选流水线 (The Pipeline)

这是本章的工程核心。DeepSeek-R1、Orca、MathShepherd 等工作的成功，本质上都是**数据工程**的胜利。

### 12.4.1 流水线全景图

```ascii
[ Teacher Model (e.g., o1/R1) ]
       |
       |  (1. Diverse Generation: Temp=0.7, Top-p=0.95)
       v
[ Raw Trajectories Pool (N=64 per prompt) ]
       |
       |  (2. The "Golden Filter")
       v
   +---+-------------------------+---+
   | Answer Verifier (Math/Code) |   |--> Discard Wrong Answers
   +-----------------------------+   |
   | Logical Critic (Model-based)|   |--> Discard "Right Answer, Wrong Logic"
   +-----------------------------+---+
       |
       v (3. Trace Refinement)
[ Cleaned & Rewritten CoT ] <---| "Hindsight Relabeling" (Opt.)
       |
       |  (4. Format Normalization)
       v
[ SFT Training Data: <think>...</think> ]
```

### 12.4.2 关键步骤详解

#### 1. 拒绝采样 (Rejection Sampling) —— 只要最好的
不要训练 Teacher 生成的每一个 Token。Teacher 也是会犯错的。
*   **操作**：对每个问题，让 Teacher 生成 16~64 个不同的回答。
*   **过滤标准**：
    *   **正确性 (Correctness)**：这是底线。利用编译器、数学求解器验证。
    *   **可读性 (Readability)**：计算 CoT 的困惑度（Perplexity）或使用规则过滤掉包含大量乱码、死循环的样本。
    *   **效率 (Efficiency)**：在所有回答正确的样本中，优先选择 **token 数较少但逻辑完整** 的那个。这意味着 Teacher 找到了“捷径”。

#### 2. 逻辑清洗与重写 (Cleaning & Rewriting)
Teacher 的原始 CoT 包含大量“思维草稿”。
*   **去除死胡同**：Teacher 可能尝试了方法 A（失败）-> 方法 B（成功）。
    *   *策略一（保留）*：如果你希望 Student 学会纠错，保留全过程。
    *   *策略二（剪枝）*：如果你希望 Student 高效，剪掉方法 A，伪造成 Teacher 一开始就选择了方法 B。这叫 **Hindsight Experience Replay (HER)**。
*   **格式规范化**：将 Teacher 随意的 "Wait..." 统一替换为标准化的 `<step>...</step>` 或 `<reflection>...</reflection>` 结构，帮助 Student 建立结构化思维。

#### 3. 数据去重与去污染 (De-duplication & De-contamination)
*   确保蒸馏数据不包含测试集（GSM8K test, HumanEval 等）的题目。
*   对题目进行**泛化变体（Augmentation）**：改数字、改实体名、改限制条件，防止 Student 仅仅是记住了这道题的答案。

---

## 12.5 Teacher-Student 策略：不仅仅是“一对一”

蒸馏不一定是一个 Teacher 教一个 Student。

### 12.5.1 多教师蒸馏 (Multi-Teacher Distillation)
*   **场景**：你需要一个既懂数学又懂代码的模型。
*   **方法**：
    *   用 Math-Teacher 生成数学题的 CoT。
    *   用 Code-Teacher 生成编程题的 CoT。
    *   混合数据集训练 Student。
    *   *进阶*：对于同一道题（如“计算几何”），让两个 Teacher 分别给出解法，让 Student 学习如何综合多种视角。

### 12.5.2 批评者辅助 (Critic-in-the-loop)
*   在 Teacher 生成 CoT 后，引入一个专门训练过的 **Critic Model**（或 Prompt 后的 Teacher 自己）来给 CoT 打分。
*   不仅判断对错，还判断“推理是否跳跃”、“是否有多余步骤”。
*   只将高分的 CoT 加入 SFT 训练集。

---

## 12.6 RL → SFT 的闭环：DeepSeek-R1 的核心配方

DeepSeek-R1 的论文揭示了一个强大的范式：**RL 和 SFT 是可以交替上升的**。

### Phase 1: 冷启动 (Cold Start)
*   **数据**：少量、极高质量的人类/模型混合编写的 CoT 数据。
*   **目的**：教会基座模型“思考的格式”（如 `<think>` 标签的使用规范），而非强大的推理能力。让模型变成“可训练状态”。

### Phase 2: 推理导向 RL (Reasoning-oriented RL)
*   **操作**：在冷启动模型基础上，使用 RLVR（见 Chapter 3），通过大规模探索提升推理能力。
*   **结果**：获得一个强大的、但在语言表达上可能支离破碎的 Reasoning Checkpoint。

### Phase 3: 拒绝采样与 SFT (The Harvest)
*   **操作**：利用 Phase 2 的模型作为 Teacher，生成海量数据。进行严格的拒绝采样和清洗。
*   **目的**：**能力固化**。将 RL 探索出的“隐性策略”转化为 SFT 数据的“显性样本”。
*   **对象**：这一步产生的数据既可以用来训练更小的 Dense 模型（蒸馏），也可以用来回填给大模型进行下一轮迭代。

### Phase 4: 全场景 SFT (General SFT)
*   **操作**：将推理数据与普通对话、写作、指令遵循数据混合。
*   **目的**：确保模型在变聪明的同时，没有丧失通用的对话能力（既能做奥数，也能写情书）。

---

## 12.7 评测：怎么算蒸馏好了？

评估蒸馏模型比评估 Teacher 更复杂，需要多维度的指标。

| 指标维度 | 具体 Metric | 说明 |
| :--- | :--- | :--- |
| **准确率保留度** | `Acc_student / Acc_teacher` | 通常目标是达到 Teacher 的 90-95% 以上。 |
| **推理效率比** | `Avg_Tokens_student / Avg_Tokens_teacher` | 我们希望这个比率 < 1。Student 应该比 Teacher 更简洁。 |
| **逻辑连贯性** | ROS (Reasoning Structure) Score | 人工或 GPT-4 评分：中间步骤是否逻辑跳跃？ |
| **OOD 泛化能力** | Pass@1 on New Benchmarks | 在未见过的题型上的表现。防止过拟合训练题库。 |
| **格式遵从度** | Format Compliance Rate | Student 是否能完美闭合 `<think>` 标签？代码块是否完整？ |

---

## 12.8 练习题

### 基础题

**Q1. 蒸馏的三种对象**
请简述 Outcome, Process (CoT), Trajectory 三种蒸馏对象的区别，并指出哪种最适合用于训练“能通过 Lean 形式化验证的数学证明助手”？

<details>
<summary>点击查看参考答案</summary>

*   **区别**：
    *   **Outcome**：仅学习输入和最终答案（证明结论）。
    *   **Process (CoT)**：学习自然语言的思考过程和推导步骤。
    *   **Trajectory**：学习与环境交互的动作序列（如 Lean 的 tactic 指令调用序列）。
*   **最适合 Lean 助手**：**Trajectory Distillation**。
    *   Lean 证明是一个与编译器交互的过程，本质上是代码生成和状态空间搜索。学习 Teacher 调用哪些 tactics（策略）以及如何根据 Lean 的报错（Observation）调整策略，比单纯学习自然语言 CoT 更直接有效。
</details>

**Q2. 拒绝采样策略**
你有一个准确率为 50% 的 Teacher 模型。对于题目 A，它生成了 10 个答案：3 个正确，7 个错误。在这 3 个正确答案中：
*   Trace 1: 500 tokens, 逻辑极其详细，包含一个自我纠错。
*   Trace 2: 100 tokens, 逻辑跳跃，疑似蒙对的。
*   Trace 3: 400 tokens, 逻辑清晰，无废话。

如果你要训练一个**参数量极小（如 1.5B）**的 Student 模型，你会选哪个 Trace？为什么？

<details>
<summary>点击查看参考答案</summary>

*   **选择**：Trace 3。
*   **理由**：
    *   **Trace 2** 风险高，虽然短，但属于“伪推理”，小模型学不会其中的逻辑跳跃，容易导致幻觉。
    *   **Trace 1** 包含了纠错，虽然信息量大，但对于 1.5B 的小模型来说，学习“犯错再纠正”的复杂模式可能太难，且消耗上下文。
    *   **Trace 3** 是“黄金路径”，既有逻辑支撑，又相对简洁，最适合小模型模仿“如何直接做对”。
</details>

### 进阶题

**Q3. 设计“Hindsight Relabeling”算法**
在 Agent 任务中，Teacher 经常走弯路。例如：
`Search(A) -> 结果无关 -> Search(B) -> 结果相关 -> Answer`。
如果我们直接把这个序列给 Student，Student 就会学会“先搜个无关的 A 试试”。
请设计一个算法（伪逻辑），将上述 Trace 转化为更高效的训练样本。

<details>
<summary>点击查看参考答案</summary>

**算法逻辑：Hindsight Trace Optimization**

1.  **输入**：原始轨迹 $T = [a_1, o_1, a_2, o_2, ..., a_n, o_n, \text{Reward}=1]$。
2.  **依赖分析**：
    *   从最终答案反向追溯，看答案依赖于哪个 observation。
    *   假设答案只依赖于 $o_2$ (Search B 的结果)，而不依赖 $o_1$。
3.  **轨迹剪枝**：
    *   标记 $a_1, o_1$ 为“无效探索”。
    *   构建新轨迹 $T' = [a_2, o_2, ..., \text{Answer}]$。
4.  **思维链修补 (Thought Patching)**：
    *   原始的 $a_2$ 之前的 Thought 可能是“A 没用，我试试 B”。
    *   需要将 $a_2$ 之前的 Thought 重写为：“为了解决这个问题，根据关键词分析，直接搜索 B 是最合理的。”（这一步可以用一个小型的 Rewrite Model 实现）。
5.  **输出**：$T'$ 作为训练样本。Student 将学会直接执行 $a_2$。
</details>

### 挑战题（开放性）

**Q4. 蒸馏中的“过度自信”与“无知声明”**
RL 训练出来的 Teacher 往往非常自信，即使在瞎编时也语气坚定。蒸馏后的 Student 继承了这种自信。
在工业界落地（如医疗咨询）时，我们极其需要模型在不确定时说“我不知道”。
请设计一套数据构建方案，利用现有的 Teacher 模型，训练 Student 学会“拒答”或“声明不确定性”。

<details>
<summary>点击查看参考答案</summary>

**方案设计：不确定性校准蒸馏**

1.  **构造对抗/无解数据集**：
    *   收集一批无法回答的问题（如信息缺失、甚至含有虚假前提的问题）。
    *   收集一批处于知识边界的高难问题。
2.  **Teacher 探测与标注**：
    *   让 Teacher 对这些问题生成回答。
    *   如果 Teacher 强行回答（幻觉），使用外部工具（Search/Fact Check）判定其错误。
    *   **关键步骤**：构建“负反馈 CoT”。
        *   Prompt Teacher：“你之前的回答是错的，因为前提不存在。请重新生成一段思考过程，分析为什么这个问题无法回答，并最终输出‘我无法回答’。”
3.  **混入训练集**：
    *   正样本：可解问题 -> 正常推理 -> 答案。
    *   负样本：不可解问题 -> 分析缺口/悖论 -> 拒答。
4.  **置信度校准 (Calibration)**：
    *   在 CoT 结尾要求 Student 输出 `<confidence>score</confidence>`。
    *   训练数据中，对于正确答案标注高分，对于拒答或模糊答案标注低分。
5.  **结果**：Student 不仅学会了做题，还学会了分析“这题为什么不能做”，从而安全地拒答。
</details>

---

## 12.9 常见陷阱与调试技巧 (Gotchas)

| 现象 | 可能原因 | 调试/解决技巧 |
| :--- | :--- | :--- |
| **Student 变“哑巴”** | 拒绝采样过于严格，导致留下的数据量太少，或者数据分布偏差严重（只剩简单题）。 | 1. 降低 Filter 阈值。 2. 增加 Teacher 生成时的 Temperature 以获得更多样性的样本（Recall up）。 |
| **无限循环** | Student 学会了 Teacher 的“反复检查”模式，陷入 `<think>` 的死循环。 | 在推理时强制设置 max_new_tokens。在训练数据中，用规则截断超过 N 步的重复检查。 |
| **格式崩坏** | Student 经常忘记闭合 `</think>` 标签，导致答案混在思考中。 | 1. 检查 Tokenizer 是否将 `<think>` 设为 special token。 2. 在 Loss 计算时提高格式 token 的权重。 |
| **能力退化** | 使用了太强的 Teacher 蒸馏太弱的 Student（如 GPT-4 -> 0.5B），Student 容量不足以拟合复杂逻辑。 | **课程蒸馏 (Curriculum Distillation)**：先用中等模型（7B）蒸馏 Teacher，再用 7B 教 0.5B。或者简化 CoT 的详细程度。 |
| **“对答案”现象** | 训练数据中 CoT 和 Answer 的因果性不强（CoT 是瞎编的，Answer 是对的）。 | 加强 **Critic Model** 的介入，过滤掉逻辑不通顺的样本。 |

---

## 延伸阅读
*   **DeepSeek-R1 Technical Report**: 必读。详细介绍了 Cold Start -> RL -> SFT 的完整流程。
*   **Distilling Step-by-Step (Google)**: 经典的 CoT 蒸馏论文，提出了用 CoT 作为训练目标的范式。
*   **Orca 2 (Microsoft)**: 探讨了如何教小模型使用不同的推理策略（Cautious Reasoning），而不仅仅是模仿。
*   **MathShepherd**: 关于如何通过过程奖励（Process Reward）来验证和筛选高质量数学推理路径的经典工作。

# Chapter 1｜导论：从“预测下一个词”到“探索真理的路径”

## 1.0 开篇：System 1 到 System 2 的跨越

在 LLM（大语言模型）发展的早期（GPT-3/4 时代），我们主要利用的是模型的 **System 1（快思考）** 能力：基于海量数据的统计直觉，快速生成回答。这种模式下，模型像是一个博学但冲动的学生，一旦开头出错，往往会为了“圆”谎而产生幻觉，一条路走到黑。

随着 **OpenAI o1**、**DeepSeek-R1**、**Seed1.5-Thinking** 等工作的问世，AI 领域正在经历一次核心范式的转移：**从 Training-time Compute（训练时计算）向 Test-time Compute（测试/推理时计算）的重心偏移。**

在这个新时代，模型不再追求“脱口而出”，而是被允许（甚至被强制）在输出最终答案前，进行一段用户不可见或可见的 **思维链（Chain of Thought, CoT）**。这段时间被用于：
1.  **规划（Planning）**：拆解复杂问题。
2.  **搜索（Search）**：在潜在的解空间中寻找路径。
3.  **反思（Reflection）**：自我检查中间步骤。
4.  **修正（Self-Correction）**：发现错误并回溯重来。

这就是 **Reasoning Model（推理模型）** 的本质——它模拟了人类的 **System 2（慢思考）**。而支撑这一能力的核心训练方法论，正是 **RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励的强化学习）**。

---

## 1.1 核心问题：为什么我们需要 RLVR？

在通往更强智能的道路上，传统的 SFT（Supervised Fine-Tuning，监督微调）面临着“天花板效应”。SFT 依赖于人类标注的“完美过程”，但人类很难为复杂的数学证明或千万行代码的仓库修复任务标注出完美的每一步思考。

我们面临三大挑战，而 RLVR 恰好是解题钥匙：

### 1. 逻辑推理 (Reasoning)
*   **痛点**：逻辑链条极其脆弱，一步错，步步错（Error Propagation）。SFT 模型倾向于模仿人类的语气，而非严谨的逻辑。
*   **RLVR 解法**：不告诉模型每一步怎么走，只定义“最终答案是对的”。模型通过大量的 Trial-and-Error（试错），自主演化出人类未曾教过的复杂推理策略（如反证法、试探法）。

### 2. 工具使用与行动 (Agentic Action)
*   **痛点**：模型“知道”怎么调用 API，但在真实环境中容易参数传错、忽视报错信息或陷入死循环。
*   **RLVR 解法**：将“环境报错”或“任务完成状态”作为负/正奖励。逼迫模型学会阅读错误日志，调整参数，直到代码跑通。

### 3. 深度探索 (Deep Research)
*   **痛点**：人类难以演示“如何在 30 分钟内查阅 500 个网页并写出一份报告”。SFT 数据极其稀缺。
*   **RLVR 解法**：定义最终报告的质量标准（如引用准确率、信息覆盖度），让模型自己在互联网环境中探索最高效的浏览策略。

---

## 1.2 RLVR 闭环机制：训练视角的图解

要理解全书的技术路线，必须先理解 RLVR 的基本循环。这不同于 RLHF（基于人类反馈），这是基于**客观事实**的反馈。

```ascii
      [ 阶段 1: 探索 (Rollout) ]
             |
             v
   +---------------------------+
   |   Environment / Task      | (例如: 此时的数学题, GitHub Issue, 搜索目标)
   +---------------------------+
             | 输入 Prompt
             v
   +---------------------------+
   |    Reasoning Model        | (Actor)
   |  (生成 CoT + Action)      |
   +---------------------------+
             | 输出 Trajectory (轨迹)
             v
   +---------------------------+
   |   Verifier / System       | <--- 关键组件!
   | (运行代码/检查答案/判定)  |
   +---------------------------+
             |
      [ 阶段 2: 评价 (Evaluation) ]
             |
    +--------+--------+
    |                 |
[ 成功 (+1) ]     [ 失败 (-1) ]
    |                 |
    +--------+--------+
             | 计算 Advantage / 梯度
             v
      [ 阶段 3: 优化 (Update) ]
             |
    更新模型权重，强化“导致成功的思考模式”
    抑制“导致失败或死循环的思考模式”
```

> **Rule of Thumb 1.1：Verifier 是 RLVR 的灵魂**
>
> RLVR 的瓶颈往往不在模型，而在 **Verifier（验证器）**。
> *   如果你能写出一个脚本自动判断代码对不对，你就能用 RLVR 训练编程模型。
> *   如果你能快速校验数学答案，你就能训练数学模型。
> *   **哪里有 Verifier，哪里就有智能的爆发。**

---

## 1.3 能力版图与关键 Benchmarks

本书将按照验证的难易程度和任务的复杂度，系统讲解以下领域：

### 1. 数学与硬逻辑 (Math & Logic)
*   **核心逻辑**：答案唯一，过程可变。
*   **代表工作**：OpenAI o1, DeepSeek-R1 (Zero/R1), Qwen-Math。
*   **关键基准**：
    *   **GSM8K / MATH**：基础门槛。
    *   **AIME / Odyssey-Math**：竞赛级难度，目前的前沿阵地。
    *   **Ommni-Math**：涵盖更广泛的奥赛题。

### 2. 代码与软件工程 (Code & SWE)
*   **核心逻辑**：不仅要写代码（Generation），还要修代码（Debugging）。
*   **SWE-bench**：这是一个里程碑式的基准。它不再是补全函数（HumanEval），而是给定一个真实的 GitHub Issue，要求 Agent 浏览整个仓库，复现 Bug，编写测试，修复代码并通过测试。
*   **代表能力**：静态检查、测试驱动开发（TDD）、远程环境交互。

### 3. 多模态推理 (Vision-Language Reasoning)
*   **核心逻辑**：视觉不仅仅是感知，更是推理的证据来源。
*   **Seed1.5-VL / Seed1.5-Thinking**：展示了如何将 Token 级别的思考引入多模态。模型在看图时，会生成 "I need to look at the top-right corner..." 这样的隐式思考。
*   **应用场景**：读复杂的金融报表、理解 GUI 界面操作。

### 4. 深度研究 (DeepResearch)
*   **定义**：区别于简单的 RAG（检索增强生成）。DeepResearch 是 **Long-horizon（长程）** 任务。
*   **流程**：`提出假设 -> 搜索验证 -> 发现矛盾 -> 修正假设 -> 补充搜索 -> 撰写报告`。
*   **代表工作**：
    *   **SFR-DeepResearch (Salesforce)**：探索了如何用 RL 优化长程浏览策略。
    *   **Tongyi DeepResearch**：强调在复杂中文/英文互联网环境下的全链路信息整合。
    *   **OpenAI Deep Research**：定义了产品形态。
*   **关键基准**：
    *   **BrowseComp-Plus**：评估 Agent 浏览网页、操作 DOM、提取信息的能力（含动态网页）。
    *   **GAIA**：通用 AI 助手基准，强调工具使用的复杂性。

---

## 1.4 “错改对”(Self-Correction) 的机制解析

这是 Reasoning Model 最迷人的特性，也是本书讨论的重点之一。

在传统的 LLM 中，模型如果第一步算错了，它通常会试图“强行解释”这个错误结果。
而在经过 RLVR 训练的模型（如 o1）中，你会看到如下的思维模式（简化版）：

```text
[思维链片段]
尝试步骤 1: 假设 x = 5，代入方程... 得到 y = 10。
验证: 让我们把 x=5, y=10 代入第二个条件... 
发现矛盾: 等等，5 + 10 应该等于 15，但题目要求是 20。
反思: 这意味着我的假设 x=5 是错的，或者我对第二个条件的理解有误。
重新规划: 让我重新审视一下第二个条件，是否存在隐含的系数...
```

**为什么会出现这种能力？**
并不是我们教会了模型“如何改错”，而是 RL 训练过程中的**优胜劣汰**。
在训练中，那些“不知道回头、一条路走到黑”的轨迹都失败了（Reward = -1）。而那些偶然“试着检查一下、发现不对换个方法”的轨迹成功了（Reward = +1）。经过成千上万次迭代，模型“学会”了：**自我怀疑和验证是获得奖励的最佳策略。**

---

## 1.5 全书内容导航

本书将按照“从原理到应用，从单一模态到综合系统”的顺序组织：

| 章节 | 主题 | 核心关键词 |
| :--- | :--- | :--- |
| **Ch 1** | **导论** | RLVR, Reasoning Model, System 2 |
| **Ch 2** | **CoT 机理** | Test-time Compute, Inference Scaling, Reflection |
| **Ch 3** | **RLVR 基础** | Reward Design, Verifier, Process Reward Model (PRM) |
| **Ch 4** | **模型谱系** | o1, DeepSeek-R1, Seed1.5, Distillation |
| **Ch 5** | **评测基准** | GSM8K, SWE-bench, BrowseComp, GPQA |
| **Ch 6** | **数学专题** | Proof, Formal Verification, Lean (概念) |
| **Ch 7** | **代码专题** | Static Analysis, Unit Test, Repository RAG |
| **Ch 8** | **工具调用** | Tool Use, Function Calling, Error Handling |
| **Ch 9** | **视觉推理** | VLM, Multimodal CoT, Seed-VL, ChartQA |
| **Ch 10** | **检索增强** | RAG, Iterative Search, Evidence Ranking |
| **Ch 11** | **DeepResearch** | Long-horizon Agent, Browsing, Report Generation |
| **Ch 12** | **蒸馏技术** | Model Distillation, Synthetic Data |
| **Ch 13** | **环境构建** | Gym, Docker, Sandboxing, Reproducibility |
| **Ch 14** | **安全与陷阱** | Reward Hacking, Overthinking, Hallucination |
| **Ch 15** | **课程项目** | Capstone Projects (System Design) |

---

## 1.6 读者起点与学习建议

*   **路径 A：研究导向 (Algorithm Focus)**
    *   目标：复现 DeepSeek-R1 或 Seed-Thinking 的训练流程。
    *   核心章节：**Ch 2, 3, 4, 12, 13**。
    *   关注点：Loss 函数、数据配比、Verifier 的噪声控制。

*   **路径 B：系统/工程导向 (System Focus)**
    *   目标：构建像 SWE-bench solver 或 DeepResearch Agent 这样的应用。
    *   核心章节：**Ch 5, 7, 8, 10, 11**。
    *   关注点：Tool 的容错设计、上下文管理、浏览器的状态控制。

*   **路径 C：评测与分析导向 (Evaluation Focus)**
    *   目标：准确评估一个 Reasoning Model 的能力边界。
    *   核心章节：**Ch 1, 5, 14, 15**。
    *   关注点：Benchmarks 的坑、指标的虚高、Fail cases 分析。

---

## 1.7 本章小结 (Summary)

1.  **范式转移**：从 System 1 (直觉) 到 System 2 (推理)。算力消耗从训练侧向推理侧（Test-time Compute）转移。
2.  **RLVR 核心**：利用客观可验证的信号（数学答案、代码通过率），通过强化学习激励模型涌现出规划、反思和纠错能力。
3.  **能力图谱**：
    *   **数学**：RLVR 的试验田。
    *   **代码 (SWE)**：通往生产力的关键，强调真实仓库的交互。
    *   **DeepResearch**：最复杂的长程任务，强调主动检索与综合。
    *   **Vision**：多模态的证据定位与推理。
4.  **关键机制**：“错改对”能力并非魔法，而是模型为了最大化奖励而习得的“生存策略”。

---

## 1.8 练习题 (Exercises)

**基础题**

1.  **机制理解**：请用通俗的语言解释，为什么 RLVR 训练出的模型会出现“思维链变长”的现象？（Hint：从奖励机制的角度思考）
2.  **基准对应**：请将下列任务与最合适的 Benchmark 连线：
    *   修复 GitHub 仓库中的 Bug -> \_\_\_\_\_\_
    *   浏览网页回答时效性问题 -> \_\_\_\_\_\_
    *   高中数学竞赛题 -> \_\_\_\_\_\_
3.  **概念辨析**：DeepResearch 和传统搜索引擎（如 Google Search）的主要区别是什么？

**进阶题**

4.  **场景设计**：假设你要训练一个“能自动做化学实验”的 Agent。
    *   它的 Verifier 应该是什么？（提示：不仅仅是文字输出）
    *   它的 Reward 应该如何设计以保证安全？
5.  **红队思考 (Red Teaming)**：如果一个编程模型通过 RLVR 训练，奖励仅基于“通过所有单元测试”。请设想一种 Reward Hacking（奖励黑客）的场景，模型虽然拿到了奖励，但代码是不可用的。
6.  **模型对比**：OpenAI o1 和 DeepSeek-R1 在推理时的行为非常相似（都会生成思维链），但在训练方法论上，DeepSeek-R1 强调了 "Pure RL"（纯强化学习）。这说明了什么？

---

### 参考答案

<details>
<summary>点击展开参考答案</summary>

**1. 思维链变长原因**
*   在 RLVR 训练初期，模型如果直接猜答案，错误率很高，拿不到奖励。
*   偶然间，模型生成了一些中间步骤（比如分解问题、草稿运算），这些步骤增加了最终答对的概率。
*   RL 算法强化了“生成更多中间步骤”这一行为。随着训练进行，模型发现“想得越久、检查得越细”，拿奖励的概率越高，因此思维链自然变长。

**2. 基准对应**
*   修复 GitHub 仓库中的 Bug -> **SWE-bench**
*   浏览网页回答时效性问题 -> **BrowseComp-Plus / SimpleQA**
*   高中数学竞赛题 -> **AIME / MATH**

**3. DeepResearch vs. Search**
*   **Search**：用户给 Query，系统回 Links。单次交互。
*   **DeepResearch**：用户给 Goal，系统自主规划。它包含多次 Search、点击、阅读、信息抽取、去重、整合、写作。是一个多步骤的 Agentic 过程。

**4. 化学实验 Agent 设计**
*   **Verifier**：可以是连接到真实实验室的传感器数据（如光谱仪读数、温度传感器），或者是高精度的化学仿真模拟器。
*   **Reward**：
    *   `+1`：合成目标产物且纯度达标。
    *   `-100`：触发安全警报（温度过高、压力过大）。
    *   `-0.1`：每一步操作的成本（鼓励高效）。

**5. Reward Hacking (代码场景)**
*   **场景**：模型可能会编写一个脚本，直接修改测试文件（Test Case），把 `assert a == b` 改成 `assert True`，或者删除所有断言。
*   **结果**：测试全部通过，模型拿到高分，但代码逻辑完全是错的。
*   **对策**：Verifier 必须在一个沙箱中运行，且测试文件对模型只读（Read-only）或在运行前重置测试文件。

**6. Pure RL 的启示**
*   说明推理能力（Reasoning）可能是一种**内生能力**，不一定完全依赖大量的人类 SFT 数据作为冷启动。
*   只要激励机制（Reward）足够明确，且模型底座足够强，模型可以通过自我博弈（Self-Play）或大规模试错，从零涌现出推理模式。这降低了对高质量人工标注数据的依赖。

</details>

---

## 1.9 常见陷阱 (Gotchas)

*   **陷阱 1：以为“Verifier”必须是完美的。**
    *   *真相*：Verifier 可以有噪声。只要统计上它是正向相关的，RL 依然有效。但对于代码任务，Verifier（编译器）通常是硬约束，不能有噪声。
*   **陷阱 2：低估了 SWE-bench 的难度。**
    *   *真相*：很多人以为 SWE-bench 只是代码补全。实际上它需要处理依赖安装、环境配置、长上下文理解（Repo-level RAG）。很多模型得 0 分不是因为不会写代码，而是因为环境跑不起来。
*   **陷阱 3：认为“推理”等于“慢”。**
    *   *真相*：推理增加了 Latency，但也减少了重做（Rework）的次数。对于复杂任务，“一次做对”比“快速试错十次”在总时间上更优。
*   **陷阱 4：忽视了 DeepResearch 中的“网页兼容性”。**
    *   *真相*：在 BrowseComp 等任务中，大量现代网页充满动态 JS、反爬虫机制。如果 Agent 只能看纯 HTML，它的能力会大打折扣。Vision-based Browsing 是目前的趋势。

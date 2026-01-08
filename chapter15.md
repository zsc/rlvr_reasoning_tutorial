# Chapter 15｜课程项目：从 Bench 复现到系统搭建

> **本章目标**：
> 1.  提供四个不同方向的“顶点项目”（Capstone Project）详细设计规范，覆盖 **Math/Logic (RLVR)**、**DeepResearch**、**SWE Agent** 和 **Multimodal**。
> 2.  建立“系统设计书”的编写标准，学会定义输入输出、评测指标、基准线（Baseline）和消融实验。
> 3.  掌握实验设计（Experimental Design）的核心方法论，特别是如何量化“推理时间计算（Test-time Compute）”的投入产出比。
>
> **前置知识**：建议完成前十四章的学习，特别是 Chapter 5（评测）、Chapter 10-11（搜索与 DeepResearch）及 Chapter 13（环境构建）。

---

## 15.1 项目导读：工程严谨性 (Engineering Rigor)

在推理模型和 Agent 领域，写一个能跑通的脚本往往很容易，但构建一个**鲁棒（Robust）、可复现（Reproducible）、可度量（Measurable）**的系统却非常困难。本章要求读者以“发一篇顶会 Paper”或“上线一个企业级 Feature”的标准来对待课程项目。

一个合格的工程项目应包含以下五个维度：
1.  **架构解耦**：推理策略（Policy）、环境（Env）、验证器（Verifier）必须是独立的模块。
2.  **数据闭环**：数据不仅用于测试，还应包含如何从失败案例中提取“负样本”用于迭代。
3.  **基准（Baseline）建设**：必须证明你的方法比简单的 Prompting 或暴力搜索更好。
4.  **成本/延迟分析**：推理能力的提升往往伴随着 Token 和时间的指数级消耗，必须绘制 Trade-off 曲线。
5.  **失败模式分析**：不仅要看 Pass Rate，更要看 Agent 是怎么“死”的（死循环、幻觉、工具报错）。

---

## 15.2 项目选题 A：推理模型评测复现 (The Benchmarker)

**方向**：基础研究、RLVR 验证、数学/逻辑推理。
**核心任务**：复现并量化“推理时间计算（Test-time Compute）”对性能的影响。通过在 GSM8K / MATH / AIME 等基准上实施高级搜索策略，验证 OpenAI o1 或 DeepSeek-R1 的核心假设。

### 15.2.1 系统架构设计

该项目侧重于**算法策略**而非外部交互。核心是构建一个可插拔的“搜索控制器”。

```ascii
[输入问题集] (e.g., MATH dataset)
      |
      v
+-----------------------+       +-------------------------+
|  搜索控制器 (Searcher)| <---> |  策略模型 (Policy LLM)  |
|  - 负责维护搜索树      |       |  - 生成 Next Step       |
|  - 决定回滚/剪枝       |       |  - 生成完整 CoT         |
+-----------------------+       +-------------------------+
      |        ^
      |        | (评分/反馈)
      v        |
+-----------------------+
|  验证器 (Verifier/RM) |
|  - 过程奖励 (PRM)     |
|  - 结果奖励 (ORM)     |
+-----------------------+
      |
      v
[候选路径池] -> [聚合策略 (Majority Vote / Best-of-RM)] -> [最终答案]
```

### 15.2.2 关键实现细节
1.  **生成器配置**：支持 `temperature` 采样，支持 `n` (每次生成样本数)。
2.  **验证器实现**：
    *   **Rule-based**：对于格式固定的答案（如 $\boxed{42}$），检查格式是否合规。
    *   **Model-based**：训练或 Prompt 一个小模型作为 Judge，给步骤打分。
    *   **Self-consistency**：不依赖 RM，纯粹靠生成 64 条路径取众数。
3.  **搜索算法**：实现至少两种：
    *   **Best-of-N**：并行生成 N 条，由 RM 选最好的。
    *   **Tree Search (BFS/DFS)**：逐步生成，每步由 RM 打分，低分剪枝。

### 15.2.3 核心实验变量 (The Variables)
你需要设计实验来回答以下问题（选 1-2 个）：
*   **Scaling Law of Inference**：随着采样数 $N$ ($2^0, 2^1, ..., 2^6$) 的增加，Pass@1 的提升是否呈现对数线性关系？在哪一点饱和？
*   **Verifier vs. Voter**：对比“训练过的 RM”与“简单的多数投票”在选择答案时的准确率。RM 在难题上是否比投票更有效？
*   **自我纠错能力**：给模型提供错误的中间步骤，测试其后续生成中是否有“Wait, this looks wrong”的自我修正行为。

---

## 15.3 项目选题 B：DeepResearch 报告生成系统 (The Researcher)

**方向**：RAG、长文本生成、复杂信息检索、Agentic Workflow。
**核心任务**：构建一个类似 SFR-DeepResearch 或 Tongyi DeepResearch 的系统。给定一个模糊的研究话题，系统需要进行“递归式搜索”，生成一份包含丰富引用、逻辑严密的长篇研究报告（3000字+）。

### 15.3.1 系统架构设计 (Manager-Worker 模式)

DeepResearch 的核心是**“边想边搜”**与**“去重合成”**。

```ascii
[用户话题] (e.g., "固态电池最新商业化进展及头部玩家对比")
      |
      v
+------------------------------------------------------------+
|  Global Manager (Planner)                                  |
|  - 维护全局状态：已收集事实 (Knowledge Graph)、待查缺口    |
|  - 决策：继续深入子话题 A？还是转向子话题 B？还是结束？    |
+------------------------------------------------------------+
      | (分发子任务)           ^ (汇总摘要/证据)
      v                       |
+---------------------------+ |
|  Research Worker (Agent)  | |
|  - 动作循环：             | |
|    Query -> Search ->     | |
|    Select -> Read ->      | |
|    Extract -> Reflect     | |
+---------------------------+ |
      | (Web/Docs)            |
      v                       |
[互联网 / 知识库]              |
                              |
      +-----------------------+
      |
      v
[Writer] (整合所有证据，解决冲突，生成带引用的 Markdown 报告)
```

### 15.3.2 关键挑战与设计规范
1.  **去重机制 (Deduplication)**：
    *   如果 Manager 派发了两个相似的任务，如何避免 Worker 阅读同一篇网页？
    *   *Rule-of-thumb*：维护一个全局 URL 访问记录 Set；对抓取的文本计算 SimHash。
2.  **停止条件 (Stopping Criteria)**：
    *   不能只设 `MAX_STEPS`。需实现“信息饱和度检测”：如果连续 3 次搜索提取到的新事实（New Facts）少于阈值，则该分支停止。
3.  **引用对齐 (Citation Grounding)**：
    *   生成的报告中 `[3]` 必须严格指向 URL 3。
    *   *Rule-of-thumb*：在 Writer 的 Prompt 中强制注入 `{id}: {content}` 映射表，并要求禁止编造 ID。

### 15.3.3 交付物要求
*   **报告质量评测**：使用 BrowseComp 或自定义的 10 个高难问题，对比“单次搜索 RAG”与“DeepResearch Agent”的回答。
*   **轨迹可视化**：绘制一个 Mermaid 流程图，展示从根问题到子问题，再到网页的访问路径。

---

## 15.4 项目选题 C：SWE-bench 风格修复 Agent (The Engineer)

**方向**：代码生成、软件工程、Docker/沙箱、反馈循环。
**核心任务**：给定一个 GitHub Issue 描述和一个代码仓库，让 Agent 自动定位问题、复现 Bug、编写补丁并通过测试。这是目前 AI 落地最难也最有价值的方向。

### 15.4.1 系统架构设计 (环境交互优先)

此项目重在**环境反馈**。代码不能只看，必须跑。你必须构建一个沙箱。

```ascii
[Issue Description] + [Repo Codebase]
      |
      v
+------------------+       +-----------------------------+
|  Agent (Coder)   | <---> |  执行环境 (Docker Container)|
+------------------+       +-----------------------------+
      |                         ^
      | 1. 探索 (Explore)       |
      | - ls, find, grep        |
      | - read_file             |
      | ------------------------> (返回文件结构/内容)
      |
      | 2. 定位与复现 (Locate & Reproduce)
      | - 编写 reproduce.py     |
      | - run reproduce.py      |
      | ------------------------> (返回 Error/Fail - 确认问题存在)
      |
      | 3. 修复 (Edit)          |
      | - edit_file (diff)      |
      | ------------------------> (返回 Apply Success)
      |
      | 4. 验证 (Verify)        |
      | - run reproduce.py      |
      | - run existing tests    |
      | ------------------------> (返回 Pass/Fail)
      |
      v
[提交 Patch]
```

### 15.4.2 关键设计点
1.  **Reproducer 是核心**：强制 Agent 在改代码前，必须先写出一个能复现 Bug 的脚本（Fail-to-Pass 模式）。这是区分“瞎猜”和“真正修复”的金标准。
2.  **上下文管理**：仓库代码太大，无法放入 Context。需要实现：
    *   **Repo Map**：基于树结构的简略代码索引。
    *   **检索工具**：基于符号（Symbol）或关键词的搜索。
3.  **Linting 拦截**：在运行测试前，增加一步静态语法检查（Syntax Check），防止因少个括号导致运行浪费时间。

### 15.4.3 交付物要求
*   **Pass Rate**：在 SWE-bench Lite (前 20-50 题) 上的通过率。
*   **轨迹日志**：展示一个完整任务的交互过程（Agent 输入 -> 环境 stdout/stderr -> Agent 思考）。

---

## 15.5 项目选题 D：多模态研究助手 (The Analyst)

**方向**：Vision-Language Model (VLM)、文档理解、图表推理。
**核心任务**：处理包含大量图表、流程图、表格的 PDF 文档（如财报、技术白皮书）。回答需要跨文本和图表推理的问题（例如：“根据图3的增长率，推算文本中提到的2025年目标是否合理？”）。

### 15.5.1 系统架构设计 (多路召回与对齐)

```ascii
[PDF 文档]
   |
   +--- (文本路径) ---> [Layout解析] ---> [Text Chunks] ---> [Vector DB (Text)]
   |
   +--- (视觉路径) ---> [截图/Crop] ---> [VLM Captioning] ---> [Vector DB (Image Desc)]
                                     |
                                     v
                                [原始图片库 (Raw Images)]

[用户提问]
    |
    v
[Router/Query Rewrite] --> 检索文本 + 检索图片
    |
    v
[VLM Reasoner] (输入：问题 + 文本片段 + 原始图片 + 图片标题)
    |
    v
[CoT 推理：先读图，再读文，最后合成]
    |
    v
[答案 + 证据定位 (Bounding Box 或页码)]
```

### 15.5.2 关键设计点
1.  **跨模态验证**：如果文本说“增长了”，但图表显示“下降了”，模型应报告冲突（Conflict Detection）。
2.  **分辨率策略**：Seed1.5-VL 或 GPT-4o 对高分辨率图支持较好，但 Token 贵。需设计切图（Cropping）或降采样策略。
3.  **表格处理**：对于密集表格，VLM 直接看图容易出错。增加一个工具：将表格图片 OCR 转为 Markdown/CSV，辅助 VLM 推理。

---

## 15.6 实验设计模板：科学方法的必修课

无论选择哪个项目，单纯跑通是不够的。必须按照以下结构进行实验设计。

### 15.6.1 必须包含的对照组 (Baselines)
1.  **Zero-shot Direct**：不思考，直接问模型（Baseline 下界）。
2.  **Basic CoT**：仅使用 Prompt `Let's think step by step`，不使用工具或复杂循环（Baseline 中界）。
3.  **Your System**：你的完整方案。
4.  *(可选)* **Oracle / Human Upper Bound**：如果资源允许，人工评估最佳可能结果（理论上界）。

### 15.6.2 消融研究 (Ablation Studies)
通过“控制变量法”证明你系统的某个模块是有效的，而不是运气好。
*   **Without Verifier**：如果去掉验证器/复现脚本，成功率下降多少？ -> 证明验证模块的价值。
*   **Without Search**：如果禁止上网，只靠模型内知识，幻觉增加了多少？ -> 证明检索的价值。
*   **Loop Limit**：将迭代轮数从 5 轮减到 1 轮，效果差多少？ -> 证明“慢思考”的价值。

### 15.6.3 评估指标 (Metrics)
不要只看 Pass Rate。
*   **正确性 (Accuracy)**：Pass@1, Pass@k。
*   **可信度 (Grounding)**：引用准确率（Citation Precision），即引用的链接是否真的支持论点。
*   **效率 (Efficiency)**：
    *   **Token Cost**：解决一个问题平均花费多少美元？
    *   **Latency**：平均耗时多少秒？
    *   **Tokens/Success**：每获得一个成功解答，需要消耗多少 Token（衡量性价比）。

---

## 15.7 交付物模板与评分标准 (Rubric)

### 15.7.1 最终报告结构 (Proposal & Final Report)
1.  **摘要 (Abstract)**：150 字，概括任务、方法、核心结论（例如：“引入动态停止机制后，Token 消耗减少 30% 但准确率持平”）。
2.  **方法 (Methodology)**：
    *   系统架构图（ASCII 或 Mermaid）。
    *   关键 Prompt 策略（描述 Chain 怎么串的）。
    *   工具/环境定义（输入输出 Schema）。
3.  **实验设置 (Setup)**：
    *   数据集来源与预处理。
    *   基座模型（DeepSeek-V3, GPT-4o, Llama-3, etc.）。
    *   评测指标的具体计算公式。
4.  **结果 (Results)**：
    *   主表（Main Table）：对比 Baseline 和 Your System 的各项指标。
    *   消融实验表：证明各模块贡献。
    *   成本-效果曲线图。
5.  **案例分析 (Case Studies)**：
    *   **Good Case**：系统展现出惊人推理能力的例子（High-light）。
    *   **Bad Case**：系统陷入死循环、产生严重幻觉或被环境卡住的例子（Failure Analysis）。
6.  **结论与展望**。

### 15.7.2 评分维度 (Rubric)

| 维度 | 权重 | 评分标准 (5分制) |
| :--- | :--- | :--- |
| **可复现性** | 30% | Prompt 公开，数据流程清晰，代码逻辑（伪代码）无歧义，他人可据此复现。 |
| **系统完整度** | 25% | 包含完整的输入处理、推理循环、输出验证；有异常处理机制（Retry/Timeout）。 |
| **实验深度** | 25% | 包含 Baseline 对比、消融实验和成本分析；不仅仅是堆砌 Feature。 |
| **洞察力** | 20% | 对 Bad Case 的分析深入，能指出模型能力的边界（如“模型不擅长处理否定句中的逻辑链”）。 |

---

## 15.8 本章习题

### 基础题
1.  **指标定义**：为“DeepResearch 报告生成”项目定义 3 个具体的量化指标。除了“用户满意度”外，如何用自动化脚本衡量“引用质量”？
2.  **基准选择**：如果你要复现 DeepSeek-R1 的数学推理能力，你会选择哪些数据集？为什么不能只用 GSM8K？
3.  **成本估算**：假设你使用 SWE-bench 进行评测，每个 Issue 平均需要 Agent 进行 5 轮交互，每轮消耗 4k input / 1k output tokens。若你有 100 个 Issue，按当前主流 API 价格（如 $2.5/M input, $10/M output），请估算一次完整评测的成本。

### 进阶题
4.  **消融设计**：在 SWE-bench Agent 中，设计一个消融实验来验证“先写复现脚本（Reproducer）再修代码”这一策略的必要性。你需要对比哪两个具体的配置？
5.  **失败模式预测**：在多模态财报分析项目中，预测 3 种 VLM 可能出现的特有幻觉（不同于纯文本模型的幻觉），并提出基于规则的检测方法。
6.  **验证器陷阱**：在项目 A（数学推理）中，如果你训练了一个 Reward Model，但发现它对“错误答案但步骤很长”的回复给分很高，这叫什么现象？你会如何在实验设计阶段监控这种现象？

### 挑战题（项目提案）
7.  **撰写 Proposal**：从上述 A/B/C/D 中任选一个（或自拟），按照 15.7.1 的结构，撰写一份 500 字左右的项目提案（Proposal）。重点描述你的**验证策略**（即系统如何知道自己做对了）和**风险控制**（如何防止 Token 爆炸）。

---

### 习题参考答案

<details>
<summary>点击展开参考答案</summary>

#### 基础题答案

1.  **DeepResearch 指标**：
    *   **Citation Recall (引用召回率)**：提取报告中的 URL，爬取网页内容，使用 NLI (Natural Language Inference) 模型判断网页内容是否蕴含（Entail）报告中的陈述。
    *   **Information Density (信息密度)**：有效事实数 / 总字数。
    *   **Format Compliance (格式合规率)**：Markdown 结构是否正确，引用标记是否为 `[x]` 格式。

2.  **基准选择**：
    *   **GSM8K**：由于过于流行，大概率已被模型训练集污染，无法测试真实推理能力。
    *   应加入 **MATH**（覆盖更广的数学领域）、**AIME**（竞赛难度，测试深层推理）、**LiveBench-Math**（最新题目，防污染）。

3.  **成本估算**：
    *   单轮成本：(4k * $2.5 + 1k * $10) / 1000k = $0.01 + $0.01 = $0.02。
    *   单题成本：5 轮 * $0.02 = $0.10。
    *   总成本：100 题 * $0.10 = $10.00。
    *   *注意*：实际工程中需乘以 3 倍的安全系数（用于 Retry、Context 膨胀、System Prompt 开销），预算建议设为 $30 - $50。

#### 进阶题答案

4.  **消融设计**：
    *   **配置 A（实验组 - Reproducer First）**：Prompt 强制要求 "Step 1: Create a `reproduce.py` that fails. Step 2: Fix code..."，且环境会在 Agent 提交修复前自动运行该脚本确认 Fail -> Pass。
    *   **配置 B（对照组 - Direct Fix）**：Prompt 仅要求 "Fix the issue provided in description"，直接修改代码并运行仓库原有的测试套件。
    *   **预期差异**：配置 A 能拦截那些“通过了旧测试但没修复新 Bug”的假阳性案例。

5.  **多模态幻觉与检测**：
    *   **位置幻觉**：VLM 说“如左上角所示”，但实际在右下角。-> 检测：OCR 提取文字坐标，计算中心点位置。
    *   **趋势幻觉**：图表下降，VLM 说上升。-> 检测：若图表简单，用 CV 算法提取曲线斜率；或对比文本中的“-5%”与 VLM 生成的“增长”。
    *   **颜色/图例混淆**：把蓝色柱子当成红色图例。-> 检测：通过 Color Histogram 辅助判断。

6.  **验证器陷阱**：
    *   现象：**Reward Hacking (奖励黑客)** 或 **Length Bias (长度偏见)**。
    *   监控：保留一个“人类标注的 Golden Set (含正确和错误过程)”。在训练/评测过程中，定期计算 RM 在 Golden Set 上的准确率。如果 RM 给 Golden Set 中的错误长思维链打高分，说明过拟合了长度特征。

#### 挑战题（Proposal 示例 - DeepResearch）

**项目标题**：基于动态信息熵阈值的深度研报 Agent

**摘要**：
构建一个能够自动撰写行业分析报告的 Agent。重点研究“停止搜索”的策略，对比固定轮数搜索与基于信息熵增益的动态停止策略。

**验证策略 (Verifier Strategy)**：
采用双重验证机制：
1.  **事实冲突验证**：每次 Worker 提取新信息后，调用一个小模型 Judge 对比新信息与全局知识库，标记冲突（Conflict）或冗余（Redundant）。
2.  **覆盖度验证**：在 Manager 层面，维护一个“问题分解树”。只有当所有子问题的叶节点都关联了至少 2 个独立来源的证据时，才允许进入写作阶段。

**风险控制 (Risk Control)**：
1.  **全局 Budget**：设置最大 Token 上限（如 50k tokens/task）和最大 API 调用花费。
2.  **死循环熔断**：检测连续 3 次 Action 重复（如反复访问同一 URL），强制跳出或降级策略。
3.  **生成长度限制**：限制 Worker 的摘要输出长度，防止 Context 溢出。

</details>

---

## 15.9 常见陷阱 (Gotchas)

在实施这些项目时，你可能会遇到以下“坑”：

*   **陷阱 1：LLM-as-a-Judge 的偏见**：你用 GPT-4o 评估你的模型，结果发现你的模型分数很高。**原因**：模型往往偏爱自己生成的风格（Self-preference），或者偏爱长答案。**对策**：务必混入一定比例的人工复核，计算人类与 LLM 评分的一致性（Pearson Correlation）。
*   **陷阱 2：测试集泄漏 (Data Contamination)**：你的模型表现极好，结果一看训练数据，里面包含了测试题。**对策**：使用最新的、模型训练截止日期之后的题目（如最新的 Codeforces 比赛题或上周的 arXiv 论文）。
*   **陷阱 3：环境搭建的时间黑洞**：特别是在做 SWE-bench 类项目时，搭建一个能跑通 Docker、能安装所有 Python 依赖的环境，往往比写 Agent 逻辑本身花的时间还多。**对策**：直接使用现成的 Docker 镜像（如 SWE-bench 官方提供的），不要试图从零构建 OS。
*   **陷阱 4：忽略温度的影响**：在做 Baseline 对比时，Zero-shot 用了 `temp=0`，而你的 CoT 用了 `temp=0.7`。这会导致比较不公平。**对策**：所有对比实验应明确固定采样参数，或者报告 Best-of-N 的 N 值。

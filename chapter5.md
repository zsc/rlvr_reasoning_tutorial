# Chapter 5｜评测与基准全景：从数学到 Agent，从 BrowseComp 到 SWE-bench

## 1. 开篇：定义“思考”的标尺

在 RLVR（Reinforcement Learning with Verifiable Rewards）和推理模型（Reasoning Models）的语境下，评测（Evaluation）的角色发生了根本性转变：它从**“对知识的考查”**转变为**“对搜索过程和策略的考查”**。

对于 OpenAI o1、DeepSeek-R1 或 SWE-agent 这类系统，我们不再关注“它是否知道拿破仑哪一年去世”（这是知识），我们关注的是“面对一个从未见过的复杂数学猜想或 GitHub Issue，它能否通过分解、假设、验证、工具调用，最终逼近正确答案”（这是推理）。

本章将构建一个多维度的评测坐标系，帮助读者从**静态推理**（Math/Code）走向**动态交互**（Agent/Tools），最终到达**开放世界研究**（DeepResearch）。

**本章学习目标**：
1.  **建立全景图**：掌握 Math, Code, Agent, Vision, DeepResearch 五大领域的 SOTA 基准。
2.  **理解机制**：深入 SWE-bench 的 Docker 容器机制和 BrowseComp 的 WARC 快照机制。
3.  **RLVR 对齐**：学会识别哪些 Benchmark 提供“稠密奖励”（适合过程监督），哪些提供“稀疏奖励”（适合结果监督）。
4.  **防污染与鲁棒性**：掌握 LiveCodeBench 和动态数据生成的方法，对抗“背题”。

---

## 2. 评测金字塔与 RLVR 适配性

为了训练强推理模型，我们需要不同粒度的反馈信号。以下是评测基准的金字塔结构：

```ascii
+-----------------------------------------------------------------------+
| LEVEL 4: 开放世界探索 (Deep Research & Autonomous Exploration)        |
| Benchmarks: GAIA, BrowseComp-Plus, WebWalkerQA, Humanity's Last Exam  |
| -> 特征：环境不可控、多步长(100+ steps)、奖励极其稀疏、多模态输入     |
| -> RLVR 挑战：如何设计中间奖励？如何保证环境可复现？                  |
+-----------------------------------------------------------------------+
| LEVEL 3: 工程与工具交互 (Engineering & Tool Use)                      |
| Benchmarks: SWE-bench, τ-bench, Berkeley Function Calling             |
| -> 特征：环境半可控(Docker/Simulators)、状态有记忆、有明确执行结果    |
| -> RLVR 价值：编译器和单元测试是完美的 Verifier                       |
+-----------------------------------------------------------------------+
| LEVEL 2: 封闭域高难推理 (Hard Reasoning - Closed World)               |
| Benchmarks: MATH, AIME, GPQA, LiveCodeBench, Codeforces               |
| -> 特征：答案唯一(Exact Match)、过程复杂、无外部环境干扰              |
| -> RLVR 价值：最佳的“冷启动”训练场，适合训练 CoT 模式                 |
+-----------------------------------------------------------------------+
| LEVEL 1: 基础能力 (Basic Competency - Deprecated for Reasoning)       |
| Benchmarks: MMLU, GSM8K, HumanEval                                    |
| -> 特征：单步或浅层推理，模型极易过拟合，已饱和                     |
+-----------------------------------------------------------------------+
```

---

## 3. 数学与科学推理：纯粹逻辑的试金石

这是 Reasoning Model（如 o1, DeepSeek-R1）的基础训练场。其核心价值在于**答案的确定性**允许我们进行大规模的强化学习。

### 3.1 核心基准详解

*   **GSM8K (Grade School Math 8K)**
    *   **现状**：SOTA 模型已达 95%+，对于强模型已失去区分度。
    *   **RLVR 用途**：仅作为“冒烟测试”（Smoke Test），确保模型没有遗忘基础算术逻辑。

*   **MATH (Mathematics for Machine Learning)**
    *   **构成**：12,500 道竞赛级题目，涵盖代数、几何、数论、计数、微积分等。
    *   **评测难点**：
        *   **格式清洗**：模型输出的 `\frac{1}{2}` 和 `0.5` 需要归一化。
        *   **等价性判定**：需要符号计算库（如 SymPy）来判断 $x+y$ 与 $y+x$ 是否相等，而不仅仅是字符串匹配。
    *   **RLVR 价值**：难度分层极佳，适合用于训练奖励模型（Reward Model）。

*   **AIME / AMC / OlympiadBench**
    *   **定位**：美国数学邀请赛及国际奥赛题。这是目前 o1 类模型的主战场。
    *   **特征**：题目通常需要极长的 CoT（思维链），且往往包含陷阱。
    *   **Pass@K 意义**：在此类高难基准上，Pass@1 低但 Pass@64 高，意味着模型具备“灵感”，但缺乏“定力”（验证能力）。

*   **GPQA (Google-Proof Q&A)**
    *   **设计哲学**：由生物、物理、化学博士编写。题目设计原则是“外行即使拿着 Google 搜索，如果不懂原理也选不对”。
    *   **防作弊**：旨在对抗简单的 RAG（检索增强）。它迫使模型必须**内化**科学原理，并进行多步逻辑推演。
    *   **Diamond 子集**：专家人类准确率仅 65%，非专家 <20%，而强推理模型正在逼近专家水平。

### 3.2 规则经验 (Rule of Thumb)
*   **训练时**：使用 MATH 和 Codeforces 数据，因为它们有明确的验证器（Answer Check / Test Cases）。
*   **评测时**：使用 AIME 和 GPQA，因为它们更能代表泛化推理能力，且相对较难被“背诵”。

---

## 4. 代码与软件工程：从刷题到修 Bug

代码是唯一具有**客观、可执行、细粒度反馈**的领域，是 RLVR 最肥沃的土壤。

### 4.1 算法与片段生成 (The "LeetCode" Level)
*   **HumanEval / MBPP**：经典的函数级补全。对于强模型已饱和。
*   **LiveCodeBench (LCB)**：
    *   **反污染机制**：**持续更新**。它每月从 LeetCode、AtCoder、Codeforces 抓取最新比赛题目。确保评测时题目一定在模型的“知识截止日期”之后。
    *   **三维能力**：
        1.  **Generation**：写代码解题。
        2.  **Self-Repair**：给定错误代码和报错信息，进行修复。
        3.  **Test Output Prediction**：给定代码和输入，预测输出（代码模拟执行能力）。

### 4.2 仓库级软件工程 (The "Senior Engineer" Level)
*   **SWE-bench / SWE-bench Verified**
    *   **任务定义**：解决真实 GitHub 仓库（如 Django, scikit-learn, flask）中的 Issue。模型获得整个代码库权限，需提交 `git diff`。
    *   **评测流程（Harness）**：
        1.  **环境快照**：基于 Issue 提交前的 commit 构建 Docker 镜像。
        2.  **应用补丁**：将模型的 Patch 应用。
        3.  **Fail-to-Pass (F2P)**：运行针对该 Bug 新增的测试用例。模型必须让其**通过**（证明 Bug 被修好了）。
        4.  **Pass-to-Pass (P2P)**：运行仓库原有的测试用例。模型必须让其**保持通过**（证明没有引入 Regression）。
    *   **Verified 版本**：原版中很多 Issue 描述模糊或环境无法搭建。Verified 版由人工筛选了 ~500 个高质量任务，是目前的黄金标准。

*   **RepoBench**：侧重于**跨文件上下文检索**（Context Retrieval）和补全，考察模型“在几万行代码中找定义”的能力。

---

## 5. Agent 与工具调用：协议、规划与记忆

### 5.1 工具使用的语法与协议
*   **Berkeley Function Calling Leaderboard (BFCL)**：
    *   **侧重**：AST（抽象语法树）级别的准确性。
    *   **考点**：参数类型错误、缺失参数、幻觉参数、多函数并发调用、嵌套调用。

### 5.2 状态一致性与长期记忆
*   **τ-bench (Tau-bench)**：
    *   **痛点解决**：很多 Agent 评测是单轮的。τ-bench 模拟了订票、零售等场景的**连续对话**。
    *   **核心考点**：**World State Consistency**。例如，用户第 1 轮说“我要红色的”，第 5 轮说“算了还是改回第一轮那个颜色”，Agent 必须记得那是红色，并更新数据库状态。
    *   **Verifier**：它使用一个隐藏的数据库作为 Ground Truth，验证 Agent 的操作是否与用户意图严格一致。

### 5.3 综合助理能力
*   **GAIA (General AI Assistants)**
    *   **设计理念**：Conceptually simple, computationally hard.
    *   **例子**：“请找出附件 Excel 中所有并在 2023 年增长率超过 5% 的公司，并制作一个 PDF 简报。”
    *   **难度分级**：Level 1（简单查找）到 Level 3（多步、多模态、工具组合）。Level 3 是目前 Agent 的分水岭。

---

## 6. DeepResearch 与浏览：在信息海洋中游泳

这是目前“思考型模型”最前沿的应用——像人类研究员一样上网、阅读、整理、写作。

### 6.1 浏览环境与复现性 (Reproducibility)
RLVR 训练 Agent 上网最大的痛点是**互联网在变**。今天搜“OpenAI 股价”和明天搜，结果不同，奖励函数就会失效。

*   **BrowseComp / BrowseComp-Plus**
    *   **核心技术：WARC (Web ARChive)**。它不让 Agent 访问公网，而是访问一个本地的“Wayback Machine”。
    *   **工作流**：
        1.  录制：在特定时间点爬取任务相关的网页，保存为 `.warc` 文件。
        2.  重放：评测时，启动本地代理服务器。Agent 发出的 URL 请求被拦截，返回 WARC 中的静态内容。
    *   **价值**：保证了**环境冻结**。无论何时跑评测，Agent 看到的网页内容由像素级的一致性，这对于 RL 训练至关重要。

*   **BrowseComp-ZH**：
    *   针对中文互联网（微信公众号、知乎、今日头条）的特有结构（强移动端适配、动态加载、登录墙）进行适配的基准。

### 6.2 深度研究能力
*   **WebWalkerQA**
    *   **考点**：**结构化遍历**。
    *   **例子**：“统计该大学物理系所有教授的 h-index 平均值。”
    *   **能力要求**：Agent 不能只搜一次。它必须进入系主页 -> 找到教职员工列表 -> 遍历每个人 -> 搜索 Scholar -> 统计。

*   **SimpleQA (OpenAI)**
    *   **考点**：**事实准确性**与**校准（Calibration）**。
    *   **关键指标**：不仅看正确率，还看 **F1 Score**（回答了且答对）和 **Not Answered Rate**（不知道时选择闭嘴）。这用于惩罚幻觉。

*   **Humanity’s Last Exam (HLE)**
    *   **定位**：超高难度多模态问答。
    *   **内容**：涵盖无法通过简单搜索解决的学术难题，必须结合搜索到的长文档、图表进行复杂的推理和计算。

---

## 7. 视觉与多模态推理 (Vision-Reasoning)

*   **MMMU (Massive Multi-discipline Multimodal Understanding)**
    *   专家级多模态基准，涵盖艺术、商业、科学等。类似于“带图的 GPQA”。
*   **MathVista**
    *   视觉数学推理。例如几何题读图、函数图像分析。
*   **VCR (Visual Commonsense Reasoning)**
    *   不仅选答案，还要选“理由”（Rationale）。
*   **RLVR 关注点**：**Grounding（落地/溯源）**。即模型生成的推理过程，是否真的对应图片中的某个区域（Bounding Box），而不是瞎编。

---

## 8. 评测方法论与指标体系

### 8.1 常用指标 (Metrics)
1.  **Pass@1**：贪婪解码或低温采样一次的准确率。代表模型的**可靠性**。
2.  **Pass@N (Best-of-N)**：采样 N 次，只要有一次对就算对。代表模型的**探索上限**。
3.  **Majority Voting (Pass@Maj)**：采样 N 次，取出现最多的答案。通常用于提升最终性能。
4.  **Cost / Time per Task**：在 DeepResearch 中，完成任务所消耗的 Token 数和时间。
5.  **Success Rate (SR)** vs. **Goal Completion Rate (GCR)**：在 Agent 任务中，SR 通常指完全正确，GCR 可能指部分完成。

### 8.2 LLM-as-a-Judge 的修正
直接用 GPT-4 打分存在 **Verbosity Bias**（偏好长回复）。在 RLVR 评测中，应尽量采用：
*   **确定性校验**：Regex 提取答案、代码执行、API 状态断言。
*   **Reference-based Judge**：给 Judge 模型提供详细的“金标准答案”和“评分细则（Rubric）”，而不是让它凭感觉打分。

### 8.3 数据防污染 (Decontamination)
*   **N-gram Overlap**：检查测试集题目是否在预训练语料中出现过。
*   **Dynamic Evaluation**：如 LiveCodeBench，使用模型训练后才产生的数据。
*   **Synthetic Alteration**：对数学/代码题目进行变量重命名、数值替换、逻辑取反，构建“变体集”。

---

## 9. 本章小结

1.  **RLVR 的燃料是 Verifier**：在选择基准时，优先选择那些能提供**确定性反馈**的任务（MATH, SWE-bench, BrowseComp）。
2.  **拒绝“静态考试”**：对于 Agent 能力，必须使用包含环境交互的基准（Docker 容器、WARC 快照），静态 QA 无法反映真实的规划能力。
3.  **区分“背诵”与“推理”**：使用 LiveCodeBench 和 GPQA 来剥离模型的记忆能力，迫使其展示推理能力。
4.  **DeepResearch 正在成为新战场**：评测重点从“单点问答”转向“长程研究报告”，关注 BrowseComp 和 GAIA Level 3。

---

## 10. 练习题

### 基础题

**Q1. SWE-bench 的判定逻辑**
在 SWE-bench 中，如果一个模型生成的补丁让所有 `fail_to_pass` 测试都通过了，但导致了一个 `pass_to_pass` 测试失败，这个任务算成功吗？这反映了软件工程中的什么概念？

<details>
<summary>点击查看提示与参考答案</summary>

**提示**：
*   修好 Bug 很重要，但不破坏现有功能更重要。
*   想一想“回归”这个词。

**参考答案**：
*   **不算成功**。任务会被判定为失败。
*   这反映了软件工程中的**回归测试（Regression Testing）**概念。即修复新问题的代码不能破坏系统中原有的正常功能。在 RLVR 训练代码 Agent 时，必须同时给予“修复奖励”和“无回归惩罚”，否则模型倾向于删除大量代码来“碰巧”通过新测试。
</details>

**Q2. 指标理解**
某推理模型在 MATH 数据集上 Pass@1 为 40%，Pass@64 为 85%。这说明该模型处于什么状态？如果你是算法工程师，下一步该做什么？

<details>
<summary>点击查看提示与参考答案</summary>

**提示**：
*   Pass@64 很高，说明“能做出来”的潜力很大。
*   Pass@1 低，说明“经常做错”或“不稳定”。

**参考答案**：
*   **状态**：模型具备很强的**潜在推理能力**（能搜索到正确答案），但**策略不稳定**（Zero-shot 表现差），或者缺乏有效的**自我验证**机制。它像一个“偶尔灵光一闪但经常马虎的天才”。
*   **下一步行动**：
    1.  **拒绝采样微调（RFT）**：利用 Pass@64 生成的大量正确轨迹作为 SFT 数据，进行监督微调，将潜力内化为稳定性。
    2.  **训练 Verifier（验证器）**：训练一个奖励模型来从 64 个候选中挑选最佳答案，从而在推理时提升 Pass@1。
</details>

---

### 进阶题

**Q3. 评测复现性设计**
你正在为公司内部的金融分析 Agent 设计评测集。该 Agent 需要访问 Bloomberg 终端查实时股价并写报告。直接用实时数据评测有什么问题？参照 BrowseComp 的思路，请设计一个改进方案。

<details>
<summary>点击查看提示与参考答案</summary>

**提示**：
*   股价每秒都在变。
*   如果模型今天说“涨了”，明天说“跌了”，怎么判断对错？

**参考答案**：
*   **问题**：
    1.  **不可复现**：每次运行结果不同，无法对比模型迭代前后的效果。
    2.  **无法定义 Ground Truth**：如果评测集的标准答案是写死的（例如“涨幅 2%”），实时数据变化后，标准答案就失效了，会导致误判。
*   **改进方案（Mock / Snapshot）**：
    1.  **数据录制**：抓取某一天的 Bloomberg 数据接口返回（JSON/XML）和相关新闻网页。
    2.  **构建 Mock Server**：搭建一个内部模拟服务，拦截 Agent 对 Bloomberg 的 API 请求，固定返回录制好的数据。
    3.  **静态评测集**：基于录制的数据，编写固定的问答对（例如：“根据录制数据，当日开盘价是多少？”）。
    4.  这样 Agent 无论何时运行，面对的都是“同一天”的市场，评测结果可对比。
</details>

**Q4. 难度分级与 Curriculum**
GAIA 基准将任务分为 Level 1, 2, 3。请分析这种分级对于训练 RLVR 模型的意义（参考 Curriculum Learning）。

<details>
<summary>点击查看提示与参考答案</summary>

**提示**：
*   一开始就做最难的题，RL 往往学不到任何东西（奖励一直为 0）。

**参考答案**：
*   **冷启动意义**：Level 1（简单信息查找）任务容易完成，能为 RL 提供早期的正向奖励（Positive Reward），帮助模型学会基本的工具调用格式。
*   **能力攀升**：Level 2（多步骤）迫使模型学会简单的串行规划。
*   **攻坚**：Level 3（长程、多模态、隐晦指令）用于在模型成熟后进行强化，防止策略陷入局部最优。
*   在 RLVR 中，通常先混合大量 Level 1 和少量 Level 2 进行训练，随着胜率提升，逐渐增加 Level 3 的比例，这被称为**课程学习（Curriculum Learning）**。
</details>

---

### 挑战题

**Q5. 开放设计：DeepResearch 的中间奖励**
DeepResearch 任务（如“写一份 5000 字的行业分析报告”）往往需要数小时运行，只有最后一步才有“好/坏”的评价。对于 RL 来说，奖励太稀疏（Sparse Reward）。
请设计一套**过程奖励（Process Reward）**机制，基于 WebWalker 和 SimpleQA 的思路，在 Agent 研究过程中给予反馈。

<details>
<summary>点击查看提示与参考答案</summary>

**提示**：
*   不要只看结果，看“动作的有效性”。
*   搜到了有用信息吗？链接点对了吗？

**参考答案**：
**设计思路：Dense Rewards for Deep Research**
1.  **相关性奖励（Relevance Reward）**：
    *   每当 Agent 执行搜索或点击链接后，使用一个轻量级模型（如 GPT-4o-mini）判断当前页面内容与 User Query 的相关性。如果相关，给予微小的正奖励 (+0.1)。
2.  **信息获取奖励（Information Gain Reward）**：
    *   维护一个“已获取事实集合”。每当 Agent 将新的、不重复的关键事实写入笔记/草稿区时，给予奖励 (+0.5)。
3.  **结构遍历奖励（Structural Reward - ref WebWalker）**：
    *   如果任务需要遍历（如“所有教授”），每成功访问一个新的、符合模式的子页面，给予奖励。
4.  **死循环/死胡同惩罚（Stagnation Penalty）**：
    *   如果 Agent 连续 N 步在同一个域名下打转且没有提取新信息，给予负奖励。
5.  **引用校验奖励（Citation Reward）**：
    *   在生成报告阶段，每生成一个带有正确 URL 引用的句子，给予奖励；如果引用是 404 或内容不符，给予重罚。
</details>

---

## 11. 常见陷阱与错误 (Gotchas)

*   **陷阱 1：Evaluation Harness 的各种坑**。
    *   *现象*：在跑 SWE-bench 时，Docker 启动失败、依赖包下载超时、Git 冲突。
    *   *应对*：不要低估工程难度。使用官方提供的 Verified 镜像，并预先下载所有依赖到本地缓存。不要在受限网络环境下裸跑 Agent 评测。
*   **陷阱 2：正则表达式的脆弱性**。
    *   *现象*：MATH 评测脚本用正则提取 `\boxed{}` 中的答案，但模型输出了 `\boxed { 0.5 }`（多了空格），导致被判错。
    *   *应对*：使用更鲁棒的解析器（如 sympy 解析或专门的 normalization 函数），并在评测前人工检查 50 个样本的解析情况。
*   **陷阱 3：Test Set Leakage（测试集泄露）**。
    *   *现象*：模型在 LeetCode 旧题上表现神勇，在新题上由人代写。
    *   *应对*：始终关注 Benchmark 的发布日期。对于 Code，必须使用 LiveCodeBench 或自建私有库。
*   **陷阱 4：忽略了“拒答”能力**。
    *   *现象*：强制模型回答所有问题，导致幻觉率飙升。
    *   *应对*：在评测中混入 10% 的无解问题（Unanswerable questions），如果模型编造答案，给予双倍扣分。让模型学会说“根据现有搜索结果，我无法确认...”。

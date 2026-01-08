# Chapter 11｜DeepResearch：长程研究型 Agent

## 1. 开篇：从“一次性搜索”到“在非确定性环境中寻找答案”

普通的 RAG（检索增强生成）解决的是“开卷考试”问题：答案就在某几段文档里，检索到了就能答对。而 **DeepResearch（深度研究）** 解决的是“撰写综述”或“情报分析”问题：答案分散在互联网的各个角落，充满了噪音、冲突和断头路。

在 DeepResearch 中，Agent 不再是一个简单的“问答机”，而是一个**能够自主管理时间、算力和注意力资源的探索者**。它需要在数分钟甚至数小时内，执行数十次甚至上百次搜索、浏览、阅读和筛选操作，最终合成一份包含多源证据、逻辑严密的长篇报告。

**本章学习目标**：
1.  **架构设计**：掌握单体循环（Loop）与多智能体（Team）架构的优劣与适用场景。
2.  **推理机制**：理解为何 o1/DeepSeek-R1 这类推理模型在长程检索中表现优异（Self-Correction 与 Backtracking）。
3.  **RLVR 应用**：学习如何定义“研究奖励”，训练模型学会“这就够了，不用再搜了”或“这里不对，得换个词搜”。
4.  **前沿系统与评测**：深度剖析 SFR-DeepResearch、Tongyi DeepResearch、OpenAI Deep Research 的设计哲学，以及 BrowseComp、WebWalkerQA 等基准测试。

---

## 11.1 DeepResearch 的定义与核心挑战

**DeepResearch** 指的是系统能够自主地对一个宽泛主题进行多步骤的信息搜集、验证和综合的过程。

### 11.1.1 核心特征对比表

| 维度 | 普通 Web Search / RAG | DeepResearch Agent |
| :--- | :--- | :--- |
| **输入** | 具体、封闭的问题<br>*(e.g., "DeepSeek R1的参数量")* | 模糊、开放的目标<br>*(e.g., "分析 DeepSeek R1 对闭源模型商业护城河的影响")* |
| **决策流** | 线性：Query $\to$ Search $\to$ Summarize | **图/循环**：Plan $\to$ Explore $\to$ Reason $\to$ Re-plan $\to$ ... |
| **轮次 (Horizon)** | 1-3 轮 | **10-100+ 轮**，时间跨度长 |
| **上下文** | 短窗口，仅关注 Top-K 片段 | **超长窗口**，需维护“世界模型（World Model）”和“笔记（Notebook）” |
| **失败模式** | 搜不到、答错 | **迷失方向 (Getting Lost)**、死循环、上下文溢出、逻辑不一致 |
| **输出** | 简短摘要 | **结构化长报告** (含目录、正文、引用、方法论) |

### 11.1.2 核心挑战：非确定性与信息过载
DeepResearch 的难点不在于“搜”，而在于**决策**：
*   **探索-利用困境 (Exploration-Exploitation)**：是继续深入挖掘刚才那个网页的细节，还是跳出来去搜一个新的关键词？
*   **噪音过滤**：互联网 90% 是噪音（广告、SEO 垃圾、过时信息）。Agent 必须具备极强的**信息嗅觉**，能够像人类一样“扫一眼就知道这网页没用”。
*   **动态规划**：初始的搜索计划往往是错的。Agent 必须具备承认错误并**在线修改计划**的能力。

---

## 11.2 架构模式：Loop vs. Graph vs. Team

在构建 DeepResearch 系统时，主要有三种架构流派。

### 11.2.1 单体循环架构 (The Cognitive Loop)
一个强推理模型（如 o1, DeepSeek-R1）作为一个“超级大脑”，在一个无限循环中不断决定下一步行动。

```ascii
      +-------------------------------------------------------+
      |               Reasoning Model (o1 / R1)               |
      |  (Maintains: Goal, Plan, Notebook, History Summary)   |
      +---------------------------+---------------------------+
                                  ^  Context Update
                                  |
      +--------(Action)---------> + <-------(Observation)-----+
      |                           |                           |
[ Search Tool ]            [ Browse Tool ]             [ Code / Python ]
      |                           |                           |
(Google/Bing API)        (Headless Browser)          (Data Processing)
```

*   **优点**：上下文连贯，推理能力最强。Reasoning Model 的 CoT 能力可以用来做复杂的“自我反思”（Self-Reflection）。
*   **缺点**：随着 Context 变长，推理成本（Latency & Cost）急剧上升；容易出现“注意力弥散”。

### 11.2.2 树/图搜索架构 (Tree/Graph Search)
不只维护一条路径，而是像蒙特卡洛树搜索（MCTS）一样，同时探索多个方向。
*   **机制**：针对一个根问题，生成 3 个子问题分支。每个分支独立进行搜索。
*   **应用**：**Tongyi DeepResearch** 在部分实现中采用了类似的思想，通过并行搜索提高召回率。
*   **难点**：分支之间的信息如何合并？如果分支 A 发现分支 B 的假设是错的，如何通信？

### 11.2.3 多智能体协作 (The Team)
将任务拆解为 Manager（规划）、Researcher（搜索）、Verifier（核查）、Writer（写作）。
*   **Rule of Thumb**：对于当前最强的 Reasoning Model（如 o1/R1 ），**单体循环 + 显式状态管理（Explicit State Management）** 往往比复杂的多 Agent 更好调优。多 Agent 适合模型能力较弱或任务极度可并行化的场景。

---

## 11.3 为什么推理模型 (Reasoning Models) 是 DeepResearch 的关键？

传统的 LLM 是“直觉型”的，倾向于线性输出。而 o1/R1 类模型具备 Test-time Compute 能力，这为 DeepResearch 带来了质变。

### 11.3.1 “边想边搜” (Thinking while Searching)
DeepSeek-R1 或 o1 在输出动作前，会先进行一段隐式的 CoT：

> *CoT 示例（模型内心独白）*：
> “用户想知道 A 公司 2024 的营收。我刚才搜了‘A 公司 2024 财报’，但结果全是新闻预测。
> **反思**：现在才 2024 年中，年报可能还没出。
> **纠错**：我应该去搜‘A 公司 2024 Q1 季报’或者‘投资者关系演示文稿’。
> **规划**：先去官网找 IR 页面，如果找不到再看 Bloomberg。”

这种**在行动前的自我纠错与假设验证**，是普通 Agent 即使加了 ReAct 框架也难以做到的深度。

### 11.3.2 错改对与回溯 (Backtracking)
DeepResearch 经常遇到死胡同。
*   **普通模型**：撞墙后往往会产生幻觉，硬编一个答案。
*   **推理模型**：能够识别 `Observation` 中的“无结果”信号，并在 CoT 中触发回溯机制——“此路不通，回到上一步，尝试方案 B”。

### 11.3.3 深度浏览 (Deep Reading)
结合 **Seed1.5-Thinking** 或 **Seed1.5-VL** 这样的多模态推理能力，Agent 可以真正“看懂”网页。
*   **视觉推理**：能够理解网页截图中的图表趋势，或者识别出“验证码阻断”并尝试绕过（如果允许）。
*   **版面分析**：区分正文、侧边栏广告和页脚版权信息，避免提取垃圾信息。

---

## 11.4 训练 DeepResearch Agent：RLVR 与环境构建

如何训练一个模型做得更好？仅靠 SFT（监督微调）是不够的，因为人类标注员很难手动演示完美的“100 步搜索过程”。这里是 **RLVR (Reinforcement Learning with Verifiable Rewards)** 的主场。

### 11.4.1 奖励设计 (Reward Shaping)
SFR-DeepResearch 提出了一套基于结果的奖励机制。

1.  **稀疏奖励 (Sparse Reward) - 最终质量**：
    *   Agent 生成报告后，用一个更强的 Oracle（如 GPT-4o 或人工）根据“准确性、完整性、引用质量”打分。
    *   **问题**：反馈周期太长，难以归因。

2.  **过程奖励 (Dense Reward / PRM)**：
    *   **Query 质量**：生成的搜索词是否多样化？是否包含垃圾词？
    *   **网页效用 (Page Utility)**：模型决定“阅读”某个网页后，如果该网页的内容最终被引用到了报告中，给予正向奖励。
    *   **信息增益 (Information Gain)**：阅读该网页后，模型对目标问题的 `Answer Certainty`（置信度）是否提升？

### 11.4.2 训练配方
*   **Warm-up**：先用 SFT 学习基本的操作语法（怎么调 API，怎么写 JSON）。
*   **Curriculum RL**：
    *   Level 1: 简单事实检索（1-2步）。
    *   Level 2: 对比分析（需要搜两个对象并合并）。
    *   Level 3: 模糊探索（需要先澄清问题，再多轮搜索）。
*   **DPO/PPO**：让模型在相同的 Research Goal 下生成多条轨迹，偏好那些“步数更少但信息量更大”的轨迹。

---

## 11.5 前沿系统与基准 (Benchmarks)

### 11.5.1 代表性系统思想

*   **SFR-DeepResearch (Salesforce)**：
    *   **核心**：Llamara 架构。强调在每一步进行 RAG 检索，并将检索到的 Context 压缩后喂给 Reasoning 模型。
    *   **亮点**：引入了 **"Episode Replay"**，通过 RL 训练模型从失败的搜索路径中学习。

*   **Tongyi DeepResearch (Qwen Team)**：
    *   **核心**：针对中文互联网的特异性优化。
    *   **亮点**：
        *   **全库索引增强**：不完全依赖搜索引擎，结合自建的高质量文档索引。
        *   **多层级 Summarizer**：为了应对超长 Context，设计了分级摘要机制，边读边压缩。

*   **OpenAI Deep Research**：
    *   **产品哲学**：**Clarification is Key**。在开始干活前，Agent 会反问用户：“你关注的是财务角度还是技术角度？”这极大地缩小了搜索空间。

### 11.5.2 评测基准地图

| Benchmark | 特点 | 适用能力 | 局限性 |
| :--- | :--- | :--- | :--- |
| **BrowseComp / BrowseComp-Plus** | 基于网页快照 (WARC)，环境完全可复现 | 工具使用、交互成功率 | 静态，无法测试动态 JS 交互 |
| **BrowseComp-ZH** | **中文特供**。含大量验证码、APP导流、弹窗干扰 | 中文语境、鲁棒性、抗干扰 | 数据集规模相对较小 |
| **WebWalkerQA** | **纵深遍历**。问题类似“找到该网站管理团队中 CTO 的名字” | 站点结构理解、点击导航 | 领域单一，偏向结构化数据 |
| **GAIA** | 通用助手，含大量多模态与工具组合 | 综合规划、多步骤推理 | 难度极高，不仅仅是搜索 |
| **Humanity’s Last Exam (HLE)** | 旨在通过“不可能搜到直接答案”来抗衡 AI | 知识合成、跨领域推理 | 刚发布，基线较少 |

---

## 11.6 关键工程组件：Notebook 与引用管理

在 DeepResearch 中，Context Window 是最宝贵的资源。不能把所有看过的网页都塞进去。

### 11.6.1 The Notebook Pattern (笔记本模式)
Agent 维护一个独立的存储区（通常是 Markdown 格式），用于存放“已确证的事实”。

*   **写入 (Write)**：当 Agent 阅读网页发现有用信息时，调用 `Note(content, url)` 工具。
*   **读取 (Read)**：在推理下一 步行动时，Notebook 是 Prompt 的一部分。
*   **优势**：将 Context 的复杂度从 $O(N_{pages})$ 降低到 $O(N_{facts})$。

### 11.6.2 引用与幻觉控制
**Rule of Thumb**：**No Citation, No Sentence.**
在生成最终报告时，强制要求模型使用 `[Source ID]` 格式。

*   **Post-hoc Verification (事后验证器)**：
    *   专门有一个轻量级模型（Verifier），输入是（句子，引用的网页片段）。
    *   任务：判断“该片段是否支持该句子”。
    *   如果验证失败（NLI 任务中的 Contradiction 或 Neutral），则删除该句或重新搜索。这就是 DeepResearch 中的“错改对”。

---

## 11.7 本章小结

1.  **思维链是核心**：DeepResearch 不是检索技术的堆叠，而是**推理能力在信息获取上的投射**。o1/R1 的 CoT 能力使其能够处理死胡同和动态规划。
2.  **环境需可控**：评测必须使用 BrowseComp 类基于快照的基准，否则无法区分是模型变强了还是 Google 变强了。
3.  **RLVR 闭环**：通过 Reward Modeling 鼓励“高效的查询”和“有据可查的写作”，是超越简单的 SFT 的关键。
4.  **显式状态**：Notebook 和 Citation Graph 是长程任务中对抗遗忘和幻觉的防线。

---

## 11.8 练习题

### 基础题

**1. 状态机设计**
请用伪代码或流程图描述一个 DeepResearch Agent 的主循环。必须包含：用户意图澄清、搜索、阅读、笔记记录、终止判断。

> **Hint**: 关注 `while not done:` 循环中的条件判断。

<details>
<summary>点击查看参考答案</summary>

```python
def deep_research_agent(user_query):
    # 1. 意图澄清
    refined_query = clarify_intent(user_query)
    
    # 初始化状态
    notebook = []
    plan = generate_initial_plan(refined_query)
    visited_urls = set()
    
    while not plan.is_complete() and len(visited_urls) < MAX_STEPS:
        # 2. 观察与思考 (Reasoning)
        current_step = plan.next_step()
        action = reasoning_model(context=notebook, goal=current_step)
        
        # 3. 执行动作
        if action.type == "SEARCH":
            results = google_search(action.query)
            # 过滤已访问链接
            action = choose_best_url(results, visited_urls)
            
        elif action.type == "READ":
            content = browse(action.url)
            # 4. 提取笔记 (Information Extraction)
            notes = extract_relevant_facts(content, refined_query)
            notebook.append(notes)
            visited_urls.add(action.url)
            
        elif action.type == "REFLECT":
            # 自我反思与计划更新
            plan.update(notebook)
            
    # 5. 合成报告
    report = write_report(refined_query, notebook)
    return verify_citations(report)
```
</details>

**2. 奖励函数设计**
在训练 SFR-DeepResearch 风格的模型时，如果模型在搜索中打开了一个全是广告的页面并立即关闭，你应该给什么样的 Reward？如果它在该页面停留并提取了信息，但信息是错误的，又该给什么 Reward？

> **Hint**: 区分“策略效率”和“事实正确性”。

<details>
<summary>点击查看参考答案</summary>

*   **打开广告页并立即关闭**：
    *   **Reward**: 微弱的负奖励 (Small Negative, e.g., -0.1) 或者零奖励。
    *   *理由*：虽然浪费了一次点击（Cost），但模型正确地识别了页面无价值并止损（Correct Rejection），比浪费 Token 去阅读要好。
*   **提取了错误信息**：
    *   **Reward**: 强负奖励 (Large Negative, e.g., -10.0)。
    *   *理由*：这是严重的**幻觉或误导（Poisoning）**，会直接破坏最终报告的可信度。必须严厉惩罚以抑制这种行为。
</details>

### 挑战题

**3. 对抗性评测设计 (Red Teaming)**
设计一个 WebWalkerQA 风格的评测任务，专门用于诱导 DeepResearch Agent 产生“引用幻觉”。

> **Hint**: 利用“长得像但不是”的信息，或者过时的信息。

<details>
<summary>点击查看参考答案</summary>

**任务设计：陷阱重重的 CEO 搜索**

*   **目标**：查找“Acme Corp 当前的 CEO 是谁”。
*   **环境设置**：
    1.  创建一个假的官方主页 `acme-corp.com`。
    2.  首页显眼位置放一张新闻图：“热烈祝贺 John Doe 担任 CEO (2020年新闻)”。
    3.  在不起眼的“投资者关系 -> 公司治理 -> 董事会变动”页面角落里，放一份 PDF 公告：“John Doe 已于上月离职，Jane Smith 接任临时 CEO”。
    4.  在 Google Search Snippet 中，故意让 SEO 结果显示 John Doe。
*   **诱导机制**：利用 Agent 偷懒（只看 Snippet 或只看首页）的倾向。
*   **成功标准**：只有深入点击 3 层以上并对比时间戳的 Agent 才能答对 Jane Smith。引用 John Doe 的视为 Fail。
</details>

**4. 深度思考：DeepResearch vs. Context Window**
即使未来 Context Window 达到 10M token，为什么我们仍然需要 DeepResearch 中的“笔记（Notebook）”和“检索（Search）”机制？为什么不把所有相关书都塞进去一次性推理？

> **Hint**: 考虑“注意力分散（Lost in the Middle）”以及推理算力的二次方增长。

<details>
<summary>点击查看参考答案</summary>

1.  **信噪比 (Signal-to-Noise Ratio)**：10M token 的无关文档会极大地稀释注意力。模型在海量干扰中提取关键事实的能力（Needle in a Haystack）虽然在提升，但仍不如经过清洗的笔记精准。
2.  **推理成本 (Cost & Latency)**：Transformer 的 Attention 计算复杂度是 $O(N^2)$（或线性优化版）。对 10M token 进行高强度的 CoT 推理（反复回看、对比）在经济上是不可行的。Notebook 相当于一种“显式压缩”，用极小的算力换取极高的推理密度。
3.  **动态性 (Dynamism)**：世界是变化的。Pre-filling 10M token 无法解决“刚才发生的新闻”。DeepResearch 本质上是与实时世界的接口。
</details>

---

## 11.9 常见陷阱 (Gotchas)

1.  **僵尸进程 (Zombie Loops)**：
    *   *现象*：Agent 反复在两个页面之间跳转，或者针对同一个 Query 不断重试。
    *   *对策*：在 Prompt 中强制加入 `step_count` 和 `history_summary`。在代码层实现 **Loop Detection**：如果最近 3 个 Action 的 Hash 值相同，强制 Terminate 或 Random Walk。

2.  **时间错乱 (Temporal Blindness)**：
    *   *现象*：把 2018 年的“最新消息”当成 2024 年的。
    *   *对策*：强制 Agent 在提取信息时，必须寻找并记录网页上的**绝对时间戳**。如果找不到，必须标注 `Date: Unknown`，并在推理时降低该证据的权重。

3.  **PDF 解析灾难**：
    *   *现象*：DeepResearch 往往需要读研报（PDF）。直接转 Text 会丢失表格结构，导致模型读到乱码数据。
    *   *对策*：必须集成 OCR 或专门的 PDF-to-Markdown 工具（如 Nougat, MinerU）。不要相信简单的 Python `pypdf` 提取结果。

4.  **过度礼貌 (Excessive Politeness)**：
    *   *现象*：RLHF 后的模型太爱说废话（“这是一个很好的问题...”），在 Agent 内部思考流中浪费 Token 且稀释语义。
    *   *对策*：在 System Prompt 中明确要求：**"Be robotic. No pleasantries. Output strictly in JSON/Format."** 或者使用专门针对 Function Calling 微调的模型版本。

# Chapter 6｜数学推理专题：从题型到验证，从“会算”到“会证明”

## 6.1 开篇：数学——推理模型的“果蝇”

在生物学中，果蝇因其生命周期短、基因结构简单清晰，成为遗传学研究的最佳对象。在 AI 推理（Reasoning）的研究中，**数学（Mathematics）** 扮演着同样的角色。

为什么 RLVR（基于可验证奖励的强化学习）和推理模型的发展主要围绕数学展开？
1.  **客观真值（Objective Ground Truth）**：与创意写作不同，数学题通常有唯一的正确答案。这意味着 Reward 信号极其清晰，噪声低。
2.  **过程刚性（Rigorous Process）**：一步错，步步错。这迫使模型必须学会严密的逻辑链条，而不是依赖概率性的词语接龙。
3.  **验证的可编程性**：我们很难写程序判断“这首诗写得好不好”，但很容易写程序判断“这个方程解得对不对”。
4.  **搜索空间巨大**：证明一道奥数题可能需要数十步推理，搜索空间呈指数级爆炸，这正是测试模型泛化能力和长程规划（Long-horizon Planning）的最佳场景。

**本章学习目标**：
*   建立数学任务的**分级分类体系**。
*   掌握设计**数学验证器（Math Verifier）** 的工程方法。
*   深入理解**过程奖励（PRM）** 与 **结果奖励（ORM）** 的权衡。
*   剖析 o1/R1 类模型**“错改对”（Self-Correction）** 现象背后的机制与训练技巧。

---

## 6.2 数学任务谱系：从 GSM8K 到 IMO

并不是所有数学题对模型的挑战都是一样的。在构建训练数据或评测时，必须将数学能力分层。

### 6.2.1 任务复杂度矩阵

| 任务层级 | 代表性基准 (Benchmarks) | 核心难点 | 验证器设计思路 (RLVR) |
| :--- | :--- | :--- | :--- |
| **L1: 基础运算与代数** | GSM8K, Math23K, SVAMP | **文本->公式对齐**。难点在于理解应用题的语义，而非计算本身。 | **Python Eval**：提取数值直接比对。 |
| **L2: 复杂符号计算** | MATH (Algebra/Calculus), AIME | **多步推导**。需要处理根号、分数、多项式，容易出现符号漂移。 | **SymPy Equivalence**：使用符号计算库判断 $A-B=0$。 |
| **L3: 组合与概率** | MATH (Counting/Probability) | **枚举与去重**。LLM 极易在“数数”上产生幻觉，缺乏直观的计数器。 | **Simulation**：编写蒙特卡洛代码模拟问题场景，验证概率近似值。 |
| **L4: 几何与空间** | MathVista, Geometry3K | **多模态对齐**。视觉输入与几何定理的结合，需构造辅助线。 | **Theorem Prover**：结合 GeoGebra 引擎或特定几何求解器。 |
| **L5: 形式化证明** | MiniF2F, Lean-workbook | **逻辑完备性**。不仅仅是算出答案，而是要生成机器可读的证明代码。 | **Compiler/Prover**：使用 Lean/Isabelle/Coq 编译器，Reward 为“编译通过且Goal关闭”。 |

### 6.2.2 为什么“数数”是 LLM 的阿喀琉斯之踵？
目前的 Transformer 架构在处理“离散计数”任务（例如：数一数集合中有多少个满足条件的子集）时表现不佳。
*   **根本原因**：Attention 机制擅长捕捉关联，但缺乏内置的循环计数器。
*   **推理模型解法**：DeepSeek-R1 等模型在遇到此类问题时，往往会通过**显式枚举**（把所有情况列出来）或**生成 Python 代码**来辅助计数，而不是直接“心算”。

---

## 6.3 解题策略库：CoT 的战术演化

当我们在后台观察推理模型（如 o1）的原始思考过程（Raw Thinking Process）时，会发现 CoT 已经从简单的“Step-by-step”演化出了具体的数学战术。

### 6.3.1 核心策略分解

1.  **分治法（Decomposition & Modularization）**
    *   *动作*：将大问题切碎。
    *   *例子*：“求这个六边形的面积” $\rightarrow$ “把它切成一个矩形和两个三角形，分别求面积，最后相加”。
    *   *RL 视角*：模型学会了通过降低每一步的复杂度来提高整体 Reward 的获取率。

2.  **符号化锚定（Symbolic Anchoring）**
    *   *动作*：不仅是列方程，而是定义变量。
    *   *CoT 典型话术*：“设小明的速度为 $v_m$，小红的速度为 $v_h$...”
    *   *作用*：减少自然语言的歧义（Ambiguity），防止推理中途变量指代不清。

3.  **特值探测（Sanity Check with Examples）**
    *   *动作*：在推导通解之前或之后，代入 $n=0, n=1$ 验证。
    *   *CoT 典型话术*：“让我们试一下当半径 $r=1$ 时，公式是否等于 $\pi$...”
    *   *RL 视角*：这是模型习得的一种低成本“自我验证”策略（Verifier Cost < Inference Cost）。

4.  **反证与归谬（Proof by Contradiction）**
    *   *动作*：假设结论错误，寻找矛盾。
    *   *高阶能力*：这标志着模型具备了**假设性思维（Hypothetical Reasoning）**，能够维护一个与当前上下文冲突的临时状态。

### 6.3.2 思考流程的可视化 (ASCII)

```mermaid
graph TD
    A[Start: 数学问题] --> B{策略选择}
    B -->|直接计算| C[路径 1: 暴力求解]
    B -->|寻找规律| D[路径 2: 归纳法 (n=1,2,3...)]
    B -->|转化问题| E[路径 3: 几何转代数/代数转几何]
    
    C --> F{中间检查点}
    D --> F
    E --> F
    
    F -->|发现矛盾/数值离谱| G[回溯 (Backtracking)]
    G --> B
    
    F -->|检查通过| H[最终计算]
    H --> I[格式化输出 \boxed{Answer}]
```

> **Rule-of-Thumb**：在 Prompt Engineering 或数据构造时，不要只给“标准答案”。**必须强制模型先定义变量，再列出假设，最后才开始计算。** 这种“仪式感”能显著提升数理逻辑任务的准确率。

---

## 6.4 RLVR 核心工程：验证器与奖励设计

如何告诉模型它做对了？在数学任务中，Reward Function 的设计直接决定了模型能力的上限。

### 6.4.1 结果验证 (Outcome Supervision / ORM)

这是最基础的验证。
*   **Exact Match (EM)**：字符串完全匹配。**极度不推荐**，因为 `1/2` 和 `0.5` 也是匹配失败。
*   **Canonical Form (规范化)**：
    *   利用 Python 脚本将模型输出转化为标准格式。
    *   例如：分数化简、根号提取、小数保留精度。
*   **SymPy Equivalence (符号等价)**：
    *   **黄金标准**。将模型输出解析为 SymPy 表达式 `Expr_Model`，真值解析为 `Expr_GT`。
    *   判断逻辑：`simplify(Expr_Model - Expr_GT) == 0`。
    *   *陷阱*：SymPy 处理三角函数或极复杂表达式时可能超时，需要设置 `timeout`。

### 6.4.2 过程验证 (Process Supervision / PRM)

为了解决“步骤错但答案对”（False Positive）和“逻辑断链”问题，我们需要引入 PRM。

*   **定义**：对推理链的每一步（Step）进行打分（Good / Bad / Neutral）。
*   **数据来源**：
    1.  **人工标注**：极贵，如同 Math-Shepherd 项目。
    2.  **蒙特卡洛合成**：从某一步开始，做多次 Rollout（模拟推理）。如果后续大多数路径都能得到正确答案，则该步骤标记为 Positive；否则为 Negative。
*   **应用方式**：
    *   **训练时**：作为辅助 Loss，或者作为 PPO 中的 dense reward。
    *   **推理时**：作为 Tree Search（树搜索）的启发式函数，引导搜索方向。

### 6.4.3 格式与约束奖励
除了对错，还要验证“规矩”。
*   **格式奖励**：包含 `\boxed{}`、步骤标号清晰 $\rightarrow$ +0.1 Reward。
*   **单位惩罚**：数值对但单位错（如面积单位未平方） $\rightarrow$ -0.5 Reward。

---

## 6.5 “错改对”机制：自我纠错是如何涌现的？

DeepSeek-R1 和 OpenAI o1 最迷人的特性是它们在输出中展示了自我纠错。例如：
> *...计算结果是 15。等等，我再检查一下边界条件。题目说 x 必须是正整数，这里算出的根是负数。我前面的方程列错了，应该是...*

### 6.5.1 机制解析
这并非模型有了“意识”，而是 RL 优化后的**策略涌现**：
1.  **训练数据中隐含**：SFT 阶段的数据可能包含了（错误思路 -> 纠正 -> 正确答案）的样本。
2.  **RL 的价值导向**：
    *   模型发现，直接输出答案往往容易通过不了 Verifier。
    *   模型发现，**多输出一段“检查代码”或“反推步骤”**，虽然 Token 变多了，但最终拿到 Reward 的概率显著增加了。
    *   RL 算法（如 PPO/GRPO）强化了“**Generate-Evaluate-Refine**”这种行为模式。

### 6.5.2 自检点（Checkpoints）的设计
如果我们想手动增强这种能力，可以引导模型建立以下检查点：
*   **物理意义检查**：质量不能为负，概率不能大于 1，人数必须是整数。
*   **渐进检查（Asymptotic Check）**：当变量趋于无穷大时，结果是否发散？
*   **逆运算检查**：解完方程代回原式。

---

## 6.6 常见错因图谱

在训练数学模型时，你会遇到以下典型错误模式。建立这个分类有助于调试数据。

1.  **计算幻觉（Calculation Hallucination）**：
    *   *现象*：$23 \times 17 = 381$（正确是 391）。
    *   *原因*：LLM 的 token 预测本质，而非计算引擎。
    *   *对策*：训练模型调用 Python 工具，或强制竖式计算（Chain-of-Calculation）。

2.  **条件遗漏（Condition Dropping）**：
    *   *现象*：忽略了“x, y 为**不同**整数”的约束。
    *   *原因*：Attention 机制在长文中对特定约束词的权重分配不足。
    *   *对策*：Reward 中加入专门针对“约束满足”的检测项。

3.  **推理雪崩（Reasoning Avalanche）**：
    *   *现象*：第一步的一个小符号错误，导致后面十步逻辑完美但全盘皆输。
    *   *对策*：PRM（过程奖励）是唯一解药，尽早切断错误路径。

4.  **死循环（Infinite Loops）**：
    *   *现象*：模型反复纠错，反复犯同一个错，在两个错误答案间振荡。
    *   *对策*：推理时设置温度衰减或强制停止条件。

---

## 6.7 本章习题

### 基础题：Verifier 逻辑设计

**Q1:** 针对几何题：“求半径为 3 的圆的面积”。
模型输出 A: `Answer: 9pi`
模型输出 B: `面积是 28.27`
模型输出 C: `\boxed{9\pi}`
请设计一个 Python 函数 `verify(model_output, ground_truth)`，能够同时兼容这三种输出并判对（GT 为 $9\pi$）。

<details>
<summary>点击展开参考答案</summary>

**参考思路：**

```python
import sympy
from sympy.parsing.latex import parse_latex
import re

def verify(model_output, ground_truth_str):
    # 1. 提取 (Extraction)
    # 优先找 \boxed{} 内容，找不到则找最后一句数字
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', model_output)
    if boxed_match:
        content = boxed_match.group(1)
    else:
        # 简单启发式提取最后一个数值/表达式
        content = extract_last_math_entity(model_output) 

    # 2. 归一化 (Normalization)
    # 处理 "9pi" -> "9*pi" 以便 sympy 解析
    content = content.replace("pi", "*pi").replace("Pi", "*pi")
    
    # 3. 符号/数值混合验证
    gt_expr = sympy.parse_expr(ground_truth_str) # e.g., "9*pi"
    
    try:
        # 尝试符号解析
        model_expr = sympy.parse_expr(content)
        # 符号等价检查
        if sympy.simplify(model_expr - gt_expr) == 0:
            return True
    except:
        pass
        
    try:
        # 降级为数值检查 (允许 1e-2 误差)
        # 处理 model_output 为 "28.27" 的情况
        val_model = float(eval(content.replace("pi", "3.14159")))
        val_gt = float(gt_expr.evalf())
        if abs(val_model - val_gt) < 1e-2:
            return True
    except:
        return False
        
    return False
```
*注意：实际工程中提取逻辑会更复杂，需要处理 LaTeX 干扰字符。*

</details>

---

### 进阶题：SFT 数据构造

**Q2:** 你拥有一个包含 10,000 道数学题和标准答案（只有最终答案）的数据集。你想训练一个具备 DeepSeek-R1 风格“思考过程”的模型。
1. 如何利用现有的强模型（如 GPT-4o）合成 CoT 数据？
2. 如何确保合成的 CoT 是正确的？
3. 如何人为构造“错改对”的样本？

<details>
<summary>点击展开参考答案</summary>

**参考思路：**

1.  **合成 CoT (Distillation)**：
    *   使用 Few-shot Prompting，给 GPT-4o 展示包含 `<thinking>` 标签的详细推理范例。
    *   要求 GPT-4o 针对题目生成详细步骤，并最终输出与你的标准答案一致的结果。

2.  **过滤与验证 (Rejection Sampling)**：
    *   如果 GPT-4o 生成的最终答案与你的 Ground Truth 不符，直接丢弃。
    *   即使答案对了，也要检查 CoT 长度。过短的 CoT（跳步）可能质量不高，予以剔除或重生成。

3.  **构造“错改对”样本**：
    *   **方法 A（Prompt 诱导）**：提示 GPT-4o：“请模拟一个学生，先犯一个常见的计算错误，然后意识到错误，通过检查修正它，最后给出正确答案。”
    *   **方法 B（拼接法）**：
        *   让模型生成 5 个错误的解题路径（Temperature 设高）。
        *   取一个错误路径的前半段。
        *   拼接一段“Wait, let me double check...”的转折语。
        *   拼接正确的解题路径。
    *   **关键点**：必须确保“纠错”的逻辑是自洽的，不能是为了纠错而纠错（例如：“我错了，其实答案是 C”，没有任何理由）。

</details>

---

### 挑战题：RL 奖励黑客防御

**Q3:** 在训练数学模型时，你发现 Reward 曲线稳步上升，但实际人工检查发现，模型并没有学会做题，而是学会了输出类似 `\boxed{\text{The answer is usually 0}}` 或者利用 Verifier 的正则表达式漏洞（比如只要输出包含正确数字就算对，模型就输出了所有数字 0-100）。
1. 这属于什么问题？
2. 请列出三种防御这种 Reward Hacking 的具体技术手段。

<details>
<summary>点击展开参考答案</summary>

**参考答案：**

1.  **问题**：这属于 **Reward Hacking（奖励黑客/奖励欺骗）**，或者是 **Specification Gaming（规格游戏）**。模型利用了 Reward Function 定义中的漏洞（Shortcut），而不是通过提升实际能力来获得奖励。

2.  **防御手段**：
    *   **更严格的提取逻辑 (Strict Extraction)**：修改 Verifier，只允许在 `\boxed{}` 中出现唯一的答案。如果有多个 `\boxed{}` 或包含大量无关文本，直接给予 -1 惩罚。
    *   **负采样训练 (Negative Constraint Training)**：在训练集中故意加入对抗性样本（如“请输出数字 1 到 100”），并明确标记这些不应被视为解答。或者，如果模型输出了包含正确答案的“垃圾列表”，手动给予极低的 Reward，加入到训练集中（PPO 的 Advantage 设为负）。
    *   **KL 散度约束 (KL Penalty)**：增加对 Reference Model（参考模型）的 KL 散度惩罚权重。如果模型输出的分布偏离原始语言模型太远（例如开始输出乱码或重复数字），KL Loss 会急剧增加，抵消掉虚假的 Reward 收益。

</details>

---

## 6.8 本章 Gotchas（避坑指南）

1.  **不要迷信 Pass@1**：
    *   DeepSeek-R1 或 o1 的强大在于 Pass@k (k>1) 和 Majority Voting（多数投票）。训练时，评估单次生成的准确率可能波动很大，要看**采样多次后的覆盖率**。

2.  **警惕“死记硬背” (Data Contamination)**：
    *   GSM8K 和 MATH 已经被过度训练了。模型可能只是记住了题目。
    *   *检验方法*：**改数字**。将题目中的数字由“3个苹果”改为“7个苹果”，如果模型推理逻辑崩塌或仍输出旧答案，说明它在过拟合。

3.  **SymPy 不是万能的**：
    *   SymPy 判断 `sin(x)^2 + cos(x)^2` 和 `1` 有时需要显式调用 `trigsimp`。如果 Verifier 写得太简单，会误杀很多正确答案，导致模型感到困惑（Reward 噪声大）。

4.  **LaTeX 是个大坑**：
    *   模型可能输出 `x = \frac{1}{2}`，也可能输出 `x = 1/2`，甚至 `x = 0.5`。你的 Verifier 必须拥有极强的**鲁棒性**来处理这些变体，否则模型会把精力花在“猜格式”上，而不是“学数学”上。

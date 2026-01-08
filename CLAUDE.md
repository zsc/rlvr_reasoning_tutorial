（交流可以用英文，所有文档中文）

## 项目背景
RLVR和 Reasoning model 的中文 markdown 教程。包含 math, code（静态检查、编译、远程服务器、SWE-bench），toolcall，vision，web search / 文档 RAG（边想边搜等），DeepResearch等（再找一些）。讨论openai-o1，deepseek-R1 一样的效果随 cot 长度而变好, 错改对能力。要包含 Seed1.5-Thinking, sfr-deepresearch，tongyi deepresearch, seed 1.5-vl 等，BrowseComp-Plus 等重要工作和benchmark （再找一些）。覆盖 reasoning 能力蒸馏，RL 友好 env 构建。 要包含大量的习题和参考答案（答案默认折叠）。

文件组织是 index.md + chapter1.md + ...
不写代码。
提供 rule-of-thumb。

## 章节结构要求
每个章节应包含：
1. **开篇段落**：简要介绍本章内容和学习目标
2. **文字论述**：以文字论述为主，适当配上ASCII 图说明。
3. **本章小结**：总结关键概念和公式
4. **练习题**：
   - 每章包含6-8道练习题
   - 50%基础题（帮助熟悉材料）
   - 50%挑战题（包括开放性思考题）
   - 每题提供提示（Hint）
   - 答案默认折叠，不包含代码
5. **常见陷阱与错误** (Gotchas)：每章包含该主题的常见错误和调试技巧

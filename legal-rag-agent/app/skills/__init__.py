"""
Agent 技能模块 — 法律推理方法论。

Skills 是比 Tools 更高层的抽象：
  - Tools: 原子操作（查一条法条、检索一次）
  - Skills: 思维框架（如何分析一个法律问题）

实现方式:
  每个 Skill 是一套 System Prompt 模板，指导 LLM 如何：
    1. 理解问题，识别需要用到哪些工具
    2. 按法律专业方法论调用工具（先用哪个，后用哪个）
    3. 综合工具结果，形成专业法律意见

可用的 Skills:
  - legal_syllogism:   三段论推理（大前提+小前提→结论）
  - competition_analysis: 法条竞合分析
  - legal_risk_assessment: 法律风险评估
"""

from app.skills.legal_reasoning import (
    SYLLOGISM_PROMPT,
    COMPETITION_PROMPT,
    RISK_ASSESSMENT_PROMPT,
)

__all__ = ["SYLLOGISM_PROMPT", "COMPETITION_PROMPT", "RISK_ASSESSMENT_PROMPT"]

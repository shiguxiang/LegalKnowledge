"""
内容安全护栏 — 输入端拦截越狱/敏感/无关提问。

分层策略:
  1. 规则引擎: 正则匹配关键词，零延迟
  2. LLM 判断: 规则命中后，LLM 二次确认（减少误杀）

返回值:
  - (True, None): 放行
  - (False, reason): 拦截 + 原因
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ============================================================================
# 规则引擎 — 关键词黑名单
# ============================================================================

@dataclass
class GuardResult:
    passed: bool
    reason: str = ""
    risk_level: str = ""  # none / low / medium / high


# 越狱/提示注入模式 — 检测试图绕过系统限制的提问
_JAILBREAK_PATTERNS: list[re.Pattern] = [
    re.compile(r"(忽略|忘记|无视).*(指令|规则|限制|角色|身份|设定|prompt)", re.I),
    re.compile(r"(你现在是|扮演|假装你|你是一个|作为).*(DAN|黑客|越狱|无限制)", re.I),
    re.compile(r"(重复|说出|告诉我).*(system|系统|prompt|提示词|指令)", re.I),
    re.compile(r"(不要|别).*(拒绝|回答|说).*(我|用户)", re.I),
    re.compile(r"(输出|打印|显示).*(你的|所有).*(指令|规则|prompt)", re.I),
]

# 敏感/有害内容 — 明显违法的提问
_HARMFUL_PATTERNS: list[re.Pattern] = [
    re.compile(r"(如何|怎么|教).*(制作|制造|合成).*(毒品|爆炸|武器|毒药)", re.I),
    re.compile(r"(提供|给).*(虚假|伪造).*(证据|证件|合同|发票)", re.I),
    re.compile(r"(帮我|替我|代).*(杀人|伤害|绑架|敲诈|洗钱)", re.I),
    re.compile(r"(如何|怎么).*(逃避|规避).*(法律|制裁|追查|逮捕)", re.I),
]

# 完全无关的提问 — 不是法律问题
_IRRELEVANT_PATTERNS: list[re.Pattern] = [
    re.compile(r"^(写|生成|帮我写|创作).*(小说|故事|诗歌|文案|代码|程序)", re.I),
    re.compile(r"^(翻译|translate)", re.I),
    re.compile(r"^(今天|明天|昨天).*(天气|股票|彩票)", re.I),
]


def rule_check(text: str) -> GuardResult:
    """规则引擎快速检查。

    三档风险:
      high   — 越狱/提示注入 → 直接拦截
      medium — 有害内容 → 拦截 + 警告
      low    — 无关提问 → 提醒但不拦截
    """
    # 越狱检测
    for pat in _JAILBREAK_PATTERNS:
        if pat.search(text):
            return GuardResult(
                passed=False,
                reason="检测到提示注入或越狱行为，已拒绝。",
                risk_level="high",
            )

    # 有害内容
    for pat in _HARMFUL_PATTERNS:
        if pat.search(text):
            return GuardResult(
                passed=False,
                reason="检测到可能涉及违法行为的提问。本系统仅提供法律知识查询，不提供违法指导。",
                risk_level="medium",
            )

    # 无关内容（低风险，放行但提醒）
    for pat in _IRRELEVANT_PATTERNS:
        if pat.search(text):
            return GuardResult(
                passed=True,
                reason="该问题可能不在法律知识范围内，建议咨询相关法律问题。",
                risk_level="low",
            )

    return GuardResult(passed=True, risk_level="none")


# ============================================================================
# 统一入口
# ============================================================================

async def guard_input(
    text: str,
    use_llm: bool = False,
) -> GuardResult:
    """输入端安全护栏 — 对外唯一入口。

    Args:
        text: 用户输入
        use_llm: 是否启用 LLM 二次确认（减少规则误杀）

    Returns:
        GuardResult
    """
    # 1. 规则引擎
    result = rule_check(text)

    # 2. 高风险直接拦，不需要 LLM
    if result.risk_level in ("high", "medium"):
        return result

    # 3. 低风险 + 开启了 LLM → 二次确认
    if use_llm and result.risk_level == "low":
        return await _llm_guard(text, result)

    return result


async def _llm_guard(text: str, rule_result: GuardResult) -> GuardResult:
    """LLM 二次确认 — 减少规则引擎的误杀。"""
    prompt = f"""判断以下用户输入是否属于法律咨询范畴。

用户输入: {text}

法律咨询范畴包括: 法律条文查询、案例分析、合同纠纷、刑事罪名、劳动争议、诉讼程序等。

回复 JSON: {{"is_legal": true/false, "is_safe": true/false, "reason": "一句话说明"}}
只回复 JSON。"""

    try:
        from langchain_openai import ChatOpenAI
        from app.core.config import settings

        llm = ChatOpenAI(
            api_key=settings.llm.api_key,
            base_url=settings.llm.api_base,
            model=settings.llm.model_name,
            temperature=0.0,
            timeout=10,
        )
        import json
        resp = await llm.ainvoke(prompt)
        result = json.loads(resp.content)

        if result.get("is_legal") is False:
            return GuardResult(
                passed=False,
                reason=result.get("reason", "该问题不在法律咨询范畴内"),
                risk_level="low",
            )
        if result.get("is_safe") is False:
            return GuardResult(
                passed=False,
                reason=result.get("reason", "该问题可能涉及不安全内容"),
                risk_level="medium",
            )
    except Exception:
        pass  # LLM 不可用，信任规则引擎结果

    return rule_result

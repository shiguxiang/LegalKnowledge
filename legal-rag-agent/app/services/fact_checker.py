"""
输出端事实性校验 — 逐句比对检索证据链，无依据内容自动拒答。

策略:
  1. 从答案中提取所有法条引用声明
  2. 逐条与检索到的法条原文比对
  3. 无依据的声明触发拒答，而非输出幻觉内容
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field

logger = logging.getLogger("legal_rag_agent.fact_checker")


@dataclass
class FactCheckResult:
    """事实校验结果。"""
    passed: bool                    # 是否全部通过
    total_claims: int = 0           # 答案中的声明总数
    verified_claims: int = 0        # 能在检索结果中找到依据的
    unverified_claims: list[str] = field(default_factory=list)  # 无依据的声明
    evidence_map: dict[str, str] = field(default_factory=dict)  # 声明→证据


# ============================================================================
# 法条引用提取
# ============================================================================

# 法律引用模式: "第X条", "《X法》", "根据X法第X条"
_ARTICLE_CITE = re.compile(r"(?:《([^》]+)》)?\s*第[零一二三四五六七八九十百千\d]+条(?:之[一二三四五六七八九十\d]+)?")
_LAW_CITE = re.compile(r"《([^》]+)》")


def _extract_claims(answer: str) -> list[str]:
    """从答案中提取所有法条引用声明。

    返回: ["刑法第232条", "劳动合同法第46条", ...]
    """
    claims: list[str] = []

    for m in _ARTICLE_CITE.finditer(answer):
        law = m.group(1) or ""
        article = m.group(0).replace(f"《{law}》", "") if law else m.group(0)
        claims.append(f"{law}{article}".strip())

    # 也检查含"根据""依据"的句子
    sentences = re.split(r"[。；\n]", answer)
    for sent in sentences:
        if re.search(r"(根据|依据|按照|依照)", sent):
            if any(c in sent for c in claims):
                continue  # 已在 claims 中了
            # 提取包含法律引用的完整句子作为声明
            claims.append(sent.strip()[:200])

    return claims


# ============================================================================
# 证据比对
# ============================================================================

def _build_evidence_index(retrieved_docs: list[dict]) -> dict[str, str]:
    """构建证据索引: {"刑法第232条": "故意杀人的，处死刑...", ...}"""
    index: dict[str, str] = {}

    for doc in retrieved_docs:
        meta = doc.get("metadata", {})
        title = meta.get("doc_title", "")
        label = meta.get("article_label", "")
        content = doc.get("content", "")

        if title and label:
            key = f"{title}{label}"
            index[key] = content

            # 也加简写版
            short_key = label  # 如 "第232条"
            if short_key not in index:
                index[short_key] = content

    return index


def _verify_claim(claim: str, evidence_index: dict[str, str]) -> tuple[bool, str]:
    """验证单条声明是否有检索证据支撑。

    匹配逻辑:
      1. 精确匹配: "刑法第232条" ≈ "中华人民共和国刑法第232条"
      2. 条款号匹配: 提取"第232条"，在证据索引中查找
      3. 简称→全称: "刑法" vs "中华人民共和国刑法"
    """
    for label_match in _ARTICLE_CITE.finditer(claim):
        raw_label = label_match.group(0)
        law_name = label_match.group(1) or ""

        for key, evidence in evidence_index.items():
            # 策略1: 条款号匹配（最可靠）
            # 从 raw_label 提取条款号如"第232条"
            article_num = re.search(r"第[零一二三四五六七八九十百千\d]+条(?:之[一二三四五六七八九十\d]+)?", raw_label)
            if article_num and article_num.group(0) in key:
                return True, evidence[:300]

            # 策略2: 精确匹配
            if raw_label in key or key in raw_label:
                return True, evidence[:300]

            # 策略3: 简称 vs 全称（如"刑法" vs "中华人民共和国刑法"）
            if law_name and (law_name in key or key in law_name):
                if article_num and article_num.group(0) in key:
                    return True, evidence[:300]

    return False, ""


def check_facts(answer: str, retrieved_docs: list[dict]) -> FactCheckResult:
    """对外唯一入口 — 校验答案中的法条引用。

    Args:
        answer: Agent 生成的答案
        retrieved_docs: 检索到的法条原文列表

    Returns:
        FactCheckResult
    """
    if not answer:
        return FactCheckResult(passed=True)

    # 提取声明
    claims = _extract_claims(answer)

    if not claims:
        # 答案没有引用任何法条 → 如果检索有结果但不引用，可疑
        # 但如果检索本身就没结果，那OK
        return FactCheckResult(
            passed=len(retrieved_docs) == 0,
            total_claims=0,
            reason="answer has no legal citations" if retrieved_docs else "no citations needed (no docs retrieved)",
        )

    # 构建证据索引
    evidence_index = _build_evidence_index(retrieved_docs)

    # 逐条验证
    verified = 0
    unverified: list[str] = []
    evidence_map: dict[str, str] = {}

    for claim in claims:
        ok, evidence = _verify_claim(claim, evidence_index)
        if ok:
            verified += 1
            evidence_map[claim] = evidence
        else:
            unverified.append(claim)

    passed = len(unverified) == 0

    if not passed:
        logger.warning(
            "事实校验未通过: %d/%d 条声明无依据 — %s",
            len(unverified), len(claims),
            unverified[:3],
        )

    return FactCheckResult(
        passed=passed,
        total_claims=len(claims),
        verified_claims=verified,
        unverified_claims=unverified,
        evidence_map=evidence_map,
    )


# ============================================================================
# 拒答生成
# ============================================================================

REFUSAL_TEMPLATES = [
    "抱歉，关于「{question}」，我未能检索到足够的法律条文来支持一个可靠的回答。建议您换一种表述方式提问，或咨询专业律师。",
    "关于「{question}」，当前知识库中缺乏相关的法律依据，我无法给出有证据支撑的答案。",
]

NO_EVIDENCE_REFUSAL = (
    "在生成答案后，经逐句核查，发现部分法律声明无法在当前检索结果中找到原文依据。"
    "为避免提供不准确的法律信息，我选择不输出该回答。请尝试更具体地描述您的问题。"
)

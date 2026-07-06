"""
自动化评测脚本。

评测指标:
  1. 检索质量 — Recall@K, MRR
  2. 答案质量 — 法条引用准确率、上下文相关性、答案忠实度

用法:
  python evaluator.py                          # 运行全部评测
  python evaluator.py --category 刑事          # 仅评测刑事类
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

EVAL_DIR = Path(__file__).resolve().parent


def load_test_cases(category: Optional[str] = None) -> list[dict]:
    """加载评测用例。"""
    with open(EVAL_DIR / "test_cases.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("test_cases", [])
    if category:
        cases = [c for c in cases if c.get("category") == category]
    return cases


def evaluate_retrieval(
    retrieved_articles: list[dict],
    expected_articles: list[str],
    k: int = 5,
) -> dict:
    """计算检索指标。

    Args:
        retrieved_articles: 实际检索到的法条（按排名）
        expected_articles:   期望检索到的法条列表
        k: 计算 Recall@K 的 K 值

    Returns:
        {"recall@K": float, "mrr": float, "hits": int}
    """
    retrieved_labels = [
        f"{a.get('doc_id', '')}_第{a.get('article_no', '')}条"
        for a in retrieved_articles[:k]
    ]

    # Recall@K: 期望法条中有多少出现在检索结果 top-K 中
    hits = 0
    first_hit_rank = 0
    for i, rl in enumerate(retrieved_labels, start=1):
        # 模糊匹配（document ID + article number）
        for expected in expected_articles:
            if _fuzzy_match(rl, expected):
                hits += 1
                if first_hit_rank == 0:
                    first_hit_rank = i
                break

    recall = hits / len(expected_articles) if expected_articles else 0
    mrr = 1.0 / first_hit_rank if first_hit_rank > 0 else 0.0

    return {
        "recall@K": round(recall, 4),
        "mrr": round(mrr, 4),
        "hits": hits,
        "total_expected": len(expected_articles),
    }


def evaluate_answer(
    answer: str,
    expected_contains: list[str],
) -> dict:
    """评估答案质量（规则匹配版）。

    生产环境建议使用 RAGAS 或 LLM-as-Judge 做语义级评估。
    """
    hits = 0
    for keyword in expected_contains:
        if keyword in answer:
            hits += 1

    coverage = hits / len(expected_contains) if expected_contains else 0

    return {
        "keyword_coverage": round(coverage, 4),
        "hits": hits,
        "total_keywords": len(expected_contains),
    }


def _fuzzy_match(retrieved: str, expected: str) -> bool:
    """法条编号模糊匹配。

    "刑法_第232条" 应匹配 "刑法_第232条"
    """
    return expected.lower().replace(" ", "") in retrieved.lower().replace(" ", "")


# ============================================================================
# 评测运行器
# ============================================================================

async def run_evaluation(category: Optional[str] = None) -> dict:
    """运行完整评测。

    需要 RAG Pipeline 和 GraphOrchestrator 可用。
    """
    test_cases = load_test_cases(category)
    if not test_cases:
        print("没有找到评测用例")
        return {"status": "no_test_cases"}

    print(f"评测用例: {len(test_cases)} 个\n")

    retrieval_scores: list[dict] = []
    answer_scores: list[dict] = []

    for tc in test_cases:
        print(f"[{tc['id']}] {tc['question'][:60]}...")

        # TODO: 在实际运行时调用 GraphOrchestrator
        # from app.graph.graph import GraphOrchestrator
        # orchestrator = GraphOrchestrator()
        # result = await orchestrator.run(tc["question"])
        # retrieved = result.get("retrieved_docs", [])
        # answer = result["answer"]

        # 当前为占位评测（验证评测框架本身）
        print(f"  类别: {tc.get('category', '-')}")
        print(f"  期望法条: {tc.get('expected_articles', [])}")
        print(f"  期望关键词: {tc.get('expected_answer_contains', [])}")
        print()

    return {
        "status": "framework_ready",
        "total_cases": len(test_cases),
        "note": "请在实际部署 RAG Pipeline 和 LLM 后运行完整评测",
    }


def main():
    parser = argparse.ArgumentParser(description="法律 RAG 系统评测")
    parser.add_argument("--category", help="按类别筛选评测用例")
    args = parser.parse_args()

    import asyncio
    asyncio.run(run_evaluation(args.category))


if __name__ == "__main__":
    main()

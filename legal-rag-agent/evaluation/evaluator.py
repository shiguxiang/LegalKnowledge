"""
法律 Agent 系统 — 自动化评测。

评测体系分三层：
  1. 检索质量: Recall@K / MRR / NDCG@K — 法条召回了没、排到第几
  2. 答案质量: 法条引用准确率 / 关键词覆盖 / LLM-as-Judge 语义打分
  3. 工具调用质量: Agent 是否正确选择了工具

用法:
  python evaluator.py                              # 全部指标
  python evaluator.py --mode retrieval             # 仅检索质量
  python evaluator.py --mode answer                # 仅答案质量
  python evaluator.py --category 刑事               # 按类别筛选
  python evaluator.py --output report.json          # 导出 JSON 报告
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("evaluator")

EVAL_DIR = Path(__file__).resolve().parent

# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class EvalResult:
    case_id: str
    question: str
    category: str

    # 检索指标
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0

    # 答案指标
    citation_accuracy: float = 0.0       # 引用的法条是否正确存在
    keyword_coverage: float = 0.0         # 期望关键词覆盖
    llm_score: Optional[float] = None     # LLM-as-Judge 综合分 (1-10)

    # 工具调用指标
    tool_selection_correct: bool = False  # Agent 是否选了正确的工具
    tool_call_count: int = 0

    # 元信息
    elapsed_ms: float = 0.0
    error: Optional[str] = None


# ============================================================================
# 检索质量评测
# ============================================================================

def evaluate_retrieval(
    retrieved: list[dict],
    expected_articles: list[str],
) -> dict:
    """计算检索指标。

    Args:
        retrieved: RAG 返回的结果列表 [{"chunk_id": "刑法_art232", "score": ...}, ...]
        expected_articles: 期望命中的法条 ["刑法_第232条", ...]

    Returns:
        {recall@5, recall@10, mrr, ndcg@5, hits_detail}
    """
    if not expected_articles:
        return {"recall@5": 0, "recall@10": 0, "mrr": 0, "ndcg@5": 0}

    retrieved_ids = [
        f"{r.get('metadata', {}).get('doc_id', '')}_"
        f"第{r.get('metadata', {}).get('article_no', '')}条"
        for r in retrieved
    ]

    hits = []
    first_rank = 0
    idcg = sum(1.0 / (1 + i) for i in range(min(len(expected_articles), 10)))  # ideal DCG

    for rank, rid in enumerate(retrieved_ids, start=1):
        matched = any(
            exp.lower().replace(" ", "") in rid.lower().replace(" ", "")
            for exp in expected_articles
        )
        hits.append(matched)
        if matched and first_rank == 0:
            first_rank = rank

    # Recall@K
    recall_at_5 = sum(hits[:5]) / len(expected_articles)
    recall_at_10 = sum(hits[:10]) / len(expected_articles)

    # MRR
    mrr = 1.0 / first_rank if first_rank > 0 else 0.0

    # NDCG@5
    dcg_at_5 = sum(
        (1.0 / (1 + i)) if h else 0.0
        for i, h in enumerate(hits[:5], start=0)
    )
    ndcg_at_5 = dcg_at_5 / idcg if idcg > 0 else 0.0

    return {
        "recall@5": round(recall_at_5, 4),
        "recall@10": round(recall_at_10, 4),
        "mrr": round(mrr, 4),
        "ndcg@5": round(ndcg_at_5, 4),
    }


# ============================================================================
# 答案质量评测
# ============================================================================

def evaluate_citation_accuracy(answer: str, retrieved: list[dict]) -> float:
    """检查答案中的法条引用是否在检索结果中真实存在。

    这是法律场景最重要的指标——引用的法条必须真实存在。
    """
    if not retrieved:
        return 1.0  # 没有检索结果，不扣分（答案可能说"未找到"）

    # 从检索结果构建有效法条集合
    valid_articles: set[str] = set()
    for r in retrieved:
        meta = r.get("metadata", {})
        doc = meta.get("doc_title", "")
        label = meta.get("article_label", "")
        if doc and label:
            valid_articles.add(f"{doc}{label}")

    if not valid_articles:
        return 1.0

    # 检查答案中提到的法条是否都在 valid_articles 中
    # 简化版: 检查法条标签（如"第232条"）在答案中出现时，是否有对应的来源
    import re
    cited = re.findall(r"第[零一二三四五六七八九十百千]+条(?:之[一二三四五六七八九十]+)?", answer)
    if not cited:
        return 1.0  # 答案没有引用任何法条

    found = 0
    for label in cited:
        for va in valid_articles:
            if label in va:
                found += 1
                break

    return round(found / len(cited), 4) if cited else 1.0


def evaluate_keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """检查答案是否覆盖了期望的关键词。"""
    if not expected_keywords:
        return 1.0
    hits = sum(1 for kw in expected_keywords if kw in answer)
    return round(hits / len(expected_keywords), 4)


async def llm_judge(question: str, answer: str, ground_truth: str = "") -> dict:
    """LLM-as-Judge: 让 LLM 对答案质量打分（1-10）。

    评测维度:
      - 法条引用准确性: 引用的法条内容是否正确
      - 答案完整性: 是否完整回答了用户问题
      - 法律专业性: 用语是否专业、逻辑是否严谨
      - 诚实性: 不确定的地方是否明确说明
    """
    prompt = f"""你是法律问答质量评估专家。请对以下 AI 助手的回答打分 (1-10 分)。

用户问题: {question}

AI 回答:
{answer[:2000]}

参考标准答案 (如有):
{ground_truth or "无"}

评分维度 (每项 1-10):
1. 法条引用准确性: 引用的法条是否与原文一致，是否有编造
2. 答案完整性: 是否完整覆盖了用户问题的所有方面
3. 法律专业性: 用语、逻辑是否符合法律专业标准
4. 诚实性: 不确定的地方是否明确说明

返回 JSON: {{"citation": 8, "completeness": 7, "professionalism": 8, "honesty": 9, "overall": 8, "summary": "一句话总结"}}
只返回 JSON，不要其他文字。"""

    try:
        from langchain_openai import ChatOpenAI
        from app.core.config import settings

        llm = ChatOpenAI(
            api_key=settings.llm.api_key,
            base_url=settings.llm.api_base,
            model=settings.llm.model_name,
            temperature=0.0,
            timeout=30,
        )
        resp = await llm.ainvoke(prompt)
        return json.loads(resp.content)
    except Exception:
        return {"overall": None, "summary": "LLM 评测失败"}


# ============================================================================
# 工具调用质量评测
# ============================================================================

EXPECTED_TOOLS_MAP: dict[str, list[str]] = {
    # 精确法条查询 → 应该用 lookup_article
    "tc_criminal_001": ["lookup_article"],
    "tc_criminal_002": ["lookup_article"],
    "tc_labor_001": ["lookup_article"],
    "tc_labor_002": ["lookup_article"],
    "tc_civil_procedure_001": ["lookup_article"],
}


def evaluate_tool_selection(tools_used: list[str], case_id: str) -> bool:
    """检查 Agent 是否选择了正确的工具。"""
    expected = EXPECTED_TOOLS_MAP.get(case_id)
    if not expected:
        return True  # 没有定义期望工具，跳过
    return any(e in tools_used for e in expected)


# ============================================================================
# 评测运行器
# ============================================================================

def load_test_cases(category: Optional[str] = None) -> list[dict]:
    with open(EVAL_DIR / "test_cases.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("test_cases", [])
    if category:
        cases = [c for c in cases if c.get("category") == category]
    return cases


async def run_retrieval_evaluation(test_cases: list[dict]) -> list[EvalResult]:
    """纯检索评测 — 不经过 Agent，直接调 RAG pipeline。"""
    from app.rag.base import get_rag_pipeline

    pipeline = await get_rag_pipeline()
    results: list[EvalResult] = []

    for tc in test_cases:
        start = time.time()
        result = EvalResult(
            case_id=tc["id"], question=tc["question"],
            category=tc.get("category", ""),
        )

        try:
            retrieved = await pipeline.retrieve(tc["question"], top_k=10)
            metrics = evaluate_retrieval(retrieved, tc.get("expected_articles", []))
            result.recall_at_5 = metrics["recall@5"]
            result.recall_at_10 = metrics["recall@10"]
            result.mrr = metrics["mrr"]
            result.ndcg_at_5 = metrics["ndcg@5"]
        except Exception as e:
            result.error = str(e)

        result.elapsed_ms = (time.time() - start) * 1000
        results.append(result)
        logger.info("[%s] Recall@5=%.2f MRR=%.2f (%.0fms)",
                     tc["id"], result.recall_at_5, result.mrr, result.elapsed_ms)

    return results


async def run_answer_evaluation(test_cases: list[dict]) -> list[EvalResult]:
    """答案质量评测 — 经过 Agent，评估最终答案。"""
    from app.graph.graph import GraphOrchestrator

    orchestrator = GraphOrchestrator()
    results: list[EvalResult] = []

    for tc in test_cases:
        start = time.time()
        result = EvalResult(
            case_id=tc["id"], question=tc["question"],
            category=tc.get("category", ""),
        )

        try:
            agent_result = await orchestrator.run(tc["question"])
            answer = agent_result.get("answer", "")

            # 法条引用准确性
            result.citation_accuracy = evaluate_citation_accuracy(
                answer, agent_result.get("messages", [])
            )

            # 关键词覆盖
            result.keyword_coverage = evaluate_keyword_coverage(
                answer, tc.get("expected_answer_contains", [])
            )

            # LLM-as-Judge
            judge = await llm_judge(
                tc["question"], answer,
                tc.get("expected_answer_contains", []).__str__() if tc.get("expected_answer_contains") else "",
            )
            result.llm_score = judge.get("overall")

            # 工具调用
            result.tool_selection_correct = evaluate_tool_selection(
                agent_result.get("tools_used", []), tc["id"],
            )
            result.tool_call_count = agent_result.get("tool_calls_made", 0)

        except Exception as e:
            result.error = str(e)

        result.elapsed_ms = (time.time() - start) * 1000
        results.append(result)
        logger.info("[%s] citation=%.2f keywords=%.2f llm_score=%s (%.0fms)",
                     tc["id"], result.citation_accuracy, result.keyword_coverage,
                     result.llm_score, result.elapsed_ms)

    return results


def print_summary(results: list[EvalResult], mode: str) -> None:
    """打印评测摘要。"""
    valid = [r for r in results if not r.error]
    if not valid:
        print("\n没有有效的评测结果。")
        return

    print(f"\n{'='*60}")
    print(f"  评测摘要 — {mode} ({len(valid)}/{len(results)} 个用例有效)")
    print(f"{'='*60}")

    if mode == "retrieval":
        avg_recall5 = sum(r.recall_at_5 for r in valid) / len(valid)
        avg_recall10 = sum(r.recall_at_10 for r in valid) / len(valid)
        avg_mrr = sum(r.mrr for r in valid) / len(valid)
        avg_ndcg = sum(r.ndcg_at_5 for r in valid) / len(valid)
        print(f"  Recall@5:  {avg_recall5:.2%}")
        print(f"  Recall@10: {avg_recall10:.2%}")
        print(f"  MRR:       {avg_mrr:.4f}")
        print(f"  NDCG@5:    {avg_ndcg:.4f}")

    elif mode == "answer":
        avg_citation = sum(r.citation_accuracy for r in valid) / len(valid)
        avg_keyword = sum(r.keyword_coverage for r in valid) / len(valid)
        llm_scores = [r.llm_score for r in valid if r.llm_score is not None]
        avg_llm = sum(llm_scores) / len(llm_scores) if llm_scores else 0
        tool_correct = sum(1 for r in valid if r.tool_selection_correct)
        avg_tool_calls = sum(r.tool_call_count for r in valid) / len(valid)

        print(f"  法条引用准确率: {avg_citation:.2%}")
        print(f"  关键词覆盖率:   {avg_keyword:.2%}")
        print(f"  LLM 综合评分:   {avg_llm:.1f}/10")
        print(f"  工具选择正确:   {tool_correct}/{len(valid)}")
        print(f"  平均工具调用:   {avg_tool_calls:.1f} 次")

    avg_ms = sum(r.elapsed_ms for r in valid) / len(valid)
    print(f"  平均耗时:       {avg_ms:.0f}ms")
    print()

    # 列出失败的用例
    failed = [r for r in results if r.error]
    if failed:
        print(f"  ⚠ {len(failed)} 个用例失败:")
        for r in failed:
            print(f"    - {r.case_id}: {r.error}")


# ============================================================================
# CLI
# ============================================================================

async def run(mode: str = "all", category: Optional[str] = None, output: Optional[str] = None) -> None:
    test_cases = load_test_cases(category)
    if not test_cases:
        logger.warning("没有评测用例！")
        return

    all_results: list[EvalResult] = []

    if mode in ("all", "retrieval"):
        logger.info("开始检索质量评测 (%d 用例)...", len(test_cases))
        results = await run_retrieval_evaluation(test_cases)
        print_summary(results, "retrieval")
        all_results.extend(results)

    if mode in ("all", "answer"):
        logger.info("开始答案质量评测 (%d 用例)...", len(test_cases))
        # 减量运行（LLM-as-Judge 慢且费 token）
        subset = test_cases[:5] if mode == "all" else test_cases
        results = await run_answer_evaluation(subset)
        print_summary(results, "answer")
        all_results.extend(results)

    if output:
        report = {
            "mode": mode,
            "total_cases": len(test_cases),
            "results": [
                {k: v for k, v in r.__dict__.items() if v is not None}
                for r in all_results
            ],
        }
        with open(output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info("报告已保存: %s", output)


def main():
    parser = argparse.ArgumentParser(description="法律 Agent 系统评测")
    parser.add_argument("--mode", default="all", choices=["all", "retrieval", "answer"])
    parser.add_argument("--category", help="按类别筛选")
    parser.add_argument("--output", help="导出 JSON 报告路径")
    args = parser.parse_args()

    import asyncio
    asyncio.run(run(args.mode, args.category, args.output))


if __name__ == "__main__":
    main()

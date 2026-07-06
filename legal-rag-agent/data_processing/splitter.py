"""
法律文本智能切分器。

与通用 RAG 不同，法律文本的切分遵循 "以条为最小语义单元" 的原则。
每条法律条文是一个完整的法律规范（假定条件 + 行为模式 + 法律后果），
不应被截断。

策略：
  1. 以 parser 输出的 article 为单位，每条 = 一个 chunk
  2. 超长条款（>2000 字符）按"款"（自然段）细分
  3. 每个 chunk 携带元数据（法律名称、章节、条款号），用于检索时的上下文展示
  4. 相邻 chunk 之间保留重叠（重叠 = 元数据中的前/后条款引用）

输出格式：
  [
    {
      "chunk_id": "刑法_art232",
      "doc_id": "刑法_20201226",
      "content": "故意杀人的，处死刑、无期徒刑或者十年以上有期徒刑...",
      "metadata": {
        "doc_title": "中华人民共和国刑法",
        "chapter_title": "第四章 侵犯公民人身权利、民主权利罪",
        "article_no": 232,
        "article_label": "第二百三十二条",
        "law_category": "刑事",
        "effective_date": "2020-12-26",
        "prev_article": 231,
        "next_article": 233,
        "char_count": 45
      }
    }
  ]
"""

from __future__ import annotations

import json
from pathlib import Path

# ============================================================================
# 法律类别识别
# ============================================================================

# 内置分类关键词（独立于 YAML 配置，确保数据管道可独立运行）
_LAW_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "刑事": ["罪", "刑罚", "有期徒刑", "无期徒刑", "死刑", "故意", "过失",
             "犯罪", "主犯", "从犯", "正当防卫", "紧急避险", "累犯",
             "自首", "立功", "数罪并罚", "缓刑", "减刑", "假释"],
    "民事": ["合同", "侵权", "婚姻", "继承", "物权", "债权", "赔偿",
             "协议", "不当得利", "无因管理"],
    "劳动": ["劳动合同", "工资", "工时", "社会保险", "工伤", "解除合同",
             "经济补偿", "劳务派遣", "试用期", "劳动报酬"],
    "行政": ["行政处罚", "行政复议", "行政许可", "行政强制", "审批",
             "登记", "备案"],
    "诉讼程序": ["诉讼", "起诉", "管辖", "证据", "判决", "裁定", "上诉",
                 "再审", "执行", "仲裁", "调解"],
}


def _classify_law_category(
    doc_title: str, chapter_title: str, content: str
) -> str:
    """根据文档标题、章节名和内容关键词判断法律类别。

    优先级：文档标题 > 章节关键词 > 内容关键词
    """
    # 从文档标题判断（最准确）
    title_keywords = {
        "刑事": ["刑法", "刑罚", "犯罪", "罪名", "监狱"],
        "民事": ["民事", "合同", "侵权", "婚姻", "继承", "物权"],
        "劳动": ["劳动", "劳动合同", "工资", "工伤"],
        "行政": ["行政", "许可", "处罚", "复议", "审批"],
        "诉讼程序": ["诉讼", "诉讼法", "仲裁"],
        "社会保障": ["救助", "保障", "保险", "福利"],
    }

    combined = doc_title + chapter_title

    for category, keywords in title_keywords.items():
        for kw in keywords:
            if kw in combined:
                return category

    # 从内容关键词判断
    for category, keywords in _LAW_CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in content:
                return category

    return "综合"


# ============================================================================
# Chunk 构建
# ============================================================================

def _build_chunk_id(doc_id: str, article_no: int, sub_index: int = 0) -> str:
    """生成全局唯一的 chunk ID。

    Args:
        doc_id: 文档标识（如 "刑法_20201226"）
        article_no: 条款编号
        sub_index: 子 chunk 序号（0 = 主条款，>0 = 超长条款的分段）
    """
    if sub_index == 0:
        return f"{doc_id}_art{article_no}"
    return f"{doc_id}_art{article_no}_p{sub_index}"


def _split_long_article(
    article: dict, doc_id: str, max_chars: int = 2000
) -> list[dict]:
    """将过长的条款按段落拆分为多个子 chunk。

    每个子 chunk 保留完整的 article_label 和 article_no 元数据。
    子 chunk 之间共享相同的条款号，通过 sub_index 区分。

    Args:
        article: parser 输出的条款字典
        doc_id: 文档 ID
        max_chars: 单 chunk 最大字符数

    Returns:
        子 chunk 列表
    """
    paragraphs = article.get("paragraphs", [])
    full_text = article.get("content", "")

    # 如果全文不超长，直接返回单 chunk
    if len(full_text) <= max_chars:
        return []

    # 按段落分组，每组不超过 max_chars
    sub_chunks: list[dict] = []
    current_text = ""
    sub_index = 1

    for para in paragraphs:
        if len(current_text) + len(para) > max_chars and current_text:
            # 当前组已满，保存并开始新组
            sub_chunks.append({
                "article_no": article["article_no"],
                "article_label": article["article_label"],
                "content": current_text.strip(),
                "is_sub_chunk": True,
                "sub_index": sub_index,
            })
            current_text = para
            sub_index += 1
        else:
            if current_text:
                current_text += "\n" + para
            else:
                current_text = para

    # 保存最后一组
    if current_text.strip():
        sub_chunks.append({
            "article_no": article["article_no"],
            "article_label": article["article_label"],
            "content": current_text.strip(),
            "is_sub_chunk": True,
            "sub_index": sub_index,
        })

    return sub_chunks


# ============================================================================
# 主函数
# ============================================================================

def split_document(parsed_doc: dict) -> list[dict]:
    """将一份解析后的法律文档切分为 chunks。

    每个"条"生成一个或多个 chunk（超长条款会产生子 chunk）。

    Args:
        parsed_doc: parser.parse_docx() 的输出

    Returns:
        chunks 列表
    """
    chunks: list[dict] = []
    doc_id = parsed_doc["doc_id"]
    doc_title = parsed_doc["title"]
    effective_date = parsed_doc["effective_date"]

    # 构建条款编号列表（用于计算前/后条款引用）
    all_articles: list[dict] = []
    for chapter in parsed_doc.get("chapters", []):
        all_articles.extend(chapter["articles"])

    article_numbers = [a["article_no"] for a in all_articles]

    for chapter in parsed_doc.get("chapters", []):
        chapter_title = chapter.get("chapter_title", "")
        part_title = chapter.get("part_title", "")
        section_title = chapter.get("section_title", "")

        # 构建完整的层级路径
        hierarchy_parts = [p for p in [part_title, chapter_title, section_title] if p]
        full_hierarchy = " > ".join(hierarchy_parts) if hierarchy_parts else chapter_title

        for article in chapter.get("articles", []):
            article_no = article["article_no"]
            article_label = article["article_label"]
            content = article.get("content", "")

            if not content.strip():
                continue

            # 法律类别
            law_category = _classify_law_category(doc_title, full_hierarchy, content)

            # 计算前/后条款（用于检索时展示上下文）
            try:
                idx = article_numbers.index(article_no)
                prev_art = article_numbers[idx - 1] if idx > 0 else None
                next_art = article_numbers[idx + 1] if idx < len(article_numbers) - 1 else None
            except ValueError:
                prev_art, next_art = None, None

            # 基础元数据
            base_metadata = {
                "doc_title": doc_title,
                "doc_id": doc_id,
                "chapter_title": chapter_title,
                "section_title": section_title,
                "part_title": part_title,
                "hierarchy": full_hierarchy,
                "article_no": article_no,
                "article_label": article_label,
                "law_category": law_category,
                "effective_date": effective_date,
                "prev_article": prev_art,
                "next_article": next_art,
            }

            # 检查是否需要分子 chunk
            sub_chunks = _split_long_article(article, doc_id)

            if sub_chunks:
                # 超长条款：每个子段生成独立 chunk
                for sc in sub_chunks:
                    chunk_id = _build_chunk_id(doc_id, article_no, sc["sub_index"])
                    chunks.append({
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "content": sc["content"],
                        "metadata": {
                            **base_metadata,
                            "char_count": len(sc["content"]),
                            "is_sub_chunk": True,
                            "sub_index": sc["sub_index"],
                        },
                    })
            else:
                # 正常条款：一个 chunk
                chunk_id = _build_chunk_id(doc_id, article_no)
                chunks.append({
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "content": content,
                    "metadata": {
                        **base_metadata,
                        "char_count": len(content),
                        "is_sub_chunk": False,
                    },
                })

    return chunks


def split_all_documents(
    parsed_dir: str | Path, output_dir: str | Path
) -> list[dict]:
    """批量切分所有解析后的文档。

    Args:
        parsed_dir: parser 输出的 JSON 目录
        output_dir: chunks 输出目录

    Returns:
        所有 chunks 的汇总列表
    """
    parsed_dir = Path(parsed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []

    for json_file in sorted(parsed_dir.glob("*.json")):
        # 跳过汇总文件
        if json_file.name.startswith("_"):
            continue

        with open(json_file, "r", encoding="utf-8") as f:
            parsed_doc = json.load(f)

        chunks = split_document(parsed_doc)
        all_chunks.extend(chunks)

        # 保存每份文档的 chunks
        doc_id = parsed_doc["doc_id"]
        out_path = output_dir / f"{doc_id}_chunks.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        print(f"{parsed_doc['title']}: {len(chunks)} chunks → {out_path}")

    # 汇总
    summary_path = output_dir / "_all_chunks.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n全部 {len(all_chunks)} 个 chunks → {summary_path}")
    return all_chunks


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    import sys

    default_parsed = Path(__file__).resolve().parent.parent / "data" / "parsed"
    default_output = Path(__file__).resolve().parent.parent / "data" / "chunks"

    parsed_dir = sys.argv[1] if len(sys.argv) > 1 else str(default_parsed)
    output_dir = sys.argv[2] if len(sys.argv) > 2 else str(default_output)

    split_all_documents(parsed_dir, output_dir)

"""
法律 .docx 文档解析器。

功能：从 .docx 法律文件中提取结构化内容，识别"编→章→节→条"的层级关系。

法律文档的特殊性：
  - 没有使用 Word 的 Heading 样式，全部是 Normal 段落
  - 层级靠文本内容识别（"第一编""第一章""第一节""第一条"）
  - 全角空格（　）表示缩进层级
  - 一个条款可能跨多个段落（后续段落不以"第X条"开头）
  - 存在特殊的条款编号如"第十七条之一""第三十二条之二"

输出格式：
  {
    "doc_id": "刑法_20201226",
    "title": "中华人民共和国刑法",
    "source_file": "中华人民共和国刑法_20201226.docx",
    "effective_date": "2020-12-26",
    "chapters": [
      {
        "chapter_no": 1,
        "part_title": "第一编 总则",       # 编（可能没有）
        "chapter_title": "第一章 刑法的任务、基本原则和适用范围",
        "section_title": null,             # 节（可能没有）
        "articles": [
          {
            "article_no": 1,
            "article_label": "第一条",
            "content": "为了惩罚犯罪，保护人民...",
            "paragraphs": ["为了惩罚犯罪..."]  # 条款内的各个自然段
          }
        ]
      }
    ]
  }
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from docx import Document


# ============================================================================
# 正则表达式 — 识别法律文档的结构层级
# ============================================================================

# 中文数字（支持"一"到"九百九十九"）
# 法律条款编号常见范围：第一条 ~ 第四百五十二条
# 不使用过于严格的 regex，而是匹配"第"和"条"之间的中文字符序列，
# 然后由 _parse_chinese_number 精确解析。
_CN_CHARS = r"[零一二三四五六七八九十百千]+"

# "第一条" "第十二条" "第一百二十三条" "第四百五十二条" 等
ARTICLE_PATTERN = re.compile(
    r"^第\s*(" + _CN_CHARS + r")\s*条(?:之[" + _CN_CHARS[1:-1] + r"])?"
)

# "第一编" "第二编"
PART_PATTERN = re.compile(r"^第\s*(" + _CN_CHARS + r")\s*编")

# "第一章" "第二章"
CHAPTER_PATTERN = re.compile(r"^第\s*(" + _CN_CHARS + r")\s*章")

# "第一节" "第二节"（可能带全角空格缩进）
SECTION_PATTERN = re.compile(r"^\s*第\s*(" + _CN_CHARS + r")\s*节")

# 目录关键词 — 目录部分不是正文，需要跳过
TOC_KEYWORDS = re.compile(r"^(目\s*录|目录|目　录)")

# 提取文件名中的日期 (如 "刑法_20201226")
DATE_IN_FILENAME = re.compile(r"(\d{8})")


# ============================================================================
# 中文数字 → 阿拉伯数字 转换
# ============================================================================

# 中文数字字符到数值的映射
_CN_NUM_MAP: dict[str, int] = {
    "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    "十": 10, "百": 100, "千": 1000,
}


def _parse_chinese_number(cn: str) -> int:
    """将中文数字字符串转换为阿拉伯数字。

    算法：遍历每个字符。数字字符累积到 current；
    遇到单位（十/百/千）时，current * 单位 累加到 result。

    支持：
      "一" → 1          "十" → 10         "十二" → 12
      "二十" → 20       "二十三" → 23     "一百" → 100
      "一百零一" → 101   "一百二十三" → 123 "三百零五" → 305
      "四百五十二" → 452  "一千" → 1000
    """
    cn = cn.strip().replace(" ", "").replace("　", "")
    if not cn:
        return 0

    # 单个数字字符（"一" ~ "九"）
    if len(cn) == 1:
        return _CN_NUM_MAP.get(cn, 0)

    result = 0
    current = 0  # 当前单位前面的数字（如 "三百" 中的 3）

    for ch in cn:
        val = _CN_NUM_MAP.get(ch, 0)

        if val >= 10:
            # 单位（十/百/千）
            if current == 0:
                current = 1  # "十" = 一十, "百" = 一百
            result += current * val
            current = 0
        else:
            # 数字（零到九）
            # "零" 不改变 current（跳过），但保留 result
            if val == 0:
                current = 0
            else:
                current = val

    # 加上末尾数字（如 "二十三" 的 "三"）
    result += current
    return result


def _extract_article_number(label: str) -> int:
    """从条款标签提取阿拉伯数字编号。

    输入: "第一条" 或 "第十二条" 或 "第一百二十三条"
    输出: 1, 12, 123
    """
    match = re.match(r"第(.+?)条", label)
    if not match:
        return 0
    return _parse_chinese_number(match.group(1))


# ============================================================================
# 文档元数据提取
# ============================================================================

def _extract_metadata(
    paragraphs: list, source_path: Path
) -> dict:
    """从文档前几段和文件名中提取元数据。

    法律文档通常在开头几段包含：
      - 标题（如"中华人民共和国刑法"）
      - 修订历史（包含日期信息）

    Args:
        paragraphs: docx 段落对象列表
        source_path: 原始文件路径

    Returns:
        {"title": str, "effective_date": str, "doc_id": str}
    """
    title = ""
    effective_date = ""
    full_text_lines: list[str] = []

    # 扫描前 10 个非空段落寻找标题和日期
    for p in paragraphs[:10]:
        text = p.text.strip()
        if not text:
            continue
        full_text_lines.append(text)

    # 标题 — 通常在第一个非空段落后面的非空行
    # 中文法律标题特征：以"中华人民共和国"开头或长度适中
    for line in full_text_lines:
        if "中华人民共和国" in line and 5 < len(line) < 40:
            title = line
            break
    if not title and full_text_lines:
        # 取第一个看起来像标题的行
        for line in full_text_lines:
            if not line.startswith("（") and len(line) > 4:
                title = line
                break

    # 日期 — 查找"通过""修订""施行"附近的日期
    date_text = " ".join(full_text_lines)
    date_match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", date_text)
    if date_match:
        effective_date = (
            f"{int(date_match.group(1)):04d}-"
            f"{int(date_match.group(2)):02d}-"
            f"{int(date_match.group(3)):02d}"
        )

    # 如果文档正文里没有日期，尝试从文件名提取
    if not effective_date:
        file_date = DATE_IN_FILENAME.search(source_path.stem)
        if file_date:
            d = file_date.group(1)
            effective_date = f"{d[:4]}-{d[4:6]}-{d[6:8]}"

    # 生成 doc_id（用于后续索引和检索的唯一标识）
    short_name = source_path.stem.rsplit("_", 1)[0]  # 去掉日期后缀
    doc_id = re.sub(r"[^\w一-鿿]", "_", short_name).strip("_")

    return {
        "title": title,
        "effective_date": effective_date,
        "doc_id": doc_id,
        "source_file": source_path.name,
    }


# ============================================================================
# 主解析逻辑
# ============================================================================

def _is_toc_or_frontmatter(text: str) -> bool:
    """判断文本是否属于目录或前言部分（非正文）。"""
    if not text.strip():
        return True
    if TOC_KEYWORDS.match(text):
        return True
    return False


def _find_first_article_index(paragraphs: list) -> int:
    """找到正文第一条开始的段落索引。

    法律文档前面通常是目录，正文从第一个"第X条"开始。
    """
    for i, p in enumerate(paragraphs):
        text = p.text.strip()
        if ARTICLE_PATTERN.match(text):
            return i
    return 0


def parse_docx(file_path: str | Path) -> dict:
    """解析单个 .docx 法律文档，返回结构化数据。

    处理流程：
      1. 提取文档标题和生效日期
      2. 定位第一条正文（跳过目录部分）
      3. 逐段扫描，按"编→章→节→条"的层级组织内容
      4. 收集跨段落的条款内容
      5. 合并到最终的结构化输出

    Args:
        file_path: .docx 文件的路径

    Returns:
        结构化的法律文档字典（格式见模块 docstring）
    """
    file_path = Path(file_path)
    doc = Document(str(file_path))
    paragraphs = doc.paragraphs

    # --- Step 1: 提取元数据 ---
    metadata = _extract_metadata(paragraphs, file_path)

    # --- Step 2: 定位正文起点 ---
    start_idx = _find_first_article_index(paragraphs)
    if start_idx == 0:
        # 如果没找到条款（可能格式特殊），从标题后面开始
        for i, p in enumerate(paragraphs):
            if p.text.strip() and not _is_toc_or_frontmatter(p.text):
                start_idx = i
                break

    # --- Step 3: 逐段扫描，构建层级结构 ---
    chapters: list[dict] = []         # 最终输出的章列表
    current_part: Optional[str] = None      # 当前编
    current_chapter: Optional[str] = None   # 当前章标题
    current_section: Optional[str] = None    # 当前节标题
    current_articles: list[dict] = []  # 当前章/节下的条款列表
    current_article: Optional[dict] = None   # 正在构建的条款

    def _flush_articles():
        """将暂存的条款写入当前章。"""
        if current_articles:
            chapters.append({
                "part_title": current_part,
                "chapter_title": current_chapter or "未命名章节",
                "section_title": current_section,
                "articles": current_articles,
            })

    def _flush_article():
        """将正在构建的条款提交到条款列表。"""
        nonlocal current_article
        if current_article is not None:
            # 把 paragraphs 列表合并为完整内容
            current_article["content"] = "\n".join(current_article["paragraphs"])
            current_articles.append(current_article)
            current_article = None

    for i in range(start_idx, len(paragraphs)):
        text = paragraphs[i].text.strip()

        # 跳过完全空行
        if not text:
            continue

        # ----- 层级识别 -----

        # 编 (Part) — "第一编 总则"
        if PART_PATTERN.match(text):
            _flush_article()
            _flush_articles()
            current_articles = []
            current_part = text
            current_chapter = None
            current_section = None
            continue

        # 章 (Chapter) — "第一章 刑法的任务..."
        if CHAPTER_PATTERN.match(text):
            _flush_article()
            _flush_articles()
            current_articles = []
            current_chapter = text
            current_section = None
            continue

        # 节 (Section) — "第一节 犯罪和刑事责任"（有缩进）
        if SECTION_PATTERN.match(text):
            _flush_article()
            _flush_articles()
            current_articles = []
            current_section = text
            continue

        # 条 (Article) — "第一条 为了惩罚..."
        article_match = ARTICLE_PATTERN.match(text)
        if article_match:
            _flush_article()  # 提交前一条

            # 提取条款编号
            article_label = article_match.group(0)
            article_no = _extract_article_number(article_label)

            # 条款正文（去掉标签后的部分）
            content_after_label = text[len(article_label):].strip()
            # 去掉条款正文开头的全角空格
            content_after_label = content_after_label.lstrip("　")

            current_article = {
                "article_no": article_no,
                "article_label": article_label,
                "paragraphs": [content_after_label] if content_after_label else [],
            }
            continue

        # ----- 非结构标记的段落：属于当前条款的延续文本 -----
        # 法律条款经常跨多个段落（特别是列举各项时）
        if current_article is not None:
            current_article["paragraphs"].append(text)
        # 如果不在任何条款中（比如在章标题和第一条之间的空白或导语），忽略

    # --- Step 4: 收尾 — 提交最后一条和最后一章 ---
    _flush_article()
    _flush_articles()

    # --- Step 5: 为每章分配 chapter_no ---
    for idx, chapter in enumerate(chapters, start=1):
        chapter["chapter_no"] = idx

    return {
        "doc_id": metadata["doc_id"],
        "title": metadata["title"],
        "source_file": metadata["source_file"],
        "effective_date": metadata["effective_date"],
        "total_articles": sum(len(ch["articles"]) for ch in chapters),
        "total_chapters": len(chapters),
        "chapters": chapters,
    }


# ============================================================================
# 批量处理与 CLI
# ============================================================================

def parse_all_documents(input_dir: str | Path, output_dir: str | Path) -> list[dict]:
    """批量解析目录下的所有 .docx 法律文档。

    Args:
        input_dir: 存放 .docx 文件的目录 (如 original/)
        output_dir: 解析结果 JSON 输出目录

    Returns:
        所有解析结果的列表
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    docx_files = sorted(input_dir.glob("*.docx"))

    for file_path in docx_files:
        print(f"解析: {file_path.name} ...")
        parsed = parse_docx(file_path)
        results.append(parsed)

        # 单独保存每份文档的解析结果
        out_path = output_dir / f"{parsed['doc_id']}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)

        print(f"  → {parsed['total_articles']} 条, {parsed['total_chapters']} 章 → {out_path}")

    # 保存汇总
    summary_path = output_dir / "_all_documents.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n全部 {len(results)} 份文档解析完成 → {summary_path}")

    return results


if __name__ == "__main__":
    import sys

    # 默认路径
    default_input = Path(__file__).resolve().parent.parent.parent / "original"
    default_output = Path(__file__).resolve().parent.parent / "data" / "parsed"

    input_dir = sys.argv[1] if len(sys.argv) > 1 else str(default_input)
    output_dir = sys.argv[2] if len(sys.argv) > 2 else str(default_output)

    parse_all_documents(input_dir, output_dir)

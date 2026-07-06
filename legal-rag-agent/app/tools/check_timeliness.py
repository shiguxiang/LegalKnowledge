"""
工具: 法条时效性检查。

检查某条法律是否仍然有效，适用的生效日期是什么。
法律修订频繁，Agent 不应引用已废止的法条。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

logger = logging.getLogger("legal_rag_agent.tools")

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"


class CheckTimelinessInput(BaseModel):
    """check_timeliness 工具的输入 schema。"""
    law_name: str = Field(
        description="法律名称。支持简称，如 '刑法', '劳动合同法'"
    )


@tool(args_schema=CheckTimelinessInput)
def check_timeliness(law_name: str) -> str:
    """检查某部法律的时效性——当前版本、生效日期、是否最新。

    使用场景:
      - Agent 准备引用某条法律时，先确认版本有效性
      - 用户问 "最新修订的XX法"
      - 涉及多个法律版本时，确认应适用哪个版本
    """
    try:
        for f in _DATA_DIR.glob("*.json"):
            if f.name.startswith("_"):
                continue
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)

            title = data.get("title", "")
            if law_name not in title and title not in law_name:
                continue

            effective_date = data.get("effective_date", "未知")
            article_count = sum(
                len(ch["articles"]) for ch in data.get("chapters", [])
            )

            # 判断时效性
            today = datetime.now()
            try:
                eff_date = datetime.strptime(effective_date, "%Y-%m-%d")
                years_since = (today - eff_date).days / 365
            except (ValueError, TypeError):
                years_since = 0

            if years_since < 1:
                status = "✅ 近期生效，时效性良好"
            elif years_since < 10:
                status = "⚠️ 已发布 {:.0f} 年，请注意是否有新修订".format(years_since)
            else:
                status = "⚠️ 已发布 {:.0f} 年，强烈建议确认是否有新版本".format(years_since)

            return (
                f"【{title}】\n"
                f"生效日期: {effective_date}\n"
                f"条款总数: {article_count}\n"
                f"时效状态: {status}\n"
                f"\n"
                f"重要提醒: 本工具仅检查知识库中的版本。实际法律效力以全国人大官网公布的最新版本为准。\n"
                f"在给出法律建议前，请告知用户确认适用最新有效的法律版本。"
            )

        return (
            f"未找到法律 '{law_name}' 的时效信息。\n"
            f"可用法律: 刑法(2020), 劳动合同法(2012), 民事诉讼法(2023), "
            f"监狱法(2026), 社会救助法(2026)"
        )

    except Exception as e:
        logger.error("check_timeliness 工具调用失败: %s", e)
        return f"时效检查失败: {str(e)}"

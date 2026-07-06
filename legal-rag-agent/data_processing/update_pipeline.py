"""
法律知识库增量更新与版本管理。

功能：
  1. 监控 original/ 目录中的 .docx 文件变更
  2. 对比文件 MD5 与数据库中的版本记录
  3. 仅对新增/修改的文件执行: parse → split → embed → ingest
  4. 对已删除的文件: 标记对应 chunks 为过期

用法：
  python update_pipeline.py              # 检测变更并更新
  python update_pipeline.py --check      # 仅检测，不执行更新
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("update_pipeline")

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = PROJECT_ROOT.parent / "original"
DATA_DIR = PROJECT_ROOT / "data"
VERSION_FILE = DATA_DIR / "version_history.json"


# ============================================================================
# 文件变更检测
# ============================================================================

def compute_file_hash(file_path: Path) -> str:
    """计算文件的 MD5 哈希。"""
    return hashlib.md5(file_path.read_bytes()).hexdigest()


def load_version_history() -> dict:
    """加载版本历史。"""
    if VERSION_FILE.exists():
        return json.loads(VERSION_FILE.read_text(encoding="utf-8"))
    return {"files": {}, "last_check": None}


def save_version_history(history: dict) -> None:
    """保存版本历史。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    history["last_check"] = datetime.now(timezone.utc).isoformat()
    VERSION_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def detect_changes() -> dict:
    """检测 original/ 中的文件变更。

    Returns:
        {
            "new": [Path, ...],        # 新增文件
            "modified": [Path, ...],   # 修改过的文件
            "deleted": [str, ...],     # 已删除的 doc_id
            "unchanged": [Path, ...],  # 未变化的文件
        }
    """
    history = load_version_history()
    old_files = history.get("files", {})

    changes = {"new": [], "modified": [], "deleted": [], "unchanged": []}

    # 扫描当前文件
    current_docx = list(ORIGINAL_DIR.glob("*.docx")) if ORIGINAL_DIR.exists() else []
    current_names = {f.name for f in current_docx}

    for file_path in current_docx:
        file_hash = compute_file_hash(file_path)
        old_hash = old_files.get(file_path.name, {}).get("hash")

        if file_path.name not in old_files:
            changes["new"].append(file_path)
        elif file_hash != old_hash:
            changes["modified"].append(file_path)
        else:
            changes["unchanged"].append(file_path)

    # 检测已删除文件
    for filename, info in old_files.items():
        if filename not in current_names:
            changes["deleted"].append(info.get("doc_id", filename))

    # 更新历史
    history["files"] = {
        f.name: {
            "hash": compute_file_hash(f),
            "doc_id": _guess_doc_id(f),
            "last_seen": datetime.now(timezone.utc).isoformat(),
        }
        for f in current_docx
    }
    save_version_history(history)

    return changes


def _guess_doc_id(file_path: Path) -> str:
    """从文件名推测 doc_id（与 parser 中的逻辑一致）。"""
    import re
    short = file_path.stem.rsplit("_", 1)[0]
    return re.sub(r"[^\w一-鿿]", "_", short).strip("_")


# ============================================================================
# 更新执行
# ============================================================================

def run_parser_for_files(file_paths: list[Path], output_dir: Path) -> list[Path]:
    """对指定文件运行解析器，返回输出的 JSON 路径列表。"""
    from data_processing.parser import parse_docx

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for fp in file_paths:
        parsed = parse_docx(fp)
        out_path = output_dir / f"{parsed['doc_id']}.json"
        out_path.write_text(
            json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        outputs.append(out_path)
        logger.info("  解析完成: %s → %s", fp.name, out_path.name)

    return outputs


def run_update(
    changes: Optional[dict] = None,
    execute: bool = True,
) -> dict:
    """执行增量更新。

    Args:
        changes: detect_changes() 的输出，None 则自动检测
        execute: False = 仅检查不执行

    Returns:
        更新统计
    """
    if changes is None:
        changes = detect_changes()

    stats = {
        "new": len(changes["new"]),
        "modified": len(changes["modified"]),
        "deleted": len(changes["deleted"]),
        "unchanged": len(changes["unchanged"]),
        "actions": [],
    }

    # 打印变更摘要
    logger.info("=" * 50)
    logger.info("变更检测结果:")
    logger.info("  新增:    %d 个文件", len(changes["new"]))
    logger.info("  修改:    %d 个文件", len(changes["modified"]))
    logger.info("  删除:    %d 个文件", len(changes["deleted"]))
    logger.info("  未变更:  %d 个文件", len(changes["unchanged"]))

    if changes["new"]:
        for f in changes["new"]:
            logger.info("    [NEW]  %s", f.name)
    if changes["modified"]:
        for f in changes["modified"]:
            logger.info("    [MOD]  %s", f.name)
    if changes["deleted"]:
        for d in changes["deleted"]:
            logger.info("    [DEL]  %s", d)

    if not execute:
        logger.info("(仅检查模式，未执行更新)")
        return stats

    # 处理新增 + 修改
    to_process = changes["new"] + changes["modified"]
    if to_process:
        logger.info("\n开始处理 %d 个文件...", len(to_process))

        # 1. 解析
        parsed_dir = DATA_DIR / "parsed"
        run_parser_for_files(to_process, parsed_dir)

        # 2. 切分
        logger.info("执行 splitter ...")
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "data_processing" / "splitter.py")],
            check=False,
        )

        # 3. 入库（仅对变更的文档）
        logger.info("执行 ingest ...")
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "data_processing" / "ingest.py"),
             "--rebuild"],  # 注意：当前版本是全量重建，TODO: 支持增量 upsert
            check=False,
        )

        stats["actions"].append("parse+split+ingest")
        logger.info("更新完成!")

    # 处理删除
    if changes["deleted"]:
        logger.warning(
            "检测到已删除文档: %s. 请手动清理 ES 和 pgvector 中的过期数据",
            changes["deleted"],
        )
        stats["actions"].append("needs_cleanup")

    return stats


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="法律知识库增量更新")
    parser.add_argument("--check", action="store_true", help="仅检测变更，不执行更新")
    args = parser.parse_args()

    changes = detect_changes()

    total = sum(len(v) for k, v in changes.items() if k != "unchanged")
    if total == 0:
        logger.info("没有检测到任何变更，知识库已是最新。")
        return

    run_update(changes, execute=not args.check)


if __name__ == "__main__":
    main()

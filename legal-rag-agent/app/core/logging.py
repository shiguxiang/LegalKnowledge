"""
结构化日志配置。

特性:
  - 控制台输出: 彩色、人类可读格式（开发用）
  - 文件输出: JSON 格式，按日期轮转（生产采集用）
  - 请求追踪: 通过 X-Request-ID 串联同一请求的所有日志
  - 审计日志: 单独的审计日志通道，记录问答交互
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from pathlib import Path
from typing import Optional

LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs"

# ---------------------------------------------------------------------------
# JSON 格式化器 —— 输出结构化日志，方便 ELK / Loki 采集
# ---------------------------------------------------------------------------

class JSONFormatter(logging.Formatter):
    """将日志记录格式化为 JSON 行。"""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }

        # 注入请求追踪 ID（由中间件设置）
        request_id: Optional[str] = getattr(record, "request_id", None)
        if request_id:
            log_entry["request_id"] = request_id

        # 注入额外上下文字段
        for key in ("user_id", "session_id", "question_hash"):
            val = getattr(record, key, None)
            if val is not None:
                log_entry[key] = val

        # 异常信息
        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# 控制台格式化器 —— 开发环境用
# ---------------------------------------------------------------------------

class ConsoleFormatter(logging.Formatter):
    """人类可读的控制台日志格式。"""

    GREY = "\x1b[38;20m"
    YELLOW = "\x1b[33;20m"
    RED = "\x1b[31;20m"
    BOLD_RED = "\x1b[31;1m"
    RESET = "\x1b[0m"

    FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

    COLORS: dict[int, str] = {
        logging.DEBUG: GREY,
        logging.INFO: RESET,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, self.RESET)
        fmt = f"{color}{self.FORMAT}{self.RESET}"
        formatter = logging.Formatter(fmt, datefmt="%m-%d %H:%M:%S")
        return formatter.format(record)


# ---------------------------------------------------------------------------
# 审计日志器 —— 独立的审计通道
# ---------------------------------------------------------------------------

_audit_logger: Optional[logging.Logger] = None


def get_audit_logger() -> logging.Logger:
    """获取审计日志器。

    审计日志单独输出到 logs/audit.log，记录所有问答交互。
    """
    global _audit_logger
    if _audit_logger is not None:
        return _audit_logger

    _audit_logger = logging.getLogger("legal_rag_agent.audit")
    _audit_logger.setLevel(logging.INFO)
    _audit_logger.propagate = False  # 不向根日志器传播

    audit_path = LOGS_DIR / "audit.log"
    handler = RotatingFileHandler(
        audit_path, maxBytes=10 * 1024 * 1024, backupCount=30, encoding="utf-8"
    )
    handler.setFormatter(JSONFormatter())
    _audit_logger.addHandler(handler)

    return _audit_logger


# ---------------------------------------------------------------------------
# 主配置函数
# ---------------------------------------------------------------------------

def configure_logging(level: str = "INFO") -> logging.Logger:
    """配置全局日志系统。

    控制台: 彩色人类可读格式
    文件:   JSON 格式，每天轮转

    Returns:
        应用根日志器 "legal_rag_agent"
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    # 创建根日志器
    root_logger = logging.getLogger("legal_rag_agent")
    root_logger.setLevel(log_level)

    # --- 控制台 handler ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(ConsoleFormatter())
    root_logger.addHandler(console_handler)

    # --- 文件 handler（JSON，按天轮转） ---
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = TimedRotatingFileHandler(
        filename=LOGS_DIR / "app.log",
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(JSONFormatter())
    root_logger.addHandler(file_handler)

    # 抑制第三方库的 DEBUG 日志（太吵了）
    for noisy_lib in ("elasticsearch", "urllib3", "httpx", "redis"):
        logging.getLogger(noisy_lib).setLevel(logging.WARNING)

    return root_logger


# ---------------------------------------------------------------------------
# 便捷获取 logger 的函数
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """获取指定名称的 logger，自动加上项目前缀。"""
    return logging.getLogger(f"legal_rag_agent.{name}")

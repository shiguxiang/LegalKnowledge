"""
LegalKnowledge MCP Server — 法律工具标准化接口。

MCP (Model Context Protocol) 是 Anthropic 发布的 AI 工具交互标准协议。
类似于"USB-C for AI tools"——任何兼容 MCP 的客户端（Claude Desktop、
Continue、Cursor 等）都可以直接使用本项目的法律检索工具。

协议: JSON-RPC 2.0 over stdio
规范: https://modelcontextprotocol.io

使用方式:
  # 作为 MCP Server 独立运行
  python app/mcp_server.py

  # 在 Claude Desktop 中配置 (~/.claude/claude_desktop_config.json):
  {
    "mcpServers": {
      "legal-knowledge": {
        "command": "python",
        "args": ["app/mcp_server.py"],
        "cwd": "/path/to/legal-rag-agent"
      }
    }
  }
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | MCP | %(message)s")
logger = logging.getLogger("legal_mcp")


# ============================================================================
# 工具定义（MCP 标准的 JSON Schema 格式）
# ============================================================================

TOOLS = [
    {
        "name": "search_law",
        "description": "语义搜索中国法律条文。输入查询文本，返回最相关的法律条文原文。适用于不确定具体条文编号的场景。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索查询文本，如 '故意杀人罪量刑标准' 或 '劳动合同解除条件'",
                },
                "law_category": {
                    "type": "string",
                    "description": "法律类别过滤: 刑事 / 民事 / 劳动 / 行政 / 诉讼程序（可选）",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回结果数量，默认 5",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "lookup_article",
        "description": "精确查询指定法律条款的完整原文。输入法律名称和条款编号，返回该条款的完整内容。适用于已知具体法条编号的场景。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "law_name": {
                    "type": "string",
                    "description": "法律名称简写: 刑法 / 劳动合同法 / 民事诉讼法 / 监狱法 / 社会救助法",
                },
                "article_number": {
                    "type": "integer",
                    "description": "条款编号（阿拉伯数字），如 232 表示第232条",
                },
                "include_neighbors": {
                    "type": "boolean",
                    "description": "是否同时返回前后条款",
                    "default": False,
                },
            },
            "required": ["law_name", "article_number"],
        },
    },
    {
        "name": "check_timeliness",
        "description": "检查某部法律的时效性——当前版本、生效日期、是否最新。引用法条前应确认其有效性。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "law_name": {
                    "type": "string",
                    "description": "法律名称简写，如 '刑法' 或 '劳动合同法'",
                },
            },
            "required": ["law_name"],
        },
    },
    {
        "name": "compare_articles",
        "description": "并排对比多条法律条文，分析构成要件异同和适用关系。适用于法条竞合分析。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "article_refs": {
                    "type": "array",
                    "description": "要对比的法条列表，每项包含 law_name 和 article_number",
                    "items": {
                        "type": "object",
                        "properties": {
                            "law_name": {"type": "string"},
                            "article_number": {"type": "integer"},
                        },
                    },
                },
            },
            "required": ["article_refs"],
        },
    },
]


# ============================================================================
# JSON-RPC 处理
# ============================================================================

async def handle_request(request: dict) -> dict | None:
    """处理 JSON-RPC 2.0 请求。"""
    method = request.get("method", "")
    req_id = request.get("id")

    # ---- 初始化 ----
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "legal-knowledge-mcp",
                    "version": "0.1.0",
                },
            },
        }

    # ---- 列出工具 ----
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOLS},
        }

    # ---- 调用工具 ----
    if method == "tools/call":
        tool_name = request.get("params", {}).get("name", "")
        tool_args = request.get("params", {}).get("arguments", {})

        result_text = await _execute_tool(tool_name, tool_args)

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": result_text}],
            },
        }

    # ---- 通知类消息（无需响应） ----
    if method.startswith("notifications/"):
        return None

    # ---- 未知方法 ----
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


async def _execute_tool(name: str, args: dict) -> str:
    """执行工具并返回文本结果。"""
    try:
        if name == "search_law":
            from app.tools.search_law import search_law
            result = await search_law.ainvoke({
                "query": args.get("query", ""),
                "law_category": args.get("law_category"),
                "top_k": args.get("top_k", 5),
            })
            return str(result)

        elif name == "lookup_article":
            from app.tools.lookup_article import lookup_article
            result = lookup_article.invoke({
                "law_name": args.get("law_name", ""),
                "article_number": args.get("article_number", 0),
                "include_neighbors": args.get("include_neighbors", False),
            })
            return str(result)

        elif name == "check_timeliness":
            from app.tools.check_timeliness import check_timeliness
            result = check_timeliness.invoke({
                "law_name": args.get("law_name", ""),
            })
            return str(result)

        elif name == "compare_articles":
            from app.tools.compare_articles import compare_articles
            result = compare_articles.invoke({
                "article_refs": args.get("article_refs", []),
            })
            return str(result)

        else:
            return f"未知工具: {name}"

    except Exception as e:
        logger.error("工具执行失败: %s — %s", name, e)
        return f"工具 '{name}' 执行失败: {str(e)}"


# ============================================================================
# stdio 传输层
# ============================================================================

async def run_stdio():
    """通过 stdin/stdout 运行 MCP 服务。"""
    logger.info("LegalKnowledge MCP Server 启动 (stdio 模式)")

    buffer = ""
    while True:
        try:
            # 从 stdin 读取一行 JSON-RPC 请求
            line = sys.stdin.readline()
            if not line:
                break

            buffer += line
            try:
                request = json.loads(buffer)
                buffer = ""
            except json.JSONDecodeError:
                continue  # 等待更多数据

            # 处理请求
            response = await handle_request(request)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()

        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error("处理请求失败: %s", e)
            error_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": str(e)},
            }
            sys.stdout.write(json.dumps(error_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    logger.info("MCP Server 已关闭")


if __name__ == "__main__":
    asyncio.run(run_stdio())

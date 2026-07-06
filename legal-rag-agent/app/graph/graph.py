"""
LangGraph Agent 编排器 — LLM 自主决策 + 工具调用循环。

架构模式: ReAct Agent (Reasoning + Acting)

  ┌──────────┐     tool_calls?     ┌───────────┐
  │  Agent   │ ───────────────────→│   Tools    │
  │  (LLM)   │                     │ (执行工具)  │
  │          │←────────────────────│            │
  └────┬─────┘    tool results     └───────────┘
       │ no tool_calls (final answer)
       ▼
      END

核心区别 vs 固定流水线:
  - 固定流水线: 代码决定"先改写→再分类→再检索→再生成"
  - Agent 循环:  LLM 决定"我现在需要查法条"→调用 search_law→
                 "结果不够，需精确查第232条"→调用 lookup_article→
                 "信息足够了"→生成答案

状态管理:
  使用 MessagesState — LangGraph 内置的消息列表状态。
  所有交互（用户输入 + LLM 响应 + 工具调用 + 工具结果）都是消息。
"""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import StateGraph, END
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, AIMessage, ToolMessage

from app.core.config import settings, yaml_config
from app.tools import ALL_TOOLS
from app.skills import SYLLOGISM_PROMPT

logger = logging.getLogger("legal_rag_agent.graph")


# ============================================================================
# System Prompt — Agent 的"人设"和工作指南
# ============================================================================

def _build_system_prompt() -> str:
    """构建 Agent 的 System Prompt。

    这是 Agent 行为的核心定义——告诉 LLM：
      1. 你是谁（角色）
      2. 你有什么工具可用（能力）
      3. 你应该怎么思考（方法论 — 来自 Skills）
      4. 你不能做什么（边界）
    """
    # 基础角色定义
    base_prompt = yaml_config.prompts.legal_advisor.get("system", "")

    if not base_prompt:
        base_prompt = "你是一位专业的中国法律顾问，精通中国法律体系。"

    # 工具使用说明
    tools_guide = """
## 知识库范围（重要！）

本系统的法律知识库**仅包含以下 6 部法律**。调用 lookup_article 或 check_timeliness 时，
law_name 参数**必须是以下之一**（支持简写）：

  1. "刑法" 或 "中华人民共和国刑法"              (2020 年版, 452 条)
  2. "劳动合同法" 或 "中华人民共和国劳动合同法"    (2012 年版, 98 条)
  3. "民事诉讼法" 或 "中华人民共和国民事诉讼法"    (2023 年版, 306 条)
  4. "监狱法" 或 "中华人民共和国监狱法"           (2026 年版, 121 条)
  5. "社会救助法" 或 "中华人民共和国社会救助法"    (2026 年版, 78 条)
  6. "病原微生物管理办法" (人间传染的高致病性病原微生物实验活动审批管理办法)

**禁止行为**: 不要使用不在上述列表中的法律名称（如"民法典""婚姻法""治安管理处罚法"等），
这些法律不在知识库中，调用工具会失败。如果用户询问的知识库未覆盖，直接告知用户。

## 可用工具

- **search_law**: 语义搜索法律条文。当你不确定具体条文时，用它搜索。
- **lookup_article**: 精确查询指定条款原文。law_name 必须从上述 6 部法律中选择。
- **check_timeliness**: 检查法律版本的时效性。law_name 必须从上述 6 部法律中选择。
- **compare_articles**: 并排对比多条法条。

## 工具使用原则

1. **先确认法律名称**: 调用 lookup_article 或 check_timeliness 前，确认 law_name 在知识库范围内。
2. **指代消解先于检索**: 如果用户问题包含"它""该条款"等指代词，结合对话历史确定指代对象。
3. **先搜后查**: 不确定条款号时，先用 search_law 搜索，找到后再用 lookup_article 查原文。
4. **引前先验**: 引用任何法条前，用 check_timeliness 确认版本有效性。
5. **诚实第一**: 如果知识库中没有相关法律，直接告知用户，不要编造。
6. **结果不足时迭代**: 如果 search_law 返回的结果不够精准，换一组关键词再搜。
"""

    # 法律推理方法论（来自 Skills）
    reasoning_framework = SYLLOGISM_PROMPT

    return f"""{base_prompt}

{tools_guide}

{reasoning_framework}
"""


# ============================================================================
# Agent 节点 — LLM 决策核心
# ============================================================================

def _build_llm():
    """构建绑定工具的 LLM 实例。"""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        api_key=settings.llm.api_key,
        base_url=settings.llm.api_base,
        model=settings.llm.model_name,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
        timeout=settings.llm.timeout,
    )

    # 绑定工具 — 这是关键步骤：让 LLM 知道它有哪些工具，并能在响应中返回 tool_calls
    return llm.bind_tools(ALL_TOOLS)


def _agent_node(state: MessagesState) -> dict:
    """
    Agent 节点 — 调用 LLM，让它决定下一步做什么。

    LLM 的响应有两种可能:
      (a) AIMessage with tool_calls → "我需要先查一下法条"
          条件边将路由到 tools 节点
      (b) AIMessage without tool_calls → "根据刑法第232条，故意杀人..."
          条件边将路由到 END

    参数:
      state: MessagesState — 包含完整的对话历史（所有消息）
        state["messages"] = [
          SystemMessage(...),     # Agent 人设
          HumanMessage(...),      # 用户问题
          AIMessage(tool_calls),  # LLM 决定调用工具
          ToolMessage(...),       # 工具返回结果
          AIMessage(tool_calls),  # LLM 再次决定调用工具
          ToolMessage(...),       # 工具返回结果
          AIMessage(...),         # LLM 最终回答（无 tool_calls）
        ]
    """
    llm = _build_llm()

    messages = state["messages"]

    # 确保 System Prompt 在最前面
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=_build_system_prompt())] + list(messages)

    logger.info("Agent: 正在思考... (当前消息数: %d)", len(messages))

    response = llm.invoke(messages)

    # 记录 Agent 的决策
    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_names = [tc.get("name", "unknown") for tc in response.tool_calls]
        logger.info("Agent: 决定调用工具 → %s", tool_names)
    else:
        content_preview = (response.content or "")[:100]
        logger.info("Agent: 生成最终答案 (%d 字符)", len(response.content or ""))

    return {"messages": [response]}


# ============================================================================
# 条件路由 — Agent 循环的核心
# ============================================================================

def _should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    """决定 Agent 循环的下一步。"""
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        # 限制最大工具调用次数，防止无限循环
        tool_call_count = sum(
            1 for m in state["messages"]
            if hasattr(m, "tool_calls") and m.tool_calls
        )
        if tool_call_count > 10:
            logger.warning("Tool call limit reached (%d), forcing end", tool_call_count)
            return "__end__"
        return "tools"

    return "__end__"


# ============================================================================
# 图构建（带工具容错）
# ============================================================================

# 工具失败时的最大重试次数
MAX_TOOL_RETRIES = 2


class RetryToolNode:
    """带容错重试的工具执行节点。

    当工具调用失败时（网络超时、ES 不可用等），自动重试。
    重试仍失败时，返回错误消息给 Agent 让它换策略，
    而不是让整个流程崩溃。
    """

    def __init__(self, tools: list, max_retries: int = MAX_TOOL_RETRIES):
        self._base_node = ToolNode(tools)
        self.max_retries = max_retries

    async def __call__(self, state: MessagesState) -> dict:
        """执行工具调用，失败时重试。"""
        import asyncio

        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", []) or []

        for attempt in range(self.max_retries + 1):
            try:
                result = await self._base_node.ainvoke(state)
                return result
            except Exception as e:
                tool_names = [tc.get("name", "?") for tc in tool_calls]
                logger.warning(
                    "工具调用失败 (attempt %d/%d): %s — %s",
                    attempt + 1, self.max_retries + 1, tool_names, e,
                )

                if attempt < self.max_retries:
                    await asyncio.sleep(1.0 * (attempt + 1))  # 递增等待
                else:
                    # 全部重试失败 → 返回错误消息给 Agent，而不是崩溃
                    from langchain_core.messages import ToolMessage
                    error_messages = []
                    for tc in tool_calls:
                        error_messages.append(ToolMessage(
                            content=(
                                f"工具 '{tc.get('name', '?')}' 执行失败 (已重试 {self.max_retries} 次): {e}。"
                                f"请尝试使用其他工具或调整查询参数后重试。"
                            ),
                            tool_call_id=tc["id"],
                        ))
                    return {"messages": error_messages}

        return {"messages": []}


def build_agent_graph():
    """构建 Agent 状态图（带工具容错 + 循环上限保护）。"""
    workflow = StateGraph(MessagesState)

    tool_node = RetryToolNode(ALL_TOOLS, max_retries=MAX_TOOL_RETRIES)

    workflow.add_node("agent", _agent_node)
    workflow.add_node("tools", tool_node)

    workflow.set_entry_point("agent")

    workflow.add_conditional_edges(
        "agent",
        _should_continue,
        {"tools": "tools", "__end__": END},
    )

    workflow.add_edge("tools", "agent")

    return workflow.compile()


# ============================================================================
# 编排器封装 — 对外的简洁接口
# ============================================================================

class GraphOrchestrator:
    """Agent 编排器 — 支持非流式和流式两种模式。

    用法:
      orchestrator = GraphOrchestrator()

      # 非流式
      result = await orchestrator.run("故意杀人罪怎么判？")

      # 流式 SSE
      async for event in orchestrator.run_stream("故意杀人罪怎么判？"):
          print(event)
    """

    def __init__(self):
        self.graph = build_agent_graph()

    # ------------------------------------------------------------------
    # 非流式
    # ------------------------------------------------------------------

    async def run(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> dict:
        """运行 Agent，返回完整结果。"""
        logger.info("=" * 50)
        logger.info("Agent 启动: '%s'", question[:100])

        from langchain_core.messages import HumanMessage

        initial_messages = self._build_initial_messages(question, chat_history)

        result = await self.graph.ainvoke({"messages": initial_messages})

        return self._parse_result(result)

    # ------------------------------------------------------------------
    # 流式 (SSE)
    # ------------------------------------------------------------------

    async def run_stream(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ):
        """流式运行 Agent，逐个产出事件。

        事件类型:
          {"type": "thinking", "message": "正在分析问题..."}
          {"type": "tool_start", "tool_name": "search_law", "args": {...}}
          {"type": "tool_end", "tool_name": "search_law", "result_preview": "..."}
          {"type": "token", "content": "根"}
          {"type": "done", "answer": "...", "tool_calls_made": 2, "tools_used": [...]}
          {"type": "error", "message": "..."}
        """
        from langchain_core.messages import HumanMessage

        initial_messages = self._build_initial_messages(question, chat_history)

        tool_calls_made = 0
        tools_used: list[str] = []
        full_answer = ""

        try:
            yield {"type": "thinking", "message": "正在分析您的问题..."}

            async for event in self.graph.astream_events(
                {"messages": initial_messages},
                version="v2",
            ):
                kind = event.get("event", "")

                # ---- LLM 流式输出 token ----
                if kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        content = chunk.content
                        if isinstance(content, str) and content:
                            full_answer += content
                            yield {"type": "token", "content": content}

                # ---- 工具开始执行 ----
                elif kind == "on_tool_start":
                    tool_name = event.get("name", "unknown")
                    tool_input = event.get("data", {}).get("input", {})
                    tool_calls_made += 1
                    tools_used.append(tool_name)
                    yield {
                        "type": "tool_start",
                        "tool_name": tool_name,
                        "args": tool_input if isinstance(tool_input, dict) else {},
                    }

                # ---- 工具执行完成 ----
                elif kind == "on_tool_end":
                    output = event.get("data", {}).get("output")
                    preview = ""
                    if hasattr(output, "content"):
                        preview = str(output.content)[:300]
                    elif isinstance(output, str):
                        preview = output[:300]
                    elif isinstance(output, (list, dict)):
                        preview = str(output)[:300]

                    yield {
                        "type": "tool_end",
                        "tool_name": event.get("name", "?"),
                        "result_preview": preview,
                    }

            # ---- 完成 ----
            yield {
                "type": "done",
                "answer": full_answer,
                "tool_calls_made": tool_calls_made,
                "tools_used": list(dict.fromkeys(tools_used)),  # 去重保序
            }

        except Exception as e:
            logger.error("Agent 流式异常: %s", e, exc_info=True)
            yield {"type": "error", "message": str(e)}

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _build_initial_messages(
        self, question: str, chat_history: list[dict] | None
    ) -> list:
        """构建 Agent 初始消息列表。"""
        from langchain_core.messages import HumanMessage

        messages = [SystemMessage(content=_build_system_prompt())]

        if chat_history:
            for msg in chat_history[-10:]:
                if msg["role"] == "user":
                    from langchain_core.messages import HumanMessage as HM
                    messages.append(HM(content=msg["content"]))
                else:
                    from langchain_core.messages import AIMessage as AIM
                    messages.append(AIM(content=msg["content"]))

        messages.append(HumanMessage(content=question))
        return messages

    def _parse_result(self, result: dict) -> dict:
        """从图执行结果中提取结构化信息。"""
        messages = result["messages"]

        tool_calls_count = sum(
            1 for m in messages
            if isinstance(m, AIMessage) and hasattr(m, "tool_calls") and m.tool_calls
        )
        tools_used_set: set[str] = set()
        for m in messages:
            if isinstance(m, AIMessage) and hasattr(m, "tool_calls") and m.tool_calls:
                for tc in m.tool_calls:
                    tools_used_set.add(tc.get("name", "unknown"))

        final_answer = ""
        for m in reversed(messages):
            if isinstance(m, AIMessage):
                if not (hasattr(m, "tool_calls") and m.tool_calls):
                    final_answer = m.content or ""
                    break

        if not final_answer:
            for m in reversed(messages):
                if isinstance(m, AIMessage) and m.content:
                    final_answer = m.content
                    break

        logger.info("Agent 完成: %d 次工具调用, 工具: %s", tool_calls_count, list(tools_used_set))

        return {
            "answer": final_answer,
            "tool_calls_made": tool_calls_count,
            "tools_used": list(tools_used_set),
            "messages": messages,
        }

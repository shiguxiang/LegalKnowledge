# ⚖️ LegalKnowledge — 法律 AI Agent

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-green)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

基于 **Agent + RAG** 的中国法律智能问答系统。LLM 自主决策调用工具，检索相关法条后给出带引用的专业答案。

> 🎯 知识库涵盖 6 部中国法律：刑法 · 劳动合同法 · 民事诉讼法 · 监狱法 · 社会救助法 · 病原微生物管理办法

---

## 🧠 核心架构

```
用户提问
    │
    ▼
┌─────────────────────────────────────────┐
│  Agent 层 (LangGraph ReAct 循环)         │
│                                          │
│  LLM 自主决策: 需要查什么? 调哪个工具?     │
│  ┌──────┐    tool_calls     ┌─────────┐  │
│  │ Agent │ ←──────────────→ │  Tools  │  │
│  │ (LLM) │    tool results  │         │  │
│  └──────┘                   └────┬────┘  │
│       │              ┌───────────┼────── │
│       │              │           │       │
│       ▼              ▼           ▼       │
│  search_law   lookup_article  compare   │
│  (语义搜索)    (精确查询)     (法条对比)  │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  RAG 检索管道                            │
│                                          │
│  指代消解 → bge-m3 向量化                  │
│  → ES BM25 关键词 + pgvector 向量双路检索  │
│  → RRF 粗排 → Cross-Encoder 精排         │
│  → Top-K 法条原文                         │
└─────────────────────────────────────────┘
```

**和传统 RAG 的区别**: 不是固定流水线（改写→检索→生成），而是 **LLM 自主决策循环**——Agent 自己决定"先搜法条 → 看原文 → 不够再搜 → 够了再答"，每次调什么工具由 LLM 判断。

---

## ✨ 功能特性

- **🧠 Agent 自主决策**: LangGraph ReAct 循环，LLM 决定何时调用工具、调用哪个、调用多少次
- **🔍 双路检索 + 精排**: ES 关键词 (BM25) + pgvector 向量 (HNSW) 双路并行，RRF 融合后 Cross-Encoder 精排
- **📝 法条精确引用**: 答案附带法律名称 + 条款编号 + 原文引用，可追溯可验证
- **💬 流式对话**: SSE 实时推送，Agent 思考过程和工具调用全程可视化
- **📚 法律文档解析**: 自研 .docx 解析器，识别"编→章→节→条"层级 + 中文数字转换
- **🔐 安全合规**: PII 脱敏、审计日志、API Key + JWT 双认证
- **🐳 一键部署**: Docker Compose 启动 ES + PostgreSQL + Redis
- **💻 开发友好**: FAISS 本地模式，无需外部服务也能跑

---

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/yourusername/LegalKnowledge.git
cd LegalKnowledge/legal-rag-agent
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 LLM

编辑 `.env`，填入你的 API Key：

```env
# 阿里百炼 DashScope
LLM__API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM__MODEL_NAME=qwen-plus

# 或者 OpenAI
# LLM__API_BASE=https://api.openai.com/v1
# LLM__MODEL_NAME=gpt-4o
```

系统会自动检测 `DASHSCOPE_API_KEY` 或 `OPENAI_API_KEY` 系统环境变量。

### 4. （可选）启动基础设施

```bash
docker-compose up -d    # 启动 ES + PostgreSQL + Redis
```

不启动 Docker 也能跑——会自动使用本地 FAISS 模式。

### 5. 解析法律文档并入库

```bash
python data_processing/parser.py     # 解析 .docx → 结构化 JSON
python data_processing/splitter.py   # 切分为 chunks
python data_processing/ingest.py --dry-run  # 试运行
```

### 6. 启动服务

```bash
python main.py
```

打开 http://localhost:8000 即可使用。

---

## 📡 API 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端聊天界面 |
| GET | `/docs` | Swagger API 文档 |
| GET | `/api/v1/health` | 健康检查 + 可用工具列表 |
| POST | `/api/v1/ask` | Agent 问答（非流式） |
| POST | `/api/v1/ask/stream` | Agent 问答（SSE 流式） |
| GET | `/api/v1/sessions/{id}` | 会话历史 |

**流式 SSE 事件类型**:

```
event: thinking    → Agent 正在思考
event: tool_start  → 开始调用工具 {tool_name, args}
event: tool_end    → 工具完成 {tool_name, result_preview}
event: token       → 答案文本片段 (逐 token)
event: done        → 完成 {answer, tool_calls_made, tools_used}
```

---

## 🛠️ 技术栈

| 层级 | 技术 |
|---|---|
| **Agent 编排** | LangGraph (ReAct Pattern), Tool Calling |
| **RAG 检索** | Elasticsearch (BM25 + kNN), pgvector (HNSW), FAISS |
| **Embedding** | bge-m3 (1024 维), bge-reranker-v2-m3 (Cross-Encoder) |
| **LLM** | Qwen-Plus (DashScope) / 兼容 OpenAI 协议的任何模型 |
| **后端** | Python 3.11+, FastAPI, asyncio |
| **存储** | PostgreSQL + pgvector, Elasticsearch, Redis |
| **前端** | 纯 HTML/CSS/JS, SSE Streaming, 响应式 |
| **运维** | Docker Compose, Pydantic-Settings, 结构化日志 |

---

## 📁 项目结构

```
legal-rag-agent/
├── main.py                      入口 — FastAPI + 前端挂载
├── docker-compose.yml           一键部署 ES + PG + Redis
├── .env                         环境变量
├── requirements.txt
├── config/app.yaml              业务配置 (Prompt / 检索策略)
│
├── frontend/index.html          聊天界面 (纯 HTML/CSS/JS)
│
├── app/
│   ├── api/routes.py            API (4 个端点)
│   ├── core/config.py           三层配置加载
│   ├── core/logging.py          JSON 结构化日志
│   ├── graph/graph.py           Agent 编排 (ReAct + 流式 + 容错)
│   ├── rag/
│   │   ├── base.py              检索管道 (消解→双路检索→RRF→精排)
│   │   ├── rerank.py            Cross-Encoder + LLM 精排
│   │   ├── query_processor.py   指代消解 + 术语归一化
│   │   └── local_store.py       FAISS 本地开发模式
│   ├── tools/ (4 个)            search_law / lookup_article / check_timeliness / compare_articles
│   ├── skills/                  法律推理方法论 (三段论/竞合/风险评估)
│   ├── middleware/              认证 (API Key+JWT) / PII 脱敏
│   ├── services/                会话管理 / 审计日志
│   └── utils/                   中文数字 / Embedding 工具
│
├── data_processing/
│   ├── parser.py                .docx 解析 (中文数字 + 法律结构识别)
│   ├── splitter.py              以"条"为单元切分
│   ├── ingest.py                向量化 + ES/pgvector 双写
│   └── update_pipeline.py       增量更新 (MD5 变更检测)
│
├── evaluation/                  评测框架（检索 + 答案 + 工具调用）
├── tests/                       单元测试
├── app/mcp_server.py            MCP Server (4 个标准化工具)
└── docker/                      PG 初始化 SQL
```

---

## 🎨 前端预览

前端为暗色法律主题，支持：

- 💬 实时流式对话，Agent 思考过程可见
- 🔧 工具调用卡片 (tool_start → tool_end)
- 📱 移动端响应式
- 🔄 多轮对话会话管理

![前端截图](docs/screenshot.png)

---

## 📊 知识库

| 法律 | 版本 | 条款数 |
|---|---|---|
| 中华人民共和国刑法 | 2020 | 452 |
| 中华人民共和国劳动合同法 | 2012 | 98 |
| 中华人民共和国民事诉讼法 | 2023 | 306 |
| 中华人民共和国监狱法 | 2026 | 121 |
| 中华人民共和国社会救助法 | 2026 | 78 |
| 病原微生物实验活动审批管理办法 | — | 25 |
| **总计** | | **1,080** |

---

## 🧪 评测体系

三层评测体系：

```bash
# 检索质量 (Recall@K / MRR / NDCG@K)
python evaluation/evaluator.py --mode retrieval

# 答案质量 (法条引用准确率 / 关键词覆盖 / LLM-as-Judge)
python evaluation/evaluator.py --mode answer

# 全部指标
python evaluation/evaluator.py --category 刑事 --output report.json
```

| 指标层 | 指标 | 说明 |
|---|---|---|
| 检索质量 | Recall@5/10, MRR, NDCG@5 | 法条是否被召回、排在什么位置 |
| 答案质量 | 引用准确率, 关键词覆盖, LLM 综合分 | 答案是否准确引用法条 |
| 工具调用 | 工具选择正确率, 平均调用次数 | Agent 是否选了正确的工具 |

## 🔌 MCP Server

支持 [Model Context Protocol](https://modelcontextprotocol.io)，将法律工具标准化为 MCP 接口：

```bash
python app/mcp_server.py
```

任何兼容 MCP 的客户端（Claude Desktop、Continue、Cursor 等）均可使用本项目工具。

```json
// ~/.claude/claude_desktop_config.json
{
  "mcpServers": {
    "legal-knowledge": {
      "command": "python",
      "args": ["app/mcp_server.py"],
      "cwd": "/path/to/legal-rag-agent"
    }
  }
}
```

---

## 📝 License

MIT License

---

## 🙏 致谢

- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) — 中文 Embedding 模型
- [LangGraph](https://github.com/langchain-ai/langgraph) — Agent 编排框架
- [pgvector](https://github.com/pgvector/pgvector) — PostgreSQL 向量扩展

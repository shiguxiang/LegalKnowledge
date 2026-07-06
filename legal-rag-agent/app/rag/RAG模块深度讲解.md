# RAG 模块深度讲解 + 面试准备

> 目标: 理解每一行代码背后的"为什么"，应对实习面试中关于 RAG 的任何问题。

---

## 目录

1. 心智模型 — 用类比理解 RAG
2. 完整管道架构图
3. base.py 逐段讲解
4. rerank.py — 为什么粗排不够
5. query_processor.py — 为什么消解在前
6. 面试高频问题 + 标准答案
7. 代码细节追问 + 防御策略

---

## 一、心智模型 — 用类比理解 RAG

**RAG 就像一个法律实习生接到老板的问题：**

```
老板: "故意杀人怎么判？"

实习生(你)的做法:
  1. 理解问题: 老板问的是"故意杀人罪"的量刑
  2. 翻法条书: 去刑法书里找相关条文
     - 看目录 → 第232条"故意杀人罪" (精确匹配)
     - 翻索引 → "杀人"关键词 → 第232、233条 (关键词匹配)
     - 凭感觉 → 翻到"侵犯人身权利"那章 (语义理解)
  3. 对比判断: 第232条比第233条更像老板要的
  4. 给出答案: "故意杀人的，处死刑、无期徒刑或十年以上..."

RAG 做的事情一模一样:
  1. 理解问题 → 指代消解 + 向量化
  2. 翻法条书 → ES 关键词 + ES 语义 + pgvector 三路检索
  3. 对比判断 → RRF 粗排 + Cross-Encoder 精排
  4. 给出答案 → 返回 Top-K 文档给 LLM 生成
```

---

## 二、完整管道架构图

```
用户问题: "它的量刑标准呢？"
    │
    ▼
┌──────────────────────────────────────────────────┐
│ STEP 0: 查询预处理 (query_processor.py)           │
│                                                   │
│ quick_normalize(): "打人" → "故意伤害"             │
│ resolve_coreferences(): "它" → "故意杀人罪"        │
│                                                   │
│ 输出: "故意杀人罪的量刑标准"                        │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────┐
│ STEP 1: 向量化 (bge-m3)                           │
│                                                   │
│ "为这个句子生成表示以用于检索相关文章："            │
│ + "故意杀人罪的量刑标准"                            │
│ → 1024 维浮点数向量                                │
└────────────────────┬─────────────────────────────┘
                     │
         ┌───────────┼───────────┐
         ▼           ▼           ▼
┌──────────┐ ┌──────────┐ ┌──────────┐
│ ES BM25  │ │ ES kNN   │ │ pgvector │
│ 关键词    │ │ 语义向量  │ │ HNSW     │
│ 检索     │ │ 检索     │ │ 检索     │
│          │ │          │ │          │
│ "第232条"│ │ "杀人→   │ │ 余弦距离  │
│  精确命中 │ │  故意杀人│ │ ANN 检索 │
│          │ │  罪"匹配  │ │          │
└────┬─────┘ └────┬─────┘ └────┬─────┘
     │            │            │
     │  各返回 top_k * 3 条    │
     └────────────┬────────────┘
                  ▼
┌──────────────────────────────────────────────────┐
│ STEP 2: RRF 粗排 (base.py: reciprocal_rank_fusion)│
│                                                   │
│ 三路结果 → 按排名融合 → 取 top_k * 3 条            │
│ ★ 只看排名位置，不关心分数绝对值                   │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────┐
│ STEP 3: Cross-Encoder 精排 (rerank.py)            │
│                                                   │
│ 30 条候选 → bge-reranker-v2-m3 逐对打分            │
│ ★ (query, doc) 拼一起过完整 transformer            │
│ ★ 能区分 "故意杀人" vs "过失致人死亡"              │
│                                                   │
│ 输出: 最终 Top-5                                   │
└────────────────────┬─────────────────────────────┘
                     │
                     ▼
              返回给 Agent/LLM
```

---

## 三、base.py 逐段讲解

### 3.1 RRF 融合算法 (第37-92行)

```python
def reciprocal_rank_fusion(
    results_by_source: dict[str, list[dict]],
    k: int = 60,
    top_n: int = 10,
) -> list[dict]:
```

**面试必问: 为什么用 RRF 而不是直接加权求和？**

答案就一句话: **三路检索的分数量纲不同，不能直接加。**

```
ES BM25 分数:  23.5   (词频统计, 范围 0~100+)
ES kNN 分数:   0.87   (余弦相似度, 范围 0~1)
pgvector 分数: 0.92   (余弦相似度, 范围 0~1)

如果直接加权:
  final = 0.3 * 23.5 + 0.4 * 0.87 + 0.3 * 0.92
        = 7.05 + 0.348 + 0.276
        = 7.674
  
  BM25 完全主导了结果！ES 向量和 pgvector 的贡献几乎为零。
```

**RRF 怎么解决:**
```python
# 核心公式: RRF_score(d) = Σ 1/(k + rank_i(d))
# rank_i(d) 是文档 d 在第 i 路检索中的排名

# 例如一条法条在:
#   ES 关键词中排第 1  → 贡献 1/(60+1) = 0.01639
#   ES 向量中排第 3    → 贡献 1/(60+3) = 0.01587
#   pgvector 中排第 2  → 贡献 1/(60+2) = 0.01613
#   总分 = 0.04839

# 另一条法条只在 ES 关键词中排第 2:
#   总分 = 1/(60+2) = 0.01613
#   明显低于三路都命中的那条
```

**k=60 是怎么来的？**
- 学术界经验值，Cormack et al. (2009) 的论文中确定
- k 越大 → 排名差异的影响越小 → 结果越"平均"
- k 越小 → 排名靠前的文档优势越大
- 60 是经过大量实验验证的平衡点

```python
    for source, results in results_by_source.items():
        for rank, item in enumerate(results, start=1):
            cid = item.get("chunk_id", "")
            if not cid:
                continue

            # RRF 分数累加 — 核心就这一行
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

            # 只保存首次出现的文档（避免重复）
            if cid not in id_to_item:
                id_to_item[cid] = item
```

**为什么用 chunk_id 做去重而不是内容？**
- 同一法条可能被三路检索都命中
- chunk_id 是全局唯一的（如 "刑法_art232"）
- 用 id 去重比用内容去重快得多（O(1) vs O(n)）

---

### 3.2 RAGPipeline 类 — 初始化 (第122-216行)

```python
async def initialize(self) -> None:
```

**面试追问: 为什么 initialize 是 async？**

因为连接外部服务（ES、PostgreSQL、Redis）都是网络 I/O，用 async 避免阻塞。注意 `asyncio.to_thread` 的用法:

```python
# 错误做法 — 阻塞事件循环
self._embed_model = SentenceTransformer(model_name, device=device)

# 正确做法 — 放到线程池
self._embed_model = await asyncio.to_thread(
    SentenceTransformer, model_name, device
)
```

模型加载是 CPU 密集型操作，Python 的 GIL 让它天然阻塞。`asyncio.to_thread` 把它扔到线程池，让事件循环继续处理其他请求。

**面试追问: 为什么每个连接都用 try-except 包裹？**

这是"优雅降级"模式。如果 ES 连不上，系统仍然启动，只是关键词检索功能不可用。比起"一个服务挂了整个系统崩溃"，这好得多。这对应分布式系统的 resilience 原则。

**本地回退的逻辑:**

```python
has_remote = self._es_client is not None or self._db_pool is not None
if not has_remote:
    # 没有远程服务 → 启用本地 FAISS
    self._local_store = get_local_store()
    self._use_local_fallback = True
```

这个判断让同一份代码在开发（无 Docker）和生产（有 ES/pgvector）环境都能跑。

---

### 3.3 主检索方法 (第233-356行)

```python
async def retrieve(self, question, top_k, use_cache, chat_history, use_rerank):
```

这是整个 RAG 模块最重要的方法。面试官会让你从头到尾讲一遍流程:

**Step 0: 指代消解**
```python
processed_question = await preprocess_query(
    question, chat_history=chat_history, use_llm=bool(chat_history),
)
```
问题在检索之前先做预处理。为什么放在这里而不是让 Agent 做？因为这是检索基础设施的职责——无论谁调用 retrieve()，都能得到准确的检索结果。

**Step 2: 向量化**
```python
query_embedding = await self._embed_query(processed_question)
```
注意这里用的是处理后的 `processed_question`，不是原始 `question`。

**Step 3: 三路并行检索**
```python
tasks = []
if self._es_client:
    tasks.append(self._es_keyword_search(processed_question, top_k))
    if query_embedding:
        tasks.append(self._es_vector_search(query_embedding, top_k))
if self._db_pool and query_embedding:
    tasks.append(self._pgvector_search(query_embedding, top_k))

raw_results = await asyncio.gather(*tasks, return_exceptions=True)
```

**面试重点: 为什么用 `asyncio.gather` + `return_exceptions=True`？**

1. `asyncio.gather` 让三路检索并行执行——总耗时 ≈ 最慢的那一路，而不是三路之和
2. `return_exceptions=True` 让某一路挂了不影响其他路——又是优雅降级

**Step 4-5: RRF + Rerank**
```python
rrf_top_n = top_k * 3 if use_rerank else top_k
fused = reciprocal_rank_fusion(results_by_source, k=rrf_k, top_n=rrf_top_n)
```

**为什么 Rerank 时要多取 3 倍候选？**

因为 RRF 只看排名，可能把真正相关但排名稍低的文档漏掉。多取一些给 Cross-Encoder 重新打分，比直接取 top_k 更精准。

```
RRF 取 30 条 → Cross-Encoder 重新打分 → 取 top 10
比 RRF 直接取 10 条准确率高 10-20%（取决于数据集）
```

---

### 3.4 三路检索对比

| | ES BM25 关键词 | ES kNN 语义 | pgvector HNSW |
|---|---|---|---|
| **原理** | 词频-逆文档频率 | dense_vector 余弦相似度 | HNSW 图 ANN 检索 |
| **分词** | ik_max_word (细粒度) | 不需要分词（向量化） | 不需要分词 |
| **优势** | 精确法条号匹配 "第232条" | 语义理解 "把人杀了"→故意杀人 | 独立于 ES，冗余保障 |
| **劣势** | 同义词盲区 | 精确编号匹配不如 BM25 | 需要单独维护 |
| **分数范围** | 0~100+ | 0~1 | 0~1 |

**面试追问: 为什么 ES 要用 ik_max_word（细粒度）做索引，用 ik_smart（粗粒度）做搜索？**

```
ik_max_word: "中华人民共和国刑法" → ["中华人民共和国", "中华人民", "中华", "华人", "人民共和国", "人民", "共和", "共和国", "国刑", "刑法"]
  → 索引越细，召回率越高

ik_smart:   "中华人民共和国刑法" → ["中华人民共和国", "刑法"]
  → 搜索越准，精确率越高

这是信息检索的经典策略: 索引时偏向召回 (recall)，查询时偏向精确 (precision)。
```

---

## 四、rerank.py — 为什么粗排不够

### 4.1 Bi-Encoder vs Cross-Encoder

这是面试高频考点。

```
Bi-Encoder (bge-m3 做 embedding):
  输入: query → [Transformer] → vector_q  (独立编码)
        doc   → [Transformer] → vector_d  (独立编码)
  相似度: cosine(vector_q, vector_d)
  
  特点: 快 (向量可以预计算), 但精度有限
        query 和 doc 在编码时没有交互

Cross-Encoder (bge-reranker-v2-m3 做 rerank):
  输入: [CLS] query [SEP] doc [SEP]  (拼在一起编码)
        → [Transformer] → relevance_score
  
  特点: 慢 (每对都要重算), 但精度高
        query 和 doc 在全过程中通过 attention 充分交互
```

**为什么法律场景需要 Cross-Encoder？**

```
搜索 "故意杀人" 时:
  BM25 → "过失致人死亡" 排第2  (共享"人""死亡"等词)
  
Cross-Encoder 看到完整的 (query, doc):
  "故意杀人" + "过失致人死亡..." → 低分  (能理解"故意"≠"过失")
  "故意杀人" + "故意杀人..."     → 高分  (精确匹配)
```

### 4.2 LLM Rerank（高级方案）

```python
async def llm_rerank(query, candidates, top_k=5):
```

这是当 Cross-Encoder 还不够精准时的终极方案——让 LLM 直接判断法条相关性。代价是成本和延迟都高很多。

面试时可以提这个方案来展示你对精度和成本的 trade-off 理解。

---

## 五、query_processor.py — 为什么消解在前

### 5.1 指代消解为什么必须在检索之前？

```
用户第1问: "刑法第232条是什么？"
Agent:     "故意杀人罪..."
用户第2问: "它的量刑标准呢？"

如果不消解:
  → Embedding("它的量刑标准呢？") → 7个字, 没有法律关键词
  → 检索结果: 随机法条, 质量极差

消解后:
  → Embedding("故意杀人罪的量刑标准") → 包含精确的法律概念
  → 检索结果: 精确命中第232条
```

### 5.2 为什么消解用 LLM 而不是规则？

```
规则可处理: "它" → 找上一句话的主语
规则处理不了: "上述规定中提到的例外情况" → 需要理解上下文语义

LLM 的优势: 理解复杂指代关系
LLM 的代价: 一次额外的 API 调用 (~1s延迟)

所以在 query_processor 中:
  - 简单场景 (无历史/无指代词) → 跳过 LLM, 零延迟
  - 复杂场景 (有指代词) → 调用 LLM
```

---

## 六、面试高频问题 + 标准答案

### Q1: RAG 是什么？为什么要用 RAG？

**标准答案:**
RAG (Retrieval-Augmented Generation) 是在 LLM 生成答案之前，先从知识库中检索相关文档作为上下文的技术。两个核心价值:

1. **解决幻觉**: LLM 的训练数据有时效性和覆盖面限制。法律条文在持续修订，LLM 不可能记住所有最新版本。RAG 让 LLM"先查后答"。

2. **可追溯性**: RAG 返回的每条答案都附带引用的源文档。在法律场景中，你可以指着答案说"这条结论来自刑法第232条"，而不是"LLM 说的"。

### Q2: 你们的 RAG 管道和普通的 RAG 有什么不同？

**标准答案:**
三点关键区别:

1. **多路检索 + RRF 融合**: 不是单一的向量检索，而是 ES 关键词 + ES 语义 + pgvector 三路并行，用 RRF 融合。解决了单一向量检索对精确法条编号不敏感的问题。

2. **Cross-Encoder Rerank**: RRF 是粗排，Cross-Encoder 是精排。法律条文的语义差异很细微，"故意杀人"和"过失致人死亡"在粗排中分数接近，只有 Cross-Encoder 能精确区分。

3. **指代消解前置**: 在多轮对话中，用户的"它""该条款"等指代词如果直接送给检索，结果会很差。我们在检索之前做了 LLM 驱动的指代消解。

### Q3: 为什么用 ES + pgvector 双引擎而不是只用一个？

**标准答案:**
三个原因:

1. **能力互补**: ES 的 BM25 擅长精确关键词匹配（"第232条" → 精确命中），dense_vector 擅长语义匹配（"把人杀了" → 理解"故意杀人"）。pgvector 作为第三路冗余。

2. **容错性**: 如果一个引擎挂了，另一个还能继续服务。RRF 的 `return_exceptions=True` 保证了优雅降级。

3. **避免单点瓶颈**: ES 在高并发场景下可能成为瓶颈。pgvector 分担部分压力。

### Q4: 你们的 Embedding 模型为什么选 bge-m3？

**标准答案:**
bge-m3 是目前中文法律文本效果最好的开源 Embedding 模型之一。两个关键特性:

1. **指令微调**: bge-m3 是 instruction-tuned 的。查询时加 "为这个句子生成表示以用于检索相关文章" 前缀，文档编码时加不同的前缀，同一个模型对同一段文本会产生不同的向量。这让查询向量和文档向量处于不同的语义空间，更贴合检索任务。

2. **1024 维**: 比 768 维有更丰富的语义表达能力，同时比 1536 维度 (OpenAI) 更高效。

### Q5: 你们的 RAG 怎么保证法律场景的准确性？

**标准答案:**
四个层面:

1. **检索层**: 多路召回 + RRF + Cross-Encoder 三级排序，最大化精确率
2. **切分层**: 以"条"为最小语义单元，不截断法律条文
3. **Agent 层**: LLM 被要求在 System Prompt 中"引用法条必须基于工具返回的真实原文"
4. **验证层**: Agent 的 verify_citations 节点会在生成后验证法条引用

### Q6: 如果知识库更新了（新法律发布），你们的系统怎么处理？

**标准答案:**
有 `update_pipeline.py` 做增量更新:

1. 监控 `original/` 目录中的 .docx 文件
2. 用 MD5 对比检测变更（新增/修改/删除）
3. 仅对变更的文件执行: parse → split → embed → ingest
4. 删除的文件: 在 ES/pgvector 中标记对应 chunks 为过期

这是增量更新而非全量重建，减少计算资源消耗。

---

## 七、代码细节追问 + 防御策略

### 追问1: "为什么要用 async/await？FastAPI 同步也能跑啊"

**防御:**
- 三路检索是 I/O 密集操作（ES 查询、pgvector 查询）
- 用 `asyncio.gather` 并行执行三路，总耗时 ≈ max(三路)，而不是 sum(三路)
- 在高并发下，async 能复用同一个线程处理多个请求，不会因为一个请求在等 I/O 而阻塞其他请求

### 追问2: "为什么不直接用 LangChain 的 RetrievalQA？"

**防御:**
- LangChain 的 RetrievalQA 是单路向量检索，不支持多路 + RRF + Rerank
- 法律场景对准确性要求极高，通用的"一刀切"方案不够
- 自己实现可以精确控制每个环节，也更容易调试和优化

### 追问3: "每次检索都查 Redis 缓存，缓存的 key 是什么？"

**防御:**
```python
cache_key = f"rag:{hashlib.md5(processed_question.encode()).hexdigest()}"
```
- 对处理后的查询文本做 MD5 哈希
- 相同问题的不同表述会得到不同的 hash（因为经过了预处理）
- TTL 默认 1 小时，覆盖用户短时间内的重复追问

### 追问4: "如果用户恶意构造超长 query 怎么办？"

**防御:**
- API 层 Pydantic 校验 `max_length=2000` 限制输入长度
- Embedding 模型本身有 `max_seq_length` 限制（bge-m3 是 8192 tokens）
- 超长文本会被截断，但不会导致崩溃

### 追问5: "你们的系统能处理多少 QPS？"

**防御:**
这是一个诚实的回答框架:
- 瓶颈在 LLM 调用（2-5秒）和 Embedding 模型（CPU 下 ~100ms/条）
- ES 和 pgvector 的检索延迟在毫秒级，不是瓶颈
- 粗略估算: 单机 CPU 模式下 ~5-10 QPS；GPU 模式下 ~20-50 QPS
- 可以通过水平扩展（多个 Embedding worker）+ ES 集群来提升

---

## 附录: RAG 模块的文件角色

| 文件 | 行数 | 一句话职责 |
|---|---|---|
| `base.py` | 531 | 主检索管道: 消解→三路检索→RRF→Rerank→缓存 |
| `rerank.py` | 221 | Cross-Encoder 精排 + LLM 精排备选 |
| `query_processor.py` | 194 | 规则归一化 + LLM 指代消解 |
| `local_store.py` | ~200 | FAISS 本地开发模式，0 外部依赖 |

## 附录: 核心概念速查表

| 概念 | 一句话 | 在哪 |
|---|---|---|
| BM25 | 基于词频的关键词检索算法 | `_es_keyword_search` |
| dense_vector kNN | 向量空间中的最近邻检索 | `_es_vector_search` |
| HNSW | 分层可导航小世界图，pgvector 的高效 ANN 索引 | `_pgvector_search` |
| RRF | 基于排名的多路结果融合 | `reciprocal_rank_fusion` |
| Cross-Encoder | query+doc 拼接编码，精度最高 | `rerank.py` |
| Bi-Encoder | query 和 doc 独立编码，速度快 | `bge-m3 embedding` |
| 指代消解 | 把"它"替换为具体指代对象 | `query_processor.py` |
| 优雅降级 | 某服务挂了系统还能降级运行 | `initialize()` |
| asyncio.gather | 并行执行多个协程 | `retrieve()` |
| 指令前缀 | bge-m3 查询/文档用不同前缀编码 | `_embed_query` |

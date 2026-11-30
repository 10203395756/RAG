# 智能客服 RAG Demo（增强版）

在最小可跑 Demo 的基础上，补齐了一套生产向的 RAG 能力链路：

**Query 改写 → 混合检索（向量 + BM25 + RRF 融合）→ BGE 风格重排 → 工具调用 / 知识库生成 → 多轮会话缓存 → SSE 流式输出**

零 API Key、离线即可跑通全链路，所有真实模型 / 服务都用开关切换。

---

## 1. 快速开始（3 步）

### 第一步：安装依赖

```bash
cd rag-demo
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> 建议使用虚拟环境，并要求 Python 3.10 及以上。

### 第二步：入库

```bash
python ingest.py
```

会自动生成 4 篇客服示例文档并建立向量库与 BM25 索引。

### 第三步：跑起来

命令行调试：

```bash
python test_cli.py
```

启动 Web 服务：

```bash
python main.py
```

访问 <http://127.0.0.1:8000/docs> 在页面直接测试接口。

---

## 2. 项目结构

```
rag-demo/
├── config.py             # 全局配置：所有开关、参数集中在这里
├── compat.py             # Python 3.12+ 下 jieba 的兼容补丁
├── local_embeddings.py   # 本地哈希向量（Mock Embedding，零下载可复现）
├── document_loader.py    # 文档加载、清洗、切分，生成唯一 chunk_id
├── vector_store.py       # 向量库封装（Chroma）
├── bm25_store.py         # BM25 关键词索引（jieba 分词）
├── hybrid_retriever.py   # 混合检索 + RRF 倒数排名融合
├── reranker.py           # 重排器（Mock 轻量重排 / 真实 BGE-Reranker）
├── query_rewriter.py     # Query 改写（指代消解 + 多轮上下文）
├── history_store.py      # 对话历史缓存（Redis / 内存自动降级）
├── tools.py              # 函数调用：查订单 / 开工单
├── generator.py          # Prompt + 生成（支持流式）
├── rag_pipeline.py       # 主流程编排，线上线下共用
├── resources.py          # 向量库、BM25 的单例管理
├── ingest.py             # 一键入库
├── main.py               # FastAPI 服务（含 SSE 流式接口）
├── test_cli.py           # 命令行调试工具
├── data/                 # 原始文档（md / txt，支持子目录）
└── chroma_db/            # 向量库与 BM25 索引持久化目录
```

---

## 3. 五项能力说明

| 能力 | 作用 | 对应文件 |
| --- | --- | --- |
| 混合检索 | 向量管语义、BM25 管精确词，RRF 融合 | `hybrid_retriever.py`、`bm25_store.py` |
| 重排 | 把 20 条候选收敛成高精度 Top-K，降幻觉 | `reranker.py` |
| Query 改写 | 补全「它 / 这个 / 那…呢」等指代，接上多轮上下文 | `query_rewriter.py` |
| 会话缓存 | 多轮对话历史，Redis 优先、内存兜底 | `history_store.py` |
| 流式返回 | SSE 逐字推送，前端打字机效果 | `main.py`、`generator.py` |
| 函数调用 | 查订单、开工单等「办事」能力 | `tools.py` |

### 检索模式切换

在 `config.py` 中修改 `RETRIEVER_MODE`，可做 A/B 对比：

- `hybrid`：向量 + BM25 融合（默认，推荐）
- `vector_only`：只用向量
- `bm25_only`：只用关键词

---

## 4. 接口说明

### POST /api/v1/chat

```json
{
  "query": "满99元免运费吗",
  "session_id": "user-001",
  "top_k": 5
}
```

返回 `answer`、`sources`、`rewritten`（改写后问题）、`evidence`（召回路径与重排分）、`tool` 等字段。

### POST /api/v1/chat/stream

同样的请求体，以 SSE 返回，事件类型：

```
data: {"type": "meta", "rewritten": "...", "sources": [...], "evidence": [...]}
data: {"type": "delta", "content": "部分回答"}
data: {"type": "done"}
```

### 其他接口

- `GET /api/v1/history/{session_id}`：查询会话历史
- `DELETE /api/v1/history/{session_id}`：清空会话历史
- `POST /api/v1/reingest`：文档更新后重建索引

---

## 5. 切换到真实模型

编辑 `config.py`：

1. `USE_MOCK_EMBEDDING = False`：改用真实 Embedding（需 `langchain-openai`，并填写 API Key）
2. `USE_MOCK_LLM = False`：改用真实大模型生成与 Function Calling
3. `USE_MOCK_RERANKER = False`：改用真实 BGE-Reranker（需 `sentence-transformers`）
4. `USE_REDIS = True`：启用 Redis 会话缓存（未连接时自动降级为内存）

修改后删除 `chroma_db` 目录，重新执行 `python ingest.py`。

---

## 6. 关键参数（`config.py`）

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 200 / 40 | 切分粒度，FAQ 宜小 |
| `VECTOR_TOP_N` / `BM25_TOP_N` | 20 / 20 | 两路召回数量 |
| `RRF_K` | 60 | RRF 融合常数 |
| `RERANK_TOP_K` | 5 | 最终送入大模型的片段数 |
| `BM25_K1` / `BM25_B` | 1.5 / 0.75 | BM25 词频饱和与长度归一系数 |
| `MAX_HISTORY_TURNS` | 10 | 每个会话保留轮数 |

---

## 7. 常见问题

- **jieba 在 Python 3.13 报 `pkgutil.ImpImporter`**：项目已内置 `compat.py` 补丁，无需处理；如仍报错，执行 `pip install -U setuptools`。
- **BM25 检索不到结果**：中文必须分词，且两路语料的 `chunk_id` 要一致；文档更新后重新执行 `python ingest.py`。
- **想测试多轮指代**：在命令行里连续问「退款多久到账？」再问「那要手续费吗」，观察改写后的完整问题。
- **端口 8000 被占用**：修改 `main.py` 末尾的 `port`。

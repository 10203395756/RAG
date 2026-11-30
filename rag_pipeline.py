"""
RAG 主流程编排
链路：Query改写 → 混合检索(向量+BM25) → 重排 → 工具调用 / 知识库生成 → 写对话历史
main.py 与 test_cli.py 都调用这里，保证线上线下逻辑一致。
"""
from collections.abc import Iterator

from config import (
    USE_RERANK,
    RERANK_TOP_K,
)
from history_store import get_history_store
from query_rewriter import rewrite as rewrite_query
from hybrid_retriever import retrieve as hybrid_retrieve
from reranker import rerank
from generator import generate_answer, generate_stream
from tools import try_call, format_tool_result
from resources import get_db, get_bm25


def _evidence(docs) -> list[dict]:
    """整理证据元信息，便于前端展示检索来源。"""
    items = []
    for doc in docs:
        items.append({
            "doc_id": doc.metadata.get("doc_id"),
            "source": doc.metadata.get("source"),
            "retrieve_source": doc.metadata.get("retrieve_source"),
            "rerank_score": doc.metadata.get("rerank_score"),
            "chunk_id": doc.metadata.get("chunk_id"),
        })
    return items


def run(query: str, session_id: str = "default", top_k: int | None = None) -> dict:
    """一次性返回完整结果。"""
    top_k = top_k or RERANK_TOP_K
    store = get_history_store()
    history = store.get(session_id)

    # 1. Query 改写（指代消解 + 多轮上下文）
    rewritten = rewrite_query(query, history)

    # 2. 工具优先：能直接办事就不走知识库
    tool_call = try_call(rewritten)
    if tool_call:
        answer = format_tool_result(tool_call)
        store.append(session_id, "user", query)
        store.append(session_id, "assistant", answer)
        return {
            "answer": answer,
            "sources": [],
            "docs": [],
            "evidence": [],
            "rewritten": rewritten,
            "tool": tool_call["tool"],
            "retrieval_count": 0,
            "is_mock": True,
        }

    # 3. 混合检索
    candidates = hybrid_retrieve(rewritten, get_db(), get_bm25())

    # 4. 重排收敛
    docs = rerank(rewritten, candidates, top_k) if USE_RERANK else candidates[:top_k]

    # 5. 生成
    result = generate_answer(query, docs)

    # 6. 写历史
    store.append(session_id, "user", query)
    store.append(session_id, "assistant", result["answer"])

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "docs": docs,
        "evidence": _evidence(docs),
        "rewritten": rewritten,
        "tool": None,
        "retrieval_count": len(docs),
        "is_mock": result["is_mock"],
    }


def run_stream(query: str, session_id: str = "default", top_k: int | None = None) -> Iterator[dict]:
    """
    流式执行，逐事件 yield：
    {type: "meta", ...}  检索元信息
    {type: "delta", content: "..."}  增量文本
    {type: "done"}       结束
    """
    top_k = top_k or RERANK_TOP_K
    store = get_history_store()
    history = store.get(session_id)

    rewritten = rewrite_query(query, history)

    # 工具分支
    tool_call = try_call(rewritten)
    if tool_call:
        answer = format_tool_result(tool_call)
        yield {
            "type": "meta", "rewritten": rewritten, "sources": [],
            "evidence": [], "tool": tool_call["tool"], "retrieval_count": 0,
        }
        yield {"type": "delta", "content": answer}
        store.append(session_id, "user", query)
        store.append(session_id, "assistant", answer)
        yield {"type": "done"}
        return

    # 检索 + 重排
    candidates = hybrid_retrieve(rewritten, get_db(), get_bm25())
    docs = rerank(rewritten, candidates, top_k) if USE_RERANK else candidates[:top_k]
    sources = [doc.metadata.get("doc_id") for doc in docs]

    yield {
        "type": "meta",
        "rewritten": rewritten,
        "sources": sources,
        "evidence": _evidence(docs),
        "tool": None,
        "retrieval_count": len(docs),
    }

    # 流式生成
    collected: list[str] = []
    for piece in generate_stream(query, docs):
        collected.append(piece)
        yield {"type": "delta", "content": piece}

    answer = "".join(collected)
    store.append(session_id, "user", query)
    store.append(session_id, "assistant", answer)
    yield {"type": "done"}


if __name__ == "__main__":
    result = run("满99元免运费吗", session_id="pipeline-demo")
    print("\n改写后问题:", result["rewritten"])
    print("证据来源:", result["evidence"])
    print(result["answer"])

"""
混合检索器
- 向量路：语义相似（懂近义词、口语化表达）
- BM25 路：关键词精确匹配（型号、编号、金额、条款号）
- 融合：RRF 倒数排名融合，只看名次不看原始分数，避免量纲不一致
按 config.RETRIEVER_MODE 自动切换 hybrid / vector_only / bm25_only。
"""
from langchain_core.documents import Document

from config import RETRIEVER_MODE, VECTOR_TOP_N, BM25_TOP_N, RRF_K
from vector_store import search_with_score
from bm25_store import BM25Store


def _rrf_fuse(rank_lists: list[tuple[str, list[Document]]], k: int = RRF_K) -> list[Document]:
    """
    RRF 融合：每个片段得分 = Σ 1/(k + 该路名次)。
    两路都靠前的片段自然排到最前。
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    hit_sources: dict[str, list[str]] = {}

    for name, docs in rank_lists:
        for rank, doc in enumerate(docs, start=1):
            cid = doc.metadata.get("chunk_id") or f"{doc.metadata.get('doc_id', 'doc')}::{rank}"
            doc.metadata["chunk_id"] = cid
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            doc_map.setdefault(cid, doc)
            hit_sources.setdefault(cid, [])
            if name not in hit_sources[cid]:
                hit_sources[cid].append(name)

    ordered = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)
    fused: list[Document] = []
    for cid in ordered:
        doc = doc_map[cid]
        doc.metadata["rrf_score"] = round(scores[cid], 6)
        doc.metadata["retrieve_source"] = "+".join(hit_sources[cid])
        fused.append(doc)
    return fused


def retrieve_vector(db, query: str, k: int = VECTOR_TOP_N) -> list[Document]:
    docs: list[Document] = []
    for doc, dist in search_with_score(db, query, k):
        doc.metadata["vector_distance"] = round(float(dist), 4)
        doc.metadata["retrieve_source"] = "vector"
        docs.append(doc)
    return docs


def retrieve_bm25(bm25: BM25Store, query: str, k: int = BM25_TOP_N) -> list[Document]:
    docs = bm25.search(query, k)
    for doc in docs:
        doc.metadata["retrieve_source"] = "bm25"
    return docs


def retrieve(query: str, db, bm25: BM25Store, candidate_k: int | None = None) -> list[Document]:
    """
    执行检索，返回候选片段列表（供重排使用）。
    """
    candidate_k = candidate_k or max(VECTOR_TOP_N, BM25_TOP_N)

    if RETRIEVER_MODE == "vector_only":
        return retrieve_vector(db, query, VECTOR_TOP_N)[:candidate_k]
    if RETRIEVER_MODE == "bm25_only":
        return retrieve_bm25(bm25, query, BM25_TOP_N)[:candidate_k]

    vec_docs = retrieve_vector(db, query, VECTOR_TOP_N)
    bm25_docs = retrieve_bm25(bm25, query, BM25_TOP_N)
    fused = _rrf_fuse([("vector", vec_docs), ("bm25", bm25_docs)], RRF_K)
    return fused[:candidate_k]


if __name__ == "__main__":
    from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
    from document_loader import load_and_split_dir
    from vector_store import init_vector_store

    chunks = load_and_split_dir(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    db = init_vector_store(chunks)
    store = BM25Store(chunks)

    for q in ["满99元免运费吗", "退款到账时间"]:
        print(f"\n=== 查询: {q} ===")
        for doc in retrieve(q, db, store)[:5]:
            print(f"  来源={doc.metadata['retrieve_source']:12s} RRF={doc.metadata.get('rrf_score')} | "
                  f"{doc.metadata['source']} | {doc.page_content[:30]}...")

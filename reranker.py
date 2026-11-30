"""
重排器（Reranker）
- Mock 模式：本地轻量重排，按「查询词命中覆盖 + 稀有词加权 + 词频」打分，零依赖可跑
- 真实模式：BGE-Reranker（sentence_transformers 的 CrossEncoder）

作用：混合检索为了召回率会放宽候选（各取 20 条），其中大量是噪声；
重排把候选收敛成高精度 Top-K，只把真正相关的证据送进大模型，直接降低幻觉。
"""
from langchain_core.documents import Document

from config import USE_MOCK_RERANKER, RERANK_TOP_K, RERANKER_MODEL
from bm25_store import tokenize

_cross_encoder = None


def _keyword_score(query_tokens: list[str], doc_text: str) -> float:
    """
    轻量重排打分：
    - 覆盖率：查询词有多少出现在片段里（主项）
    - 稀有词加权：数字/英文（订单号、金额、型号）权重更高
    - 词频加成：命中词出现多次略加分
    """
    if not query_tokens:
        return 0.0

    doc_tokens = tokenize(doc_text)
    if not doc_tokens:
        return 0.0
    doc_set = set(doc_tokens)

    hit = [t for t in query_tokens if t in doc_set]
    if not hit:
        return 0.0

    coverage = len(hit) / len(query_tokens)

    weight = 0.0
    for t in hit:
        if any(ch.isdigit() for ch in t) or any(ch.isascii() for ch in t):
            weight += 2.0          # 数字/英文标识符：精确匹配价值最高
        elif len(t) >= 2:
            weight += 1.5          # 多字实词
        else:
            weight += 0.5          # 单字

    max_weight = len(query_tokens) * 2.0
    weight_ratio = weight / max_weight if max_weight else 0.0

    freq_bonus = sum(min(doc_tokens.count(t), 3) for t in hit) * 0.05

    return coverage * 0.6 + weight_ratio * 0.3 + freq_bonus


def _get_cross_encoder():
    """懒加载真实 BGE-Reranker 模型（首次调用会下载模型）。"""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        print(f"[重排] 加载真实重排模型: {RERANKER_MODEL}")
        _cross_encoder = CrossEncoder(RERANKER_MODEL)
    return _cross_encoder


def rerank(query: str, candidates: list[Document], top_k: int = RERANK_TOP_K) -> list[Document]:
    """对候选片段重排，返回 Top-K。"""
    if not candidates:
        return []

    if USE_MOCK_RERANKER:
        query_tokens = tokenize(query)
        scored = []
        for doc in candidates:
            score = _keyword_score(query_tokens, doc.page_content)
            doc.metadata["rerank_score"] = round(score, 4)
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)

        # 丢弃完全无关键词命中的噪声片段（若全部为 0 则保留原顺序）
        positive = [(s, d) for s, d in scored if s > 0]
        picked = positive if positive else scored
        return [doc for _, doc in picked[:top_k]]

    model = _get_cross_encoder()
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = model.predict(pairs)
    scored = list(zip([float(s) for s in scores], candidates))
    scored.sort(key=lambda x: x[0], reverse=True)
    for score, doc in scored:
        doc.metadata["rerank_score"] = round(score, 4)
    return [doc for _, doc in scored[:top_k]]


if __name__ == "__main__":
    from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
    from document_loader import load_and_split_dir
    from vector_store import init_vector_store
    from bm25_store import BM25Store
    from hybrid_retriever import retrieve

    chunks = load_and_split_dir(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    db = init_vector_store(chunks)
    store = BM25Store(chunks)

    q = "满99元免运费吗"
    cands = retrieve(q, db, store)
    print(f"\n重排前候选数: {len(cands)}")
    for doc in rerank(q, cands):
        print(f"  重排分={doc.metadata['rerank_score']} | {doc.metadata['source']} | "
              f"{doc.page_content[:40]}...")

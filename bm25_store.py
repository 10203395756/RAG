"""
BM25 关键词检索索引
- jieba 中文分词，过滤标点与单字噪声
- 支持构建、保存、加载、检索
- 与向量库共用 chunk_id，便于融合去重和溯源
"""
import pickle
import re
from pathlib import Path

import compat  # noqa: F401  Python 3.12+ 兼容补丁，必须在 import jieba 之前
import jieba
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from config import BM25_K1, BM25_B, BM25_INDEX_PATH

# 纯标点/空白/特殊符号
_PUNCT_PATTERN = re.compile(r"^[\s\W_]+$", re.UNICODE)
# 无意义的高频虚词
_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "有", "我", "你", "他",
    "这", "那", "吗", "呢", "吧", "啊", "怎么", "什么", "如何", "可以",
    "需要", "以及", "一个", "一下", "请问", "麻烦", "谢谢",
}


def tokenize(text: str) -> list[str]:
    """中文分词并清洗：去标点、去停用词。"""
    tokens: list[str] = []
    for tok in jieba.lcut(text or ""):
        tok = tok.strip().lower()
        if not tok:
            continue
        if _PUNCT_PATTERN.match(tok):
            continue
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


class BM25Store:
    """BM25 关键词索引封装。"""

    def __init__(self, chunks: list[Document] | None = None):
        self.chunks: list[Document] = []
        self.bm25: BM25Okapi | None = None
        if chunks:
            self.build(chunks)

    def build(self, chunks: list[Document]) -> None:
        """用给定片段重建索引。"""
        self.chunks = list(chunks)
        corpus = [tokenize(c.page_content) or ["空"] for c in self.chunks]
        self.bm25 = BM25Okapi(corpus, k1=BM25_K1, b=BM25_B)
        print(f"[BM25] 索引构建完成，共 {len(self.chunks)} 个片段")

    def search(self, query: str, k: int = 20) -> list[Document]:
        """关键词检索，返回按 BM25 得分降序的片段。"""
        if not self.bm25 or not self.chunks:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results: list[Document] = []
        for i in ranked:
            if scores[i] <= 0:
                continue
            doc = self.chunks[i]
            doc.metadata["bm25_score"] = round(float(scores[i]), 4)
            results.append(doc)
        return results

    def save(self, path: Path | None = None) -> None:
        path = Path(path or BM25_INDEX_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [
                {"page_content": c.page_content, "metadata": c.metadata}
                for c in self.chunks
            ]
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"[BM25] 索引已保存: {path}")

    def load(self, path: Path | None = None) -> bool:
        path = Path(path or BM25_INDEX_PATH)
        if not path.exists():
            print(f"[BM25] 索引文件不存在: {path}")
            return False
        with open(path, "rb") as f:
            payload = pickle.load(f)
        chunks = [
            Document(page_content=c["page_content"], metadata=c["metadata"])
            for c in payload.get("chunks", [])
        ]
        self.build(chunks)
        return True


if __name__ == "__main__":
    from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
    from document_loader import load_and_split_dir

    chunks = load_and_split_dir(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    store = BM25Store(chunks)
    for doc in store.search("满99元免运费", 3):
        print(f"得分={doc.metadata['bm25_score']} | {doc.metadata['source']}")

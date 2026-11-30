"""
向量库模块
支持本地哈希向量（Mock，无需 API Key）与真实 Embedding 一键切换。
"""
try:
    from langchain_chroma import Chroma          # 新版独立包（推荐）
except ImportError:                              # 未安装时回退到社区包
    from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIR, USE_MOCK_EMBEDDING
from local_embeddings import HashingEmbeddings

COLLECTION_NAME = "customer_service"


def get_embeddings():
    """获取嵌入模型：Mock 用本地哈希向量，真实模式走 OpenAI 兼容接口。"""
    if USE_MOCK_EMBEDDING:
        print("[嵌入] 使用本地哈希向量（无 API Key，零下载，可复现）")
        return HashingEmbeddings(dim=512)

    print("[嵌入] 使用真实 Embedding 接口")
    from langchain_openai import OpenAIEmbeddings
    from config import EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )


def init_vector_store(docs: list[Document] | None = None) -> Chroma:
    """初始化向量库：有文档则重建写入，否则加载已有库。"""
    embeddings = get_embeddings()

    if docs:
        # 重建前先清空旧集合，避免重复入库
        try:
            old = Chroma(
                persist_directory=str(CHROMA_DIR),
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
            )
            old.delete_collection()
            print("[向量库] 已清空旧集合")
        except Exception:
            pass

        print(f"[向量库] 正在写入 {len(docs)} 个片段到 {CHROMA_DIR}")
        db = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=str(CHROMA_DIR),
            collection_name=COLLECTION_NAME,
            collection_metadata={"hnsw:space": "cosine"},
        )
        print("[向量库] 写入完成")
        return db

    print(f"[向量库] 加载已有向量库: {CHROMA_DIR}")
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        collection_metadata={"hnsw:space": "cosine"},
    )


def search_with_score(db: Chroma, query: str, k: int = 5) -> list[tuple[Document, float]]:
    """相似度检索，返回 (文档, 距离) 列表，距离越小越相近。"""
    return db.similarity_search_with_score(query, k=k)


def search_similar(db: Chroma, query: str, k: int = 5) -> list[Document]:
    """只返回文档列表。"""
    return [doc for doc, _ in search_with_score(db, query, k)]


def get_all_docs(db: Chroma) -> list[Document]:
    """取出向量库中的全部片段，用于重建 BM25 索引。"""
    data = db.get(include=["documents", "metadatas"])
    docs: list[Document] = []
    for content, meta in zip(data.get("documents", []), data.get("metadatas", [])):
        docs.append(Document(page_content=content or "", metadata=meta or {}))
    return docs


if __name__ == "__main__":
    from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
    from document_loader import load_and_split_dir

    chunks = load_and_split_dir(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    db = init_vector_store(chunks)
    for doc, score in search_with_score(db, "退款要多久到账？", 3):
        print(f"距离={score:.4f} | {doc.metadata['source']} | {doc.page_content[:40]}...")

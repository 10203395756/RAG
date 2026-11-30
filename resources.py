"""
全局资源单例：向量库、BM25 索引
- 避免每次请求都重新加载，提升响应速度
- 文档更新后调用 rebuild() 重建，或调用 reload() 重新加载
"""
from config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHROMA_DIR,
)
from document_loader import load_and_split_dir
from vector_store import init_vector_store, get_all_docs
from bm25_store import BM25Store

_db = None
_bm25 = None


def rebuild() -> int:
    """从 data 目录重建向量库与 BM25 索引，返回片段数。"""
    global _db, _bm25

    chunks = load_and_split_dir(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    if not chunks:
        print("[资源] data 目录为空，未发现可入库文档")
        return 0

    _db = init_vector_store(chunks)
    _bm25 = BM25Store(chunks)
    _bm25.save()
    print(f"[资源] 重建完成：向量库 {len(chunks)} 条，BM25 索引已同步")
    return len(chunks)


def get_db():
    """获取向量库单例，未初始化时自动加载或首次入库。"""
    global _db
    if _db is None:
        if not CHROMA_DIR.exists():
            print("[资源] 未发现向量库，自动执行首次入库")
            rebuild()
        if _db is None:
            _db = init_vector_store()
    return _db


def get_bm25() -> BM25Store:
    """获取 BM25 索引单例，索引缺失时从向量库重建。"""
    global _bm25
    if _bm25 is None:
        store = BM25Store()
        if not store.load():
            db = get_db()
            docs = get_all_docs(db)
            if docs:
                store.build(docs)
        _bm25 = store
    return _bm25


def reload() -> None:
    """清空单例缓存，下次访问重新加载。"""
    global _db, _bm25
    _db = None
    _bm25 = None

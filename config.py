"""
项目全局配置：所有路径、参数、功能开关集中管理。
换真实模型或服务时，只改这个文件即可，其余代码不用动。
"""
from pathlib import Path

# ---------- 路径 ----------
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
CHROMA_DIR = ROOT_DIR / "chroma_db"
BM25_INDEX_PATH = CHROMA_DIR / "bm25_index.pkl"

# ---------- 文档切分 ----------
# FAQ 场景建议切小一些，命中更精准；长文档可调大
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

# ---------- 模型开关：True 表示用本地 Mock（零 API Key、离线可跑） ----------
USE_MOCK_EMBEDDING = True
USE_MOCK_LLM = True
USE_MOCK_RERANKER = True

# ---------- 检索配置 ----------
# hybrid=向量+BM25 融合；vector_only=只用向量；bm25_only=只用关键词
RETRIEVER_MODE = "hybrid"
VECTOR_TOP_N = 20          # 向量路召回数量
BM25_TOP_N = 20            # BM25 路召回数量
RRF_K = 60                 # RRF 融合常数，业界默认 60
RERANK_TOP_K = 5           # 重排后最终送入大模型的片段数
USE_RERANK = True          # 是否开启重排

# BM25 超参
BM25_K1 = 1.5              # 词频饱和系数
BM25_B = 0.75              # 文档长度归一系数

# ---------- Query 改写 ----------
ENABLE_QUERY_REWRITE = True
REWRITE_HISTORY_TURNS = 3  # 改写时参考最近几轮对话

# ---------- 对话历史缓存 ----------
USE_REDIS = False                                # True 时连 Redis，连不上会自动降级为内存
REDIS_URL = "redis://localhost:6379/0"
REDIS_TTL = 3600                                 # 会话过期时间（秒）
MAX_HISTORY_TURNS = 10                           # 每个会话最多保留的轮数

# ---------- 函数调用（工具） ----------
ENABLE_TOOLS = True

# ---------- 真实模型 API 配置（Mock 模式下不用填） ----------
OPENAI_API_KEY = ""
OPENAI_BASE_URL = "https://api.deepseek.com/v1"
EMBEDDING_MODEL = "text-embedding-v3"
LLM_MODEL = "deepseek-chat"
RERANKER_MODEL = "BAAI/bge-reranker-base"

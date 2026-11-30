"""
本地哈希向量化（Mock Embedding 的增强版）
- 无需 API Key、无需下载模型、离线可跑
- 用字符 n-gram 做哈希构造确定性向量，使「字面相近」的文本向量也相近
- 相比随机向量，检索结果可解释、可复现，更接近真实语义检索的行为
"""
import hashlib
import math

from langchain_core.embeddings import Embeddings


class HashingEmbeddings(Embeddings):
    """基于字符 n-gram 哈希的确定性向量器。"""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        text = (text or "").lower().strip()
        grams: list[str] = []
        for n in (1, 2):
            for i in range(len(text) - n + 1):
                grams.append(text[i:i + n])
        if not grams:
            grams = [text or " "]
        for g in grams:
            h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


if __name__ == "__main__":
    emb = HashingEmbeddings()
    a = emb.embed_query("退款多久到账")
    b = emb.embed_query("退款到账时间是多久")
    c = emb.embed_query("发票怎么开")

    def cos(x, y):
        return sum(i * j for i, j in zip(x, y))

    print("相近问题相似度:", round(cos(a, b), 4))
    print("无关问题相似度:", round(cos(a, c), 4))

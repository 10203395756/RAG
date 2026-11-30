"""
对话历史缓存
- 优先使用 Redis（多实例共享、支持过期）
- Redis 不可用时自动降级为进程内内存缓存，保证本地无 Redis 也能跑
两者对外接口完全一致，业务代码无需关心底层是哪一种。
"""
import json
import time

from config import USE_REDIS, REDIS_URL, REDIS_TTL, MAX_HISTORY_TURNS


class BaseHistoryStore:
    """历史缓存统一接口。"""

    def get(self, session_id: str) -> list[dict]:
        raise NotImplementedError

    def append(self, session_id: str, role: str, content: str) -> None:
        raise NotImplementedError

    def clear(self, session_id: str) -> None:
        raise NotImplementedError


class MemoryHistoryStore(BaseHistoryStore):
    """进程内内存缓存，带 TTL 与轮数上限。"""

    def __init__(self):
        self._data: dict[str, dict] = {}

    def _prune(self, session_id: str) -> dict | None:
        item = self._data.get(session_id)
        if not item:
            return None
        if time.time() - item["ts"] > REDIS_TTL:
            self._data.pop(session_id, None)
            return None
        return item

    def get(self, session_id: str) -> list[dict]:
        item = self._prune(session_id)
        return list(item["turns"]) if item else []

    def append(self, session_id: str, role: str, content: str) -> None:
        item = self._prune(session_id)
        turns = list(item["turns"]) if item else []
        turns.append({"role": role, "content": content})
        self._data[session_id] = {
            "turns": turns[-(MAX_HISTORY_TURNS * 2):],
            "ts": time.time(),
        }

    def clear(self, session_id: str) -> None:
        self._data.pop(session_id, None)


class RedisHistoryStore(BaseHistoryStore):
    """Redis 缓存，跨进程共享。"""

    def __init__(self, client):
        self.client = client

    @staticmethod
    def _key(session_id: str) -> str:
        return f"rag:history:{session_id}"

    def get(self, session_id: str) -> list[dict]:
        raw = self.client.lrange(self._key(session_id), 0, -1)
        turns = [json.loads(x) for x in raw]
        return turns[-(MAX_HISTORY_TURNS * 2):]

    def append(self, session_id: str, role: str, content: str) -> None:
        key = self._key(session_id)
        payload = json.dumps({"role": role, "content": content}, ensure_ascii=False)
        self.client.rpush(key, payload)
        self.client.ltrim(key, -(MAX_HISTORY_TURNS * 2), -1)
        self.client.expire(key, REDIS_TTL)

    def clear(self, session_id: str) -> None:
        self.client.delete(self._key(session_id))


_store: BaseHistoryStore | None = None


def _build_store() -> BaseHistoryStore:
    if USE_REDIS:
        try:
            import redis

            client = redis.from_url(REDIS_URL, decode_responses=True)
            client.ping()
            print(f"[历史] 已连接 Redis: {REDIS_URL}")
            return RedisHistoryStore(client)
        except Exception as e:
            print(f"[历史] Redis 连接失败（{e}），自动降级为内存缓存")
    return MemoryHistoryStore()


def get_history_store() -> BaseHistoryStore:
    """获取全局历史缓存单例。"""
    global _store
    if _store is None:
        _store = _build_store()
    return _store


if __name__ == "__main__":
    store = get_history_store()
    sid = "test-session"
    store.clear(sid)
    store.append(sid, "user", "退款多久到账？")
    store.append(sid, "assistant", "审核通过后 1-3 个工作日到账。")
    print("历史:", store.get(sid))

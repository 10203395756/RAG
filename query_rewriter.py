"""
Query 改写模块
解决两类问题：
1. 指代省略：用户说「它多久到账」「这个要钱吗」，单独检索会丢主语
2. 多轮上下文：「那发票呢」需要结合上一轮话题才能检索到正确文档

Mock 模式：规则版改写（指代词检测 + 上下文拼接），零依赖可跑
真实模式：交给大模型改写，准确率更高
"""
from config import (
    ENABLE_QUERY_REWRITE,
    REWRITE_HISTORY_TURNS,
    USE_MOCK_LLM,
)

# 指代词：出现时说明问题依赖上下文，需要补全主语
PRONOUNS = (
    "它", "他", "她", "这个", "那个", "该", "此", "这些", "那些",
    "上面", "上述", "刚才", "前面", "前文", "呢", "还有",
)

REWRITE_PROMPT = """你是一个检索查询改写助手。请根据对话历史，把用户当前的问题改写成
一个不依赖上下文、可以独立检索的完整问题。

要求：
1. 补全指代词（它、这个、那个）指向的具体对象
2. 保持原意，不要添加历史里没有的信息
3. 只输出改写后的问题，不要任何解释

对话历史：
{history}

用户当前问题：{query}

改写后的问题："""


def _recent_user_question(history: list[dict]) -> str | None:
    """从历史里取最近一条用户提问。"""
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            return turn.get("content")
    return None


def _format_history(history: list[dict], turns: int = REWRITE_HISTORY_TURNS) -> str:
    recent = (history or [])[-turns * 2:]
    lines = []
    for turn in recent:
        role = "用户" if turn.get("role") == "user" else "客服"
        lines.append(f"{role}：{turn.get('content', '')}")
    return "\n".join(lines) if lines else "（无历史）"


def rewrite(query: str, history: list[dict] | None = None) -> str:
    """
    改写入口，返回可独立检索的问题。
    """
    query = (query or "").strip()
    if not ENABLE_QUERY_REWRITE or not history:
        return query

    if USE_MOCK_LLM:
        return _rewrite_rule_based(query, history)
    return _rewrite_with_llm(query, history)


def _rewrite_rule_based(query: str, history: list[dict]) -> str:
    """规则版改写：命中指代词时，拼接上一轮提问补全主语。"""
    prev = _recent_user_question(history)
    if not prev:
        return query

    has_pronoun = any(p in query for p in PRONOUNS) or query.startswith(("那", "那么"))

    # 命中指代，说明依赖上下文，拼上上一轮问题
    if has_pronoun:
        if prev.strip() == query.strip():
            return query
        return f"{prev}；{query}"

    return query


def _rewrite_with_llm(query: str, history: list[dict]) -> str:
    """真实模式：用大模型改写。"""
    from langchain_openai import ChatOpenAI
    from config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        temperature=0.0,
    )
    prompt = REWRITE_PROMPT.format(history=_format_history(history), query=query)
    try:
        return llm.invoke(prompt).content.strip()
    except Exception as e:  # 改写失败时回退原问题，不阻塞主流程
        print(f"[Query改写] 调用失败，回退原问题: {e}")
        return query


if __name__ == "__main__":
    history = [
        {"role": "user", "content": "退款多久到账？"},
        {"role": "assistant", "content": "审核通过后 1-3 个工作日到账。"},
    ]
    print("无历史 :", rewrite("它要多久", []))
    print("有历史 :", rewrite("它要多久", history))
    print("完整问题:", rewrite("发票怎么开", history))

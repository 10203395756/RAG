"""
LLM 生成模块
- Mock 模式：把真实检索到的证据结构化拼出来，验证链路、零依赖
- 真实模式：走 OpenAI 兼容大模型
- 同时提供整段生成（generate_answer）与流式生成（generate_stream）
"""
from collections.abc import Iterator

from config import USE_MOCK_LLM, LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

# 客服系统 Prompt：严格限制回答边界，禁止编造
CUSTOMER_SERVICE_PROMPT = """你是企业官方智能客服助手，请严格遵守以下规则回答用户问题：
1. 回答必须完全基于下面提供的「参考资料」，绝对不能编造信息、不能自己创造政策条款
2. 如果参考资料里没有足够信息回答用户问题，必须明确回复「抱歉，当前资料库中暂时没有相关信息，我将为您转接人工客服」，不能瞎猜
3. 回答要简洁准确，分点清晰，涉及流程的要说明步骤
4. 每个关键结论后面都要标注对应的来源 [doc_id]，方便用户溯源
5. 如果用户问题包含多个子问题，要逐个回答
6. 涉及退款、账号注销等高风险操作，必须提醒用户最终以官方政策为准

---
参考资料：
{context}
---

用户问题：{question}

请给出回答：
"""


def get_llm():
    """获取 LLM 实例：Mock 返回 None，真实模式返回 ChatOpenAI。"""
    if USE_MOCK_LLM:
        print("[LLM] 使用 Mock LLM（无 API Key，仅验证流程链路）")
        return None

    from langchain_openai import ChatOpenAI
    print("[LLM] 使用真实 OpenAI 兼容大模型")
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        temperature=0.1,
    )


def format_docs(docs) -> str:
    """把检索到的文档格式化成 Prompt 上下文，带编号和来源。"""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知来源")
        doc_id = doc.metadata.get("doc_id", "未知id")
        parts.append(f"[资料{i}][doc_id={doc_id}][来源={source}]\n{doc.page_content}")
    return "\n\n".join(parts)


def _mock_answer(query: str, docs) -> str:
    """Mock 回答：直接呈现真实检索到的证据，证明链路跑通。"""
    if not docs:
        return (
            f"【Mock 回答】您好，关于「{query}」，当前知识库没有检索到相关资料，"
            f"建议为您转接人工客服进一步处理。"
        )

    lines = [f"【Mock 回答】您好，关于「{query}」，检索到以下依据：", ""]
    for i, doc in enumerate(docs, 1):
        doc_id = doc.metadata.get("doc_id", "未知")
        snippet = doc.page_content.replace("\n", " ").strip()
        lines.append(f"{i}. {snippet} [{doc_id}]")
    lines.append("")
    lines.append("（Mock 模式：以上为依据原文，接入大模型后会整理成自然客服话术）")
    return "\n".join(lines)


def generate_answer(query: str, docs) -> dict:
    """生成完整回答，返回 {answer, sources, is_mock}。"""
    llm = get_llm()
    sources = [doc.metadata.get("doc_id") for doc in docs]

    if llm is None:
        return {"answer": _mock_answer(query, docs), "sources": sources, "is_mock": True}

    prompt = CUSTOMER_SERVICE_PROMPT.format(context=format_docs(docs), question=query)
    response = llm.invoke(prompt)
    return {"answer": response.content, "sources": sources, "is_mock": False}


def generate_stream(query: str, docs) -> Iterator[str]:
    """流式生成，逐块 yield 文本。"""
    llm = get_llm()

    if llm is None:
        # Mock 流式：按小块吐出，模拟打字机效果
        text = _mock_answer(query, docs)
        buf = ""
        for ch in text:
            buf += ch
            if len(buf) >= 6 or ch in "。！？：\n":
                yield buf
                buf = ""
        if buf:
            yield buf
        return

    prompt = CUSTOMER_SERVICE_PROMPT.format(context=format_docs(docs), question=query)
    for chunk in llm.stream(prompt):
        if chunk.content:
            yield chunk.content


if __name__ == "__main__":
    from langchain_core.documents import Document

    test_docs = [
        Document(
            page_content="退款审核通过后，款项将在1-3个工作日原路退回支付账户。",
            metadata={"source": "退款政策.md", "doc_id": "refund_policy"},
        )
    ]
    print(generate_answer("退款多久到账？", test_docs)["answer"])
    print("--- 流式输出 ---")
    for piece in generate_stream("退款多久到账？", test_docs):
        print(piece, end="", flush=True)
    print()

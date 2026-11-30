"""
FastAPI 主服务（生产向增强版）

接口清单：
- POST   /api/v1/chat            客服问答（一次性返回完整答案）
- POST   /api/v1/chat/stream     客服问答（SSE 流式返回，打字机效果）
- GET    /api/v1/history/{sid}   查询指定会话的历史
- DELETE /api/v1/history/{sid}   清空指定会话的历史
- POST   /api/v1/reingest        文档更新后重新入库
- GET    /                       服务信息

启动：python main.py
文档：http://127.0.0.1:8000/docs
"""
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from config import RERANK_TOP_K
import resources
import rag_pipeline
from history_store import get_history_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("=== 服务启动中 ===")
    resources.get_db()
    resources.get_bm25()
    print("=== 服务启动完成，向量库与 BM25 索引已就绪 ===")
    yield
    print("=== 服务已关闭 ===")


app = FastAPI(
    title="智能客服 RAG Demo（增强版）",
    description="混合检索 + 重排 + Query改写 + 多轮缓存 + 流式输出 + 函数调用",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., description="用户问题")
    session_id: str = Field("default", description="会话 ID，多轮对话需保持一致")
    top_k: int = Field(RERANK_TOP_K, description="最终送入大模型的片段数")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    rewritten: str
    tool: str | None
    retrieval_count: int
    evidence: list[dict]
    is_mock: bool


class ReingestResponse(BaseModel):
    success: bool
    chunk_count: int
    message: str


@app.get("/")
async def root():
    return {
        "message": "智能客服 RAG Demo 已启动",
        "docs": "访问 /docs 查看接口文档",
        "endpoints": [
            "POST /api/v1/chat",
            "POST /api/v1/chat/stream",
            "GET /api/v1/history/{session_id}",
            "DELETE /api/v1/history/{session_id}",
            "POST /api/v1/reingest",
        ],
    }


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """客服问答：改写 → 混合检索 → 重排 → 生成/工具调用。"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    result = rag_pipeline.run(req.query, req.session_id, req.top_k)
    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        rewritten=result["rewritten"],
        tool=result["tool"],
        retrieval_count=result["retrieval_count"],
        evidence=result["evidence"],
        is_mock=result["is_mock"],
    )


@app.post("/api/v1/chat/stream")
async def chat_stream(req: ChatRequest):
    """客服问答（SSE 流式）：逐事件推送检索元信息与增量文本。"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    def event_generator():
        try:
            for event in rag_pipeline.run_stream(req.query, req.session_id, req.top_k):
                payload = json.dumps(event, ensure_ascii=False)
                yield f"data: {payload}\n\n"
        except Exception as e:  # 流式中途异常也要让前端收到
            err = json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False)
            yield f"data: {err}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/history/{session_id}")
async def get_history(session_id: str):
    """查询指定会话的历史记录。"""
    return {"session_id": session_id, "turns": get_history_store().get(session_id)}


@app.delete("/api/v1/history/{session_id}")
async def clear_history(session_id: str):
    """清空指定会话的历史记录。"""
    get_history_store().clear(session_id)
    return {"success": True, "message": f"会话 {session_id} 的历史已清空"}


@app.post("/api/v1/reingest", response_model=ReingestResponse)
async def reingest():
    """文档更新后重新入库：重建向量库与 BM25 索引。"""
    try:
        count = resources.rebuild()
        return ReingestResponse(
            success=True,
            chunk_count=count,
            message=f"重新入库完成，共 {count} 个片段（向量库 + BM25 已同步）",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"入库失败: {e}")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

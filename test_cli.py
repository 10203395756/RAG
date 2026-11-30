"""
命令行测试工具（不用启动 Web 服务就能调试全链路）
运行：python test_cli.py

命令：
  直接输入问题        → 走完整链路（改写→检索→重排→生成）
  demo               → 自动跑一组内置测试问题
  stream 你的问题     → 用流式方式输出回答
  clear              → 清空当前会话历史
  session 名称        → 切换会话 ID（测试多轮上下文）
  q / exit           → 退出
"""
import sys

from config import RERANK_TOP_K
import resources
import rag_pipeline
from history_store import get_history_store

CURRENT_SESSION = "cli-default"

DEMO_QUESTIONS = [
    "满99元免运费吗",
    "退款多久到账",
    "发票开错了能重开吗",
    "订单202411300001到哪了",
    "我要转人工客服",
]


def print_result(result: dict, query: str = "") -> None:
    if result.get("rewritten") and result["rewritten"] != query:
        print(f"[改写后] {result['rewritten']}")
    if result.get("tool"):
        print(f"[工具调用] {result['tool']}")
    if result.get("evidence"):
        print("[证据片段]")
        for ev in result["evidence"]:
            print(f"  - {ev['source']} | 召回路径={ev['retrieve_source']} | "
                  f"重排分={ev['rerank_score']}")
    print("-" * 60)
    print(result["answer"])
    print("-" * 60)


def ask(query: str, stream: bool = False) -> None:
    if stream:
        print("[流式输出]")
        for event in rag_pipeline.run_stream(query, CURRENT_SESSION, RERANK_TOP_K):
            if event["type"] == "meta":
                if event.get("rewritten") and event["rewritten"] != query:
                    print(f"[改写后] {event['rewritten']}")
                if event.get("tool"):
                    print(f"[工具调用] {event['tool']}")
            elif event["type"] == "delta":
                sys.stdout.write(event["content"])
                sys.stdout.flush()
            elif event["type"] == "done":
                print()
        return

    result = rag_pipeline.run(query, CURRENT_SESSION, RERANK_TOP_K)
    print_result(result, query)


def main() -> None:
    global CURRENT_SESSION
    print("=" * 60)
    print("  智能客服 RAG Demo - 命令行测试")
    print("  直接提问；输入 demo 跑内置测试集；输入 q 退出")
    print(f"  当前会话: {CURRENT_SESSION}")
    print("=" * 60)

    resources.get_db()
    resources.get_bm25()

    while True:
        try:
            raw = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break

        if not raw:
            continue
        if raw.lower() in ("q", "exit", "quit"):
            print("再见！")
            break
        if raw == "clear":
            get_history_store().clear(CURRENT_SESSION)
            print(f"会话 {CURRENT_SESSION} 历史已清空")
            continue
        if raw.startswith("session "):
            CURRENT_SESSION = raw.split(" ", 1)[1].strip() or "cli-default"
            print(f"已切换会话: {CURRENT_SESSION}")
            continue
        if raw == "demo":
            for q in DEMO_QUESTIONS:
                print(f"\n\n########## 提问: {q} ##########")
                ask(q)
            continue
        if raw.startswith("stream "):
            ask(raw.split(" ", 1)[1].strip(), stream=True)
            continue

        try:
            ask(raw)
        except Exception as e:
            print(f"出错了: {e}")


if __name__ == "__main__":
    main()

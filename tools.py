"""
函数调用（Tool Calling）模块
让客服机器人不止能「答疑」，还能「办事」：
- query_order  ：按订单号查询订单状态与物流
- create_ticket：创建人工工单

Mock 模式：用正则/关键词识别意图，配合内存假数据，零依赖可跑
真实模式：把 TOOL_SCHEMAS 交给大模型做 Function Calling，由模型决定调用哪个工具
"""
import random
import re
import time

from config import ENABLE_TOOLS, USE_MOCK_LLM

# ---------- Mock 订单库（供演示，真实模式替换为业务接口） ----------
_MOCK_ORDERS = {
    "202411300001": {
        "order_id": "202411300001",
        "status": "已发货",
        "product": "无线蓝牙耳机 Pro",
        "logistics": "顺丰速运 SF1234567890，最新节点：已到达【贵阳转运中心】",
        "eta": "预计 1 天内送达",
    },
    "202411300002": {
        "order_id": "202411300002",
        "status": "待发货",
        "product": "保温杯 500ml",
        "logistics": "商家正在备货，尚未发货",
        "eta": "预计 48 小时内发货",
    },
    "202411300003": {
        "order_id": "202411300003",
        "status": "退款中",
        "product": "机械键盘 87 键",
        "logistics": "退款申请已通过，款项 1-3 个工作日原路退回",
        "eta": "退款处理中",
    },
}

# 订单号：8~20 位数字（前后不能再跟数字，兼容「订单202411300001到哪了」这类无空格写法）
_ORDER_ID_PATTERN = re.compile(r"(?<!\d)(\d{8,20})(?!\d)")

# 触发工具的关键词
_QUERY_ORDER_HINTS = ("订单", "物流", "快递", "发货", "到哪", "运单", "包裹", "什么时候到")
_TICKET_HINTS = ("工单", "转人工", "人工客服", "投诉", "举报", "找客服", "人工")

# ---------- 真实模式用的工具 Schema（OpenAI Function Calling 格式） ----------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "根据订单号查询订单状态、商品和物流信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "订单号，8 到 20 位数字",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "为用户创建人工客服工单",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue": {"type": "string", "description": "问题描述"},
                    "contact": {"type": "string", "description": "联系方式，可选"},
                },
                "required": ["issue"],
            },
        },
    },
]


def query_order(order_id: str) -> dict:
    """查询订单（Mock 数据；真实模式替换为查询订单系统接口）。"""
    order = _MOCK_ORDERS.get(order_id)
    if not order:
        return {
            "success": False,
            "message": f"未查询到订单 {order_id}，请确认订单号是否正确。",
        }
    return {"success": True, "data": order}


def create_ticket(issue: str, contact: str = "") -> dict:
    """创建人工工单（Mock 生成工单号）。"""
    ticket_no = f"TK{int(time.time())}{random.randint(100, 999)}"
    return {
        "success": True,
        "data": {
            "ticket_no": ticket_no,
            "issue": issue,
            "contact": contact or "未提供",
            "status": "已受理",
            "sla": "客服将在 24 小时内联系您",
        },
    }


def detect_intent(query: str) -> tuple[str | None, dict]:
    """
    Mock 意图识别：判断是否该调用工具、调用哪个、参数是什么。
    返回 (工具名, 参数)，无意图时工具名为 None。
    """
    q = query or ""

    # 1. 命中订单号 → 查订单
    match = _ORDER_ID_PATTERN.search(q)
    if match:
        return "query_order", {"order_id": match.group(1)}

    # 2. 含订单/物流类词 → 查订单（无订单号则提示补充）
    if any(h in q for h in _QUERY_ORDER_HINTS):
        return "query_order", {"order_id": ""}

    # 3. 含人工/工单类词 → 开工单
    if any(h in q for h in _TICKET_HINTS):
        return "create_ticket", {"issue": q}

    return None, {}


def call_tool(name: str, args: dict) -> dict:
    """执行工具调用。"""
    if name == "query_order":
        order_id = (args.get("order_id") or "").strip()
        if not order_id:
            return {
                "success": False,
                "message": "请提供订单号，我再帮您查询物流进度。",
                "need_more": True,
            }
        return query_order(order_id)

    if name == "create_ticket":
        issue = args.get("issue") or "用户请求人工客服"
        return create_ticket(issue, args.get("contact", ""))

    return {"success": False, "message": f"未知工具: {name}"}


def try_call(query: str) -> dict | None:
    """
    供 RAG 主流程调用的入口：
    - Mock 模式：规则识别意图并直接执行
    - 真实模式：交给大模型做 Function Calling（此处返回 None，由 generator 处理）
    返回 None 表示不触发工具，继续走知识库问答。
    """
    if not ENABLE_TOOLS:
        return None
    if not USE_MOCK_LLM:
        return None  # 真实模式由大模型决策

    name, args = detect_intent(query)
    if not name:
        return None

    result = call_tool(name, args)
    return {"tool": name, "args": args, "result": result}


def format_tool_result(call: dict) -> str:
    """把工具结果渲染成给用户看的回复文本。"""
    name = call["tool"]
    result = call["result"]

    if name == "query_order":
        if result.get("need_more"):
            return result["message"]
        if not result.get("success"):
            return result["message"]
        d = result["data"]
        return (
            f"已为您查询到订单 **{d['order_id']}**：\n"
            f"- 商品：{d['product']}\n"
            f"- 当前状态：{d['status']}\n"
            f"- 物流信息：{d['logistics']}\n"
            f"- 预计：{d['eta']}"
        )

    if name == "create_ticket":
        d = result["data"]
        return (
            f"已为您创建人工工单 **{d['ticket_no']}**：\n"
            f"- 问题描述：{d['issue']}\n"
            f"- 处理状态：{d['status']}\n"
            f"- 服务承诺：{d['sla']}"
        )

    return result.get("message", "操作已完成。")


if __name__ == "__main__":
    for q in [
        "帮我查下订单 202411300001 到哪了",
        "我要查订单",
        "我要转人工客服",
        "退款多久到账？",
    ]:
        call = try_call(q)
        print(f"\n问题: {q}")
        if call:
            print("  命中工具:", call["tool"])
            print("  回复:", format_tool_result(call).replace("\n", " | "))
        else:
            print("  未命中工具，走知识库问答")

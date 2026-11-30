# 流式返回（SSE）原理与避坑指南

> 本文面向不太熟悉后端的读者，用图和类比讲清三件事：SSE 到底是什么、为什么它能提升体验、真实项目里会踩哪些坑。全程不需要你懂网络协议。

---

## 一、一句话理解：把「一口气说完」改成「边想边说」

传统的接口是「一次性」的：浏览器发一个问题，服务端把整段答案从头到尾生成完，再一次性塞回浏览器。用户在这几秒里只能对着空白或转圈。

流式返回是把同一段答案**拆成很多小块**，生成一块就立刻推一块，浏览器收到一块就显示一块——就像有人在你面前一边想一边把话说出来，而不是憋半天再一口气说完。

![图1 非流式 vs 流式：同一个答案，两种等待体验](https://skillagent.bj.bcebos.com/sandbox_exports/20261130/fc510dc_图1-非流式与流式对比.png)

关键点：**总耗时其实没变，甚至可能略长一点点，但「感知速度」大幅提升**。用户第一秒就看到字了，就不会觉得卡。这是流式最大的价值——它优化的不是速度，是体感。

---

## 二、原理：SSE 是一种「服务器单向长推」的机制

SSE 全称 **Server-Sent Events**（服务器发送事件），是浏览器原生支持的一种能力，靠的是普通 HTTP 上的一个特殊响应类型：`text/event-stream`。

它的规矩很简单，一共四步：

1. 浏览器发起一次普通请求，但**不主动断开**，一直挂着等。
2. 服务端把响应头设成 `Content-Type: text/event-stream`，意思是「我接下来会慢慢吐数据，你别关连接」。
3. 服务端每算出一块，就按 `data: 内容\n\n` 的格式写一次，并立刻 flush（冲刷）出去。
4. 浏览器边收边触发事件，前端把内容追加到页面上。

![图2 SSE 工作原理](https://skillagent.bj.bcebos.com/sandbox_exports/20261130/cfde574_图2-SSE工作原理.png)

用生活类比：普通请求像「发快递」，一次寄一整箱；SSE 像「打电话」，接通后对方可以一句一句慢慢说，你边听边理解。快递你得等整箱到，电话则是说着说着就听懂了。

事件格式其实就是一行一行的纯文本，长这样：

```
data: {"type":"meta","sources":["退款政策"]}

data: {"type":"delta","content":"审核通过后，"}

data: {"type":"delta","content":"款项将在 1-3 个工作日"}

data: {"type":"done"}
```

注意每个 `data:` 后面要**空一行**（也就是 `\n\n`），这是 SSE 的分隔约定。少了空行，浏览器就分不出这一块到哪结束，整条流都会失效。

---

## 三、为什么选 SSE，而不是 WebSocket 或轮询

想把「服务器主动往浏览器推消息」做出来，市面上主要有三种做法，各有各的适用面。

![图3 SSE vs WebSocket vs 轮询：怎么选](https://skillagent.bj.bcebos.com/sandbox_exports/20261130/154b8fe_图3-三种实时方案对比.png)

- **SSE**：只需要服务器往浏览器推，方向是**单向**的。基于普通 HTTP，前端一行 `new EventSource(url)` 就能用，浏览器还会自动帮你处理重连。**本项目的客服问答正好是这个方向，所以选它最省事。**
- **WebSocket**：**双向**通信，能力更强但也更重，要单独维护一套连接协议。适合聊天室、协同编辑那种「双方都要随时说话」的场景。
- **轮询 Polling**：客户端每隔几秒问一次「好了没」。最简单、兼容性最好，但最浪费，会制造大量空请求，实时性还差。

一句话记忆：**只要「服务器推、浏览器收」，优先 SSE。** 需要双向实时，才上 WebSocket。

---

## 四、落到你的 rag-demo：流式是怎么串起来的

项目里的流式链路一共涉及三个文件，各管一段：

| 文件 | 职责 |
|------|------|
| `main.py` | 提供 `/api/v1/chat/stream` 接口，返回 `StreamingResponse` |
| `rag_pipeline.py` | `run_stream()` 逐事件 `yield`，依次吐 meta → delta → done |
| `generator.py` | `generate_stream()` 把答案切成小块逐块生成 |

整个流只推三种事件：

- **meta**：检索元信息，先告诉前端用了哪些资料、问题是否被改写、有没有调工具。
- **delta**：真正的增量文本，一块一块往外推。
- **done**：结束信号，前端可以据此收尾。

关键代码在 `main.py`：

```python
def event_generator():
    for event in rag_pipeline.run_stream(req.query, req.session_id, req.top_k):
        payload = json.dumps(event, ensure_ascii=False)
        yield f"data: {payload}\n\n"

return StreamingResponse(
    event_generator(),
    media_type="text/event-stream",
    headers={
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    },
)
```

那三个响应头不是装饰，每一个都有明确用途：

- `Cache-Control: no-cache`：别缓存，否则浏览器或中间层可能拿到旧的流。
- `Connection: keep-alive`：保持长连接不提前断开。
- `X-Accel-Buffering: no`：**告诉 Nginx 这类反向代理不要缓冲**。这一条最关键，否则代理会把你的小块攒成大块再发，流式效果直接消失。

命令行里也能直观看到效果：输入 `stream 满99元免运费吗`，文字会一点一点冒出来，而不是最后一次性刷出。

---

## 五、现实中的坑：多数翻车不在代码，在中间层

代码本身其实很简单，真正让流式「时灵时不灵」的，往往是部署环境里的中间环节。

![图4 流式落地最常见的 5 个坑](https://skillagent.bj.bcebos.com/sandbox_exports/20261130/e45ddee_图4-流式常见坑.png)

### 坑 1：中间层缓冲，流式变成了「延迟版非流式」

你本地测得好好的，一上线却又变成「憋很久一次性出来」。原因通常是 Nginx、网关或云厂商的负载均衡在中间把小块缓冲了。对策：服务端加 `X-Accel-Buffering: no`；Nginx 配置里关掉 `proxy_buffering`。

### 坑 2：代理默认超时，长连接被掐断

Nginx 的 `proxy_read_timeout` 默认 60 秒。如果模型生成较慢，连接会在中途被切断，前端表现为「说到一半突然没了」。对策：把代理超时调大，并定期发心跳（比如空注释行 `: ping\n\n`）保活。

### 坑 3：断线不重连，用户看到「半截话」

网络抖动、切后台都会导致断开。原生 `EventSource` **自带重连**，但默认从头再问一次，可能导致答案重复；要配合 `Last-Event-ID` 让服务端知道从哪续传。如果是自己用 fetch 实现的流式，则必须手写重连逻辑。

### 坑 4：流中途报错，前端毫无感知

非流式接口出错会返回 500，前端能捕获；**流式一旦开始推送，HTTP 状态码已经发出去了**，中途异常前端可能只看到「文字停住了」。对策：在流内约定一个 `error` 事件，出错时也推一条，前端据此提示用户。

本项目 `main.py` 里就是这么做的：

```python
except Exception as e:
    err = json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False)
    yield f"data: {err}\n\n"
```

### 坑 5：长连接吃资源

每个在线用户都是一条不断开的连接，并发一高，连接数和文件描述符会一起蹭蹭往上涨。对策：设置单机连接上限、生成结束立即关闭、必要时把 SSE 放到专门的网关后面单独限流。

### 其他常见小坑

- **格式写错**：`data:` 后面忘空行，浏览器就不认；字段名必须是 `data:` / `event:` / `id:` 这几个标准名。
- **以为只能 GET**：原生 `EventSource` 确实只支持 GET，不方便带复杂请求体。要 POST + 自定义头，就用 fetch 流式读取（本项目接口用的就是 POST）。
- **超长答案不截断**：流式适合长文本，但也要设上限，别让单次回答无限长，既费钱也难读。
- **中文编码**：`json.dumps` 时加 `ensure_ascii=False`，否则中文会变成 `\uXXXX`，虽然前端仍能解析，但日志几乎没法看。

---

## 六、参数速查表

| 项 | 建议值 / 说明 |
|------|------|
| Content-Type | `text/event-stream`（必须） |
| 事件分隔 | 每条 `data: ...` 后跟一个空行 `\n\n` |
| 反向代理缓冲 | 关闭，并加响应头 `X-Accel-Buffering: no` |
| 代理超时 | 调大到 5～10 分钟，并配心跳保活 |
| 断线重连 | 用 EventSource 自动重连，配 `Last-Event-ID` 续传 |
| 错误处理 | 流内约定 `error` 事件，别指望 HTTP 状态码 |
| 中文输出 | `json.dumps(..., ensure_ascii=False)` |

---

## 七、验收清单

流式接好之后，按下面几条逐项过一遍，避免「以为通了其实没通」：

- **首字节时间（TTFB）**：应明显小于整体生成时间，这是流式生效的核心证据。
- **逐块渲染**：命令行 `stream 你的问题`，能看到文字分块出现，而不是最后一次性刷出。
- **中途异常**：故意让生成过程抛错，确认前端能收到 `error` 事件而不是单纯卡住。
- **反向代理**：过一层 Nginx 之后，流式效果不退化（说明没被缓冲）。
- **连接释放**：回答结束后连接要正常关闭，不残留占用。

---

## 八、小结

- 流式改变的是**等待的体感**，不是总耗时。
- SSE 的本质是**一条 HTTP 长连接上分多次推送**，格式极简。
- 本项目三处配合：`main.py` 出接口、`rag_pipeline.py` 逐事件 yield、`generator.py` 切块生成。
- 真正容易踩坑的是**反向代理缓冲、超时、重连和错误兜底**，不是 SSE 本身。

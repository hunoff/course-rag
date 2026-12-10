# CourseRAG · Agentic RAG 知识库问答系统

> 混合检索 + 三道防幻觉闸门 + **Agent 决策层**(LangGraph ReAct 循环)+ **MCP 工具协议**。
> 面向 2028 届 AI 应用开发实习岗位的面试作品。

---

## 📊 实测指标

### 检索层评测(217 条,不依赖 LLM)

| 模式 | Recall@5 | HitRate@1 | MRR | 拒答准确率 |
|---|---|---|---|---|
| vector | 92.4% | **79.1%** | **0.843** | 100% |
| bm25 | 85.3% | 65.4% | 0.736 | 100% |
| **hybrid** | **92.9%** | 76.8% | 0.836 | 100% |

按题型拆开看(hybrid):

| 题型 | 条数 | Recall@5 | HitRate@1 | MRR |
|---|---|---|---|---|
| 正文细节题(LLM 出题) | 118 | 94.1% | **84.7%** | 0.885 |
| 原有库内题 | 34 | 97.1% | 85.3% | 0.912 |
| 章节标题题 | 59 | 88.1% | 55.9% | 0.693 |

> **为什么从 40 条扩到 217 条?**
> 因为 40 条样本上 5 个指标全是 100%,这个组合本身就是"样本挑过"的信号 ——
> 一条错就是 2.5%,分辨率太粗。
> **关键是成本:检索层评测不消耗 LLM 额度**(只跑本地 BM25 + 向量),
> 扩到 200 条和扩到 40 条成本几乎一样;端到端每条都要调模型,才受预算限制。
> 所以"扩样本"这个诉求应该由检索层来满足,而不是硬扩端到端。

> ⚠️ **扩样本推翻了一个旧结论。**
> 在 40 条上,hybrid 的 MRR(0.912)是三者最高,我在旧版 README 里写过
> 「混合检索召回质量最好」。扩到 217 条后:**hybrid 的 Recall@5 确实最高(92.9%),
> 但 HitRate@1 和 MRR 都被纯向量反超**(76.8% vs 79.1%,0.836 vs 0.843)。
> 原因是 RRF 融合把两路排名合并,top-1 容易落到"两路都沾边、但哪一路都不最精确"
> 的片段上,章节标题题是重灾区(hybrid 55.9% vs vector 72.9%)。
> **小样本上的排名结论不稳健 —— 这是扩样本最直接的收获,比多一个漂亮数字值钱。**

> **自检机制**:生成评测集时用 hybrid 检索 top-10 反查标注的期望片段,
> 找不到的标记为 `self_check: false`。217 条里有 8 条没过(都是章节标题题,
> 例如"2.1 Prompt 的基本结构 讲的是什么?"这种带编号、又和相邻章节高度相似的)。
> **这 8 条在正式评测里的 Recall@5 是 0%** —— 说明自检抓的是真问题,不是摆设。
> 用 `--drop-unchecked` 可以把它们剔除后再算指标。

### 端到端评测(40 条,真实 DeepSeek v4-flash 生成)

| 指标 | 值 | 说明 |
|---|---|---|
| 答案命中率 | 76.5% | 库内题里答案覆盖全部预期关键词 |
| 拒答精确率 | **66.7%** | 拒了 9 次,其中 6 次该拒 |
| 拒答召回率 | **100%** | 该拒的全拒了(= 1 − 幻觉率) |
| **误拒率** | **8.8%** | 34 条库内题里被误拒 3 条 —— 这是闸门真实付出的成本 |
| 引用覆盖率 | 77.5% | 有引用的答案占比 |
| 幻觉率 | **0%** | 该拒却编造答案的比例 |

按题型拆开:

| 题型 | 条数 | 命中率 | 误拒率 | 拒答召回 |
|---|---|---|---|---|
| 单跳事实题 | 21 | 71.4% | 4.8% | — |
| 多跳推理题 | 13 | 84.6% | 15.4% | — |
| 越界提问 | 3 | — | — | 100% |
| 对抗诱导 | 3 | — | — | 100% |

> **为什么不再只报「拒答准确率 100%」?**
> 因为"准确率"把两类错误混成一个数:拒错了(误拒)和该拒没拒(幻觉),
> 在 34:6 的不平衡样本里,**6 条库外题全拒对 + 3 条库内题误拒,准确率仍是 85%**,
> 但那个数字完全掩盖了"我拒掉了能答的题"这件事。
> 拆开之后才是真实画像:召回 100%(没有幻觉)、精确率 66.7%(拒错的比该拒的还多)、
> 误拒率 8.8%。
>
> **主动把这个成本算出来,比藏着一个 100% 可信。** 面试话术:
> 「我的拒答闸门有误拒成本,所以除了召回率我还报精确率和误拒率 ——
> 阈值是按检索模式分别标定的,就是为了在漏放和误拒之间取平衡。」

> **一个反直觉的发现**:多跳题的命中率(84.6%)反而高于单跳题(71.4%),
> 但误拒率也更高(15.4% vs 4.8%)。多跳题的特征是「要么答对、要么被拒」,
> 很少答一半;单跳题则容易答出来但漏掉某个预期关键词。
> 这提醒我:命中率这个指标对"答得不全"和"答错了"是一视同仁的。

> **关于稳定性**:检索层指标是**确定性**的,重跑必然一致(`run.bat retrieval` 可复现)。
> 端到端受 LLM 生成影响,存在批次级波动(单次约 ±2.5%,即 1 条样本;
> 引用覆盖率 75%~82.5%)。三次连续评测中,拒答召回与幻觉率稳定不动,
> 答案命中率与引用覆盖率轻微漂移 —— 这也是我坚持两层评测的原因。

完整数据见 `eval/retrieval_results.json`(217 条检索层)、
`eval/results_hybrid_v2.json`(端到端新口径)、`eval/agent_ab_results.json`(编排层 A/B)、
`eval/model_compare_results.json`(模型选型)、`eval/vector_bench_results.json`(向量扫描压测),
调试全过程见 [`DEBUGGING_NOTES.md`](./DEBUGGING_NOTES.md)。

---

## 🧠 模型选型对比

同一套 40 条评测集、同一检索链路、同一闸门,只换模型和思考模式(`run.bat models` 可复现):

| 指标 | flash · 思考 | **flash · 非思考** | pro · 思考 |
|---|---|---|---|
| 答案命中率 | 70.6% | **76.5%** | 67.6% |
| 拒答精确率 | 60.0% | **66.7%** | 60.0% |
| 误拒率 | 11.8% | **8.8%** | 11.8% |
| 幻觉率 | 0% | 0% | 0% |
| 平均延迟 | 2122 ms | **1332 ms** | 6639 ms |
| P95 延迟 | 4290 ms | **2371 ms** | 14786 ms |
| 平均输出 token | 385 | **253** | 655 |
| 其中推理 token | 63 | 0 | 417 |
| 相对输出成本 | 1.00x | **0.66x** | 1.70x |

### 结论:效果差异是噪声,成本差异是事实

**先说实话:34 条库内题里,三组只有 3 条结果不同。**
命中率 70.6% / 76.5% / 67.6% 的差距全部来自这 3 条,**统计上不足以说"非思考更准"**。
我不会拿这个去论证哪个模型更聪明。

**但成本那几行是确定的:**
- 非思考比思考省 **34% 输出 token**、快 **37%**
- pro 比 flash 多 **70% token**、慢 **3.1 倍**(P95 慢 3.4 倍),其中 64% 的输出花在推理链上

**所以选型逻辑是:在效果没有可测差异的前提下,选最便宜最快的。**
默认用 flash + 非思考;对延迟不敏感的离线场景可以保留思考模式。

### 一个反直觉的观察

**"换更大的模型"和"加长思考链"在这个任务上都没有带来收益。**

原因不难解释:RAG 的答案就在给定的参考资料里,任务本质是**抽取 + 忠实复述**,
不是**推理**。思考链让模型有时间"发挥",而发挥恰恰是这道题不需要的能力 ——
它的上限由检索质量和闸门决定,不由模型 IQ 决定。

这和上面「检索指标好 ≠ 端到端好」是同一件事的两面:
**瓶颈在检索与闸门,不在生成模型。** 所以我后面的优化方向是扩检索评测、调闸门阈值,
而不是换 pro。

> 面试话术:
> 「我对比过 flash / pro / 关闭思考三组。效果上三组只差 3 条样本,是噪声;
> 但 pro 多花 70% token、慢 3 倍多。所以我的结论不是'哪个模型更好',
> 而是**这个任务上模型能力已经饱和了** —— 瓶颈在检索层和闸门,
> 换模型不如把检索评测扩样本。」

---

## 🧩 MCP Server

检索能力不只给自家的 Agent 用,也按 **MCP(Model Context Protocol)** 标准暴露出去:

```
CourseRAG 内部                     独立 MCP Server 进程
┌──────────────┐                 ┌───────────────────────────┐
│ Agent 决策层  │──工具调用──────▶│ search_knowledge(q, top_k) │
└──────────────┘                 │ list_sections()            │
                                 │ get_chunk(chunk_id)        │
任何 MCP 客户端  ──stdio/JSON-RPC─▶└───────────────────────────┘
(Claude Desktop / Cursor)              │
                                  复用同一份索引与检索实现
```

**这和"自己写了个函数叫它 MCP"的区别在于:能被第三方进程连上。**

### 自检

```bash
python -m app.mcp_client                    # 列出工具
python -m app.mcp_client -t list_sections   # 调一个工具
python -m app.mcp_client -t search_knowledge -a "query=MCP 协议解决什么问题" -a top_k=1
```

### 接进 Claude Desktop / Cursor

```json
{
  "mcpServers": {
    "courserag": {
      "command": "C:\\Users\\<你的用户名>\\.workbuddy\\binaries\\python\\envs\\default\\Scripts\\python.exe",
      "args": ["-m", "app.mcp_server"],
      "cwd": "C:\\rag-qa-system"
    }
  }
}
```

> `cwd` 必须指向项目根目录,否则 `-m app.mcp_server` 找不到包。
> `command` 填能跑这个项目的解释器(装了 `requirements.txt` 的那个)。

### 两个真踩过的坑

**1. stdio 模式下 stdout 是 JSON-RPC 通道,不能有任何 print。**
本项目 `embeddings.py` / `pipeline.py` 里到处是 `print("[embeddings] 从本地目录加载 BGE-M3...")`。
这些日志一旦进 stdout,客户端第一个 JSON 解析就失败,而报错信息完全指不到 print 上。
解法:启动预加载索引时把 `sys.stdout` 临时接到 `sys.stderr`,加载完再恢复,
日志统一走 stderr。`tests/test_mcp.py::test_preload_keeps_stdout_clean` 守着这条。

**2. 索引必须在启动时预加载,不能懒加载。**
BGE-M3 首次加载要几十秒,如果放在第一次 `search_knowledge` 里,
多数 MCP 客户端会先超时(默认 30s),表现为"服务连上了但工具总是失败"。
宁可启动阶段多等,也不要第一次调用超时。

> MCP Python SDK 2.x 把 v1 的 `FastMCP` 改名成了 `MCPServer`
> (`from mcp.server.mcpserver import MCPServer`)。网上多数教程还是
> `from mcp.server.fastmcp import FastMCP`,那是 v1 写法,在 2.x 上直接 ImportError。

---

## 🔀 编排层 A/B 对照

同一套 40 条评测集、同一套工具、同一套闸门,只换编排层(`run.bat agent` 可复现):

| 指标 | hybrid 基线 | **LangGraph(主链路)** | 自研轻量(对照) |
|---|---|---|---|
| 答案命中率 | 76.5% | **79.4%** | 76.5% |
| 拒答准确率 | 100% | **100%** | 100% |
| 误拒率 | 8.8% | **5.9%** | 8.8% |
| 幻觉率 | 0% | **0%** | 0% |
| 引用覆盖率 | 77.5% | 80.0% | 77.5% |
| 平均延迟 | 1868 ms | 5081 ms | 5438 ms |
| P95 延迟 | 3790 ms | 11863 ms | 13906 ms |
| 平均工具轮数 | 0 | 1.12 | 1.12 |
| 平均工具调用次数 | 0 | 2.73 | 2.77 |
| 编排层代码行数 | — | 325 | **191** |

### 三个结论(都是实测的,不是推测)

**1. Agent 决策层确实提升了效果,而且没有破坏闸门。**
答案命中率 76.5% → 79.4%,误拒率 8.8% → 5.9%(34 条库内题里少误拒 1 条)。
这两个数是同一个原因的两个侧面:多跳题被拆成子问题分别检索后,
候选片段覆盖面变宽,原来"检索不到就拒"的题现在能答了。
**关键是拒答准确率仍是 100%、幻觉率仍是 0%** —— 说明增强召回没有把闸门冲垮。

**2. 代价是延迟涨了约 2.7 倍(1.9s → 5.1s)。**
多出来的部分是规划调用 + 决策轮次。这笔开销值不值得,取决于场景:
离线知识库问答可以接受,高并发在线问答就不行 —— 所以它是 `mode="agent"` 的一个选项,
而不是把原有三档模式全部替换掉。

**3. 框架版代码量反而比自研版多 70%(325 vs 191 行)。**
这一点和"用框架代码更少"的直觉相反,原因是 LangGraph 版要额外定义状态结构、
拆节点、做状态映射。它换来的不是行数,是**状态是显式的、可 JSON 序列化的** ——
换成持久化 checkpointer 就能断点续跑,自研版的状态是循环里的局部变量,做不到。
两版延迟差异(5081 vs 5438 ms)在单次实验的波动范围内,不足以作为选型依据。

> 面试时的说法:
> 「两版我都写了。框架版多写 130 行,换来显式状态和条件边,以后要加断点续跑不用重构;
> 自研版更短、更直白,但状态藏在循环里,要恢复现场得重写。
> 延迟上两版几乎一样 —— 因为真正的成本是 LLM 调用次数,不是编排代码。
> 所以选框架版的理由是**可维护性和可扩展性**,不是性能。」

---

## ⚡ 向量检索层:一次"收益可忽略"的优化,为什么要做

先给结论,因为这节的重点不是"快了多少",而是**怎么判断一次优化值不值得做**。

向量检索原来是纯 Python 循环算余弦相似度。改成 numpy 矩阵乘之后:

| 索引规模 | 纯 Python | numpy | 加速比 | 占端到端延迟(1332 ms) |
|---|---|---|---|---|
| **60(当前)** | 3.61 ms | 0.042 ms | 86x | **0.27%** |
| 200 | 11.60 ms | 0.052 ms | 224x | 0.87% |
| 500 | 28.34 ms | 0.384 ms | 74x | 2.13% |
| 1000 | 57.25 ms | 0.288 ms | 199x | 4.30% |
| 2000 | 115.26 ms | 0.469 ms | 246x | 8.65% |
| 5000 | 688.62 ms | 2.711 ms | 254x | 51.70% |

(`run.bat bench` 可复现。加速比在 70x~250x 之间跳动是正常的 —— numpy 那侧本来就是亚毫秒,
抖动主要来自测量噪声,不是真实差异。)

### 第一个判断:今天的延迟收益可以忽略

端到端 1332 ms 里,**模型调用占 94%**,查询向量编码(BGE-M3)占 78 ms,
向量扫描只占 3.6 ms。省掉 3.5 ms 等于优化掉 0.27% —— 用户完全感知不到。

所以如果只看"今天快了多少",这次改动应该被拒绝。真的想降延迟,该动的是
**减少 LLM 调用轮次**或**换更快的模型**,而不是把 3.6 ms 变成 0.04 ms。

### 第二个判断:它拆掉的是一堵 170 条片段就会撞到的墙

纯 Python 的代价是**线性增长**:约 0.11 ms/条片段。按这个斜率:

- 超过 **10 ms** 只需约 **170 条**片段
- 超过 **50 ms** 需约 **860 条**
- 超过 **100 ms** 需约 **1700 条**

而 5000 条时纯 Python 要 **689 ms** —— 那时候检索本身就是端到端延迟的一半以上。
当前索引只有 60 条(一门课的资料),但真实知识库上千条片段是常态。
**这不是"提前优化",是"在一个必然到来的规模前把结构改对"** —— 改的成本是 40 行代码,
等到线上卡了再改,要动的就是索引格式和检索接口了。

### 第三个判断:优化不能引入不确定性

比"快不快"更重要的,是"同一份索引在装没装 numpy 的机器上会不会给出不同排名"。
如果会,评测指标就会随环境漂移,那种不确定性比慢 3 毫秒糟糕得多。所以做了三层验证:

1. **单测钉等价性**:同一批随机向量,两条路径的 top-k 顺序必须逐位相同(`_vector_search`)
   和相关度必须一致到 1e-5(`relevance_score`)。跳并列时用 `kind="stable"`,
   与 `sorted(reverse=True)` 的稳定性对齐 —— 否则第 5 名的归属会随后端变化。
2. **真实索引逐位比对**:10 个真实问题 × top-10,两后端排名不一致 **0 处**。
3. **217 条评测指标回归**:Recall@5 92.9% / HitRate@1 76.8% / MRR 0.836,**与改前完全一致**。

另外两个实现细节:
- **矩阵在建索引时预乘好**,不在查询期 `np.asarray` —— 否则转换开销会吃进每次查询的延迟,优化等于白做。
- **用 float32 而不是 float64**:余弦比较只需要 7 位有效数字,float32 内存减半、缓存命中更好。
  精度差异由第 1 条测试守住。
- 序列化仍然是 JSON,索引文件格式一行没改 —— numpy 只参与计算,不进存储。

> 面试话术:
> 「这个优化在今天的索引规模下只值 0.27% 的延迟,按投入产出算是不该做的。
> 我做的理由是纯 Python 那条路是线性增长,170 条片段就超过 10 ms、1700 条超过 100 ms。
> 所以我只写了 40 行、**同时写了等价性测试** ——
> 保证装不装 numpy 排名逐位相同、评测指标不变,否则这点性能收益完全不值得换来一个不确定的评测基线。
> 我也用压测把'收益交叉点'量出来了,而不是凭'快 100 倍'这种话下结论。」

---

## 🖥️ 交互 Demo(Streamlit)

```bash
run demo                      # Windows,自动带正确解释器
python -m streamlit run demo/streamlit_app.py    # macOS / Linux
```

打开 `http://localhost:8501` 提问,能直接看到**答案之外的判定过程**:
闸门两个信号的实测值与阈值、拒答落在哪道闸门、Agent 每一步在调什么工具。

![闸门信号](docs/demo-gate.png)

### 为什么这个 Demo 不提供"公开链接"

Demo 是**本机跑**的,没有部署到公网。三个原因,都不是懒:

1. **数据不出本机** —— 知识库是自整理资料,索引里是原文片段;公开部署等于把文档挂上网。
2. **成本不可控** —— 每次提问真调 DeepSeek,公开链接上谁都能刷。
3. **要展示的是内部信号** —— 闸门数值和 Agent 轨迹在 `/ask` 的响应里虽然有,
   但走 HTTP 多一层序列化,而且 Demo 与 API 用的是**同一个 `answer_question`**,
   不存在"演示版逻辑"这种第二套实现。

### 三种状态下它分别长什么样(都是实测截图)

| 场景 | 结果 | 闸门信号 |
|---|---|---|
| 「自回归生成时为什么要把 K、V 缓存起来?」 | 作答,1 个引用 | 覆盖率 **0.900** / 相关度 **0.612**(阈值 0.5 / 0.4) |
| 「JSON Mode 和 JSON Schema 有什么区别?」 | 作答;agent 模式下拆 2 个子问题、4 次工具 | 覆盖率 0.567 → 拆解后 **0.621** |
| 「什么是 Raft 共识算法?」 | **拒答**,覆盖率不足 | 覆盖率 **0.458 < 0.500** |

最后一行的意义:0.458 离阈值只差 0.042。**只报"拒答准确率 100%"是不会让人看到这种边缘情况的**,
把实测值和阈值摆在一起,才能看出"闸门是硬阈值,不是玄学"。

![拒答](docs/demo-refusal.png)

### Agent 模式:轨迹一行一步

![Agent 轨迹](docs/demo-agent-trace.png)

```
01 plan        0 命中 1574 ms — decompose:问题同时要求成因清单和缓解措施,需分别检索
02 presearch   search_knowledge {"query":"大模型幻觉产生的主要原因有哪些"}  5 命中 2 ms
03 presearch   search_knowledge {"query":"缓解大模型幻觉的常用方法有哪些"}  5 命中 1 ms
04 llm         0 命中  697 ms — 决定调用:get_chunk, get_chunk
05 tool_call   get_chunk {"chunk_id":"...§1.4 幻觉的成因#10"}   1 命中 0 ms
06 tool_call   get_chunk {"chunk_id":"...§4.11 幻觉抑制:多道闸门#10"} 1 命中 0 ms
07 converge    0 命中    0 ms — 本轮无新增片段,判定已收敛
```

轨迹里能直接读出三件事:**为什么拆**(规划理由)、**查了什么**(两个子问题的实际 query)、
**为什么停**(第 7 步收敛而不是打满 3 轮上限)。

> 实现上踩过一个坑:`st.dataframe` 渲染的是 canvas,列一多就横向溢出、右侧被裁,
> 而且文字不可选中、不进无障碍树。轨迹恰恰是这页最该看清的东西,
> 所以改成"一步一行"的文本 —— 自动换行、可复制、窄屏也不丢内容。

### 三个工程细节

- **streamlit 是可选依赖**:不装它,服务 / 评测 / 单测全部照常(`requirements.txt` 里单独分组)。
- **每个交互一次 `asyncio.run()`**:Streamlit 回调是同步的;pipeline 里所有 httpx 客户端
  都是 `async with` 随用随建,没有跨事件循环的全局 client,所以反复 run 不会踩
  "Event loop is closed"。
- **展示层单独成文件**(`demo/presenters.py`):22 个纯函数测试覆盖拒答归因、闸门表格、
  轨迹行、用量差分。streamlit 的渲染本身不写单测 —— UI 断言维护成本远高于收益。

---

## 🔍 这个项目最值得看的部分

不是功能,是**调试过程**。开发中定位并修复了十个真实缺陷,全部是跑评测 / 跑测试跑出来的:

| # | 缺陷 | 症状 | 修复 |
|---|---|---|---|
| 1 | RRF 误用分数当排名 | 两路排序被拉平成同一结果,混合检索失效但**不报错** | 统一为排名输入 |
| 2 | RRF 下两路首位互相抬轿 | 单路精确命中被挤下去,混合不如纯 BM25 | 命中路数提为第一排序键(55.9%→67.6%) |
| 3 | 关键词覆盖率做相关性判断失效 | 库外题覆盖率高达 0.469(词出现了但不是文档主题) | 换成语义相似度作为主信号 |
| 4 | 双信号阈值全局统一 | hybrid 拒答率仅 50%,三档表现参差 | 按检索模式分别标定(幻觉率 50%→0%) |
| 5 | Agent 的 `tools → agent` 写成无条件回边 | 每轮多跑一次模型调用才判断要不要停,收敛时白烧 1-2s | 改成条件边,在 tools 侧就判定出图 |
| 6 | 多跳候选片段用原问题算覆盖率 | 库内多跳题被误拒(覆盖率 0.489 < 阈值 0.5),Agent 反而不如单轮基线 | 覆盖率取「原问题与各子问题的最大值」 |
| 7 | `add_messages` 按 id 去重 | 同一消息对象重复入图被当成"更新"而非"追加",循环提前结束且**不报错** | 每次返回新 id 的消息副本 |
| 8 | 40 条样本上"hybrid 的 MRR 最高" | 扩到 217 条后被推翻:hybrid Recall@5 最高,但 top-1 精度和 MRR 都不如纯向量 | 扩样本 + 分类报指标,并把"小样本排名结论不稳健"写进文档 |
| 9 | 关闭思考模式用错参数 | `enable_thinking=false` 传了**不报错也不生效**,推理 token 照样产生(实测 63 个) | 改用 `thinking={"type":"disabled"}`,并用 `usage.reasoning_tokens` 做断言 |
| 10 | 压测时没关 GC | 测出「1000 条 118ms、2000 条 107ms」这种物理上不可能的倒挂 | 计时期间 `gc.disable()`,取中位数而非平均值 |

---

## 这是什么

一个把课程资料变成可问答知识库的 Web 服务。用户提问,系统基于检索到的原文作答,
每个结论都带引用溯源(文件名 / 页码 / 章节),检索不到就明确拒答而不是编造。

**为什么做这个场景**:课程资料是学生最熟悉、也最容易验证正确性的领域。
面试官可以随手拿你的文档出题,当场验证你的系统答得对不对 —— 这比演示一个
无法验证的通用聊天机器人有说服力得多。

## 核心特性

| 特性 | 说明 |
|---|---|
| **按结构切分** | Markdown 按标题层级切,保留章节名;PDF 按页切,保留页码。不机械按字数切 |
| **混合检索** | 向量召回(语义)+ BM25(精确词)→ RRF 融合 |
| **Agent 决策层** | 先判定问题复杂度,再路由到「直接检索 / 子问题拆解 / 工具补充检索」;循环上限 3 轮,带收敛检测 |
| **MCP Server** | 检索能力封装成标准 MCP 协议(stdio),三个工具可被 Claude Desktop / Cursor 等第三方客户端直连 |
| **工具调用** | 三个工具:`search_knowledge` / `list_sections` / `get_chunk`,纯函数实现,Agent 与 MCP 共用同一份 |
| **三道防幻觉闸门** | 关键词覆盖率 + 语义相似度双信号 / 模型自评置信度 / 引用真实性校验 |
| **结构化输出** | JSON Schema 约束模型输出,解析失败自动降级重试 |
| **引用溯源** | 每条引用可追溯到 chunk_id / 源文件 / 页码,幻觉引用会被过滤 |
| **本地语义向量** | BGE-M3 本地推理(1024 维),无需 embedding API,离线可跑 |
| **阈值标定** | 闸门阈值按检索模式分别网格搜索标定,附标定脚本 |
| **双层评测** | 检索层评测(不依赖 LLM)+ 端到端评测 + **编排层 A/B 对照**,三者互为参照 |
| **密钥防护** | pre-commit hook 扫描暂存区,真Key 直接拒绝提交 |

## 🔐 密钥安全

项目开源,API Key 存在 `.env` 里。除了 `.gitignore` 排除,还加了一层**提交期拦截**:

```bash
python scripts/install_hooks.py   # 一次性启用(相当于"装依赖"的一步)
```

启用后,任何 `git commit` 都会先扫描暂存区:

- 检测到真实密钥(`sk-` / `sk-sp-` / `AIza` / `ghp_` 等格式)→ **直接拒绝提交**
- `.env` / `credentials.json` 等敏感文件名 → **直接拒绝提交**
- 文档里的教学示例(`sk-your-key-here`)→ 正常放行,不会误报

### 实现方式(开源项目标准做法)

hook 文件放在 **`.githooks/pre-commit`** 而不是 `.git/hooks/`:

| 做法 | 别人 clone 后 | 换机器 | 评价 |
|---|---|---|---|
| `.git/hooks/` | ❌ 得不到 | ❌ 路径失效 | 只保护自己 |
| **`.githooks/` + `core.hooksPath`** | ✅ 得到 | ✅ 相对路径定位 | **保护所有 fork 者** |

```bash
git config core.hooksPath .githooks
```

hook 内部用 `git rev-parse --show-toplevel` 定位仓库根,不硬编码绝对路径 ——
所以在 `/Users/xxx/xxx` 或 `D:\projects\xxx` 下 clone 都正常工作。

> ⚠️ `core.hooksPath` 是**本地配置**,不随克隆传播(git 的设计),
> 所以使用者仍需跑一次上面那条命令。这是开源项目的通行做法,相当于装依赖。

> ⚠️ 已经被提交过的密钥,改文件名或加 gitignore 都没用,**必须去平台重置**。

## 技术栈

| 层 | 选型 |
|---|---|
| API | FastAPI · Pydantic v2 · httpx(async) |
| 检索 | **自研**混合检索 · BM25 · RRF 融合 · BGE-M3(sentence-transformers,1024 维) |
| Agent 编排 | **LangGraph**(StateGraph / 条件边 / 消息 reducer)· ReAct 循环;另保留自研轻量循环做 A/B |
| 工具协议 | **MCP**(Python SDK 2.x / stdio 传输)· 工具定义与 LLM function calling 共用一份 schema |
| 模型层 | DeepSeek V4(flash / pro 可切)· 思考模式可关 · 实测对比后选 flash 非思考 |
| 生成 | OpenAI 兼容协议(DeepSeek / 通义 / Ollama 可换)· JSON Schema 结构化输出 |
| 工程 | Git · pytest(139 用例 / pytest-asyncio)· 自研评测框架(端到端 / 检索层 / A-B)· 微基准压测 |
| Demo | **Streamlit**(可选依赖)· 直接复用 `answer_question`,不另写一套演示逻辑 |

> **"自研"和"用框架"并存,是刻意的分层**:检索层(BM25 + 向量 + RRF)是手写的,
> 因为那部分最能体现对召回机制的理解;编排层用 LangGraph,因为它解决的问题
> (状态机、条件边、断点续跑)不值得自己重造一遍。
> 两版编排跑同一套评测,对比数据见下方「编排层 A/B 对照」。

## 快速开始

> **Windows 用户**:`run.bat` 已经封装好正确的 Python 解释器,直接 `run index` / `run server` / `run eval` 即可。
> macOS / Linux 用户用下面的命令。

### 1. 安装

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

可选(本地语义向量后端,约 2.2GB 模型):

```bash
python -m pip install sentence-transformers modelscope
python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-m3', cache_dir='./models')"
```

### 2. 配置模型

编辑 `.env`:

```bash
# 对话模型(OpenAI 兼容协议,换服务商只改这三行)
LLM_API_KEY=你的key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-v4-flash

# 向量化后端:local_st = 本地 BGE-M3(真实语义,离线可用)
EMBEDDING_BACKEND=local_st
```

也可以用交互式脚本配置(带格式校验和连通性测试):

```bash
python scripts/setup_key.py
```

### 3. 准备文档

把资料放进 `data/` 目录(支持 `.md` / `.pdf` / `.txt`)。
仓库里已有一份示例 `data/sample_course.md` 和我整理的
`data/ai_app_dev_handbook.md`(约 7000 字,8 章),可直接跑通。

### 4. 构建索引

```bash
python -m scripts.build_index
```

### 5. 启动服务

```bash
python -m uvicorn app.main:app --reload --port 8000
```

访问 http://127.0.0.1:8000/docs 查看交互式 API 文档,可直接 `/ask` 提问。

### 6. 跑评测

```bash
# 端到端评测(需要 LLM Key)
python -m eval.run_eval --compare

# 检索层评测(不需要 LLM,217 条,分类报指标)
python -m eval.run_retrieval_eval --compare
python -m eval.run_retrieval_eval --compare --drop-unchecked   # 剔除自检未通过样本

# 重新生成检索评测集(LLM 出题,一次性,约 4 分钟;结果落盘后评测永久免费)
python -m eval.build_retrieval_dataset_v2

# 按检索模式标定闸门阈值
python -m eval.calibrate_per_mode

# 编排层 A/B 对照(LangGraph vs 自研轻量,需要 LLM Key)
python -m eval.run_agent_ab --limit 5    # 先跑 5 条验证链路
python -m eval.run_agent_ab              # 完整 40 条(约 9 分钟)

# 模型选型对比(3 组 × 40 条,约 7 分钟)
python -m eval.run_model_compare --limit 5   # 先验证链路
python -m eval.run_model_compare

# MCP Server 自检(走 stdio + JSON-RPC,和第三方客户端同一路径)
python -m app.mcp_client

# 向量扫描规模压测(纯 Python vs numpy,不需要 LLM)
python -m eval.bench_vector

# 交互 Demo(需先 pip install streamlit)
python -m streamlit run demo/streamlit_app.py
```

输出示例(端到端,新口径):

```
检索模式:hybrid   样本 40 条(库内 34 / 库外 6)
答案命中率    : 76.5%
拒答精确率    : 66.7%  (拒了的里面有多少该拒)
拒答召回率    : 100.0%  (= 1 - 幻觉率)
误拒率        : 8.8%  (库内题被误拒 —— 这是真实成本)
引用覆盖率    : 77.5%
幻觉率        : 0.0%  (越低越好)

题型            条数      命中率         误拒率         拒答召回
单跳事实题         21      71.4%       4.8%        —
多跳推理题         13      84.6%       15.4%       —
越界提问          3       —           —           100.0%
对抗诱导          3       —           —           100.0%
```

### 6. 启用真实模型(可选)

编辑 `.env` 填入 Key:

```bash
LLM_API_KEY=sk-xxx
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
EMBEDDING_API_KEY=sk-xxx
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_BACKEND=api
```

全部走 OpenAI 兼容协议,换服务商只改 base_url。阿里百炼有免费额度,适合学生。

## API

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 提问
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"死锁的四个必要条件是什么?"}'

# 切换检索模式(用于对照实验)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"快速排序复杂度","mode":"bm25"}'

# 走 Agent 决策链路(默认 LangGraph 主链路)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"向量检索和 BM25 分别有什么优劣?RRF 又为什么要融合两路?","mode":"agent"}'

# 切成自研轻量版做 A/B 对照
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"...","mode":"agent","agent_impl":"lightweight"}'
```

`mode="agent"` 的响应多一个 `agent_trace` 字段,记录每一步决策:

```json
{
  "agent_trace": {
    "impl": "langgraph",
    "route": "decompose",
    "sub_questions": ["向量检索的优劣", "BM25 的优劣", "RRF 的动机"],
    "rounds": 1,
    "steps": [
      {"round": 0, "action": "plan", "note": "decompose / 需要组合多处信息"},
      {"round": 0, "action": "presearch", "tool": "search_knowledge", "hits": 5},
      {"round": 1, "action": "converge", "note": "direct 首轮召回已打满 top_k=5"}
    ],
    "llm_calls": 2,
    "tool_calls": 3,
    "hit_cap": false
  }
}
```

## 架构

```
data/*.md|pdf|txt
      │
      ▼
 app/chunking.py    按结构切分(标题层级 / 页码),保留来源元数据
      │
      ▼
 app/embeddings.py  向量化(api 后端 或 本地 BGE-M3)
      │
      ▼
 app/retrieval.py   向量召回 + BM25 → RRF 融合 → Top-K
      │
      ▼
 ┌─────────────────── mode = agent ────────────────────┐
 │ app/agent/planner.py   复杂度判定 → direct / decompose │
 │ app/agent/graph.py     LangGraph:plan → agent ⇄ tools  │
 │ app/tools.py           检索 / 列章节 / 取片段原文       │
 │        ▲                          │                    │
 │        └── app/mcp_server.py  ◀───┘ 同一份工具实现      │
 │            (stdio / JSON-RPC,供外部 MCP 客户端直连)     │
 └──────────────────────────┬──────────────────────────┘
                            │ 只产出候选片段,不产出答案
      ▼
 app/pipeline.py    闸门一:关键词覆盖率 + 语义相似度 → 低于阈值直接拒答
      │
      ▼
 app/llm.py         JSON Schema 约束生成 → 解析失败自动重试 → 降级兜底
      │
      ▼
 app/pipeline.py    闸门二:模型置信度  闸门三:引用真实性校验
      │
      ▼
 AnswerResult(answer + citations + confidence + refused + agent_trace)
```

**Agent 层只负责"查什么",不负责"怎么答"** —— 它产出的是候选片段,
生成、闸门、引用校验全部回到 `_gate_and_generate()` 这个共用函数。
这样 Agent 写得再差,最多是检索得不好,不可能让原有三档模式的拒答判定失真。

## 四个设计决策(面试时讲这四个)

### 0. Agent 决策层为什么这么切?(新增)

Agent 只负责**查什么**,不负责**怎么答**。它跑完之后把候选片段交回
`_gate_and_generate()`,和 hybrid 档走同一个函数生成、闸门、引用校验。

这样切有三个好处:
- **不可能改坏原有指标** —— 三档模式的代码路径一行未动,Agent 出问题最多是"检索得不好"
- **闸门不存在实现漂移** —— 两条链路跑的是同一个函数,不是"复制了一份类似的逻辑"
- **能单独评估编排层的价值** —— A/B 对照里,效果差异只能来自编排,不掺杂生成层的变化

一个具体的坑:多跳题的候选片段是按**子问题**召回的,用原问题去算关键词覆盖率
会系统性偏低(实测某题 0.489 < 阈值 0.5 被误拒,而同题走 hybrid 单轮是能答的)。
所以 Agent 模式的覆盖率取「原问题与各子问题的最大值」,语义相似度仍只用原问题 ——
主题是否匹配不能被子问题替代。**这就是不做 A/B 会漏掉的那类问题。**

### 1. 为什么混合检索而不是只用向量?

向量检索擅长语义泛化("怎么防止数据丢失"能召回"事务回滚机制"),
但对专有名词、错误码、API 名的精确匹配是短板。BM25 补的就是这块。
两者分数不在同一量纲(余弦 vs BM25),所以用 RRF 融合而非加权求和 ——
RRF 只依赖排名,不需要归一化,更鲁棒。

实测数据:BM25 模式的引用覆盖率(75.0%)高于纯向量(58.3%),
说明精确匹配对引用溯源确实更有效。

### 2. 为什么需要关键词覆盖率这个额外信号?

开发中实测发现一个反直觉的问题:**RRF 融合得分无法区分"库内问题"和"库外问题"** ——
库内问题 top1 得分 0.0325,库外问题 0.0328,几乎没差别。因为 RRF 只保序不保绝对值。

所以引入第二个正交信号:把查询拆成关键词,看有多少能在候选片段里找到。
库内问题覆盖率 0.29-0.76,库外问题 0.09-0.19。区分度明确,拒答准确率从 0% 提到 100%。

### 3. 为什么要用结构化输出 + 引用校验?

自由文本输出有两个问题:一是没法稳定解析,二是模型可能引用不存在的来源。
用 JSON Schema 约束后,输出可解析;再校验每个 citation 的 chunk_id 是否真实存在于本次
检索结果中,把幻觉引用直接过滤掉。**没有这一层,系统看起来专业但实际上在编。**

## 项目结构

```
rag-qa-system/
├── app/
│   ├── config.py       配置(环境变量集中管理)
│   ├── schemas.py      Pydantic 模型(结构化输出契约 + Agent 轨迹)
│   ├── chunking.py     文档解析与结构化切分
│   ├── embeddings.py   向量化(api / local_st / local 三后端)
│   ├── retrieval.py    混合检索 + BM25 + RRF + 覆盖率计算 + numpy 矩阵加速
│   ├── tools.py        工具纯函数(Agent 与 MCP 共用同一份实现)
│   ├── mcp_server.py   MCP Server(stdio,薄封装三个工具)
│   ├── mcp_client.py   MCP 客户端(自检 / 演示,走标准 JSON-RPC)
│   ├── llm.py          LLM 调用 / 结构化输出 / tool calling 对话
│   ├── pipeline.py     主流程 + 三道闸门(三档模式与 agent 共用)
│   ├── agent/
│   │   ├── planner.py      复杂度判定(direct / decompose)+ 规则兜底
│   │   ├── graph.py        LangGraph 主链路(状态图 + 条件边)
│   │   ├── lightweight.py  自研轻量循环(A/B 对照版)
│   │   ├── state.py        图状态(TypedDict + 消息 reducer)
│   │   └── base.py         两版共用的提示词与预检索逻辑
│   └── main.py         FastAPI 入口
├── demo/
│   ├── streamlit_app.py   交互 Demo(提问 / 闸门信号 / 引用 / Agent 轨迹)
│   └── presenters.py      展示层纯函数(不依赖 streamlit,可单测)
├── docs/                README 用截图
├── eval/
│   ├── dataset.json           40 条评测集(32 库内 + 8 对抗)
│   ├── run_eval.py            端到端评测(真实 LLM 参与)
│   ├── run_retrieval_eval.py  检索层评测(不依赖 LLM,分类报指标)
│   ├── build_retrieval_dataset_v2.py  生成 217 条检索评测集(LLM 出题 + 自检)
│   ├── run_agent_ab.py        **编排层 A/B 对照**(LangGraph vs 自研)
│   ├── run_model_compare.py   **模型选型对比**(flash / pro / 关闭思考)
│   ├── bench_vector.py        **向量扫描规模压测**(纯 Python vs numpy)
│   ├── calibrate_thresholds.py 全局阈值标定
│   └── calibrate_per_mode.py  分模式阈值标定
├── tests/               单元测试(139 个)
│   ├── test_retrieval.py  检索层 + 并发安全回归
│   ├── test_llm.py        JSON 解析容错 + 引用校验
│   ├── test_chunking.py   切分逻辑
│   ├── test_pipeline.py   索引重建 + 缓存隔离
│   ├── test_agent.py      工具参数校验 / 决策分支 / 循环上限 / 两版一致性
│   ├── test_mcp.py        工具定义与 schema / 调用分发 / stdio 协议卫生
│   └── test_eval.py       拒答 precision/recall/误拒率的口径正确性
├── scripts/
│   ├── build_index.py     索引构建
│   ├── setup_key.py       API Key 配置(带连通性校验)
│   ├── guard_secrets.py   密钥扫描(提交期拦截)
│   └── install_hooks.py   启用版本化 git hooks
├── data/
│   └── ai_app_dev_handbook.md  自整理知识库
└── .env.example
```

## 🧪 测试

```bash
python -m pytest tests/ -v        # 139 个单元测试,约 9 秒(不含 MCP 端到端)
```

**测试重点不是"覆盖率",而是三类高价值场景:**

| 测试文件 | 覆盖内容 |
|---|---|
| `test_retrieval.py` | RRF 融合公式的数学正确性、重排规则、拒答闸门双信号、中英混合分词、numpy 与纯 Python 后端等价性 |
| `test_llm.py` | JSON 解析容错(模型常包 markdown 代码块)、幻觉引用过滤、降级模式不伪装答案 |
| `test_chunking.py` | 按标题层级切分、片段 ID 唯一性、元数据完整性 |
| `test_pipeline.py` | 索引强制重建、查询缓存跨后端隔离、分模式阈值差异 |
| `test_agent.py` | 工具参数校验(top_k 越界/空 query/编造 chunk_id)、决策分支、循环上限与收敛、两版行为一致性 |
| `test_mcp.py` | 工具定义与描述一致性、input schema 必填项、业务错误不改抛协议异常、stdout 不被日志污染 |
| `test_eval.py` | 拒答 precision / recall / 误拒率三个易混口径、分类汇总不漏样本、分母为 0 返回 None 而非 0% |
| `test_demo.py` | Demo 展示层:拒答归因覆盖每个已知闸门、闸门表格判定、轨迹一行一步、用量差分、结论级别(拒答不该一律标红) |

**并发安全回归测试**值得单说:

```python
async def request(vec):
    hits = r.search("q", vec, mode="hybrid")
    await asyncio.sleep(random.uniform(0, 0.01))   # 制造交错
    return r.relevance_score("q", hits, vec)
```

它模拟多个请求同时打进 `/ask` 端点。**修复前这个测试 50 轮里 50 轮复现"串味"** ——
请求 A 的语义闸门用上了请求 B 的查询向量,导致拒答判定错误。
单线程跑评测永远测不出来,只有并发场景才暴露。

## 已知局限(主动说出来的部分)

- **检索层是 O(n) 全量扫描**:虽然已改成 numpy 矩阵乘(60 条 0.04ms、5000 条 2.7ms),
  但复杂度仍是线性的;要到十万级片段才需要 FAISS / HNSW 这类近似最近邻索引。
  当前不引入是因为 ANN 会带来召回损失,而这个项目的闸门对召回很敏感 —— 不值得为不存在的规模买单
- 端到端评测仍是 40 条(每条都要调模型),指标存在 ±2.5% 的批次波动;
  检索层已扩到 217 条且是确定性的,两层规模不同是成本决定的,不是偏心
- 检索评测集的 `expected_chunk_ids` 由"关键词定位 + LLM 出题"自动标注,
  不是人工标注;8 条自检未通过的样本已标注出来,但自动标注本身的偏差仍在
- 关键词覆盖率与语义相关度的阈值是网格搜索标定的,只在本知识库上验证过,
  换文档集需要重新标定
- 模型对比只有 2 个可用模型(同网关下的 flash / pro),没有覆盖 Qwen / GLM / 本地开源模型;
  三组效果差异落在 3 条样本内,属于噪声,不构成"哪个模型更好"的结论
- Agent 的复杂度判定只在 40 条评测集上验证过;多跳拆解质量依赖模型,
  拆太窄时靠"回退原问题重试"兜底,不是每次都拆得好
- Demo 只在本机跑,没有公网部署:知识库是自有资料(不适合公开)、真实模型调用有成本、
  且 Demo 要展示的就是闸门与轨迹这些内部信号,公开链接反而更容易被刷
- 目前只支持单轮问答,没有多轮对话上下文与查询改写(query rewriting)
- PDF 解析未处理扫描件(需 OCR),复杂表格解析效果一般
- `local` 哈希向量后端只捕捉字面重叠,无语义能力,仅用于开发期跑通链路

## 待扩展

- MCP Server 走 SSE / Streamable HTTP 传输,支持远程多客户端共享一个索引进程
- 增加多轮对话与查询改写(query rewriting)
- 检索层引入 ANN 索引(FAISS / HNSW),支撑十万级片段
- Demo 的公网部署(需要先解决鉴权与调用限额,否则等于开放别人的 API key)
- 引入 Reranker 模型做精排

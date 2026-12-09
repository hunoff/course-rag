# CourseRAG · 基于 RAG 的课程资料问答系统

> 一个可离线运行的文档问答服务:混合检索 + 结构化输出 + 三道防幻觉闸门。
> 面向 2028 届 AI 应用开发实习岗位的面试作品。

---

## 📊 实测指标

**检索层评测**(不依赖 LLM,BGE-M3 真实语义向量,40 条样本):

| 模式 | Recall@5 | HitRate@1 | MRR | 拒答准确率 |
|---|---|---|---|---|
| vector | 94.1% | 85.3% | 0.883 | **100%** |
| bm25 | **97.1%** | **85.3%** | 0.892 | **100%** |
| **hybrid** | **97.1%** | **85.3%** | **0.912** | **100%** |

**端到端评测**(真实 DeepSeek v4-flash 生成):

| 模式 | 答案命中率 | 拒答准确率 | 引用覆盖率 | **幻觉率** |
|---|---|---|---|---|
| vector | 73.5% | **100%** | 75.0% | **0%** |
| bm25 | **82.4%** | **100%** | **80.0%** | **0%** |
| hybrid | 76.5% | **100%** | 75.0% | **0%** |

> **关于数字的稳定性**:检索层指标(Recall@5 / MRR)是**确定性**的,重跑必然一致 ——
> 上表每个数字都能用 `run.bat retrieval` 复现。
>
> 端到端指标受 LLM 生成影响,存在**批次级波动**(单次运行约 ±2.5%,即 1 条样本;
> 引用覆盖率波动更大,75%~82.5%)。连续三次完整评测的观察:
>
> | 指标 | 三次运行结果 | 稳定性 |
> |---|---|---|
> | 拒答准确率 | 100% / 100% / 100% | ✅ 稳定 |
> | 幻觉率 | 0% / 0% / 0% | ✅ 稳定 |
> | 答案命中率 | vector 76.5→73.5→73.5,bm25 82.4→82.4→82.4 | ⚠️ 轻微波动 |
> | 引用覆盖率 | 75.0%~82.5% | ⚠️ 波动较明显 |
>
> **这也是我坚持做检索层评测的原因**:端到端数字会漂,检索层不会。
> 面试被追问指标时,给出检索层的确定性数据 + 端到端的多次验证结论,
> 比只报一个端到端数字更可信。

> **一个反直觉的发现**:混合检索的召回质量最高(MRR 0.912),但端到端答案命中率
> 反而低于纯 BM25(76.5% vs 82.4%)。原因是 BM25 在技术术语场景召回的片段更"干净",
> 而混合检索会带进语义沾边但词面相关的片段,干扰了生成。
> **这让我意识到:检索指标好 ≠ 端到端好,必须端到端验证。**

完整评测数据见 `eval/results.json` 与 `eval/retrieval_results.json`,
调试全过程见 [`DEBUGGING_NOTES.md`](./DEBUGGING_NOTES.md)。

---

## 🔍 这个项目最值得看的部分

不是功能,是**调试过程**。开发中定位并修复了四个真实缺陷,全部是跑评测跑出来的:

| # | 缺陷 | 症状 | 修复 |
|---|---|---|---|
| 1 | RRF 误用分数当排名 | 两路排序被拉平成同一结果,混合检索失效但**不报错** | 统一为排名输入 |
| 2 | RRF 下两路首位互相抬轿 | 单路精确命中被挤下去,混合不如纯 BM25 | 命中路数提为第一排序键(55.9%→67.6%) |
| 3 | 关键词覆盖率做相关性判断失效 | 库外题覆盖率高达 0.469(词出现了但不是文档主题) | 换成语义相似度作为主信号 |
| 4 | 双信号阈值全局统一 | hybrid 拒答率仅 50%,三档表现参差 | 按检索模式分别标定(幻觉率 50%→0%) |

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
| **三道防幻觉闸门** | 关键词覆盖率 + 语义相似度双信号 / 模型自评置信度 / 引用真实性校验 |
| **结构化输出** | JSON Schema 约束模型输出,解析失败自动降级重试 |
| **引用溯源** | 每条引用可追溯到 chunk_id / 源文件 / 页码,幻觉引用会被过滤 |
| **本地语义向量** | BGE-M3 本地推理(1024 维),无需 embedding API,离线可跑 |
| **阈值标定** | 闸门阈值按检索模式分别网格搜索标定,附标定脚本 |
| **双层评测** | 检索层评测(不依赖 LLM)+ 端到端评测,两者互为对照 |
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
| 检索 | 自研混合检索 · BM25 · RRF 融合 · BGE-M3(sentence-transformers,1024 维) |
| 生成 | OpenAI 兼容协议(DeepSeek / 通义 / Ollama 可换)· JSON Schema 结构化输出 |
| 工程 | Git · GitHub Actions · pytest · k6 压测 |

> **没装 LangChain 是刻意的** —— 手写全链路是为了理解每个组件的取舍,
> 面试时能说清"为什么这么设计"而不是"框架这么用的"。详见 `DEBUGGING_NOTES.md`。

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

# 检索层评测(不需要 LLM)
python -m eval.run_retrieval_eval --compare

# 按检索模式标定闸门阈值
python -m eval.calibrate_per_mode
```

输出三种检索方式的对比表:

```
模式          答案命中率         拒答准确率         引用覆盖率         幻觉率
vector      76.5%         100.0%        77.5%         0.0%
bm25        82.4%         100.0%        80.0%         0.0%
hybrid      76.5%         100.0%        77.5%         0.0%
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
```

## 架构

```
data/*.md|pdf|txt
      │
      ▼
 app/chunking.py    按结构切分(标题层级 / 页码),保留来源元数据
      │
      ▼
 app/embeddings.py  向量化(api 后端 或 本地哈希后端)
      │
      ▼
 app/retrieval.py   向量召回 + BM25 → RRF 融合 → Top-K
      │
      ▼
 app/pipeline.py    闸门一:关键词覆盖率 → 低于阈值直接拒答
      │
      ▼
 app/llm.py         JSON Schema 约束生成 → 解析失败自动重试 → 降级兜底
      │
      ▼
 app/pipeline.py    闸门二:模型置信度  闸门三:引用真实性校验
      │
      ▼
 AnswerResult(answer + citations + confidence + refused)
```

## 三个设计决策(面试时讲这三个)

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
│   ├── schemas.py      Pydantic 模型(结构化输出契约)
│   ├── chunking.py     文档解析与结构化切分
│   ├── embeddings.py   向量化(api / local_st / local 三后端)
│   ├── retrieval.py    混合检索 + BM25 + RRF + 覆盖率计算
│   ├── llm.py          LLM 调用与结构化输出解析
│   ├── pipeline.py     主流程 + 三道闸门
│   └── main.py         FastAPI 入口
├── eval/
│   ├── dataset.json           40 条评测集(32 库内 + 8 对抗)
│   ├── run_eval.py            端到端评测(真实 LLM 参与)
│   ├── run_retrieval_eval.py  检索层评测(不依赖 LLM)
│   ├── calibrate_thresholds.py 全局阈值标定
│   └── calibrate_per_mode.py  分模式阈值标定
├── tests/               单元测试(58 个)
│   ├── test_retrieval.py  检索层 + 并发安全回归
│   ├── test_llm.py        JSON 解析容错 + 引用校验
│   ├── test_chunking.py   切分逻辑
│   └── test_pipeline.py   索引重建 + 缓存隔离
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
python -m pytest tests/ -v        # 58 个单元测试,约 4 秒
```

**测试重点不是"覆盖率",而是三类高价值场景:**

| 测试文件 | 覆盖内容 |
|---|---|
| `test_retrieval.py` | RRF 融合公式的数学正确性、重排规则、拒答闸门双信号、中英混合分词 |
| `test_llm.py` | JSON 解析容错(模型常包 markdown 代码块)、幻觉引用过滤、降级模式不伪装答案 |
| `test_chunking.py` | 按标题层级切分、片段 ID 唯一性、元数据完整性 |
| `test_pipeline.py` | 索引强制重建、查询缓存跨后端隔离、分模式阈值差异 |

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

- **检索层是 O(n) 全量扫描**:1024 维余弦相似度逐个算,当前 60 个片段约 11ms 够用;
  若扩到万级需要 FAISS 或矩阵化(numpy 已在依赖里,目前只用于少量计算)
- 评测集 40 条,样本量仍偏小,指标置信区间较宽
- 关键词覆盖率与语义相关度的阈值是网格搜索标定的,只在本知识库上验证过,
  换文档集需要重新标定
- 目前只支持单轮问答,没有多轮对话上下文与查询改写(query rewriting)
- PDF 解析未处理扫描件(需 OCR),复杂表格解析效果一般
- `local` 哈希向量后端只捕捉字面重叠,无语义能力,仅用于开发期跑通链路

## 待扩展

- 接入 LangChain / LangGraph 重写一版,做"手写 vs 框架"的对比
- 增加多轮对话与查询改写(query rewriting)
- 检索层向量化(FAISS / numpy 矩阵乘法),支撑更大规模知识库
- 引入 Reranker 模型做精排
- 评测集扩到 50+ 条,做阈值敏感性分析

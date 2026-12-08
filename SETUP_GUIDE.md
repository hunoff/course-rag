# Setup Guide · 环境说明与常用命令

## ⚠️ 本机有 3 个 Python,只能用 `envs/default`

实测结果(2026-12-07):

| 解释器 | fastapi / httpx / pydantic | sentence-transformers | modelscope | pymupdf | 可用 |
|---|---|---|---|---|---|
| **`envs/default`** | ✅ | ✅ | ✅ | ✅ | ⭐ **用这个** |
| `AppData/Local/Programs/Python/Python313` | ❌ | ❌ | ❌ | ❌ | ❌ |
| `versions/3.13.12` | ❌ | ✅ | ✅ | ✅ | ❌ |

**如果报 `ModuleNotFoundError`,就是用错解释器了。**

---

## 设置别名(Git Bash)

写进 `~/.bashrc`,以后直接用 `py`:

```bash
alias py="/c/Users/10427/.workbuddy/binaries/python/envs/default/Scripts/python"
```

或者每次直接写全路径。

### Windows CMD
```cmd
set PY=C:\Users\10427\.workbuddy\binaries\python\envs\default\Scripts\python.exe
```

### PowerShell
```powershell
$env:PY = "C:\Users\10427\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
```

---

## 常用命令速查

### 进入项目
```bash
cd C:\Users\10427\WorkBuddy\2026-12-02-11-23-27\rag-qa-system
```

### 配置 DeepSeek Key
```bash
py scripts/setup_key.py            # 交互式填写 + 连通性测试
py scripts/setup_key.py --check    # 只检查当前状态
```

### 构建索引
```bash
py -m scripts.build_index
```
> 换向量后端后必须重建。代码会自动检测 `meta.json` 里的后端/模型变化并重建。

### 评测
```bash
py -m eval.run_eval --compare                    # 端到端三模式(需要 Key)
py -m eval.run_retrieval_eval --compare          # 检索层三模式(不需要 Key)
py -m eval.calibrate_per_mode                    # 按模式标定闸门阈值
py -m eval.build_retrieval_dataset               # 生成检索评测集
```

### 切换向量后端对比
```bash
py -m eval.run_eval --compare --backend local      # 哈希向量
py -m eval.run_eval --compare --backend local_st   # 本地 BGE-M3
py -m eval.run_eval --compare --backend api        # 远程 API
```

### 启动服务
```bash
py -m uvicorn app.main:app --reload --port 8000
```
打开 http://127.0.0.1:8000/docs

---

## 目录结构

```
rag-qa-system/
├── app/
│   ├── config.py       分层配置(环境变量 > .env > 默认值)
│   ├── schemas.py      Pydantic 模型
│   ├── chunking.py     结构化切分
│   ├── embeddings.py   三档向量后端(local / local_st / api)
│   ├── retrieval.py    混合检索 + BM25 + RRF + 双信号
│   ├── llm.py          LLM 调用与结构化输出
│   ├── pipeline.py     主流程 + 三道闸门
│   └── main.py         FastAPI
├── eval/
│   ├── dataset.json              端到端评测集(40 条)
│   ├── retrieval_dataset.json    检索评测集(自动生成)
│   ├── run_eval.py               端到端评测
│   ├── run_retrieval_eval.py     检索层评测
│   ├── build_retrieval_dataset.py
│   ├── calibrate_thresholds.py
│   ├── calibrate_per_mode.py
│   └── results.json / retrieval_results.json / per_mode_thresholds.json
├── scripts/
│   ├── build_index.py
│   └── setup_key.py
├── data/
│   └── ai_app_dev_handbook.md    知识库语料
├── models/                        BGE-M3 缓存(4.3G,已 gitignore)
├── .index/                        索引缓存(已 gitignore)
├── .env                           你的 Key(已 gitignore)
├── .env.example                   配置模板
└── README.md
```

---

## 常见问题

### `.env` 写不进去(Permission denied)
用脚本:`py scripts/setup_key.py`,它用原子替换绕过锁定。
或者用 `mv .env.new .env` 手动替换。

### 模型要重新下载
`local_st` 后端会在 `models/` 下缓存。如果换了解释器,modelscope 缓存路径可能不同,
会重新下一份(约 5 秒,不影响使用)。

### 索引维度不匹配
换 embedding 模型后维度会变(哈希 512 → BGE-M3 1024)。
代码会自动检测并重建索引,也可以手动:
```bash
rm -rf .index && py -m scripts.build_index
```

### 首次运行很慢
BGE-M3 模型加载约 60-100 秒(从磁盘读 2.2GB)。进程内单例,只加载一次。

### 评测跑得慢
端到端评测 40 条 × 3 模式 = 120 次 LLM 调用。DeepSeek 大约 3-5 分钟。
本地 BGE-M3 的向量计算有 LRU 缓存,不是瓶颈。

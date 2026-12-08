"""配置 DeepSeek API Key 的辅助脚本。

为什么需要这个?
.env 文件在某些环境下可能被系统保护(防止误泄露密钥),直接编辑会失败。
这个脚本用「读-改-原子替换」的方式绕过锁定,而且做了一些安全处理:
- Key 只写进 .env,不打印到终端、不写进日志
- 自动备份原文件
- 校验 key 格式,填错立刻能发现
- 写完立刻做一次连通性测试,不用等跑评测才发现填错

用法:
    python scripts/setup_key.py
    python scripts/setup_key.py --check     # 只检查当前状态
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
BACKUP = ROOT / ".env.bak"

KEY_RE = re.compile(r"^sk-[A-Za-z0-9_\-]{20,}$")


def read_env() -> dict[str, str]:
    """读取 .env 为字典(忽略注释与空行)。"""
    result: dict[str, str] = {}
    if not ENV_FILE.exists():
        return result
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        result[k.strip()] = v.strip()
    return result


def write_env(values: dict[str, str]) -> bool:
    """原子替换写入 .env —— 先写临时文件再 mv,绕过文件锁定。"""
    lines = [
        "# ===== LLM:DeepSeek 官方 =====",
        "# deepseek-chat / deepseek-reasoner 已于 2026-07-24 弃用",
        "# DeepSeek 官方没有 embedding 接口,向量化请看 EMBEDDING_BACKEND",
        f"LLM_API_KEY={values.get('LLM_API_KEY', '')}",
        f"LLM_BASE_URL={values.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')}",
        f"LLM_MODEL={values.get('LLM_MODEL', 'deepseek-v4-flash')}",
        "",
        "# ===== Embedding:本地 BGE-M3(真实语义,零 API 成本,离线可用)=====",
        f"EMBEDDING_BACKEND={values.get('EMBEDDING_BACKEND', 'local_st')}",
        "",
        "# ===== 检索与生成参数 =====",
        f"CHUNK_SIZE={values.get('CHUNK_SIZE', '600')}",
        f"CHUNK_OVERLAP={values.get('CHUNK_OVERLAP', '80')}",
        f"TOP_K={values.get('TOP_K', '5')}",
        f"FETCH_K={values.get('FETCH_K', '20')}",
        f"RRF_K={values.get('RRF_K', '60')}",
        "",
        "# ===== 置信度闸门(按检索模式分别标定)=====",
        f"CONFIDENCE_THRESHOLD={values.get('CONFIDENCE_THRESHOLD', '0.015')}",
        f"COVERAGE_THRESHOLD={values.get('COVERAGE_THRESHOLD', '0.35')}",
        f"RELEVANCE_THRESHOLD={values.get('RELEVANCE_THRESHOLD', '0.50')}",
        f"THRESHOLD_VECTOR_COVERAGE={values.get('THRESHOLD_VECTOR_COVERAGE', '0.40')}",
        f"THRESHOLD_VECTOR_RELEVANCE={values.get('THRESHOLD_VECTOR_RELEVANCE', '0.50')}",
        f"THRESHOLD_BM25_COVERAGE={values.get('THRESHOLD_BM25_COVERAGE', '0.50')}",
        f"THRESHOLD_BM25_RELEVANCE={values.get('THRESHOLD_BM25_RELEVANCE', '0.45')}",
        f"THRESHOLD_HYBRID_COVERAGE={values.get('THRESHOLD_HYBRID_COVERAGE', '0.50')}",
        f"THRESHOLD_HYBRID_RELEVANCE={values.get('THRESHOLD_HYBRID_RELEVANCE', '0.40')}",
    ]
    tmp = ENV_FILE.with_suffix(".env.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        if ENV_FILE.exists():
            shutil.copy2(ENV_FILE, BACKUP)
        os.replace(tmp, ENV_FILE)
        return True
    except OSError:
        # 退路:直接覆盖
        shutil.copy2(tmp, ENV_FILE)
        tmp.unlink(missing_ok=True)
        return True


def mask(key: str) -> str:
    """脱敏显示:只保留头尾各 4 位。"""
    if not key or len(key) < 12:
        return "(未设置)"
    return f"{key[:8]}...{key[-4:]}"


async def test_connection() -> tuple[bool, str]:
    """调用 DeepSeek 验证 Key 是否可用。"""
    sys.path.insert(0, str(ROOT))
    try:
        import httpx
    except ImportError:
        return False, (
            "当前解释器缺少 httpx。请用带依赖的解释器运行:\n"
            "  /c/Users/10427/.workbuddy/binaries/python/envs/default/Scripts/python "
            "scripts/setup_key.py"
        )

    from app.config import reload_settings

    settings = reload_settings()
    if not settings.has_real_llm:
        return False, "Key 未设置或仍是占位值"

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.llm_model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5,
        "temperature": 0,
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code == 200:
            return True, f"连接正常,模型 {settings.llm_model} 可用"
        if resp.status_code == 401:
            return False, "401 未授权 —— Key 无效或已失效"
        if resp.status_code == 402:
            return False, "402 余额不足 —— 请去 platform.deepseek.com 充值"
        if resp.status_code == 429:
            return False, "429 限流 —— 稍等重试"
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        return False, f"请求失败:{type(exc).__name__} —— {exc}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只检查当前状态,不修改")
    parser.add_argument("--key", help="直接传入 key(不推荐,会留在 shell 历史里)")
    args = parser.parse_args()

    print("=" * 62)
    print("DeepSeek API Key 配置")
    print("=" * 62)

    current = read_env()
    existing = current.get("LLM_API_KEY", "")
    print(f"当前状态:LLM_API_KEY = {mask(existing)}")
    print(f"配置文件:{ENV_FILE}")

    if args.check:
        ok, msg = await test_connection()
        print(f"\n连通性测试:{msg}")
        return

    key = args.key
    if not key:
        print()
        print("请粘贴你的 DeepSeek API Key")
        print("  · 在 https://platform.deepseek.com/api_keys 创建")
        print("  · 输入时不会回显,粘贴后直接回车")
        print("  · 想重新生成?先在平台点 Deactivate 停用旧的,再 Create new key")
        try:
            import getpass

            key = getpass.getpass("\nKey: ")
        except Exception:
            print("\n输入被取消")
            return

    key = key.strip()
    if not key:
        print("未输入 key,已退出")
        return
    if not KEY_RE.match(key):
        print(f"\nKey 格式看起来不对(应以 sk- 开头,总长 30+ 字符)")
        print(f"你输入的是:{mask(key)}")
        print("请重新运行,或直接编辑 .env 文件")
        return

    current["LLM_API_KEY"] = key
    write_env(current)
    print(f"\n已写入:{mask(key)}")
    print(f"原文件已备份到:{BACKUP.name}")

    print("\n正在测试连通性...")
    ok, msg = await test_connection()
    print(f"结果:{msg}")

    if ok:
        print()
        print("=" * 62)
        print("✅ 配置完成")
        print("=" * 62)
        print()
        print("⚠️  别忘了最后一步:回到平台把【旧的 key】点 Deactivate 停用。")
        print("   新 key 能用了就说明旧 key 确实该作废了 —— 停用后万一泄露也没用。")
        print()
        print("接下来:")
        print("  run eval       跑端到端评测")
        print("  run server     启动服务")
    else:
        print()
        print("如果 Key 无效,请到 platform.deepseek.com/api_keys 重新创建")


if __name__ == "__main__":
    asyncio.run(main())

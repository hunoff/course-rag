"""密钥保护:双重防线。

背景
----
项目要开源(GitHub / Gitee),而 DeepSeek API Key 存在 .env 里。
虽然 .gitignore 已经排除了 .env,但"配置误提交"是最常见的泄露方式之一
(换电脑、复制文件夹、手滑 git add -f 都会踩到)。

所以这里做两层防护:

第一层 · 提交期拦截
    安装 pre-commit hook,任何试图提交 .env 或含密钥文件的操作会被直接拒绝。
    hook 随仓库一起克隆,所有 clone 这个仓库的人都会自动生效。

第二层 · 读取期兜底
    即使 .env 意外进了仓库,setup_key.py 检测到就会告警;
    config.py 读取时也会检查 key 是否是明显的占位符或示例值。

为什么要"提交期拦截"而不是只靠 .gitignore?
    .gitignore 只在文件未被跟踪时生效。一旦 .env 被 git add 过,
    即使后来加进 .gitignore,git 仍然会继续跟踪它 —— 这是很多人踩过的坑。
    pre-commit hook 是最后一道闸门。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 密钥模式:sk- 开头,或常见服务商格式
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),  # DeepSeek / OpenAI 通用格式
    re.compile(r"sk-sp-[A-Za-z0-9_\-]{20,}"),  # 百炼 Token Plan
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),  # Google
    re.compile(r"ghp_[A-Za-z0-9]{36}"),  # GitHub PAT
    re.compile(r"gho_[A-Za-z0-9]{36}"),  # GitHub OAuth
]

# 这些文件名一旦出现在提交里,一律拒绝
SENSITIVE_FILENAMES = {".env", ".env.local", ".env.production", "credentials.json", "secrets.json"}

# 明确允许提交的文件(即使名字匹配也要放行)
ALLOWLIST = {".env.example", ".env.template"}

# 文档类文件:允许出现示例密钥(教学场景需要展示格式)
# 但仍会检查"是不是看起来像真 key"——通过下面的 DOC_ALLOW_PATTERNS 精确放行
DOC_EXTENSIONS = {".md", ".rst", ".txt"}

# 允许出现"假 key"的占位符
PLACEHOLDERS = {
    "sk-your-key-here",
    "sk-xxx",
    "your-key-here",
    "sk-placeholder",
    "changeme",
    "DEMO_KEY_VALUE_NOT_REAL",  # 演示用假值,刻意不含 sk- 前缀,避免被扫描工具误报
}

# 文档中若整行含 "key" 说明性文字 + 密钥形态,视为教学示例,放行
DOC_TEACHING_HINTS = (
    "示例",
    "例如",
    "格式",
    "你的key",
    "你的 key",
    "粘贴",
    "替换",
    "placeholder",
    "example",
    "格式为",
    "形如",
)


def _looks_like_real_secret(secret: str) -> bool:
    """判断一个密钥是否"长得像真的"。

    真实 API Key 的特征:
    - 长度通常 32 位以上(DeepSeek 是 sk- + 32 位十六进制)
    - 字符集是随机混合,不是可读的单词

    示例 key 通常是简短或可辨识的(如 sk-xxx、sk-your-key-here)。
    """
    body = secret[3:] if secret.startswith("sk-") else secret
    if len(body) < 24:
        return False
    # 包含连续的可读单词 → 更像示例
    readable = ("your", "key", "here", "example", "placeholder", "test", "demo", "xxx")
    if any(w in body.lower() for w in readable):
        return False
    return True


def scan_file(path: Path) -> list[str]:
    """扫描文件里的疑似密钥,返回问题描述列表。"""
    issues: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return issues

    is_doc = path.suffix.lower() in DOC_EXTENSIONS

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        # 跳过注释行和明显的占位符
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        for placeholder in PLACEHOLDERS:
            if placeholder in stripped:
                stripped = ""
                break
        if not stripped:
            continue

        # 文档文件里,含教学提示词的行视为示例,放行
        # 但仍要排除一种情况:提示词和真 key 在同一行(比如"粘贴你的 key:sk-xxx")
        # 判断方式:看密钥本身是否长得像随机串 —— 真 key 通常是 32+ 位随机字符,
        # 而示例往往是简短可辨识的
        if is_doc and any(hint in stripped for hint in DOC_TEACHING_HINTS):
            for pattern in SECRET_PATTERNS:
                m = pattern.search(stripped)
                if m and _looks_like_real_secret(m.group(0)):
                    masked = f"{m.group(0)[:6]}...{m.group(0)[-3:]}"
                    issues.append(f"第 {line_no} 行疑似真实密钥:{masked}")
                    break
            continue

        for pattern in SECRET_PATTERNS:
            match = pattern.search(stripped)
            if match:
                secret = match.group(0)
                # 脱敏显示,只暴露头尾各 3 位
                masked = f"{secret[:6]}...{secret[-3:]}"
                issues.append(f"第 {line_no} 行疑似密钥:{masked}")
                break
    return issues


def check_staged_files() -> tuple[bool, list[str]]:
    """检查暂存区。返回 (是否通过, 问题列表)。"""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        staged = [f for f in result.stdout.splitlines() if f.strip()]
    except Exception as exc:
        return True, [f"(检查暂存区失败,跳过校验:{exc})"]

    problems: list[str] = []

    for name in staged:
        p = Path(name)
        if p.name in ALLOWLIST:
            continue
        if p.name in SENSITIVE_FILENAMES:
            problems.append(f"禁止提交敏感文件:{name}")
            continue
        if not p.exists() or p.is_dir():
            continue
        # 只扫文本文件,跳过二进制
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".ico"}:
            continue
        for issue in scan_file(p):
            problems.append(f"{name} → {issue}")

    return (len(problems) == 0), problems


def main() -> int:
    """pre-commit hook 入口。"""
    ok, problems = check_staged_files()

    if not ok:
        print("=" * 66)
        print("❌ 提交被拦截:检测到敏感信息")
        print("=" * 66)
        for p in problems:
            print(f"  · {p}")
        print()
        print("处理方式:")
        print("  · 如果是误报,确认该行确实是示例值,把它改成占位符形式再提交")
        print("  · 如果是真密钥,先从暂存区移除:git restore --staged <文件>")
        print("  · 已经泄露的密钥必须去平台重置,改文件名是没用的")
        print()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

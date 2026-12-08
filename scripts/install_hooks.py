"""安装 pre-commit 密钥防护 hook。

用法:
    python scripts/install_hooks.py

作用:
    在 .git/hooks/pre-commit 写入一个调用脚本,任何 git commit 都会先做密钥扫描。
    检测到真密钥时直接拒绝提交。

    这个 hook 文件会随仓库一起克隆 —— 所有 clone 你仓库的人都会自动获得这层保护,
    这也是"开源项目"的正确做法:保护的不只是自己,也包括后来 fork 的人。
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = ROOT / ".git" / "hooks"
HOOK_FILE = HOOKS_DIR / "pre-commit"

HOOK_CONTENT = """#!/bin/sh
# CourseRAG 密钥防护 pre-commit hook
# 由 scripts/install_hooks.py 生成,请勿手动修改
#
# 作用:提交前扫描暂存区,发现真实 API Key 就拒绝提交。
# 退出码非 0 会中止 git commit。

exec "{python}" "{guard}" "$@"
"""


def main() -> int:
    if not (ROOT / ".git").exists():
        print("[跳过] 不是 git 仓库(或用了 worktree),未安装 hook")
        return 0

    HOOKS_DIR.mkdir(parents=True, exist_ok=True)

    # 找当前解释器,保证 hook 里用的是同一个
    python = sys.executable.replace("\\", "/")

    content = HOOK_CONTENT.format(python=python, guard=str(ROOT / "scripts" / "guard_secrets.py"))

    # 已有 hook 就备份,不覆盖别人的东西
    if HOOK_FILE.exists():
        backup = HOOK_FILE.with_suffix(".bak")
        try:
            original = HOOK_FILE.read_text(encoding="utf-8")
            if "guard_secrets" in original:
                print(f"[OK] hook 已存在: {HOOK_FILE}")
                return 0
            HOOK_FILE.write_text(original, encoding="utf-8")
            print(f"[备份] 原有 hook 已备份到 {backup.name}")
        except OSError:
            pass

    HOOK_FILE.write_text(content, encoding="utf-8")

    # 加可执行权限(Windows 上 git 用的是 git bash,权限位仍会被记录)
    try:
        HOOK_FILE.chmod(HOOK_FILE.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    except OSError:
        pass

    print(f"[OK] pre-commit 密钥防护 hook 已安装:{HOOK_FILE}")
    print()
    print("自测方法(会构造一个假的 key 形态,验证拦截生效):")
    print('  python scripts/guard_secrets.py    # 扫描当前暂存区')
    print('  git add <某个含密钥的文件> && git commit   # 会被拦截')
    return 0


if __name__ == "__main__":
    sys.exit(main())

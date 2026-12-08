"""启用版本化的 git hooks(密钥防护)。

用法:
    python scripts/install_hooks.py
    python scripts/install_hooks.py --check    # 只检查状态

背景
----
git 的 hook 默认放在 .git/hooks/,这个目录**不会被提交**,所以别人 clone 你的仓库
不会自动获得任何 hook 保护。

标准解法是把 hook 放在仓库里的 .githooks/ 目录(纳入版本管理),
再用 `git config core.hooksPath .githooks` 让 git 去那里找。

这样:
  - hook 文件随仓库一起克隆
  - 所有 fork 你的人 clone 后跑一次这个脚本(或按 README 说明操作)就自动受保护
  - hook 内容用相对路径定位,换机器 clone 也生效

为什么还需要"跑一次脚本"?
    `core.hooksPath` 是**本地仓库配置**,不随克隆传播 —— 这是 git 的设计。
    所以仍然需要一次本地启用动作。
    但对开源项目来说,把这一步写进 README 的 Quick Start 是标准做法,
    相当于"安装依赖"的一步。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = ROOT / ".githooks"
HOOK_FILE = HOOKS_DIR / "pre-commit"


def run_git(*args: str) -> tuple[int, str]:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30
    )
    return result.returncode, (result.stdout + result.stderr).strip()


def check() -> bool:
    """检查是否已启用。返回是否处于启用状态。"""
    code, out = run_git("config", "--get", "core.hooksPath")
    enabled = code == 0 and out.strip() == ".githooks"
    hook_exists = HOOK_FILE.exists()

    print(f"core.hooksPath : {out.strip() if code == 0 else '(未设置)'}")
    print(f"hook 文件      : {HOOK_FILE} {'✅' if hook_exists else '❌ 缺失'}")
    print(f"状态          : {'✅ 已启用' if enabled and hook_exists else '❌ 未启用'}")

    if not enabled:
        print()
        print("启用命令:python scripts/install_hooks.py")
    return enabled and hook_exists


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只检查状态")
    args = parser.parse_args()

    if args.check:
        check()
        return 0

    if not (ROOT / ".git").exists():
        print("[跳过] 不是 git 仓库")
        return 0

    if not HOOK_FILE.exists():
        print(f"[错误] hook 文件不存在:{HOOK_FILE}")
        return 1

    code, out = run_git("config", "core.hooksPath", ".githooks")
    if code != 0:
        print(f"[错误] 设置 core.hooksPath 失败:{out}")
        return 1

    # 确保 hook 有可执行权限(git bash 会检查)
    try:
        import stat

        HOOK_FILE.chmod(HOOK_FILE.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass

    print("=" * 62)
    print("✅ 版本化 git hooks 已启用")
    print("=" * 62)
    print()
    print(f"  core.hooksPath → .githooks")
    print(f"  hook 文件     → {HOOK_FILE.relative_to(ROOT)}")
    print()
    print("效果:任何 git commit 都会先扫描暂存区,发现真实 API Key 直接拒绝。")
    print()
    print("验证方式:")
    print("  1) 正常提交 —— 应该成功")
    print("  2) 提交一个含密钥的文件 —— 应该被拦截")
    print()
    print("检查状态:python scripts/install_hooks.py --check")
    return 0


if __name__ == "__main__":
    sys.exit(main())

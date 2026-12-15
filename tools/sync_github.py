"""sync_github.py - 一键把本项目同步到 GitHub（走 REST API，绕开被阻断的 git 协议）

用法（推荐双击同目录的 `同步到GitHub.cmd`）：
    python tools/sync_github.py                # 同步（缺 token 会提示输入并保存）
    python tools/sync_github.py --dry-run       # 只看会改哪些文件，不提交
    python tools/sync_github.py -m "说明"       # 自定义提交说明
    python tools/sync_github.py --init-token    # 只更新 token

为什么不用 git push：本机到 github.com 的 git 协议会被网络阻断（300s 超时），
而 api.github.com 正常。本脚本用 Git Data API：算本地 blob SHA → 只传变化文件 → 建树 → 提交 → 更新分支。

Token 存放：`.secrets/github_token`（已在 .gitignore，不会进仓库；随时可在 GitHub 设置里撤销）
          同时会写入 Windows 用户级环境变量 `GH_PAT`（仅当前用户，不回显明文；重开终端/IDE 后生效）
读取顺序：环境变量 `GH_PAT` → `.secrets/github_token`。
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

API = "https://api.github.com"
CURL = r"C:\Windows\System32\curl.exe"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRETS_DIR = os.path.join(ROOT, ".secrets")
TOKEN_FILE = os.path.join(SECRETS_DIR, "github_token")
GH_PAT_ENV = "GH_PAT"
DEFAULT_REPO = "xiaoxinlxx/maple"


class TokenAuthError(RuntimeError):
    """明确的 token 鉴权失效（Bad credentials / 401 / Requires authentication）。

    只有这种错误才允许触发"重新输入 token"；网络/超时一律视为 `NetworkError`，
    绝不能把有效 token 当失效清掉（C-369）。
    """


class NetworkError(RuntimeError):
    """网络/超时/连接失败 —— 与 token 是否有效无关，不可据此清空或重输 token。"""


def _find_git() -> str:
    """定位 git.exe：环境变量 → PATH → 官方安装路径 → WorkBuddy 内置 PortableGit。

    C-275：迁移到新机后 `C:\\Program Files\\Git` 并不存在（git 来自 IDE 自带的
    PortableGit），写死路径会让同步直接 `WinError 2`。
    """
    env = os.environ.get("GIT_EXE")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("git")
    if found:
        return found
    candidates = [
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files (x86)\Git\cmd\git.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Git", "cmd", "git.exe"),
    ]
    for base in (
        r"D:\Program Files\WorkBuddy\versions",
        r"C:\Program Files\WorkBuddy\versions",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "WorkBuddy", "versions"),
    ):
        try:
            for name in sorted(os.listdir(base), reverse=True):
                candidates.append(os.path.join(
                    base, name, "resources", "vendor", "PortableGit", "mingw64", "bin", "git.exe"))
        except OSError:
            continue
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return "git"


GIT = _find_git()

# 只上传"必要文件"：代码、文档、配置、结构化数据、运行日志。
# 排除大体积素材/二进制（原型地图渲染图、驱动 exe/dll、精灵帧 png、录像、模型权重）。
SKIP_DIRS = ("drivers/", "_unpacked/", "datasets/", "models/",
             "_probe/", ".venv/", ".secrets/",
             # C-278：分图地图缓存（一图一个 JSON，全量 40~60MB）属本地素材，不入库
             "assets/maps/",
             # C-299：ESP32-S3 固件的构建产物与组件缓存（build/ 几十 MB、
             # managed_components/ 是 idf 组件管理器的下载缓存）不入库；
             # 源码在 firmware/<项目>/{main,*.txt,*.defaults,idf.cmd} 照常上传。
             # C-319：小游戏识别/作答模块只留本地，不进公开仓（含 GUI 侧惰性导入兜底）
             "src/minigame/", "_local/",
             "firmware/esp32s3_hid/build/",
             "firmware/esp32s3_hid/managed_components/")
SKIP_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".mp4", ".avi", ".exe",
             ".dll", ".sys", ".onnx", ".pt", ".pth", ".zip", ".rar", ".7z",
             # C-299：固件二进制/中间件（.bin 是烧录镜像，源码可重编）
             ".bin", ".elf", ".o", ".a", ".map")


def is_skipped(path: str) -> bool:
    p = path.replace("\\", "/").lstrip("./")
    # 0 字节文件（多为早退的测试留下的空日志）不进仓库：只会让人误判"日志丢了"
    try:
        full = os.path.join(ROOT, p)
        if os.path.isfile(full) and os.path.getsize(full) == 0:
            return True
    except Exception:
        pass
    if any(p.startswith(d) for d in SKIP_DIRS):
        return True
    # C-278：`*.bak` / `*.bak.20261206_120331` 这类自动备份不入库（内容可从 git 历史找回）
    base = os.path.basename(p)
    if base.endswith(".bak") or ".bak." in base:
        return True
    return os.path.splitext(p)[1].lower() in SKIP_EXTS


# ---- C-283：仓库白名单（用户决定：GitHub 只放源码与日志，2026-12-06）----
# 白名单外的一切（参考包/原型/驱动/地图缓存/项目文档/快照/cmd 启动器…）：
#   ① 本地照常保留；② 远端存在的一律从树里摘除；③ 之后的新文件也进不了仓库。
# C-299：新增 `firmware/`（ESP32-S3 HID 桥固件源码，属"源码"范畴）
KEEP_DIRS = ("src/", "web/", "tools/", "tests/", "logs/", "firmware/")
KEEP_TOP = {".gitignore", ".gitattributes", "config.json"}
KEEP_LOG_EXTS = (".log", ".md", ".json", ".jsonl")


def in_keep_set(path: str) -> bool:
    # 注意不要用 lstrip("./")：它会把点文件开头的 "." 一并剥掉（.gitignore→gitignore）
    p = path.replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    top = p.split("/", 1)[0] if "/" in p else p
    if top in ("src", "web", "tools", "tests", "firmware"):
        return True
    if p in KEEP_TOP:
        return True
    if p.startswith("logs/"):
        return os.path.splitext(p)[1].lower() in KEEP_LOG_EXTS
    return False


def write_log_index(top: int = 30) -> None:
    """C-210：生成 logs/INDEX.md —— 按时间倒序列出最近日志与体积。

    起因：GitHub 文件列表是按**文件名**排序的，`_run_*.log` 会排在 `grind_*.log`
    前面，导致"最新完整日志"看起来像是几天前那个；另外 0B 的空日志更误导人。
    """
    logs_dir = os.path.join(ROOT, "logs")
    if not os.path.isdir(logs_dir):
        return
    items = []
    for name in os.listdir(logs_dir):
        full = os.path.join(logs_dir, name)
        if not os.path.isfile(full) or name in (".gitkeep", "INDEX.md"):
            continue
        if os.path.splitext(name)[1].lower() not in (".log", ".jsonl", ".json"):
            continue
        try:
            st = os.stat(full)
        except OSError:
            continue
        if st.st_size <= 0:
            continue
        items.append((st.st_mtime, name, st.st_size))
    items.sort(reverse=True)
    lines = ["# 运行日志索引（自动生成，勿手改）", "",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- 本地日志文件：{len(items)} 个（0 字节文件不入库）", "",
             "| 修改时间 | 文件 | 大小 |", "| :--- | :--- | ---: |"]
    for mt, name, size in items[:top]:
        ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(mt))
        kb = f"{size/1024:.1f} KB" if size < 1024 * 1024 else f"{size/1048576:.2f} MB"
        lines.append(f"| {ts} | `{name}` | {kb} |")
    if len(items) > top:
        lines.append(f"| … | 其余 {len(items) - top} 个更早日志省略 | |")
    try:
        with open(os.path.join(logs_dir, "INDEX.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except Exception:
        pass


# ---------------- 基础设施 ----------------
def load_token() -> str:
    tok = os.environ.get("GH_PAT", "").strip()
    if tok:
        return tok
    if os.path.isfile(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as fh:
            return fh.read().strip()
    return ""


def _is_auth_message(msg: str) -> bool:
    """判断 GitHub 返回的 message 是否属于"鉴权失效"（而不是其它业务错误/限流）。"""
    m = (msg or "").lower()
    hints = (
        "bad credentials",
        "requires authentication",
        "unauthorized",
        "invalid token",
        "token expired",
        "401",
    )
    return any(h in m for h in hints)


def _set_user_env(name: str, value: str) -> bool:
    """把变量写入 Windows **用户级**环境变量（HKCU\\Environment，仅当前用户）。

    C-369：token 经子进程环境变量传给 PowerShell，**不出现在命令行参数/日志里**，
    脚本本身也不打印明文；写入失败（非 Windows / 无 PowerShell）返回 False。
    """
    if os.name != "nt":
        return False
    ps = (
        "$ErrorActionPreference='Stop';"
        f"[Environment]::SetEnvironmentVariable('{name}', $env:MXD_SYNC_ENV_VAL, 'User')"
    )
    env = dict(os.environ)
    env["MXD_SYNC_ENV_VAL"] = value
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, timeout=20, env=env,
        )
        return out.returncode == 0
    except Exception:
        return False


def save_token(tok: str):
    tok = tok.strip()
    os.makedirs(SECRETS_DIR, exist_ok=True)
    with open(TOKEN_FILE, "w", encoding="utf-8") as fh:
        fh.write(tok)
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except Exception:
        pass
    # C-369：同步写入 Windows 用户级环境变量 GH_PAT（只写当前用户、不回显明文）
    if _set_user_env(GH_PAT_ENV, tok):
        os.environ[GH_PAT_ENV] = tok
        print(f"[ok] 已同步写入 Windows 用户环境变量 {GH_PAT_ENV}（仅当前用户；"
              f"需重启终端/IDE 后对新进程生效）")
    else:
        print(f"[i] 未写入 Windows 用户环境变量 {GH_PAT_ENV}（非 Windows 或 PowerShell 不可用），"
              f"仅保存到 .secrets/github_token")


TOKEN_INPUT = os.path.join(SECRETS_DIR, "token_input.txt")


def prompt_token_via_notepad() -> str:
    """弹记事本让用户粘贴 token（控制台里 Ctrl+V / 右键粘贴常常不可用）。"""
    os.makedirs(SECRETS_DIR, exist_ok=True)
    if not os.path.exists(TOKEN_INPUT):
        header = (
            "# 把 GitHub token 粘贴到下面的空行里（整行只放 token，前后不要有空格）\n"
            "# 生成地址：https://github.com/settings/tokens/new   权限勾选：repo\n"
            "# 保存（Ctrl+S）并关闭本记事本，脚本会自动继续。\n"
            "\n\n"
        )
        with open(TOKEN_INPUT, "w", encoding="utf-8") as fh:
            fh.write(header)
    print()
    print(">>> 已打开记事本：把 token 粘贴进去，Ctrl+S 保存后关闭窗口即可继续……")
    try:
        subprocess.run(["cmd", "/c", "start", "", "/wait", "notepad.exe", TOKEN_INPUT])
    except Exception:
        return ""
    tok = ""
    if os.path.exists(TOKEN_INPUT):
        with open(TOKEN_INPUT, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip().lstrip("\ufeff")
                if not line or line.startswith("#"):
                    continue
                tok = line
                break
        try:
            os.remove(TOKEN_INPUT)
        except Exception:
            pass
    return tok



_TLS = threading.local()


def api(method: str, path: str, token: str, payload=None, timeout: int = 120):
    url = API + path
    cmd = [CURL, "-s", "-S", "--max-time", str(timeout), "-X", method, url,
           "-H", f"Authorization: Bearer {token}",
           "-H", "Accept: application/vnd.github+json",
           "-H", "X-GitHub-Api-Version: 2022-11-28",
           "-H", "User-Agent: lxx-sync"]
    tmp = None
    if payload is not None:
        os.makedirs(SECRETS_DIR, exist_ok=True)
        # 每个线程复用独立临时文件：多线程上传不互相覆盖，且避免高频删文件
        tmp = getattr(_TLS, "payload", None)
        if tmp is None:
            tmp = os.path.join(SECRETS_DIR, f"payload_{os.getpid()}_{threading.get_ident()}.json")
            _TLS.payload = tmp
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        cmd += ["-H", "Content-Type: application/json", "--data-binary", f"@{tmp}"]
    out = None
    for attempt in range(3):
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if out.returncode == 0:
            break
        import time as _t
        _t.sleep(1.5 * (attempt + 1))
    if out is None or out.returncode != 0:
        # 连接失败/超时（rc=28 等）≠ token 失效：抛 NetworkError，由调用方决定重试而非重输
        raise NetworkError(f"网络请求失败 rc={None if out is None else out.returncode}: {(out.stderr or '')[:200]}")
    body = (out.stdout or "").strip()
    try:
        js = json.loads(body) if body else None
    except ValueError:
        raise NetworkError(f"GitHub 返回非 JSON 响应（可能是代理/网关拦截）：{body[:160]}")
    if isinstance(js, dict) and js.get("message") and not any(k in js for k in ("sha", "tree", "object")):
        msg = str(js.get("message"))
        if _is_auth_message(msg):
            raise TokenAuthError(f"GitHub 鉴权失效：{msg}")
        raise RuntimeError(f"GitHub 返回错误：{msg}")
    return js


def git_blob_sha(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def ensure_repo() -> None:
    """本地没有 `.git` 时就地初始化（迁移包不带 .git，但同步要靠 git 归一化 blob）。

    C-275：只做 `git init` + `git add -A`，**不 commit、不 push**（AGENTS §3.8 不擅自提交），
    历史提交仍由同步脚本走 REST Git Data API 生成。
    """
    if os.path.isdir(os.path.join(ROOT, ".git")):
        return
    print(f"[init] 本地无 .git，先 git init（不提交，仅用于 blob 归一化）：{ROOT}")
    subprocess.run([GIT, "-C", ROOT, "init", "-q"], check=True)
    # 迁移包可能带着旧机的 core.fileMode / safe.directory 语义差别，统一置 false 避免权限位噪声
    subprocess.run([GIT, "-C", ROOT, "config", "core.fileMode", "false"], capture_output=True)


def local_files() -> list[str]:
    ensure_repo()
    out = subprocess.run([GIT, "-C", ROOT, "-c", "core.quotepath=false", "ls-files"], capture_output=True, check=True)
    return [p for p in out.stdout.decode("utf-8", "replace").splitlines() if p.strip()]


def stage_and_index() -> dict:
    """把工作区全部暂存，返回 {path: (mode, blob_sha)}（git 归一化后的真实 blob）。"""
    ensure_repo()
    subprocess.run([GIT, "-C", ROOT, "add", "-A"], capture_output=True, check=True)
    out = subprocess.run([GIT, "-C", ROOT, "-c", "core.quotepath=false", "ls-files", "-s"], capture_output=True, check=True)
    index = {}
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        meta, path = line.split("\t", 1)
        mode, sha, _stage = meta.split()
        index[path] = (mode, sha)
    return index


def deleted_paths() -> list[str]:
    """本地相对 HEAD 被删除、但远端可能还存在的路径。"""
    out = subprocess.run([GIT, "-C", ROOT, "-c", "core.quotepath=false", "status", "--porcelain", "-uall"],
                         capture_output=True, check=True)
    paths = []
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        if line[:2].strip() == "D":
            p = line[3:].strip().strip('"')
            if " -> " in p:
                p = p.split(" -> ", 1)[1]
            paths.append(p.replace("\\", "/"))
    return paths


def prune_missing(remote_paths) -> set:
    """远端存在、但本地已不存在的路径（=删除），用于从远端树里摘除。

    不能只靠 `git status` 的 D：本地仓库 HEAD 往往不含这些日志（日志是先上传
    到远端、本地 git 从未提交过），所以必须按"本地磁盘为准"来算。
    """
    out = set()
    for p in remote_paths:
        if p.endswith("/"):
            continue
        if not os.path.exists(os.path.join(ROOT, p.replace("/", os.sep))):
            out.add(p)
    return out


def changed_paths() -> list[str]:
    """相对本地 HEAD 的改动文件（含未跟踪的新文件）。"""
    out = subprocess.run([GIT, "-C", ROOT, "-c", "core.quotepath=false", "status", "--porcelain", "-uall"],
                         capture_output=True, check=True)
    paths = []
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:          # 重命名
            path = path.split(" -> ", 1)[1]
        paths.append(path.strip('"'))
    return paths


def blob_content(sha: str) -> bytes:
    out = subprocess.run([GIT, "-C", ROOT, "cat-file", "blob", sha], capture_output=True, check=True)
    return out.stdout


def verify_token(token: str):
    js = api("GET", "/user", token)
    return js.get("login", "?")


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--branch", default="main")
    ap.add_argument("-m", "--message", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--init-token", action="store_true", help="只设置/更新 token")
    ap.add_argument("--full", action="store_true",
                    help="全量同步（默认只同步本次改动文件，其余沿用远端内容）")
    ap.add_argument("--jobs", type=int, default=6, help="并发上传线程数（默认 6）")
    ap.add_argument("--all-files", action="store_true",
                    help="不过滤，连原型图/驱动 exe/精灵帧 png 一起上传（默认只传必要文件）")
    args = ap.parse_args()

    print("=" * 62)
    print("  项目同步到 GitHub")
    print(f"  仓库：{args.repo}    分支：{args.branch}")
    print("=" * 62)

    token = load_token()
    if token and not args.init_token:
        try:
            login = verify_token(token)
            print(f"[ok] 已读取本地 token（账号：{login}）")
        except TokenAuthError as exc:
            # 只有明确的鉴权失效（Bad credentials / 401 / Requires authentication）才允许重输
            print(f"[!] 本地 token 鉴权失效：{exc}")
            token = ""
        except NetworkError as exc:
            # 网络/超时：token 原样保留，不弹记事本、不重新输入（C-369）
            print(f"\n[x] 网络/超时导致无法校验 token（非 token 失效，未清空本地 token）：{exc}")
            print("    请检查网络/代理后重试；本次不会清空 token，也不需要重新输入。")
            return 3
        except Exception as exc:
            # 未知错误同样保守处理：宁可退出也不误判成 token 失效
            print(f"\n[x] 校验 token 时出错（非明确鉴权失效，未清空本地 token）：{exc}")
            print("    请检查网络/代理后重试。")
            return 3
    if not token or args.init_token:
        print("\n需要一个 GitHub Personal Access Token（classic，勾选 repo 权限）：")
        print("  生成地址：https://github.com/settings/tokens/new")
        print("\n方式一（推荐）：脚本会弹出记事本，把 token 粘进去保存关闭即可")
        print("方式二：用记事本手动新建下面这个文件，把 token 粘进去保存，再重新双击：")
        print("        " + TOKEN_FILE)
        print("方式三：直接在本窗口输入（可能无法粘贴，需手打）")
        tok = prompt_token_via_notepad().strip()
        if not tok:
            try:
                tok = getpass.getpass("粘贴 token（输入不回显，回车确认）：").strip()
            except Exception:
                tok = ""
        if not tok:
            print("未拿到 token，退出")
            return 2
        try:
            login = verify_token(tok)
        except TokenAuthError as exc:
            print(f"[!] 输入的 token 鉴权失败：{exc}")
            print("    未保存该 token；请确认复制完整且勾选了 repo 权限后重试。")
            return 3
        except NetworkError as exc:
            print(f"[x] 网络/超时导致无法校验 token（未保存）：{exc}")
            print("    请检查网络/代理后重试。")
            return 3
        save_token(tok)
        print(f"[ok] token 已验证（账号：{login}），已保存到 .secrets/github_token 与用户环境变量 {GH_PAT_ENV}")
        token = tok
        if args.init_token:
            return 0

    write_log_index()
    index = stage_and_index()
    files = sorted(index.keys())
    skipped = []
    if not args.all_files:
        skipped = [p for p in files if is_skipped(p)]
        files = [p for p in files if not is_skipped(p)]
    # C-283：白名单外一律不上传（参考包/原型/驱动/地图缓存/文档/快照…只留本地）
    outside = [p for p in files if not in_keep_set(p)]
    files = [p for p in files if in_keep_set(p)]
    print(f"\n本地跟踪文件：{len(index)} 个（已 git add -A 归一化）")
    print(f"白名单内可上传：{len(files)} 个；跳过 {len(skipped)} 个二进制/素材 + "
          f"{len(outside)} 个白名单外（参考包/原型/文档等，只留本地）")

    ref = api("GET", f"/repos/{args.repo}/git/ref/heads/{args.branch}", token)
    parent = ref["object"]["sha"]
    remote = {}
    try:
        remote_tree = api("GET", f"/repos/{args.repo}/git/trees/{parent}?recursive=1", token)
        remote = {i["path"]: i["sha"] for i in remote_tree.get("tree", []) if i["type"] == "blob"}
    except RuntimeError as exc:
        # 仓库被清空时 HEAD 指向空树，GitHub 对该 tree 的 recursive 查询返回 404
        if "Not Found" not in str(exc):
            raise
        print("[!] 远端为空树（仓库当前无文件），按全量同步处理")
    print(f"远端 HEAD：{parent[:7]}，远端文件：{len(remote)} 个")
    if not remote and not args.full:
        print("[i] 远端无文件，自动切换到全量同步（--full）")
        args.full = True

    CHUNK = 40      # 单次提交的文件上限（GitHub 对大 tree 请求会超时）

    # 删除：git 标记的 + 远端有但本地没有的（后者更可靠）+ 白名单外/已跳过（SKIP_DIRS）的远端残留
    # C-319：`is_skipped()` 里新增的排除项（如 `src/minigame/`、`_local/`）也要能把**已上传过的**
    # 旧文件从远端摘掉，否则"上传时跳过"只是不再更新，旧副本会一直挂在公开仓里。
    deleted = set(deleted_paths()) | prune_missing(remote.keys())
    deleted |= {p for p in remote if not in_keep_set(p) or is_skipped(p)}

    # 默认增量：只处理改动文件；未改动路径沿用远端 blob
    if not args.full:
        # C-283：只处理白名单内的改动文件 —— 否则白名单外的本地文件（参考包/原型/…）
        # 在远端被摘除后会因 sha 不匹配被当成"新增"重新传上去，清理白做。
        _files_set = set(files)
        keep = [p for p in changed_paths() if p in _files_set]
        print(f"\n增量模式：本次改动的文件 {len(keep)} 个（其余 {len(files) - len(keep)} 个沿用远端内容）")
        missing = [p for p in keep if p not in index]
        if missing:
            print("  注意：以下路径不在索引里（可能已删除/被忽略）：", missing[:5])
        _del = set(deleted)
        entries = [{"path": p, "mode": "100644", "type": "blob", "sha": sha}
                   for p, sha in remote.items() if p not in _del]
        if _del:
            print(f"  删除 {len(_del)} 个已移除文件（远端同步摘除）")
        remote_paths = set(remote)
        added, changed, same = [], [], 0
        for rel in keep:
            if rel not in index:
                continue
            mode, sha = index[rel]
            path = rel.replace("\\", "/")
            if remote.get(path) == sha:
                same += 1
                continue
            (added if path not in remote_paths else changed).append(path)
            if args.dry_run:
                continue
            data = blob_content(sha)
            res = api("POST", f"/repos/{args.repo}/git/blobs", token,
                      {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"})
            entries = [e for e in entries if e["path"] != path]
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": res["sha"]})
        if args.dry_run:
            print(f"\n新增 {len(added)} / 修改 {len(changed)} / 未变 {same}")
            for p in (added + changed)[:40]:
                print("   ~", p)
            if _del:
                print(f"   - 将删除 {len(_del)} 个（白名单外/本地已删）")
            print("\n[dry-run] 未提交")
            return 0
        if not (added or changed or _del):
            print("\n已是最新，无需提交 ✅")
            return 0
        # ---- 分块提交：GitHub 单次 tree 太大直接超时（本次 123 文件就炸了）----
        pending = list(added) + list(changed)
        total = len(pending)
        if total <= CHUNK:
            batches = [(pending, entries, parent)]
        else:
            batches = []
            idx = 0
            cur_entries = [e for e in entries if e["path"] not in set(pending)]
            cur_parent = parent
            for i in range(0, total, CHUNK):
                batch = pending[i:i + CHUNK]
                batches.append((batch, None, cur_parent))
                idx += 1
            # 逐块上传（树在循环里累加）
            base_entries = {e["path"]: e for e in entries if e["path"] not in set(pending)}
            last_commit = None
            for bi, batch in enumerate([pending[i:i + CHUNK] for i in range(0, total, CHUNK)], 1):
                for path in batch:
                    rel = next((r for r in keep if r.replace("\\", "/") == path), None)
                    if rel is None:
                        continue
                    mode, sha = index[rel]
                    data = blob_content(sha)
                    res = api("POST", f"/repos/{args.repo}/git/blobs", token,
                              {"content": base64.b64encode(data).decode("ascii"),
                               "encoding": "base64"})
                    base_entries[path] = {"path": path, "mode": "100644",
                                          "type": "blob", "sha": res["sha"]}
                tree = api("POST", f"/repos/{args.repo}/git/trees", token,
                           {"tree": list(base_entries.values())})
                msg = (args.message or "sync") + (f"（{bi}/{-(-total//CHUNK)}）"
                                                  if -(-total // CHUNK) > 1 else "")
                commit = api("POST", f"/repos/{args.repo}/git/commits", token,
                             {"message": msg, "tree": tree["sha"], "parents": [cur_parent]})
                api("PATCH", f"/repos/{args.repo}/git/refs/heads/{args.branch}", token,
                    {"sha": commit["sha"], "force": False})
                cur_parent = commit["sha"]
                last_commit = commit
                print(f"   [batch {bi}] {len(batch)} 个文件 → {commit['sha'][:7]}")
            print(f"\n✅ 同步成功（分 {bi} 批）：https://github.com/{args.repo}/commit/{last_commit['sha']}")
            print(f"   新增 {len(added)} / 修改 {len(changed)}")
            return 0

        tree = api("POST", f"/repos/{args.repo}/git/trees", token, {"tree": entries})
        msg = args.message or f"sync: +{len(added)} ~{len(changed)}"
        commit = api("POST", f"/repos/{args.repo}/git/commits", token,
                     {"message": msg, "tree": tree["sha"], "parents": [parent]})
        api("PATCH", f"/repos/{args.repo}/git/refs/heads/{args.branch}", token,
            {"sha": commit["sha"], "force": False})
        print(f"\n✅ 同步成功：https://github.com/{args.repo}/commit/{commit['sha']}")
        print(f"   新增 {len(added)} / 修改 {len(changed)}")
        return 0

    entries, changed, added, same = [], [], [], 0
    pending = []          # [(path, sha)] 待上传
    for rel in files:
        mode, sha = index[rel]
        path = rel.replace("\\", "/")
        if remote.get(path) == sha:
            same += 1
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
            continue
        (added if path not in remote else changed).append(path)
        if args.dry_run:
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
            continue
        pending.append((path, sha))

    if pending and not args.dry_run:
        total, done = len(pending), 0
        lock = threading.Lock()
        sha_of = {}

        def _upload(item):
            nonlocal done
            path, sha = item
            data = blob_content(sha)
            res = api("POST", f"/repos/{args.repo}/git/blobs", token,
                      {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"})
            sha_of[path] = res["sha"]
            with lock:
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"  上传中 {done}/{total} …", flush=True)

        print(f"\n并发上传 {total} 个文件（--jobs {max(1, args.jobs)}）…", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            list(pool.map(_upload, pending))
        for path, _sha in pending:
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha_of[path]})

    deleted = [p for p in remote if p not in {e["path"] for e in entries}]
    print(f"\n新增 {len(added)} / 修改 {len(changed)} / 删除 {len(deleted)} / 未变 {same}")
    for p in (added + changed)[:30]:
        print("   +", p)
    for p in deleted[:30]:
        print("   -", p)

    if args.dry_run:
        print("\n[dry-run] 未提交")
        return 0
    if not (added or changed or deleted):
        print("\n已是最新，无需提交 ✅")
        return 0

    tree = api("POST", f"/repos/{args.repo}/git/trees", token, {"tree": entries})
    msg = args.message or f"sync: +{len(added)} ~{len(changed)} -{len(deleted)}"
    commit = api("POST", f"/repos/{args.repo}/git/commits", token,
                 {"message": msg, "tree": tree["sha"], "parents": [parent]})
    api("PATCH", f"/repos/{args.repo}/git/refs/heads/{args.branch}", token,
        {"sha": commit["sha"], "force": False})
    print(f"\n✅ 同步成功：https://github.com/{args.repo}/commit/{commit['sha']}")
    print(f"   commit {commit['sha']}")
    print(f"   说明：{msg}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"\n❌ 失败：{exc}")
        sys.exit(1)

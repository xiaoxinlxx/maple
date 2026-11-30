"""sync_github.py - 一键把本项目同步到 GitHub（走 REST API，绕开被阻断的 git 协议）

用法（推荐双击同目录的 `同步到GitHub.cmd`）：
    python tools/sync_github.py                # 同步（缺 token 会提示输入并保存）
    python tools/sync_github.py --dry-run       # 只看会改哪些文件，不提交
    python tools/sync_github.py -m "说明"       # 自定义提交说明
    python tools/sync_github.py --init-token    # 只更新 token

为什么不用 git push：本机到 github.com 的 git 协议会被网络阻断（300s 超时），
而 api.github.com 正常。本脚本用 Git Data API：算本地 blob SHA → 只传变化文件 → 建树 → 提交 → 更新分支。

Token 存放：`.secrets/github_token`（已在 .gitignore，不会进仓库；随时可在 GitHub 设置里撤销）
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import os
import subprocess
import sys

API = "https://api.github.com"
CURL = r"C:\Windows\System32\curl.exe"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRETS_DIR = os.path.join(ROOT, ".secrets")
TOKEN_FILE = os.path.join(SECRETS_DIR, "github_token")
DEFAULT_REPO = "xiaoxinlxx/maple"
GIT = r"C:\Program Files\Git\cmd\git.exe"


# ---------------- 基础设施 ----------------
def load_token() -> str:
    tok = os.environ.get("GH_PAT", "").strip()
    if tok:
        return tok
    if os.path.isfile(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as fh:
            return fh.read().strip()
    return ""


def save_token(tok: str):
    os.makedirs(SECRETS_DIR, exist_ok=True)
    with open(TOKEN_FILE, "w", encoding="utf-8") as fh:
        fh.write(tok.strip())
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except Exception:
        pass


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
        tmp = os.path.join(SECRETS_DIR, "payload.json")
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
        raise RuntimeError(f"网络请求失败 rc={None if out is None else out.returncode}: {(out.stderr or '')[:200]}")
    body = (out.stdout or "").strip()
    js = json.loads(body) if body else None
    if isinstance(js, dict) and js.get("message") and not any(k in js for k in ("sha", "tree", "object")):
        raise RuntimeError(f"GitHub 返回错误：{js.get('message')}")
    return js


def git_blob_sha(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def local_files() -> list[str]:
    out = subprocess.run([GIT, "-C", ROOT, "ls-files"], capture_output=True, check=True)
    return [p for p in out.stdout.decode("utf-8", "replace").splitlines() if p.strip()]


def stage_and_index() -> dict:
    """把工作区全部暂存，返回 {path: (mode, blob_sha)}（git 归一化后的真实 blob）。"""
    subprocess.run([GIT, "-C", ROOT, "add", "-A"], capture_output=True, check=True)
    out = subprocess.run([GIT, "-C", ROOT, "ls-files", "-s"], capture_output=True, check=True)
    index = {}
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        meta, path = line.split("\t", 1)
        mode, sha, _stage = meta.split()
        index[path] = (mode, sha)
    return index


def changed_paths() -> list[str]:
    """相对本地 HEAD 的改动文件（含未跟踪的新文件）。"""
    out = subprocess.run([GIT, "-C", ROOT, "status", "--porcelain", "-uall"],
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
        except Exception as exc:
            print(f"[!] 本地 token 失效：{exc}")
            token = ""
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
        login = verify_token(tok)
        save_token(tok)
        print(f"[ok] token 已验证（账号：{login}），已保存到 .secrets/github_token")
        token = tok
        if args.init_token:
            return 0

    index = stage_and_index()
    files = sorted(index.keys())
    print(f"\n本地跟踪文件：{len(files)} 个（已 git add -A 归一化；.gitignore 已排除 .venv/_probe/datasets/models/logs）")

    ref = api("GET", f"/repos/{args.repo}/git/ref/heads/{args.branch}", token)
    parent = ref["object"]["sha"]
    remote_tree = api("GET", f"/repos/{args.repo}/git/trees/{parent}?recursive=1", token)
    remote = {i["path"]: i["sha"] for i in remote_tree.get("tree", []) if i["type"] == "blob"}
    print(f"远端 HEAD：{parent[:7]}，远端文件：{len(remote)} 个")

    # 默认增量：只处理改动文件；未改动路径沿用远端 blob
    if not args.full:
        keep = changed_paths()
        print(f"\n增量模式：本次改动的文件 {len(keep)} 个（其余 {len(files) - len(keep)} 个沿用远端内容）")
        missing = [p for p in keep if p not in index]
        if missing:
            print("  注意：以下路径不在索引里（可能已删除/被忽略）：", missing[:5])
        entries = [{"path": p, "mode": "100644", "type": "blob", "sha": sha}
                   for p, sha in remote.items()]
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
            print("\n[dry-run] 未提交")
            return 0
        if not (added or changed):
            print("\n已是最新，无需提交 ✅")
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
    for rel in files:
        mode, sha = index[rel]
        path = rel.replace("\\", "/")
        data = None if (args.dry_run or remote.get(path) == sha) else blob_content(sha)
        if remote.get(path) == sha:
            same += 1
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
            continue
        (added if path not in remote else changed).append(path)
        if args.dry_run:
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
            continue
        res = api("POST", f"/repos/{args.repo}/git/blobs", token,
                  {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"})
        entries.append({"path": path, "mode": "100644", "type": "blob", "sha": res["sha"]})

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

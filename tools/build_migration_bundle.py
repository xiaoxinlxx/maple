"""build_migration_bundle.py — 生成迁移导出包（只读原工程，不做任何修改）

用法：python build_migration_bundle.py
输出：C:\\Users\\56993\\Desktop\\maple_migration_bundle
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(r"C:\Users\56993\Desktop\LXX\焚绝_0921")
DST = Path(r"C:\Users\56993\Desktop\maple_migration_bundle")

# ---- 顶层目录/文件级排除 ----
EXCLUDE_DIRS = {
    ".venv", "venv", "env", ".git", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "node_modules", ".idea", ".vscode",
    ".secrets",                      # 含 github_token，绝不进 U 盘
    "logs",                          # 运行日志/录像/截图，单独按需处理
    "_probe", "_unpacked",           # 调试截图/解包临时目录（可用源工程重新生成）
    "datasets",                      # 原始训练视频（体积大，需要时另行拷）
    "runs", "output", "outputs",
    ".claude", ".dsh",
}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".pyd.tmp", ".log", ".mp4", ".avi",
                  ".png.tmp", ".zip.tmp", ".rar.tmp"}
EXCLUDE_NAME_PAT = ("~$", ".tmp", ".bak_", ".orig", ".rej")

# 大文件阈值：超过 80MB 的单文件只登记不复制（避免 U 盘爆量），可 --force-large 强制
LARGE_MB = 80


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDE_DIRS


def sha1_of(path: Path, limit: int = 4 << 20) -> str:
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        left = limit
        while left > 0:
            b = f.read(min(1 << 20, left))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()[:12]


def main() -> int:
    force_large = "--force-large" in sys.argv
    if not SRC.is_dir():
        print(f"[失败] 源目录不存在：{SRC}")
        return 2
    if DST.exists():
        print(f"[提示] 目标已存在，先清空：{DST}")
        # 源工程里有些 .bak 是只读属性，copy2 会带过来导致 rmtree 失败 → 先清只读
        for p in DST.rglob("*"):
            try:
                if p.is_file():
                    p.chmod(0o666)
            except OSError:
                pass
        shutil.rmtree(DST, ignore_errors=True)
        if DST.exists():
            shutil.rmtree(DST)
    DST.mkdir(parents=True, exist_ok=True)

    copied, skipped_large, total_bytes = [], [], 0
    dir_counts = {}
    for base, dirs, files in os.walk(SRC):
        base_p = Path(base)
        rel = base_p.relative_to(SRC)
        dirs[:] = [d for d in dirs if not is_excluded_dir(d)]
        for fn in files:
            if fn.endswith(tuple(EXCLUDE_SUFFIX)):
                continue
            if any(p in fn for p in EXCLUDE_NAME_PAT):
                continue
            src_f = base_p / fn
            try:
                size = src_f.stat().st_size
            except OSError:
                continue
            if size > LARGE_MB * 1024 * 1024 and not force_large:
                skipped_large.append((str(rel / fn), size))
                continue
            dst_f = DST / rel / fn
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src_f, dst_f)
            except OSError as e:
                print(f"  [跳过] {rel / fn}: {e}")
                continue
            try:
                dst_f.chmod(0o666)             # 去掉源文件的只读属性
            except OSError:
                pass
            copied.append(str(rel / fn).replace("\\", "/"))
            total_bytes += size
            top = str(rel).split("\\")[0] if str(rel) != "." else "(根目录)"
            dir_counts[top] = dir_counts.get(top, 0) + 1

    print(f"[复制] {len(copied)} 个文件，{total_bytes / 1048576:.1f} MB")
    if skipped_large:
        print(f"[跳过] {len(skipped_large)} 个超大文件（>{LARGE_MB}MB）：")
        for name, size in skipped_large:
            print(f"   - {name}  {size / 1048576:.1f} MB")

    # ---------------- 环境清单 ----------------
    venv_py = SRC / ".venv" / "Scripts" / "python.exe"
    py = str(venv_py) if venv_py.is_file() else sys.executable
    env_lines = []
    env_lines.append("# 环境快照（旧电脑 → 新电脑重装参考）")
    env_lines.append(f"# 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    env_lines.append(f"# 源目录：{SRC}")
    env_lines.append("")
    env_lines.append("## 系统 / Python")
    env_lines.append(f"OS            : {platform.platform()}")
    env_lines.append(f"OS 版本       : {platform.version()}")
    env_lines.append(f"机器名        : {platform.node()}")
    env_lines.append(f"虚拟环境 python: {py}")
    try:
        out = subprocess.run([py, "-V"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace").stdout.strip()
        env_lines.append(f"Python 版本   : {out}")
    except Exception as e:
        env_lines.append(f"Python 版本   : 取不到（{e}）")

    env_lines.append("")
    env_lines.append("## 显卡 / CUDA")
    for cmd in (["nvidia-smi"], ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                 "--format=csv"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=15)
            if r.returncode == 0 and r.stdout.strip():
                env_lines.append(f"$ {' '.join(cmd)}")
                env_lines.extend("  " + ln for ln in r.stdout.strip().splitlines()[:12])
                break
        except Exception:
            continue
    else:
        env_lines.append("nvidia-smi 不可用（无 N 卡或未装驱动）")
    try:
        r = subprocess.run(["wmic", "path", "win32_VideoController", "get", "name"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=15)
        names = [ln.strip() for ln in (r.stdout or "").splitlines()[1:] if ln.strip()]
        if names:
            env_lines.append("显卡        : " + " / ".join(names))
    except Exception:
        pass

    env_lines.append("")
    env_lines.append("## 核心库版本")
    core = ("torch", "torchvision", "onnxruntime", "onnxruntime-directml",
            "onnxruntime-gpu", "opencv-python", "opencv-python-headless", "numpy",
            "paddleocr", "paddlepaddle", "easyocr", "rapidocr-onnxruntime",
            "pytesseract", "ultralytics", "pillow", "pywin32", "pygetwindow",
            "mss", "scipy", "requests", "PyYAML")
    freeze = ""
    try:
        r = subprocess.run([py, "-m", "pip", "freeze"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=180)
        freeze = r.stdout or ""
    except Exception as e:
        freeze = f"# pip freeze 失败：{e}\n"
    fz = {}
    for ln in freeze.splitlines():
        if "==" in ln:
            k, v = ln.split("==", 1)
            fz[k.strip().lower()] = (k.strip(), v.strip())
    for name in core:
        hit = fz.get(name.lower())
        env_lines.append(f"{name:28s}: {hit[1] if hit else '（未安装）'}")

    prov = []
    try:
        r = subprocess.run([py, "-c",
                            "import onnxruntime as o;print(','.join(o.get_available_providers()))"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
        prov = [p.strip() for p in (r.stdout or "").split(",") if p.strip()]
    except Exception:
        pass
    env_lines.append("")
    env_lines.append("## onnxruntime 可用执行提供者")
    env_lines.append("  " + (", ".join(prov) if prov else "（取不到）"))
    env_lines.append("  说明：出现 DmlExecutionProvider 才代表 DirectML 可用；"
                     "CUDAExecutionProvider 需 onnxruntime-gpu 且 CUDA/cuDNN 匹配。")
    (DST / "environment_snapshot.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    req = []
    req.append("# requirements_snapshot.txt — 由旧电脑 .venv 导出（pip freeze 原样）")
    req.append(f"# 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    req.append("# 新电脑建议：python -m venv .venv && .venv\\Scripts\\pip install -r requirements_snapshot.txt")
    req.append("# 注意：onnxruntime / onnxruntime-directml / onnxruntime-gpu 三者互斥，按新机显卡只装一个。")
    req.append("")
    req.append("# ---- 核心（手工标注版本）----")
    for name in core:
        hit = fz.get(name.lower())
        if hit:
            req.append(f"# {name} == {hit[1]}")
    req.append("")
    req.append("# ---- pip freeze 全量 ----")
    req.extend(ln for ln in freeze.splitlines() if ln.strip() and not ln.startswith("#"))
    (DST / "requirements_snapshot.txt").write_text("\n".join(req) + "\n", encoding="utf-8")
    print("[生成] environment_snapshot.txt / requirements_snapshot.txt")

    # ---------------- 路径与状态体检 ----------------
    issues = []
    cfg_path = SRC / "config.json"
    cfg = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception as e:
            issues.append(f"config.json 解析失败：{e}")

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
        elif isinstance(o, str):
            s = o
            if (len(s) > 2 and s[1] == ":") or s.startswith("\\\\") or "\\Users\\" in s or "/home/" in s:
                issues.append(f"绝对路径：{path} = {s}")
    walk(cfg)

    hwnd = cfg.get("window_hwnd")
    if hwnd:
        issues.append(f"旧窗口句柄：window_hwnd = {hwnd}（新电脑必须清零，否则会走回退查找）")
    for k in ("window_title", "window_process"):
        if cfg.get(k):
            issues.append(f"窗口指纹：{k} = {cfg.get(k)!r}（新电脑若客户端不同需改）")

    # 其它 json/ini 配置里的绝对路径
    for pat in ("*.json", "*.ini", "*.cfg", "*.yaml", "*.yml"):
        for f in SRC.glob(pat):
            if f.name in ("config.json",):
                continue
            if f.stat().st_size > 2 * 1024 * 1024:
                continue
            try:
                txt = f.read_text(encoding="utf-8-sig", errors="replace")
            except Exception:
                continue
            if "\\Users\\" in txt or (":\\" in txt and "http" not in txt[:200]):
                for ln in txt.splitlines():
                    if "\\Users\\" in ln:
                        issues.append(f"{f.name}: {ln.strip()[:120]}")
                        break

    scan_lines = ["# 迁移体检报告（旧电脑残留项）", ""]
    if issues:
        scan_lines.append(f"共 {len(issues)} 条需要在新电脑确认：")
        scan_lines.append("")
        scan_lines.extend(f"- [ ] {i}" for i in issues)
    else:
        scan_lines.append("未发现绝对路径/旧句柄残留。")
    scan_lines.append("")
    scan_lines.append("## 排除清单（未进迁移包）")
    for d in sorted(EXCLUDE_DIRS):
        scan_lines.append(f"- {d}/")
    scan_lines.append("- 日志/录像/截图：logs/*.log、*.jsonl、*.mp4、*.png")
    scan_lines.append("- `.secrets/`（含 GitHub token，属凭据，**不要拷进 U 盘**）")
    if skipped_large:
        scan_lines.append("")
        scan_lines.append("## 超大文件（未复制，需按需单独拷）")
        for name, size in skipped_large:
            scan_lines.append(f"- {name}  {size / 1048576:.1f} MB")
    (DST / "MIGRATION_SCAN.txt").write_text("\n".join(scan_lines) + "\n", encoding="utf-8")
    print(f"[体检] {len(issues)} 条残留项 → MIGRATION_SCAN.txt")

    # ---------------- 清单 ----------------
    (DST / "FILE_MANIFEST.txt").write_text(
        "# 迁移包文件清单（相对路径 | 大小KB | sha1前12位）\n" +
        "\n".join(f"{n} | {(DST / n).stat().st_size / 1024:.1f} | {sha1_of(DST / n)}"
                  for n in copied) + "\n", encoding="utf-8")

    total = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file())
    print(f"[汇总] 迁移包：{DST}")
    print(f"[汇总] 文件数：{sum(1 for _ in DST.rglob('*') if _.is_file())}，"
          f"总大小：{total / 1048576:.1f} MB")
    print("[分布]")
    for k, v in sorted(dir_counts.items(), key=lambda kv: -kv[1]):
        print(f"   {k}: {v} 个")
    (DST / "_bundle_meta.json").write_text(json.dumps({
        "source": str(SRC), "dest": str(DST), "files": len(copied),
        "bytes": total, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "skipped_large": skipped_large, "issues": issues,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

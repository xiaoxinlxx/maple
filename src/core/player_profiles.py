"""player_profiles.py - 多角色预设目录的发现 / 合并 / 解析（C-278）

约定（per-character asset bundle）
--------------------------------
    assets/players/<角色名>/
        player_nametag.png      必需：铭牌模板（本端实机裁图，与角色名强相关）
        hat_left.png            建议：帽子左向模板
        hat_right.png           建议：帽子右向模板
        best.onnx               可选：该角色专用人物 YOLO（优先于 config.player_model_path）
        profile.json            可选：{"job": "ice_lightning", "player_hat_to_feet": 38, "note": "…"}

设计要点
--------
* **可移植**（SKILL.md Portability Rule）：只以 `PROJECT_ROOT` 为锚点，配置里存**相对路径**
  （`assets/players/<名>`），不写盘符；绝对路径只在本机运行时内部展开，不回写配置。
* **不猜**：目录里没有 `player_nametag.png` 就不算一个角色（避免把 `templates_candidate/`
  这类临时目录列进下拉框）；`profile.json` 解析失败只记 `error`，不打断扫描。
* **配置与目录合并**：`config.player_profiles` 里手写的条目**优先**（允许给同一角色改
  `job` / `player_hat_to_feet` / 指向别处的 `template_dir`），目录只补缺省值。
* 只读文件、不发任何输入、不碰游戏进程（runtime 侧可安全调用，含 Web 控制台）。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PLAYERS_DIR = os.path.join(PROJECT_ROOT, "assets", "players")
DEFAULT_TEMPLATE_DIR = os.path.join(PROJECT_ROOT, "assets", "templates")

# 没有它就当不成角色目录（铭牌是主锚点，帽子只是辅证）
REQUIRED_TEMPLATES: Tuple[str, ...] = ("player_nametag.png",)
OPTIONAL_TEMPLATES: Tuple[str, ...] = ("hat_left.png", "hat_right.png")
MODEL_FILENAME = "best.onnx"
PROFILE_FILENAME = "profile.json"
# profile.json 里认可的键（其余忽略，避免把临时字段带进 config）
_PROFILE_KEYS = ("job", "player_hat_to_feet", "note", "model")
DEFAULT_NAME = "default"


# ----------------------------------------------------------------- 路径工具
def players_root(root: Optional[str] = None) -> str:
    """角色根目录；`root` 可显式覆盖（测试用临时目录）。"""
    return os.path.abspath(root) if root else DEFAULT_PLAYERS_DIR


def _rel(path: str) -> str:
    """仓库内 → 相对路径（posix 风格，写进 config）；仓库外 → 原绝对路径。"""
    full = os.path.abspath(path)
    try:
        rel = os.path.relpath(full, PROJECT_ROOT)
    except ValueError:                 # 跨盘符
        return full
    return full.replace("\\", "/") if rel.startswith("..") else rel.replace("\\", "/")


def _abs(path: str) -> str:
    """相对路径按 `PROJECT_ROOT` 展开；绝对路径原样返回。"""
    text = str(path or "").strip().strip('"')
    if not text:
        return ""
    if os.path.isabs(text):
        return os.path.abspath(text)
    return os.path.abspath(os.path.join(PROJECT_ROOT, text.replace("/", os.sep)))


def sanitize_name(name: str) -> str:
    """目录名安全化：去掉路径分隔符与 Windows 非法字符，保留中文。"""
    bad = '<>:"/\\|?*'
    out = "".join(ch for ch in str(name or "").strip() if ch not in bad)
    out = out.strip(" .")
    return out[:48]


# ----------------------------------------------------------------- 扫描
_SCAN_CACHE: Dict[str, Any] = {"key": None, "data": {}, "at": 0.0}
_SCAN_TTL_SEC = 1.0        # Web 端 1Hz 拉状态，别每次都 stat 一遍


def _dir_signature(base: str) -> Tuple:
    """目录签名：子目录名 + mtime。变了才重扫。"""
    try:
        items = []
        with os.scandir(base) as it:
            for ent in it:
                try:
                    if ent.is_dir():
                        items.append((ent.name, ent.stat().st_mtime_ns))
                except OSError:
                    continue
        items.sort()
        return (os.path.abspath(base), tuple(items))
    except OSError:
        return (os.path.abspath(base), ())


def _read_profile_json(folder: str) -> Tuple[Dict[str, Any], str]:
    """读 `<folder>/profile.json`；返回 (内容, 错误说明)。"""
    path = os.path.join(folder, PROFILE_FILENAME)
    if not os.path.isfile(path):
        return {}, ""
    try:
        with open(path, encoding="utf-8-sig") as fp:
            raw = json.load(fp)
    except (OSError, ValueError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return {}, "profile.json 不是对象"
    out: Dict[str, Any] = {}
    for key in _PROFILE_KEYS:
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    if "player_hat_to_feet" in out:
        try:
            out["player_hat_to_feet"] = float(out["player_hat_to_feet"])
        except (TypeError, ValueError):
            out.pop("player_hat_to_feet", None)
    if "job" in out:
        out["job"] = str(out["job"]).strip().lower()
    return out, ""


def scan_player_dirs(root: Optional[str] = None, use_cache: bool = True) -> Dict[str, Dict[str, Any]]:
    """扫描 `assets/players/*`，返回 `{角色名: 元数据}`（按名称排序，稳定输出）。

    单条元数据：
        {"name", "template_dir" (相对路径), "template_dir_abs", "model" (相对|""),
         "model_abs", "job", "player_hat_to_feet" (float|None), "note",
         "templates_missing": [...], "profile_error": str, "source": "dir"}
    """
    base = players_root(root)
    key = _dir_signature(base)
    now = time.time()
    if use_cache and _SCAN_CACHE["key"] == key and (now - _SCAN_CACHE["at"]) < _SCAN_TTL_SEC:
        return dict(_SCAN_CACHE["data"])

    found: Dict[str, Dict[str, Any]] = {}
    try:
        names = sorted((n for n in os.listdir(base)
                        if os.path.isdir(os.path.join(base, n))),
                       key=lambda s: s.casefold())
    except OSError:
        names = []

    for name in names:
        if name.startswith(".") or name.startswith("_"):
            continue
        folder = os.path.join(base, name)
        have = {f for f in REQUIRED_TEMPLATES if os.path.isfile(os.path.join(folder, f))}
        if not have:
            continue                      # 不是角色目录（例如临时目录）
        missing = [f for f in OPTIONAL_TEMPLATES
                   if not os.path.isfile(os.path.join(folder, f))]
        prof, err = _read_profile_json(folder)
        model = os.path.join(folder, str(prof.get("model") or MODEL_FILENAME))
        model_abs = os.path.abspath(model) if os.path.isfile(model) else ""
        found[name] = {
            "name": name,
            "template_dir": _rel(folder),
            "template_dir_abs": os.path.abspath(folder),
            "model": _rel(model_abs) if model_abs else "",
            "model_abs": model_abs,
            "job": str(prof.get("job") or "").strip().lower(),
            "player_hat_to_feet": prof.get("player_hat_to_feet"),
            "note": str(prof.get("note") or ""),
            "templates_missing": missing,
            "profile_error": err,
            "source": "dir",
        }

    _SCAN_CACHE.update({"key": key, "data": found, "at": now})
    return dict(found)


# ----------------------------------------------------------------- 合并
def merge_profiles(
    cfg_profiles: Optional[Dict[str, Any]] = None,
    discovered: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """合并 `config.player_profiles` 与目录扫描结果。

    规则：
      * 顺序：config 里已有的键先（保持用户书写顺序），目录新增的按名称排后面；
      * 同一个角色：config 的值优先，目录只补 `template_dir` / `model` / `job` /
        `player_hat_to_feet` 的空位；
      * config 里指向不存在目录的条目**保留**（可能是别名或尚未拷素材），
        但要如实标记 `template_dir_exists=False`，前端提示"目录不存在"。
    """
    cfg_profiles = cfg_profiles if isinstance(cfg_profiles, dict) else {}
    discovered = discovered or {}
    merged: Dict[str, Dict[str, Any]] = {}

    for name, raw in cfg_profiles.items():
        entry = dict(raw) if isinstance(raw, dict) else {}
        tpl = _abs(entry.get("template_dir") or "")
        entry["name"] = str(name)
        entry["template_dir"] = _rel(tpl) if tpl else ""
        entry["template_dir_abs"] = tpl
        entry["template_dir_exists"] = bool(tpl and os.path.isdir(tpl))
        if not entry.get("model_abs") and entry.get("model"):
            mpath = _abs(str(entry["model"]))
            entry["model_abs"] = mpath if os.path.isfile(mpath) else ""
        entry.setdefault("source", "config")
        disc = discovered.get(str(name))
        if disc:
            entry["source"] = "config+dir"
            if not entry["template_dir_abs"]:
                entry["template_dir"] = disc["template_dir"]
                entry["template_dir_abs"] = disc["template_dir_abs"]
                entry["template_dir_exists"] = True
            if not entry.get("model_abs") and disc.get("model_abs"):
                entry["model"] = disc["model"]
                entry["model_abs"] = disc["model_abs"]
            for key in ("job", "player_hat_to_feet", "note"):
                if entry.get(key) in (None, "", 0) and disc.get(key) not in (None, "", 0):
                    entry[key] = disc[key]
        merged[str(name)] = entry

    for name, disc in discovered.items():
        if name in merged:
            continue
        entry = dict(disc)
        entry["template_dir_exists"] = True
        merged[name] = entry

    return merged


def profile_names(
    cfg_profiles: Optional[Dict[str, Any]] = None,
    root: Optional[str] = None,
) -> List[str]:
    """下拉框用的角色名列表（config ∪ 目录，去重、稳定顺序）。"""
    return list(merge_profiles(cfg_profiles, scan_player_dirs(root)).keys())


# ----------------------------------------------------------------- 解析
def resolve_profile(
    name: str,
    cfg: Optional[Dict[str, Any]] = None,
    root: Optional[str] = None,
) -> Dict[str, Any]:
    """把预设名解析成 run_grind 真正要用的值。

    返回 `{"name", "origin", "template_dir", "model_path", "job",
           "player_hat_to_feet", "note", "warnings": [...]}`
    其中 `template_dir` / `model_path` 是**绝对路径或空串**，可直接用。

    取值顺序（"角色目录优先、config 兜底"）：
      模板目录：profile.template_dir → assets/players/<名>（存在）→ assets/templates
      人物模型：profile.model → assets/players/<名>/best.onnx → config.player_model_path
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    name = str(name or "").strip() or DEFAULT_NAME
    warnings: List[str] = []
    discovered = scan_player_dirs(root)
    merged = merge_profiles(cfg.get("player_profiles") or {}, discovered)
    entry = merged.get(name) or {}

    origin = str(entry.get("source") or ("dir" if name in discovered else "none"))
    if name not in merged:
        warnings.append(f"未找到角色预设「{name}」，模板/模型全部走 config 默认值")

    tpl_abs = str(entry.get("template_dir_abs") or "")
    if not tpl_abs:
        disc = discovered.get(name) or {}
        tpl_abs = str(disc.get("template_dir_abs") or "")
    if not tpl_abs or not os.path.isdir(tpl_abs):
        if tpl_abs:
            warnings.append(f"模板目录不存在：{_rel(tpl_abs)}")
        tpl_abs = DEFAULT_TEMPLATE_DIR

    model_abs = str(entry.get("model_abs") or "")
    if not model_abs:
        model_abs = str((discovered.get(name) or {}).get("model_abs") or "")
    model_from = "角色目录" if model_abs else ""
    if not model_abs:
        cfg_model = _abs(str(cfg.get("player_model_path") or ""))
        if cfg_model and os.path.isfile(cfg_model):
            model_abs, model_from = cfg_model, "config"
        elif cfg_model:
            warnings.append(f"config.player_model_path 不存在：{_rel(cfg_model)}")
            model_abs = ""

    hat = entry.get("player_hat_to_feet")
    if hat is None:
        hat = (discovered.get(name) or {}).get("player_hat_to_feet")
    if hat is not None:
        try:
            hat = float(hat)
        except (TypeError, ValueError):
            hat = None

    return {
        "name": name,
        "origin": origin,
        "template_dir": tpl_abs,
        "template_dir_rel": _rel(tpl_abs) if tpl_abs else "",
        "template_dir_is_default": os.path.abspath(tpl_abs) == os.path.abspath(DEFAULT_TEMPLATE_DIR),
        "model_path": model_abs,
        "model_path_rel": _rel(model_abs) if model_abs else "",
        "model_from": model_from,
        "job": str(entry.get("job") or "").strip().lower(),
        "player_hat_to_feet": hat,
        "note": str(entry.get("note") or ""),
        "warnings": warnings,
    }


# ----------------------------------------------------------------- 持久化
def persist_profile(cfg: Dict[str, Any], name: str, root: Optional[str] = None) -> Dict[str, Any]:
    """把某个角色名写进 `cfg["player_profiles"]` 并设为当前，返回摘要。

    * 只**补缺省**，不覆盖用户手写的 `job` / `player_hat_to_feet` / `template_dir`；
    * 路径一律写相对路径（可移植）；找不到目录时仍允许写入（别名场景），
      但返回 `found=False` 让调用方提示。
    """
    name = sanitize_name(name) or DEFAULT_NAME
    disc = scan_player_dirs(root).get(name) or {}
    profs = cfg.setdefault("player_profiles", {})
    if not isinstance(profs, dict):
        profs = {}
        cfg["player_profiles"] = profs
    entry = profs.get(name)
    if not isinstance(entry, dict):
        entry = {}
        profs[name] = entry
    filled: List[str] = []
    if disc:
        if not entry.get("template_dir"):
            entry["template_dir"] = disc["template_dir"]
            filled.append("template_dir")
        if not entry.get("model") and disc.get("model"):
            entry["model"] = disc["model"]
            filled.append("model")
        for key in ("job", "player_hat_to_feet", "note"):
            if entry.get(key) in (None, "", 0) and disc.get(key) not in (None, "", 0):
                entry[key] = disc[key]
                filled.append(key)
    cfg["player_profile"] = name
    return {"name": name, "found": bool(disc), "filled": filled,
            "template_dir": str(entry.get("template_dir") or "")}

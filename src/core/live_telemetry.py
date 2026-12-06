"""C-280 / D-229：主程序 ↔ 网页控制面的**轻量只读状态交换**。

为什么不走 socket/队列：`tools/run_grind.py` 是 40Hz 的控制热循环，网页只是"看"，
任何带锁/带网络抖动的通道都会把延迟上限塞进主循环。这里只用三个文件：

    logs/live_telemetry.json    生产者 = run_grind（原子写，默认 5Hz）
    logs/live_preview.lease     生产者 = web（每次 /api/frame 续租，含 override 标志）
    logs/live_preview.jpg       生产者 = run_grind，**仅当租约有效且未接管时**才写

三条硬规则（对应 SKILL.md 的非阻塞热循环 / 零空闲浪费 / 可移植性）：

1. **原子写**：先写同目录 `.tmp` 再 `os.replace`。读侧永远看到完整 JSON，
   不会读到半截（Windows 上 `os.replace` 是原子的）。
2. **零空闲浪费**：没有网页访问 → 租约过期 → 主程序不调 `draw_debug`、不编码 JPEG；
   遥控端不看时，这块开销严格为 0（只有一次 `os.path.getmtime` 级的文件读）。
3. **路径只存相对值**：`config.json` 里 `live_telemetry.file` / `preview.file`
   都是仓库相对路径，运行时用 `PROJECT_ROOT` 展开，不出现盘符。

失败一律**吞掉**：遥测是旁路，写失败绝不能让主循环抛异常。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "file": "logs/live_telemetry.json",
    "hz": 5.0,
    "stale_sec": 3.0,
    "preview": {
        "enabled": True,
        "file": "logs/live_preview.jpg",
        "lease_file": "logs/live_preview.lease",
        "lease_ttl_sec": 2.5,
        "hz": 6.0,
        "quality": 70,
        "scale": 0.75,
        "draw": True,
    },
}


# ---------------------------------------------------------------- 路径
def _abs(path: str, root: Optional[str] = None) -> str:
    """相对路径按仓库根展开（可移植性规范）；绝对路径原样返回。"""
    text = str(path or "").strip()
    if not text:
        return ""
    if os.path.isabs(text):
        return text
    return os.path.join(root or PROJECT_ROOT, text.replace("/", os.sep))


def resolve_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """把 `config.live_telemetry` 与默认值合并（浅层 + preview 一层）。"""
    cfg = dict(DEFAULTS)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k == "preview" and isinstance(v, dict):
                pv = dict(DEFAULTS["preview"])
                pv.update(v)
                cfg["preview"] = pv
            else:
                cfg[k] = v
    return cfg


def telemetry_path(cfg: Optional[Dict[str, Any]] = None,
                   root: Optional[str] = None) -> str:
    return _abs(resolve_config(cfg).get("file") or DEFAULTS["file"], root)


def preview_path(cfg: Optional[Dict[str, Any]] = None,
                 root: Optional[str] = None) -> str:
    return _abs((resolve_config(cfg).get("preview") or {}).get("file"), root)


def lease_path(cfg: Optional[Dict[str, Any]] = None,
               root: Optional[str] = None) -> str:
    return _abs((resolve_config(cfg).get("preview") or {}).get("lease_file"), root)


# ---------------------------------------------------------------- 原子读写
def atomic_write_bytes(path: str, data: bytes) -> bool:
    if not path or data is None:
        return False
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)          # 原子替换：读侧永不见半截文件
        return True
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return False


def atomic_write_json(path: str, obj: Dict[str, Any]) -> bool:
    try:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        return False
    return atomic_write_bytes(path, raw)


def read_json(path: str, stale_sec: float = 0.0,
              now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """读 JSON；`stale_sec>0` 时按 mtime 判过期（过期返回 None）。"""
    try:
        if not path or not os.path.isfile(path):
            return None
        if stale_sec > 0:
            age = (now if now is not None else time.time()) - os.path.getmtime(path)
            if age > float(stale_sec):
                return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def read_bytes(path: str, max_age_sec: float = 0.0,
               now: Optional[float] = None) -> Optional[bytes]:
    try:
        if not path or not os.path.isfile(path):
            return None
        if max_age_sec > 0:
            age = (now if now is not None else time.time()) - os.path.getmtime(path)
            if age > float(max_age_sec):
                return None
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        return None


# ---------------------------------------------------------------- 生产者（run_grind 侧）
class TelemetryWriter:
    """带节流的原子写。`publish()` 在热循环里被调，不做任何阻塞操作。"""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None,
                 root: Optional[str] = None) -> None:
        self.cfg = resolve_config(cfg)
        self.enabled = bool(self.cfg.get("enabled", True))
        self.path = telemetry_path(cfg, root)
        self.hz = max(0.2, float(self.cfg.get("hz") or 5.0))
        self._interval = 1.0 / self.hz
        self._last_at = 0.0
        self.fail_count = 0
        self.write_count = 0

    def publish(self, payload: Dict[str, Any], force: bool = False) -> bool:
        """默认按 `hz` 节流；`force=True` 立即写（收尾/状态突变时用）。"""
        if not self.enabled:
            return False
        now = time.time()
        if not force and (now - self._last_at) < self._interval:
            return False
        self._last_at = now
        body = dict(payload or {})
        body.setdefault("ts", round(now, 3))
        body.setdefault("pid", os.getpid())
        ok = atomic_write_json(self.path, body)
        if ok:
            self.write_count += 1
        else:
            self.fail_count += 1
        return ok


class PreviewLease:
    """租约读侧 + JPEG 写侧（挂在 run_grind 上）。"""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None,
                 root: Optional[str] = None) -> None:
        pv = resolve_config(cfg)["preview"]
        self.enabled = bool(pv.get("enabled", True))
        self.jpg_path = _abs(pv.get("file"), root)
        self.lease_file = _abs(pv.get("lease_file"), root)
        self.ttl = max(0.2, float(pv.get("lease_ttl_sec") or 2.5))
        self.hz = max(0.2, float(pv.get("hz") or 6.0))
        self.quality = int(pv.get("quality") or 70)
        self.scale = float(pv.get("scale") or 1.0)
        self.draw = bool(pv.get("draw", True))
        self._interval = 1.0 / self.hz
        self._last_jpeg_at = 0.0
        self.encode_count = 0
        self._last_logged_active = False

    def state(self, now: Optional[float] = None) -> Tuple[bool, bool]:
        """返回 `(lease_active, override_active)`；只读一个几十字节的 JSON。"""
        if not self.enabled:
            return False, False
        info = read_json(self.lease_file, stale_sec=self.ttl, now=now)
        if not info:
            return False, False
        return True, bool(info.get("override"))

    def active(self, now: Optional[float] = None) -> bool:
        return self.state(now)[0]

    def due(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else float(now)
        return (now - self._last_jpeg_at) >= self._interval

    def publish_jpeg(self, jpeg: bytes, now: Optional[float] = None) -> bool:
        self._last_jpeg_at = time.time() if now is None else float(now)
        ok = atomic_write_bytes(self.jpg_path, jpeg)
        if ok:
            self.encode_count += 1
        return ok


# ---------------------------------------------------------------- 消费侧（web 侧）
def read_telemetry(cfg: Optional[Dict[str, Any]] = None,
                   now: Optional[float] = None, root: Optional[str] = None
                   ) -> Optional[Dict[str, Any]]:
    c = resolve_config(cfg)
    if not bool(c.get("enabled", True)):
        return None
    return read_json(_abs(c.get("file"), root),
                     stale_sec=float(c.get("stale_sec") or 3.0), now=now)


def touch_lease(cfg: Optional[Dict[str, Any]] = None, override: bool = False,
                root: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> bool:
    """网页每次取帧都续租（写时间戳 + 接管标志）。主程序靠它决定要不要画/编码。"""
    pv = resolve_config(cfg)["preview"]
    body = {"ts": round(time.time(), 3), "override": bool(override)}
    if extra:
        body.update(extra)
    return atomic_write_json(_abs(pv.get("lease_file"), root), body)


def read_preview_jpeg(cfg: Optional[Dict[str, Any]] = None,
                      now: Optional[float] = None, root: Optional[str] = None
                      ) -> Optional[bytes]:
    pv = resolve_config(cfg)["preview"]
    if not bool(pv.get("enabled", True)):
        return None
    # 容忍半个租约周期的延迟：主程序按 preview.hz 写，卡一帧不算过期
    ttl = max(0.2, float(pv.get("lease_ttl_sec") or 2.5))
    return read_bytes(_abs(pv.get("file"), root), max_age_sec=ttl, now=now)

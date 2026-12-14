"""wecom_notify.py - 企业微信 Webhook 旁路播报（C-357）

设计约束（AGENTS.md §5）：
- **只读旁路**：只读 `logs/live_telemetry.json` 与 `logs/live_preview.jpg`，绝不写。
- **独立守护线程**：不进入 ControlWorker(40Hz) / VisionWorker 的任何循环，靠 `time.sleep(1)` 自身节流。
- **零阻塞网络**：HTTP 超时 3~5s，所有异常吞掉并计数，绝不影响挂机主进程。

播报内容：
1) 即时告警：测谎 `override_active` false→true、角色死亡（hp 触底边沿）、主程序心跳停止（异常退出）。
2) 定时战报：按 `exp_interval_min` 汇总 地图/平台/运行时长/本次总经验/实时与平均经验每小时。
3) 选了 `send_preview_image` 且 `logs/live_preview.jpg` 新鲜时，附一张 image（base64+md5）。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "webhook_url": "",
    # C-358：token 不入库（AGENTS §4.6）——优先读这个文件（相对项目根）。
    # 只在 webhook_url 为空时使用；文件首尾空白/BOM 会清掉。
    "webhook_url_file": "",
    "exp_interval_min": 15,
    "alert_override": True,
    "alert_dead": True,
    "send_preview_image": True,
}

PREVIEW_FRESH_SEC = 3.0      # 截图新鲜度窗口
TELEMETRY_STALE_SEC = 30.0   # 心跳停止判定（running=true 但 ts 不更新）
# C-359：死亡告警**只认实锤信号**（DeathDialogDetector 的 dead 或 FSM 的 DEAD），
# 严禁用 hp_ratio 判死 —— 当前 status_bars 未标定（bars_trusted=false）时 hp 常读成 0% 伪值。
DEAD_COOLDOWN_SEC = 120.0    # 同一轮死亡最多推一次的冷却窗
HTTP_TIMEOUT = 4.0


def load_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """把 `config.notify.wecom` 与默认值合并（缺项补默认，不抛异常）。"""
    raw = ((cfg or {}).get("notify") or {}).get("wecom") or {}
    out = dict(DEFAULTS)
    for k, v in raw.items():
        out[k] = v
    try:
        out["exp_interval_min"] = max(1.0, float(out.get("exp_interval_min") or 15))
    except Exception:
        out["exp_interval_min"] = 15.0
    out["enabled"] = bool(out.get("enabled"))
    for k in ("alert_override", "alert_dead", "send_preview_image"):
        out[k] = bool(out.get(k, DEFAULTS[k]))
    out["webhook_url"] = str(out.get("webhook_url") or "").strip()
    out["webhook_url_file"] = str(out.get("webhook_url_file") or "").strip()
    return out


def resolve_webhook(cfg: Dict[str, Any], root: str) -> str:
    """解析最终 Webhook：`webhook_url` 优先；为空则读 `webhook_url_file`（相对 root）。"""
    wc = load_cfg(cfg)
    url = wc.get("webhook_url") or ""
    if url:
        return url
    rel = wc.get("webhook_url_file") or ""
    if not rel:
        return ""
    p = rel if os.path.isabs(rel) else os.path.join(root, rel)
    try:
        with open(p, "r", encoding="utf-8-sig") as fp:
            return fp.read().strip()
    except Exception:
        return ""


def _md5_b64(data: bytes) -> Tuple[str, str]:
    return base64.b64encode(data).decode("ascii"), hashlib.md5(data).hexdigest()


class WecomNotifier:
    """旁路播报器。`post` 可注入（测试用），默认 urllib。"""

    def __init__(self, cfg: Dict[str, Any], root: str,
                 log: Optional[Callable[[str], None]] = None,
                 post: Optional[Callable[[Dict[str, Any]], bool]] = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.cfg = load_cfg(cfg)
        self.root = root
        self.log = log or (lambda _m: None)
        self._post_override = post
        self.clock = clock
        self._tele = os.path.join(root, ((cfg or {}).get("live_telemetry") or {}).get(
            "file") or "logs/live_telemetry.json")
        self._preview = os.path.join(root, (
            ((cfg or {}).get("live_telemetry") or {}).get("preview") or {}
        ).get("file") or "logs/live_preview.jpg")

        # 状态
        self._prev_override = False
        self._prev_hp: Optional[float] = None
        self._last_tele_ts: Optional[float] = None
        self._last_report_at = 0.0
        self._dead_alerted = False
        self._dead_last_at = 0.0
        self._dead_prev = False
        self._exit_alerted = False
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.stats: Dict[str, int] = {"sent": 0, "failed": 0, "skipped": 0}
        # 初始化时就把最终 URL 解析出来（inline 优先，其次 webhook_url_file）
        self.webhook_url = resolve_webhook(cfg, root)

    # ---------------- 底层发送 ----------------
    def _post(self, payload: Dict[str, Any]) -> bool:
        if self._post_override is not None:
            try:
                ok = bool(self._post_override(payload))
            except Exception as exc:                        # noqa: BLE001
                self.stats["failed"] += 1
                self.log(f"[notify] post 回调异常：{exc}")
                return False
            self.stats["sent" if ok else "failed"] += 1
            return ok
        url = self.webhook_url or resolve_webhook(self.cfg, self.root)
        if not url:
            self.stats["skipped"] += 1
            return False
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                _ = resp.read(4096)
            self.stats["sent"] += 1
            return True
        except Exception as exc:                            # noqa: BLE001
            self.stats["failed"] += 1
            self.log(f"[notify] 发送失败（已忽略）：{type(exc).__name__}: {exc}")
            return False

    @staticmethod
    def md_payload(content: str) -> Dict[str, Any]:
        return {"msgtype": "markdown", "markdown": {"content": content}}

    @staticmethod
    def text_payload(content: str) -> Dict[str, Any]:
        return {"msgtype": "text", "text": {"content": content}}

    def image_payload(self, data: bytes) -> Dict[str, Any]:
        b64, md5 = _md5_b64(data)
        return {"msgtype": "image", "image": {"base64": b64, "md5": md5}}

    # ---------------- 数据读取（只读） ----------------
    def read_telemetry(self) -> Optional[Dict[str, Any]]:
        try:
            with open(self._tele, "r", encoding="utf-8") as fp:
                return json.load(fp)
        except Exception:
            return None

    def read_preview(self) -> Optional[bytes]:
        try:
            age = self.clock() - os.path.getmtime(self._preview)
            if age > PREVIEW_FRESH_SEC:
                return None
            with open(self._preview, "rb") as fp:
                return fp.read()
        except Exception:
            return None

    def _maybe_send_image(self) -> None:
        if not self.cfg.get("send_preview_image"):
            return
        data = self.read_preview()
        if not data:
            return
        self._post(self.image_payload(data))

    # ---------------- 文案 ----------------
    @staticmethod
    def _fmt_num(v: Any, nd: int = 0) -> str:
        try:
            return f"{float(v):,.{nd}f}"
        except Exception:
            return "-"

    def build_override_msg(self, tele: Dict[str, Any]) -> str:
        mid = tele.get("map_id") or "?"
        gt = tele.get("override_game_type") or tele.get("override_phase") or "测谎"
        x = tele.get("world_x")
        y = tele.get("world_y")
        plat = tele.get("platform_id")
        return (f"## ⚠️ 触发测谎\n"
                f"> 类型：**{gt}**\n"
                f"> 地图：**{mid}**（平台 {plat}）\n"
                f"> 坐标：<font color=\"warning\">({self._fmt_num(x, 1)}, {self._fmt_num(y, 1)})</font>\n"
                f"> 状态：`{tele.get('fsm_state') or '-'}`  FPS {self._fmt_num(tele.get('fps'), 1)}\n"
                f"> 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

    @staticmethod
    def is_dead(tele: Optional[Dict[str, Any]]) -> bool:
        """**只认实锤**：`dead is True` 或 `state/fsm_state == "DEAD"`。

        绝不看 `hp` / `hp_ratio`：怀旧服 status_bars 尚未标定（`bars_trusted=false`）时
        血条像素经常被读成 0%，据此判死会疯狂误报。
        """
        if not tele:
            return False
        if tele.get("dead") is True:
            return True
        for key in ("state", "fsm_state", "bot_state"):
            if str(tele.get(key) or "").strip().upper() == "DEAD":
                return True
        return False

    def build_dead_msg(self, tele: Dict[str, Any]) -> str:
        # C-359：血条未标定（bars_trusted=false）时不显示 HP 百分比，避免误导
        if tele.get("bars_trusted", True):
            hp_line = f"> HP：{self._fmt_num((tele.get('hp') or 0) * 100, 1)}%\n"
        else:
            hp_line = "> 血条：未标定（bars_trusted=false，不显示）\n"
        return (f"## ☠️ 角色死亡\n"
                f"> 地图：**{tele.get('map_id') or '?'}**（平台 {tele.get('platform_id')}）\n"
                f"> 坐标：({self._fmt_num(tele.get('world_x'), 1)}, {self._fmt_num(tele.get('world_y'), 1)})\n"
                + hp_line
                + f"> 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

    def build_exit_msg(self, tele: Optional[Dict[str, Any]]) -> str:
        mid = (tele or {}).get("map_id") or "?"
        return (f"## 🔴 主程序心跳停止（疑似异常退出）\n"
                f"> 最后地图：**{mid}**\n"
                f"> 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

    def build_exp_report(self, tele: Dict[str, Any], elapsed_s: Optional[float] = None) -> str:
        el = float(elapsed_s if elapsed_s is not None else (tele.get("elapsed") or 0.0))
        h, rem = divmod(int(el), 3600)
        m, s = divmod(rem, 60)
        gain = tele.get("total_gain") or 0
        rt = tele.get("realtime_exp_per_hour")
        avg = tele.get("avg_exp_per_hour") or tele.get("exp_hour")
        pct = tele.get("exp_percent")
        pct_txt = f"{self._fmt_num(pct, 2)}%" if pct is not None else "-"
        return (f"## 📊 经验战报（每 {self._fmt_num(self.cfg.get('exp_interval_min'), 0)} 分钟）\n"
                f"> 地图：**{tele.get('map_id') or '?'}**（平台 {tele.get('platform_id')}）\n"
                f"> 运行时长：**{h:02d}:{m:02d}:{s:02d}**\n"
                f"> 本次总经验：**{self._fmt_num(gain)}**\n"
                f"> 实时经验/小时：**{self._fmt_num(rt)}**\n"
                f"> 平均经验/小时：**{self._fmt_num(avg)}**\n"
                f"> 经验条：{pct_txt}　HP {self._fmt_num((tele.get('hp') or 0) * 100, 0)}%　"
                f"FPS {self._fmt_num(tele.get('fps'), 1)}\n"
                f"> 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

    # ---------------- 一次轮询（纯逻辑，测试直调） ----------------
    def tick_once(self, now: Optional[float] = None) -> List[str]:
        """执行一次检查，返回本次触发的事件名列表（便于测试断言）。"""
        now = self.clock() if now is None else float(now)
        events: List[str] = []
        tele = self.read_telemetry()
        if tele is None:
            self.stats["skipped"] += 1
            return events

        # 心跳（异常退出）：running=true 但 ts 长时间不更新
        ts = tele.get("ts")
        try:
            ts_f = float(ts) if ts is not None else None
        except Exception:
            ts_f = None
        if ts_f is not None:
            if self._last_tele_ts is not None and tele.get("running") and \
                    (ts_f - self._last_tele_ts) < 1e-9:
                stale = now - float(ts_f)
                if stale > TELEMETRY_STALE_SEC and not self._exit_alerted:
                    self._post(self.md_payload(self.build_exit_msg(tele)))
                    self._exit_alerted = True
                    events.append("exit")
            self._last_tele_ts = ts_f
        if tele.get("running"):
            self._exit_alerted = False

        # 1) 测谎边沿 false → true
        ov = bool(tele.get("override_active"))
        if ov and not self._prev_override and self.cfg.get("alert_override"):
            self._post(self.md_payload(self.build_override_msg(tele)))
            self._maybe_send_image()
            events.append("override")
        self._prev_override = ov

        # 2) 死亡：**只认 dead==True / state=="DEAD"**（C-359）
        #    边沿触发 + 冷却去重：同一轮死亡只推一次，恢复存活后重置。
        dead_now = self.is_dead(tele)
        if (self.cfg.get("alert_dead") and dead_now and not self._dead_prev
                and (now - self._dead_last_at) >= DEAD_COOLDOWN_SEC):
            self._post(self.md_payload(self.build_dead_msg(tele)))
            self._maybe_send_image()
            self._dead_alerted = True
            self._dead_last_at = now
            events.append("dead")
        if not dead_now:
            self._dead_alerted = False        # 复活 → 重置，下一轮可再报
            self._dead_prev = False
        else:
            self._dead_prev = True
        # 兼容：外部若读 `_prev_hp` 仍保留字段，但**不再**参与判死
        try:
            self._prev_hp = float(tele.get("hp")) if tele.get("hp") is not None else None
        except Exception:
            self._prev_hp = None

        # 3) 定时战报
        interval = float(self.cfg.get("exp_interval_min") or 15) * 60.0
        if interval > 0 and (self._last_report_at <= 0 or (now - self._last_report_at) >= interval):
            if self._last_report_at > 0:      # 首轮不报，避免刚启动就刷屏
                self._post(self.md_payload(self.build_exp_report(tele)))
                events.append("exp_report")
            self._last_report_at = now
        return events

    # ---------------- 守护线程 ----------------
    def _loop(self) -> None:
        self.log(f"[notify] 企业微信播报已启动（间隔 {self.cfg.get('exp_interval_min')}min）")
        try:
            while not self._stop.is_set():
                try:
                    self.tick_once()
                except Exception as exc:                    # noqa: BLE001
                    self.log(f"[notify] tick 异常（已忽略）：{type(exc).__name__}: {exc}")
                self._stop.wait(1.0)
        finally:
            self.log("[notify] 企业微信播报已退出")

    def start(self) -> bool:
        if not self.cfg.get("enabled"):
            self.log("[notify] notify.wecom.enabled=false → 不启动")
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="wecom-notify",
                                        daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    # ---------------- 手动测试入口 ----------------
    def send_test(self) -> bool:
        """发一条测试消息（CLI / 网页按钮共用）。"""
        tele = self.read_telemetry() or {}
        content = ("## ✅ 企业微信播报测试\n"
                   f"> 来自 `wecom_notify` 旁路模块\n"
                   f"> 当前地图：**{tele.get('map_id') or '未运行'}**\n"
                   f"> enabled={self.cfg.get('enabled')}　间隔={self.cfg.get('exp_interval_min')}min　"
                   f"附截图={self.cfg.get('send_preview_image')}\n"
                   f"> 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
        ok = self._post(self.md_payload(content))
        if self.cfg.get("send_preview_image"):
            self._maybe_send_image()
        return ok

"""override_server.py —— 高优先级小游戏接管回环 TCP NDJSON 服务端（SKILL.md Phase 6）

协议与并发不变式（严格对齐 `SKILL.md` Phase 6 §1）：
  1. **仅绑回环**：默认 ``127.0.0.1:24910``，拒绝任何非回环绑定地址；``TCP_NODELAY=1``，
     单行上限 **64 KB**（超限立即断开）。
  2. **静默与回执**：请求带 ``"noreply": true`` 时静默执行零回包；否则回显 ``"id"`` 与
     ``{"ok": true/false, ...}\\n``。
  3. **操作集**：``ping`` / ``start``（``ttl_ms`` 夹 ``500..30000`` 默认 ``2000``、
     ``mouse_mode`` / ``release_all`` / ``game_type`` / ``phase``）/ ``heartbeat`` /
     ``move_rel``（相对位移 ``dx/dy`` → ``KeySink.mouse_move`` / ``MM``）/ ``move_px`` /
     ``mouse_button``（``button`` + ``down`` → ``KeySink.mouse_button`` / ``MB``·``MU``）/
     ``mouse_down`` / ``mouse_up`` / ``click`` / ``release_all`` / ``end``。
  4. **所有权与断线重连抢占**：未激活返回 ``code="not_active"``，非持有 socket 返回
     ``code="not_owner"``；新客户端发 ``start`` 允许干净抢占（``session_seq`` 递增、
     释放旧持有者按键）。
  5. **60Hz 合并移动线程（``KvmOverrideMover``）**：``noreply`` 的 ``move_px`` 走
     latest-wins 单工作线程，不持 ``_state_lock``；严格遵循锁顺序 DAG：
     ``_state_lock`` → ``flush pending move`` → ``hid_lock`` → ``_stats_lock``。
  6. **防粘键看门狗**：30ms 节拍监控 TTL 过期，叠加 socket ``finally`` 兜底：
     任何断连/超时/漏发 ``end`` 都会自动松开所有鼠标/键盘按键、恢复 ``mouse_mode``、
     清零接管态并触发恢复回调。

零本地 Win32 合成输入、零本地抓屏、零内存读取（满足 `tools/scan_boundaries.py`）。
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time
from typing import Any, Callable, Dict, Optional, Set, Tuple

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 24910
MAX_LINE_BYTES = 65536
MIN_TTL_MS = 500
MAX_TTL_MS = 30000
DEFAULT_TTL_MS = 2000
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
VALID_BUTTONS = {"left", "right", "middle"}


def px_to_hid16(coord: float, dim: float) -> int:
    """SKILL.md Phase 6：把像素坐标 ``(coord, dim)`` 映射到有符号 16 位 HID ``[-32768..32767]``。"""
    d = float(dim)
    if not (math.isfinite(d) and d > 0.0):
        raise ValueError(f"非法尺寸 dim={dim!r}")
    c = float(coord)
    if not math.isfinite(c):
        raise ValueError(f"非法坐标 coord={coord!r}")
    clamped = max(0.0, min(d - 1.0, c))
    val = int(round(((clamped + 0.5) / d) * 65535.0)) - 32768
    return max(-32768, min(32767, val))


def _clamp_ttl_ms(raw: Any) -> int:
    try:
        v = float(raw)
        if not math.isfinite(v):
            return DEFAULT_TTL_MS
        return max(MIN_TTL_MS, min(MAX_TTL_MS, int(v)))
    except (TypeError, ValueError):
        return DEFAULT_TTL_MS


class KvmOverrideMover:
    """60Hz ``move_px`` 合并工作线程（latest-wins，绝不持 ``_state_lock``）。"""

    def __init__(self, exec_fn: Callable[[float, float, float, float], None]) -> None:
        self._exec_fn = exec_fn
        self._move_lock = threading.Lock()
        self._pending: Optional[Tuple[float, float, float, float]] = None
        self._evt = threading.Event()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.submitted = 0
        self.executed = 0
        self.coalesced = 0

    def start(self) -> "KvmOverrideMover":
        if self._thread is None or not self._thread.is_alive():
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._run, name="override-mover", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_evt.set()
        self._evt.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)

    def submit(self, x: float, y: float, width: float, height: float) -> None:
        with self._move_lock:
            if self._pending is not None:
                self.coalesced += 1
            self._pending = (float(x), float(y), float(width), float(height))
            self.submitted += 1
            self._evt.set()

    def clear(self) -> None:
        with self._move_lock:
            self._pending = None

    def flush(self) -> bool:
        """同步冲刷最后一次待发移动（严格在离散点击/松键/结束前调用）。"""
        with self._move_lock:
            item = self._pending
            self._pending = None
        if item is None:
            return False
        self._exec_fn(*item)
        self.executed += 1
        return True

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            self._evt.wait(0.05)
            self._evt.clear()
            while not self._stop_evt.is_set():
                with self._move_lock:
                    item = self._pending
                    self._pending = None
                if item is None:
                    break
                try:
                    self._exec_fn(*item)
                    self.executed += 1
                except Exception:
                    pass


class OverrideServer:
    """高优先级小游戏接管回环 TCP NDJSON 服务端（SKILL.md Phase 6）。"""

    def __init__(
        self,
        hid_sink: Any,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        hid_lock: Optional[threading.RLock] = None,
        on_override_change: Optional[Callable[[bool, Dict[str, Any]], None]] = None,
        watchdog_interval_sec: float = 0.03,
        log: Callable[[str], None] = print,
    ) -> None:
        if str(host).strip().lower() not in LOOPBACK_HOSTS:
            raise ValueError(f"OverrideServer 只允许绑定回环地址（收到 {host!r}）")
        self.host = str(host).strip()
        self.port = int(port)
        self.hid_sink = hid_sink
        self.hid_lock = hid_lock if hid_lock is not None else threading.RLock()
        self.on_override_change = on_override_change
        self.watchdog_interval_sec = max(0.01, min(0.1, float(watchdog_interval_sec)))
        self.log = log

        # 严格 DAG 锁顺序：_state_lock → mover.flush() → hid_lock → _stats_lock
        self._state_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stop_evt = threading.Event()

        self.override_pause_event = threading.Event()
        self.override_resume_event = threading.Event()
        self.override_resume_event.set()

        self._active = False
        self._owner_id: Optional[int] = None
        self._session_seq = 0
        self._game_type = ""
        self._phase = ""
        self._started_at = 0.0
        self._deadline = 0.0
        self._ttl_ms = DEFAULT_TTL_MS
        self._mouse_mode = ""
        self._prior_mouse_mode = ""
        self._held_buttons: Set[str] = set()
        self._client_seq = 0
        self._client_socks: Set[socket.socket] = set()

        self._stats = {
            "starts": 0, "ends": 0, "ttl_expiries": 0, "disconnect_cleanups": 0,
            "moves": 0, "clicks": 0, "keys": 0, "rejected": 0,
        }
        self._mover = KvmOverrideMover(self._execute_move_px)
        self._srv_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._wdt_thread: Optional[threading.Thread] = None

    # ---------------- 属性与状态 ----------------
    @property
    def override_active(self) -> bool:
        with self._state_lock:
            return bool(self._active)

    @property
    def bound_port(self) -> int:
        if self._srv_sock is not None:
            try:
                return int(self._srv_sock.getsockname()[1])
            except OSError:
                pass
        return self.port

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            st = {
                "override_active": bool(self._active),
                "session_seq": int(self._session_seq),
                "override_game_type": str(self._game_type),
                "override_phase": str(self._phase),
                "override_started_at": float(self._started_at),
                "ttl_ms": int(self._ttl_ms),
                "mouse_mode": str(self._mouse_mode),
                "held_buttons": sorted(self._held_buttons),
            }
        with self._stats_lock:
            st["stats"] = dict(self._stats)
            st["mover"] = {
                "submitted": self._mover.submitted,
                "executed": self._mover.executed,
                "coalesced": self._mover.coalesced,
            }
        return st

    # ---------------- 生命周期 ----------------
    def start(self) -> "OverrideServer":
        if self._srv_sock is not None:
            return self
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(8)
        srv.settimeout(0.2)
        self._srv_sock = srv
        self._stop_evt.clear()
        self._mover.start()
        self._accept_thread = threading.Thread(target=self._accept_loop, name="override-srv", daemon=True)
        self._wdt_thread = threading.Thread(target=self._watchdog_loop, name="override-wdt", daemon=True)
        self._accept_thread.start()
        self._wdt_thread.start()
        return self

    def stop(self) -> None:
        self._stop_evt.set()
        srv, self._srv_sock = self._srv_sock, None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        for s in list(self._client_socks):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        self._teardown_active("server_stop")
        self._mover.stop()
        for t in (self._accept_thread, self._wdt_thread):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=1.5)

    # ---------------- HID 执行辅助 ----------------
    def _safe_log(self, msg: str) -> None:
        if callable(self.log):
            try:
                self.log(msg)
            except Exception:
                pass

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + int(delta)

    def _execute_move_rel(self, dx: int, dy: int) -> None:
        """C-309：相对鼠标转发，直接调 ``KeySink.mouse_move(dx, dy)``（对应串口 ``MM``）。"""
        with self.hid_lock:
            fn_rel = getattr(self.hid_sink, "mouse_move", None)
            if callable(fn_rel):
                fn_rel(int(dx), int(dy))
        self._inc_stat("moves")

    def _execute_move_px(self, x: float, y: float, width: float, height: float) -> None:
        hx = px_to_hid16(x, width)
        hy = px_to_hid16(y, height)
        with self.hid_lock:
            fn_px = getattr(self.hid_sink, "move_px", None)
            if callable(fn_px):
                fn_px(x, y, width, height)
            else:
                fn_abs = getattr(self.hid_sink, "mouse_move_abs", None)
                if callable(fn_abs):
                    fn_abs(hx, hy)
                else:
                    fn_rel = getattr(self.hid_sink, "mouse_move", None)
                    if callable(fn_rel):
                        fn_rel(int(round(x)), int(round(y)))
        self._inc_stat("moves")

    def _release_hid_inputs(self, buttons: Set[str], restore_mode: str = "") -> None:
        with self.hid_lock:
            mb = getattr(self.hid_sink, "mouse_button", None)
            if callable(mb):
                for b in sorted(buttons):
                    try:
                        mb(b, False)
                    except Exception:
                        pass
            rel = getattr(self.hid_sink, "release_all_keys", None)
            if callable(rel):
                try:
                    rel()
                except Exception:
                    pass
            if restore_mode:
                sm = getattr(self.hid_sink, "set_mouse_mode", None)
                if callable(sm):
                    try:
                        sm(restore_mode)
                    except Exception:
                        pass

    def _notify_change(self, active: bool, meta: Dict[str, Any]) -> None:
        if callable(self.on_override_change):
            try:
                self.on_override_change(bool(active), dict(meta))
            except Exception:
                pass

    def _teardown_active(self, reason: str, expected_owner: Optional[int] = None) -> bool:
        """严格按 DAG 锁序清理接管态：_state_lock → flush → hid_lock → _stats_lock。"""
        with self._state_lock:
            if not self._active:
                return False
            if expected_owner is not None and self._owner_id != expected_owner:
                return False
            buttons = set(self._held_buttons)
            self._held_buttons.clear()
            restore_mode = self._prior_mouse_mode
            self._active = False
            self._owner_id = None
            self._mouse_mode = restore_mode
            self._game_type = ""
            self._phase = ""
            self._started_at = 0.0
            self._deadline = 0.0
            seq = self._session_seq
            self.override_pause_event.clear()
            self.override_resume_event.set()
        self._mover.clear()
        self._release_hid_inputs(buttons, restore_mode=restore_mode)
        if reason == "ttl_expired":
            self._inc_stat("ttl_expiries")
        elif reason == "disconnect":
            self._inc_stat("disconnect_cleanups")
        else:
            self._inc_stat("ends")
        with self._stats_lock:
            moves_n = int(self._stats.get("moves", 0))
            clicks_n = int(self._stats.get("clicks", 0))
        self._notify_change(False, {
            "reason": reason,
            "session_seq": seq,
            "moves": moves_n,
            "clicks": clicks_n,
        })
        return True

    # ---------------- 后台线程 ----------------
    def _accept_loop(self) -> None:
        while not self._stop_evt.is_set() and self._srv_sock is not None:
            try:
                conn, _ = self._srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(0.5)
            except OSError:
                pass
            self._client_seq += 1
            cid = self._client_seq
            self._client_socks.add(conn)
            self._safe_log(f"[接管] 客户端 #{cid} 已连接")
            threading.Thread(
                target=self._handle_client, args=(conn, cid),
                name=f"override-cli-{cid}", daemon=True,
            ).start()

    def _watchdog_loop(self) -> None:
        while not self._stop_evt.is_set():
            expired = False
            with self._state_lock:
                if self._active and time.monotonic() >= self._deadline:
                    expired = True
            if expired:
                self._teardown_active("ttl_expired")
            self._stop_evt.wait(self.watchdog_interval_sec)

    # ---------------- 客户端连接 ----------------
    def _handle_client(self, conn: socket.socket, cid: int) -> None:
        buf = bytearray()
        try:
            while not self._stop_evt.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        if len(buf) > MAX_LINE_BYTES:
                            return
                        break
                    raw_line = bytes(buf[:nl])
                    del buf[:nl + 1]
                    if len(raw_line) > MAX_LINE_BYTES:
                        return
                    if not raw_line.strip():
                        continue
                    resp = self._dispatch_line(raw_line, cid)
                    if resp is not None:
                        try:
                            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                        except OSError:
                            return
        finally:
            self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass
            # 若该 socket 仍持有接管权，断连必须自动松键并恢复主程序
            was_owner = self._teardown_active("disconnect", expected_owner=cid)
            self._safe_log(f"[接管] 客户端 #{cid} 已断开" + ("（已自动释放接管并全松键）" if was_owner else ""))

    # ---------------- 请求分发 ----------------
    def _dispatch_line(self, raw_line: bytes, cid: int) -> Optional[Dict[str, Any]]:
        try:
            req = json.loads(raw_line.decode("utf-8"))
        except Exception as exc:
            self._inc_stat("rejected")
            self._safe_log(f"[接管] 拒绝客户端 #{cid} bad_json: {exc}")
            return {"ok": False, "code": "bad_json", "error": str(exc)}
        if not isinstance(req, dict):
            self._inc_stat("rejected")
            self._safe_log(f"[接管] 拒绝客户端 #{cid} bad_request: non-object")
            return {"ok": False, "code": "bad_request", "error": "request must be JSON object"}

        noreply = bool(req.get("noreply", False))
        req_id = req.get("id")
        op = str(req.get("op") or "").strip().lower()

        def reply(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if noreply:
                return None
            out = dict(payload)
            if req_id is not None:
                out["id"] = req_id
            return out

        if op == "ping":
            with self._state_lock:
                return reply({"ok": True, "active": self._active, "session_seq": self._session_seq})

        if op == "start":
            ttl_ms = _clamp_ttl_ms(req.get("ttl_ms", DEFAULT_TTL_MS))
            want_rel = bool(req.get("release_all", True))
            mouse_mode = str(req.get("mouse_mode") or "").strip()
            game_type = str(req.get("game_type") or "").strip()[:64]
            phase = str(req.get("phase") or "").strip()[:64]
            with self._state_lock:
                prev_buttons = set(self._held_buttons)
                self._held_buttons.clear()
                if not self._active:
                    self._prior_mouse_mode = str(getattr(self.hid_sink, "mouse_mode", "") or "")
                self._session_seq += 1
                seq = self._session_seq
                self._active = True
                self._owner_id = cid
                self._ttl_ms = ttl_ms
                self._deadline = time.monotonic() + ttl_ms / 1000.0
                self._started_at = time.time()
                self._game_type = game_type
                self._phase = phase
                if mouse_mode:
                    self._mouse_mode = mouse_mode
                self.override_pause_event.set()
                self.override_resume_event.clear()
            self._mover.clear()
            if want_rel or prev_buttons:
                self._release_hid_inputs(prev_buttons)
            if mouse_mode:
                with self.hid_lock:
                    sm = getattr(self.hid_sink, "set_mouse_mode", None)
                    if callable(sm):
                        try:
                            sm(mouse_mode)
                        except Exception:
                            pass
            self._inc_stat("starts")
            self._notify_change(True, {"session_seq": seq, "game_type": game_type,
                                       "phase": phase, "ttl_ms": ttl_ms})
            return reply({"ok": True, "session_seq": seq, "ttl_ms": ttl_ms})

        # 其余控制指令必须校验「已激活 + 持有者一致」
        with self._state_lock:
            if not self._active:
                self._inc_stat("rejected")
                self._safe_log(f"[接管] 拒绝客户端 #{cid} op={op!r} code=not_active")
                return reply({"ok": False, "code": "not_active", "error": "override is not active"})
            if self._owner_id != cid:
                self._inc_stat("rejected")
                self._safe_log(f"[接管] 拒绝客户端 #{cid} op={op!r} code=not_owner")
                return reply({"ok": False, "code": "not_owner", "error": "socket does not own override"})
            # 合法持有者指令均顺延看门狗 TTL
            self._deadline = time.monotonic() + self._ttl_ms / 1000.0

        if op == "heartbeat":
            if "ttl_ms" in req:
                new_ttl = _clamp_ttl_ms(req.get("ttl_ms"))
                with self._state_lock:
                    self._ttl_ms = new_ttl
                    self._deadline = time.monotonic() + new_ttl / 1000.0
            if "phase" in req:
                with self._state_lock:
                    self._phase = str(req.get("phase") or "").strip()[:64]
            return reply({"ok": True, "ttl_ms": self._ttl_ms})

        if op == "move_rel":
            try:
                raw_dx = float(req["dx"])
                raw_dy = float(req["dy"])
                if not (math.isfinite(raw_dx) and math.isfinite(raw_dy)):
                    raise ValueError(f"dx/dy 必须为有限数（收到 {raw_dx!r}, {raw_dy!r}）")
                dx = int(round(raw_dx))
                dy = int(round(raw_dy))
            except (KeyError, TypeError, ValueError) as exc:
                self._inc_stat("rejected")
                return reply({"ok": False, "code": "bad_params", "error": str(exc)})
            self._mover.clear()
            self._execute_move_rel(dx, dy)
            return reply({"ok": True, "dx": dx, "dy": dy})

        if op == "move_px":
            try:
                x = float(req["x"])
                y = float(req["y"])
                w = float(req["width"])
                h = float(req["height"])
                hx = px_to_hid16(x, w)
                hy = px_to_hid16(y, h)
            except (KeyError, TypeError, ValueError) as exc:
                self._inc_stat("rejected")
                return reply({"ok": False, "code": "bad_params", "error": str(exc)})
            if noreply:
                self._mover.submit(x, y, w, h)
                return None
            self._mover.clear()
            self._execute_move_px(x, y, w, h)
            return reply({"ok": True, "hid_x": hx, "hid_y": hy})

        if op in ("mouse_button", "mouse_down", "mouse_up"):
            btn = str(req.get("button") or "left").strip().lower()
            if btn not in VALID_BUTTONS:
                self._inc_stat("rejected")
                return reply({"ok": False, "code": "bad_params", "error": f"invalid button {btn!r}"})
            if op == "mouse_button":
                raw_down = req.get("down")
                if not isinstance(raw_down, bool):
                    self._inc_stat("rejected")
                    return reply({"ok": False, "code": "bad_params",
                                  "error": "mouse_button requires boolean 'down'"})
                down = raw_down
            else:
                down = op == "mouse_down"
            self._mover.flush()
            with self._state_lock:
                if down:
                    self._held_buttons.add(btn)
                else:
                    self._held_buttons.discard(btn)
            with self.hid_lock:
                mb = getattr(self.hid_sink, "mouse_button", None)
                if callable(mb):
                    mb(btn, down)
            return reply({"ok": True, "button": btn, "down": down})

        if op == "click":
            btn = str(req.get("button") or "left").strip().lower()
            if btn not in VALID_BUTTONS:
                self._inc_stat("rejected")
                return reply({"ok": False, "code": "bad_params", "error": f"invalid button {btn!r}"})
            hold_ms = 0
            if "hold_ms" in req or "duration_ms" in req:
                try:
                    raw_hold = float(req.get("hold_ms", req.get("duration_ms", 0)))
                    if not math.isfinite(raw_hold):
                        raise ValueError("hold_ms must be finite")
                    hold_ms = max(0, min(500, int(round(raw_hold))))
                except (TypeError, ValueError) as exc:
                    self._inc_stat("rejected")
                    return reply({"ok": False, "code": "bad_params", "error": str(exc)})
            self._mover.flush()
            if "dx" in req or "dy" in req:
                try:
                    raw_dx = float(req.get("dx", 0))
                    raw_dy = float(req.get("dy", 0))
                    if not (math.isfinite(raw_dx) and math.isfinite(raw_dy)):
                        raise ValueError("dx/dy must be finite")
                    self._execute_move_rel(int(round(raw_dx)), int(round(raw_dy)))
                except (TypeError, ValueError) as exc:
                    self._inc_stat("rejected")
                    return reply({"ok": False, "code": "bad_params", "error": str(exc)})
            elif "x" in req and "y" in req and "width" in req and "height" in req:
                try:
                    self._execute_move_px(float(req["x"]), float(req["y"]),
                                          float(req["width"]), float(req["height"]))
                except (TypeError, ValueError) as exc:
                    self._inc_stat("rejected")
                    return reply({"ok": False, "code": "bad_params", "error": str(exc)})
            with self.hid_lock:
                mb = getattr(self.hid_sink, "mouse_button", None)
                if callable(mb):
                    mb(btn, True)
                    if hold_ms > 0:
                        time.sleep(hold_ms / 1000.0)
                    mb(btn, False)
                else:
                    cc = getattr(self.hid_sink, "click_client", None)
                    if callable(cc):
                        cc(int(req.get("x", 0)), int(req.get("y", 0)))
            self._inc_stat("clicks")
            return reply({"ok": True, "button": btn})

        if op in ("key_tap", "key_press"):
            raw_key = str(req.get("key") or "").strip().lower()
            if not raw_key or len(raw_key) > 16 or not all(ch.isalnum() or ch == "_" for ch in raw_key):
                self._inc_stat("rejected")
                return reply({"ok": False, "code": "bad_params", "error": f"invalid key {raw_key!r}"})
            hold_ms = 75
            if "hold_ms" in req or "duration_ms" in req:
                try:
                    raw_hold = float(req.get("hold_ms", req.get("duration_ms", 75)))
                    if not math.isfinite(raw_hold):
                        raise ValueError("hold_ms must be finite")
                    hold_ms = max(20, min(500, int(round(raw_hold))))
                except (TypeError, ValueError) as exc:
                    self._inc_stat("rejected")
                    return reply({"ok": False, "code": "bad_params", "error": str(exc)})
            self._mover.flush()
            with self.hid_lock:
                pk = getattr(self.hid_sink, "press_key", None)
                if callable(pk):
                    pk(raw_key, duration_ms=hold_ms)
                else:
                    kd = getattr(self.hid_sink, "key_down", None)
                    ku = getattr(self.hid_sink, "key_up", None)
                    if callable(kd) and callable(ku):
                        kd(raw_key)
                        time.sleep(hold_ms / 1000.0)
                        ku(raw_key)
            self._inc_stat("keys")
            return reply({"ok": True, "key": raw_key, "hold_ms": hold_ms})

        if op == "release_all":
            self._mover.flush()
            with self._state_lock:
                buttons = set(self._held_buttons)
                self._held_buttons.clear()
            self._release_hid_inputs(buttons)
            return reply({"ok": True})

        if op == "end":
            self._mover.flush()
            self._teardown_active("end", expected_owner=cid)
            return reply({"ok": True})

        self._inc_stat("rejected")
        self._safe_log(f"[接管] 拒绝客户端 #{cid} unknown_op={op!r}")
        return reply({"ok": False, "code": "unknown_op", "error": f"unknown op: {op}"})

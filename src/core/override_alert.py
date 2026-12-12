"""override_alert.py —— 接管（测谎/小游戏）激活瞬间的提示音（C-320 / D-267）。

设计约束（全部来自 AGENTS §5「控制线程永不等待」+ C-309 的锁序 DAG）：

1. **绝不在回调线程里发声**：`OverrideServer._notify_change()` 可能是在持有
   `_state_lock` 的路径上被调用的（见 `src/net/override_server.py` 顶部锁序说明），
   `winsound.Beep` 每次要几十~上百毫秒，直接调用会把 24910 的应答和控制环一起拖住。
   这里只在回调里做「判断边沿 + 起一个 daemon 线程」，返回耗时在微秒级。
2. **只在「进入接管」那一下响一次**：内部记 `(prev_active)`，`False→True` 才触发；
   `True→True` 一律忽略（防止识别端重复 `start` 或心跳重连导致连响）。
3. **异常静默兜底**：没有声卡、`.wav` 路径写错、非 Windows 平台、winsound 被禁用……
   一律吞掉，只记 `last_error`，绝不抛出——提示音失败不影响接管与挂机。

对外只有两个入口：`on_change(active, meta)` 与 `status()`。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

# 提示音默认参数（Beep 三连，约 0.6s，比单声更容易在挂机时被注意到）
DEFAULT_BEEP_TIMES = 3
DEFAULT_BEEP_FREQ = 900
DEFAULT_BEEP_MS = 140
DEFAULT_BEEP_GAP_S = 0.07

# 相对路径按仓库根解析（`src/core/override_alert.py` 往上两级）
ROOT = Path(__file__).resolve().parents[2]


class OverrideAlert:
    """接管提示音：边沿触发 + 后台线程发声 + 异常静默。"""

    def __init__(
        self,
        enabled: bool = True,
        wav_path: str | Path = "",
        *,
        player: Optional[Callable[[], None]] = None,
        beep_times: int = DEFAULT_BEEP_TIMES,
        beep_freq: int = DEFAULT_BEEP_FREQ,
        beep_ms: int = DEFAULT_BEEP_MS,
        beep_gap_s: float = DEFAULT_BEEP_GAP_S,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._wav_path = str(wav_path or "").strip()
        self._player = player                  # 单测注入；None 时走 winsound
        self._beep_times = max(1, int(beep_times))
        self._beep_freq = int(beep_freq)
        self._beep_ms = max(20, int(beep_ms))
        self._beep_gap_s = max(0.0, float(beep_gap_s))
        self._log = log

        self._lock = threading.Lock()
        self._active = False                   # 上一次已知的接管态（边沿判据）
        self._thread: Optional[threading.Thread] = None
        self._triggered = 0                    # 实际响过几次（诊断用）
        self._suppressed = 0                   # 因为"已经是激活态"而忽略的次数
        self._last_error = ""
        self._warned_missing_wav = False

    # ------------------------------------------------------------------ 对外
    def on_change(self, active: bool, meta: Dict[str, Any] | None = None) -> bool:
        """接管态变化回调。返回 True 表示本次真的触发了提示音（异步）。

        只在 `False -> True` 的边沿触发；同一进程内不会因为重复 start/心跳而连响。
        """
        active = bool(active)
        with self._lock:
            prev, self._active = self._active, active
            rising = active and not prev
            if active and prev:
                self._suppressed += 1
            if not rising or not self._enabled:
                return False
            self._triggered += 1
        try:
            t = threading.Thread(target=self._play_guarded, name="override-alert", daemon=True)
            self._thread = t
            t.start()
        except Exception as exc:               # noqa: BLE001  — 起线程都失败就彻底放弃
            self._last_error = f"thread: {exc}"
            return False
        return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "wav_path": self._wav_path,
                "last_active": self._active,
                "triggered": self._triggered,
                "suppressed": self._suppressed,
                "last_error": self._last_error,
            }

    def reset(self) -> None:
        """把边沿状态清零（测试/换局用；不会打断正在播放的那一声）。"""
        with self._lock:
            self._active = False

    # ------------------------------------------------------------------ 发声
    def _resolved_wav(self) -> Optional[Path]:
        if not self._wav_path:
            return None
        p = Path(self._wav_path).expanduser()
        if not p.is_absolute():
            p = ROOT / p
        try:
            return p if p.is_file() else None
        except OSError:
            return None

    def _play_guarded(self) -> None:
        """后台线程体：任何异常都不许冒出去（线程里的异常只会污染日志）。"""
        try:
            if self._player is not None:
                self._player()
                return
            self._play_system()
        except Exception as exc:               # noqa: BLE001
            self._last_error = f"play: {exc}"

    def _play_system(self) -> None:
        import winsound                        # 仅 Windows；失败由 _play_guarded 兜住

        wav = self._resolved_wav()
        if wav is not None:
            # 阻塞式播放（SND_FILENAME 不带 SND_ASYNC）：本函数就在 daemon 线程里，
            # 阻塞它不影响回调线程与控制环，且能保证整段 .wav 放完。
            winsound.PlaySound(str(wav), winsound.SND_FILENAME)
            return
        if self._wav_path and not self._warned_missing_wav:
            self._warned_missing_wav = True
            if callable(self._log):
                try:
                    self._log(f"[接管] 提示音 wav 不存在（{self._wav_path}），改用系统 Beep")
                except Exception:
                    pass
        for i in range(self._beep_times):
            winsound.Beep(self._beep_freq, self._beep_ms)
            if i + 1 < self._beep_times and self._beep_gap_s > 0:
                time.sleep(self._beep_gap_s)

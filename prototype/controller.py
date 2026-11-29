"""Interception driver adapter for optional keyboard and mouse output."""
from __future__ import annotations

import threading


_KEY_ALIASES = {
    "control": "ctrl",
    "pgdown": "pgdn",
    "ins": "insert",
}


def normalize_key(key: str) -> str:
    """Return the canonical key name shared by validation and output."""
    normalized = str(key).strip().lower()
    return _KEY_ALIASES.get(normalized, normalized)


class KeyboardController:
    """Send held-key transitions through interception-python, never SendInput."""

    def __init__(self) -> None:
        self.held: set[str] = set()
        self._interception = None
        self._initialized = False
        self._lock = threading.RLock()

    def initialize(self) -> None:
        if self._initialized:
            return
        try:
            import interception
        except ImportError as exc:
            raise RuntimeError(
                "缺少 interception-python。请在 prototype/.venv 中安装 requirements.txt。"
            ) from exc
        try:
            # Detect both device types as in the reference adapter; its probing
            # routine can otherwise stop at a virtual keyboard device.
            interception.auto_capture_devices(keyboard=True, mouse=True)
        except Exception as exc:
            raise RuntimeError(
                "Interception 初始化失败。请确认已单独安装 Interception 驱动并重启电脑。"
            ) from exc
        self._interception = interception
        self._initialized = True

    def update(self, keys: set[str]) -> None:
        with self._lock:
            self._update_locked(keys)

    def _update_locked(self, keys: set[str]) -> None:
        requested = {normalize_key(key) for key in keys if key}
        if requested or self.held:
            self.initialize()
        if not self._initialized:
            return
        for key in self.held - requested:
            self._interception.key_up(key)
            self.held.discard(key)
        for key in requested - self.held:
            self._interception.key_down(key)
            self.held.add(key)

    def tap_key(self, key: str, duration_ms: int = 35) -> None:
        """Press one key briefly; release asynchronously despite slow vision ticks."""
        normalized = normalize_key(key)
        with self._lock:
            self.initialize()
            if normalized not in self.held:
                self._interception.key_down(normalized)
                self.held.add(normalized)

        def release() -> None:
            with self._lock:
                if normalized in self.held:
                    try:
                        self._interception.key_up(normalized)
                    finally:
                        self.held.discard(normalized)

        timer = threading.Timer(max(1, int(duration_ms)) / 1000.0, release)
        timer.daemon = True
        timer.start()

    def release_all(self) -> None:
        """Best-effort release; retain failed keys so a later call can retry."""
        if not self.held:
            return
        if not self._initialized:
            try:
                self.initialize()
            except Exception:
                return
        for key in tuple(self.held):
            try:
                self._interception.key_up(key)
            except Exception:
                continue
            self.held.discard(key)

    def mouse_move_to(self, x: int, y: int) -> None:
        self.initialize()
        self._interception.move_to(int(x), int(y))

    def mouse_click(self, x: int, y: int, button: str = "left") -> None:
        if button not in {"left", "right", "middle", "mouse4", "mouse5"}:
            raise ValueError(f"Unsupported mouse button: {button}")
        self.initialize()
        self._interception.move_to(int(x), int(y))
        self._interception.mouse_down(button)
        self._interception.mouse_up(button)

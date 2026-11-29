"""Run diary for the prototype.

Every capture session writes a human-readable log so a failed in-game test
(rope mount, walk overshoot, lost position...) can be diagnosed afterwards
from the log alone, without watching the screen.

Layout per run:

    logs/diary_YYYYMMDD_HHMMSS_<label>/
        diary.log          text lines: [HH:MM:SS +elapsed] message | k=v ...
        frames/            annotated frame dumps at rope-stage transitions

Log lines are plain text on purpose: the user can open diary.log in any
editor and read what the bot saw and decided, step by step.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

LOG_ROOT = Path(__file__).resolve().parent / "logs"

# Stage strings that mark an interesting rope-mount transition worth a
# frame dump (substring match against the route step text).
ROPE_STAGE_MARKERS = (
    "jump toward rope", "grab rope", "grab missed", "rope mount failed",
    "climb up", "climb down", "dismount rope", "approach rope",
    "jump cooldown",
)


class RunDiary:
    """Append-only text diary for one capture session."""

    def __init__(self, label: str = "run") -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = LOG_ROOT / f"diary_{stamp}_{label}"
        self.frames_dir = self.dir / "frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(exist_ok=True)
        self.path = self.dir / "diary.log"
        self._lock = threading.Lock()
        self._file = open(self.path, "a", encoding="utf-8")
        self._start = time.monotonic()
        self._frame_seq = 0
        self._last_rope_stage: str | None = None
        self.log("日记开始", log=str(self.path))

    # -- writing ---------------------------------------------------------

    def log(self, msg: str, **fields) -> None:
        """Write one line: [HH:MM:SS +elapsed] msg | k=v k=v ..."""
        elapsed = time.monotonic() - self._start
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp} +{elapsed:8.3f}s] {msg}"
        if fields:
            line += " | " + " ".join(f"{k}={v}" for k, v in fields.items())
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    # -- frames ----------------------------------------------------------

    def dump_frame(self, frame_bgr, tag: str) -> str | None:
        """Save one annotated frame; returns the file path."""
        if frame_bgr is None:
            return None
        try:
            self._frame_seq += 1
            name = f"rope_{self._frame_seq:04d}_{tag}.jpg"
            path = self.frames_dir / name
            cv2_write = getattr(self, "_cv2", None)
            if cv2_write is None:
                import cv2 as _cv2  # local import keeps module light for tests
                self._cv2 = _cv2
                cv2_write = _cv2
            # cv2.imwrite cannot handle non-ASCII paths on Windows; go
            # through imencode and write the buffer with plain open().
            ok, buf = cv2_write.imencode(".jpg", frame_bgr,
                                         [cv2_write.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return None
            with open(path, "wb") as fh:
                fh.write(buf.tobytes())
            return str(path)
        except Exception:
            return None

    def note_rope_stage(self, stage: str, frame_bgr=None) -> None:
        """Dump a frame when the rope stage changes to an interesting one."""
        if stage == self._last_rope_stage:
            return
        self._last_rope_stage = stage
        if any(marker in stage for marker in ROPE_STAGE_MARKERS):
            path = self.dump_frame(frame_bgr, stage.replace(" ", "_").replace(":", ""))
            if path:
                self.log("rope stage frame", stage=stage, frame=path)

    # -- lifecycle -------------------------------------------------------

    def close(self) -> None:
        try:
            self.log("日记结束")
            with self._lock:
                self._file.close()
        except Exception:
            pass

    def __enter__(self) -> "RunDiary":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

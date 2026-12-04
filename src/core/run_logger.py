"""run_logger.py - 结构化运行日志（JSONL），方便事后定位问题

参考包日志线索（`motion_controller.py` 的日志字段 + `SKILL.md` 的 `/api/logs`）：
  - 「宏观对齐」：目标梯绳世界 X、当前世界坐标
  - 「起跳触发/起跳门放行」：起跳时世界坐标、Vx、预测位移、预测相交 X、距绳轴误差、
    核心放行窗 / 物理吸附窗、实时 capture_sec
  - 「爬升/受击/回撤」：耗时、原因、重规划
于是这里固定记录这些字段，一行一个事件，便于后续用脚本统计成功率与误差分布。

用法：
    lg = RunLogger("logs/route_20261129.jsonl")
    lg.log("grab_attempt", anchor=..., rope_screen=..., delta=..., mode="airborne",
           capture_sec=0.16, vx=123.0, pred=..., err=..., result="ok")
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional


class RunLogger:
    def __init__(self, path: Optional[str] = None, echo: bool = False, log=print):
        self.path = path
        self.echo = echo
        self._log = log
        self._t0 = time.time()
        self._lines = 0
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                self._fh = open(path, "a", encoding="utf-8")
            except Exception:
                self._fh = None
        else:
            self._fh = None

    def log(self, event: str, **fields: Any):
        rec = {"t": round(time.time() - self._t0, 3), "event": event}
        for k, v in fields.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                rec[k] = v
            elif isinstance(v, (tuple, list)):
                rec[k] = [round(x, 2) if isinstance(x, float) else x for x in v]
            else:
                rec[k] = str(v)
        line = json.dumps(rec, ensure_ascii=False)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()
            self._lines += 1
        if self.echo and self._log:
            self._log(f"[log] {line}")

    def close(self):
        if self._fh:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        # C-210：一行没写的日志文件直接删掉 —— 0B 文件进仓库只会误导阅读者
        if self.path and self._lines == 0:
            try:
                if os.path.isfile(self.path) and os.path.getsize(self.path) == 0:
                    os.remove(self.path)
            except Exception:
                pass

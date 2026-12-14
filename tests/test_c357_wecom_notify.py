"""test_c357_wecom_notify.py —— C-357：企业微信旁路播报

覆盖：
  A. 测谎边沿触发（false→true 只发一次；持续 true 不重复；回落后再触发可再发）
  B. 定时经验战报：间隔到点才发、文案含 地图/平台/时长/总经验/实时与平均每小时
  C. 网络异常不崩：post 抛异常 / 返回 False / 遥测文件缺失 → 全部不抛、计数正确
  D. 图片：新鲜截图才发 image（base64+md5 正确）、过期不发
  E. 死亡边沿 + 心跳停止（异常退出）
  F. 旁路约束：源码无 sleep 于 tick、只读文件（不写 logs）

运行：`.venv\\Scripts\\python.exe tests/test_c357_wecom_notify.py`
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.wecom_notify import WecomNotifier, load_cfg

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


BASE_TELE = {
    "running": True, "elapsed": 3672.0, "map_id": "211040000", "platform_id": 1,
    "world_x": 832.5, "world_y": -208.7, "fsm_state": "ATTACK", "fps": 37.5,
    "hp": 0.62, "override_active": False, "override_game_type": "",
    "total_gain": 873614, "realtime_exp_per_hour": 270434.2,
    "avg_exp_per_hour": 478974.9, "exp_percent": 15.84,
}


class Env:
    def __init__(self, cfg_extra=None):
        self.dir = tempfile.mkdtemp(prefix="c357_")
        self.tele = os.path.join(self.dir, "live_telemetry.json")
        self.prev = os.path.join(self.dir, "live_preview.jpg")
        self.posts = []
        cfg = {
            "live_telemetry": {"file": self.tele, "preview": {"file": self.prev}},
            "notify": {"wecom": {"enabled": True, "webhook_url": "https://example.invalid/hook",
                                 "exp_interval_min": 15, "alert_override": True,
                                 "alert_dead": True, "send_preview_image": True}},
        }
        for k, v in (cfg_extra or {}).items():
            cfg["notify"]["wecom"][k] = v
        self.cfg = cfg
        self.n = WecomNotifier(cfg, self.dir, log=lambda m: None,
                               post=self._post)

    def _post(self, payload):
        self.posts.append(payload)
        return True

    def write_tele(self, **kw):
        d = dict(BASE_TELE)
        d.update(kw)
        d.setdefault("ts", time.time())
        with open(self.tele, "w", encoding="utf-8") as fp:
            json.dump(d, fp, ensure_ascii=False)
        return d

    def write_preview(self, data=b"\xff\xd8\xff\xe0FAKEJPEG"):
        with open(self.prev, "wb") as fp:
            fp.write(data)
        return data

    def kinds(self):
        return [p.get("msgtype") for p in self.posts]

    def texts(self):
        return [((p.get("markdown") or {}).get("content") or (p.get("text") or {}).get("content") or "")
                for p in self.posts]


def group_a():
    print("\n--- A. 测谎边沿触发 ---")
    e = Env()
    e.write_tele(override_active=False)
    ev1 = e.n.tick_once()
    check("A1 初始 false → 不发告警", "override" not in ev1, str(ev1))

    e.write_tele(override_active=True, override_game_type="测谎-方向键")
    ev2 = e.n.tick_once()
    check("A2 false→true → 触发一次", ev2.count("override") == 1, str(ev2))
    md = e.texts()[-1]
    check("A3 文案含类型/地图/坐标",
          "测谎-方向键" in md and "211040000" in md and "832.5" in md, md[:60].replace("\n", " "))

    ev3 = e.n.tick_once()
    check("A4 持续 true → 不重复发", "override" not in ev3, str(ev3))

    e.write_tele(override_active=False)
    e.n.tick_once()
    e.write_tele(override_active=True)
    ev4 = e.n.tick_once()
    check("A5 回落后再触发 → 再发一次", ev4.count("override") == 1, str(ev4))


def group_b():
    print("\n--- B. 定时经验战报 ---")
    e = Env()
    e.write_tele()
    t0 = 1_000_000.0
    ev0 = e.n.tick_once(now=t0)              # 首轮只记录起点
    check("B1 首轮不发战报（避免刚启动刷屏）", "exp_report" not in ev0, str(ev0))

    ev1 = e.n.tick_once(now=t0 + 60)
    check("B2 未到间隔不发", "exp_report" not in ev1, str(ev1))

    ev2 = e.n.tick_once(now=t0 + 15 * 60 + 1)
    check("B3 到 15 分钟 → 发一条", ev2.count("exp_report") == 1, str(ev2))
    md = e.texts()[-1]
    for token in ("地图", "211040000", "平台 1", "01:01:12", "873,614",
                  "270,434", "478,975"):
        check(f"B4 文案含 {token}", token in md, md[:0])
    check("B5 是 markdown 类型", e.kinds()[-1] == "markdown", str(e.kinds()[-3:]))


def group_c():
    print("\n--- C. 网络/文件异常不崩 ---")
    # C1: post 抛异常
    e = Env()
    e.write_tele(override_active=False)

    def boom(_payload):
        raise RuntimeError("network down")

    e.n._post_override = boom
    try:
        e.write_tele(override_active=True)
        ev = e.n.tick_once()
        check("C1 post 抛异常不影响 tick", ev.count("override") == 1, str(ev))
        check("C1b 失败计数递增", e.n.stats["failed"] >= 1, str(e.n.stats))
    except Exception as exc:                      # noqa: BLE001
        check("C1 post 抛异常不影响 tick", False, f"{type(exc).__name__}: {exc}")

    # C2: 遥测文件不存在
    e2 = Env()
    try:
        ev = e2.n.tick_once()
        check("C2 遥测缺失 → 静默返回", ev == [], str(ev))
    except Exception as exc:                      # noqa: BLE001
        check("C2 遥测缺失 → 静默返回", False, str(exc))

    # C3: 遥测是坏 JSON
    e3 = Env()
    with open(e3.tele, "w", encoding="utf-8") as fp:
        fp.write("{ not json ")
    try:
        check("C3 坏 JSON → 静默返回", e3.n.tick_once() == [], "ok")
    except Exception as exc:                      # noqa: BLE001
        check("C3 坏 JSON → 静默返回", False, str(exc))

    # C4: 默认 urllib 实发（打不存在的域名）不抛
    e4 = Env()
    e4.n._post_override = None                    # 走真实 urllib
    e4.n.cfg["webhook_url"] = "http://127.0.0.1:9/none"
    e4.write_tele(override_active=True)
    try:
        ev = e4.n.tick_once()
        check("C4 真实网络失败 → 不抛、记 failed", ev.count("override") == 1
              and e4.n.stats["failed"] >= 1, str(e4.n.stats))
    except Exception as exc:                      # noqa: BLE001
        check("C4 真实网络失败 → 不抛", False, f"{type(exc).__name__}: {exc}")


def group_d():
    print("\n--- D. 截图附带 ---")
    e = Env()
    e.write_tele(override_active=False)
    data = e.write_preview(b"\xff\xd8\xff\xe0" + os.urandom(64))
    e.write_tele(override_active=True)
    e.n.tick_once()
    imgs = [p for p in e.posts if p.get("msgtype") == "image"]
    check("D1 新鲜截图 → 发 image", len(imgs) == 1, str(e.kinds()))
    if imgs:
        b = imgs[0]["image"]["base64"]
        check("D2 base64 正确", base64.b64decode(b) == data)
        check("D3 md5 正确", imgs[0]["image"]["md5"] == hashlib.md5(data).hexdigest())

    e2 = Env()
    e2.write_tele(override_active=False)
    e2.write_preview()
    old = time.time() - 60
    os.utime(e2.prev, (old, old))
    e2.write_tele(override_active=True)
    e2.n.tick_once()
    check("D4 过期截图 → 不发 image",
          all(p.get("msgtype") != "image" for p in e2.posts), str(e2.kinds()))

    e3 = Env({"send_preview_image": False})
    e3.write_tele(override_active=False)
    e3.write_preview()
    e3.write_tele(override_active=True)
    e3.n.tick_once()
    check("D5 关掉开关 → 不发 image",
          all(p.get("msgtype") != "image" for p in e3.posts), str(e3.kinds()))


def group_e():
    print("\n--- E. 死亡与心跳停止 ---")
    # C-359：**只认 dead==True / state=="DEAD"**，hp 不参与判死
    e = Env()
    e.write_tele(dead=False, fsm_state="ATTACK", hp=0.60)
    e.n.tick_once()
    e.write_tele(dead=True, fsm_state="DEAD", hp=0.0)
    ev = e.n.tick_once()
    check("E1 dead=True → 死亡告警", "dead" in ev, str(ev))
    md = e.texts()[-1]
    check("E1b 血条可信时显示 HP", "HP：" in md, md.splitlines()[3][:40] if len(md.splitlines()) > 3 else "")
    # 血条不可信（怀旧服现状）→ 不显示 HP 百分比
    e1x = Env()
    e1x.write_tele(bars_trusted=False, hp=0.0, dead=True, fsm_state="DEAD")
    e1x.n.tick_once()
    md2 = e1x.texts()[-1]
    check("E1c bars_trusted=false → 显示「未标定」且不出现 HP 百分比",
          "未标定" in md2 and "HP：" not in md2, md2.replace("\n", " ")[:70])
    e.write_tele(dead=True, fsm_state="DEAD", hp=0.0)
    ev2 = e.n.tick_once()
    check("E2 持续 dead → 不重复（边沿触发）", "dead" not in ev2, str(ev2))

    # 冷却窗：复活 → 再死（冷却内不再推）
    e.write_tele(dead=False, fsm_state="ATTACK", hp=0.6)
    e.n.tick_once()
    e.write_tele(dead=True, fsm_state="DEAD")
    ev3 = e.n.tick_once()
    check("E3 复活后再死（冷却 120s 内）→ 不重复推", "dead" not in ev3, str(ev3))

    # state=="DEAD" 也算（无 dead 字段时）
    e2s = Env()
    e2s.write_tele(state="DEAD")
    ev4 = e2s.n.tick_once()
    check("E3b state=='DEAD' 也判死", "dead" in ev4, str(ev4))

    # ★ 核心回归：bars_trusted=False + hp=0.0 + dead=False → 绝不误发
    e5 = Env()
    e5.write_tele(bars_trusted=False, hp=0.0, hp_ratio=0.0, dead=False, fsm_state="ATTACK")
    for _ in range(5):
        e5.write_tele(bars_trusted=False, hp=0.0, hp_ratio=0.0, dead=False, fsm_state="ATTACK")
        ev5 = e5.n.tick_once()
        if "dead" in ev5:
            break
    check("E4 bars_trusted=False + hp=0.0 + dead=False → 不误发死亡",
          all(p.get("msgtype") != "text" for p in e5.posts)
          and not any("角色死亡" in x for x in e5.texts()), str(e5.kinds()))

    e2 = Env()
    ts_old = time.time() - 120
    e2.write_tele(running=True, ts=ts_old)
    e2.n.tick_once(now=time.time() - 119)
    e2.write_tele(running=True, ts=ts_old)      # ts 不前进
    ev3 = e2.n.tick_once(now=time.time())
    check("E3 心跳停止 → 异常退出告警", "exit" in ev3, str(ev3))


def group_f():
    print("\n--- F. 旁路与非阻塞约束 ---")
    src = open(os.path.join(ROOT, "src", "core", "wecom_notify.py"), encoding="utf-8").read()
    body = src.split("def tick_once")[1].split("def _loop")[0]
    check("F1 tick_once 内无 sleep（不自阻塞）", "time.sleep" not in body)
    check("F2 守护线程是 daemon", "daemon=True" in src)
    check("F3 HTTP 超时 <= 5s", "HTTP_TIMEOUT = 4.0" in src)
    check("F4 只读遥测（无 open(...,'w') 指向 tele）",
          "self._tele, \"w\"" not in src and "self._tele, 'w'" not in src)
    c = load_cfg({})
    check("F5 默认 enabled=False（不擅自开网）", c["enabled"] is False, str(c["enabled"]))
    check("F6 默认间隔 15min", c["exp_interval_min"] == 15.0, str(c["exp_interval_min"]))


# ---------------------------------------------------------------- G
def group_g():
    """C-358：webhook 从 .secrets 文件读取（token 不入库）。"""
    print("\n--- G. webhook 文件来源 ---")
    from src.core.wecom_notify import resolve_webhook
    e = Env()
    e.n._post_override = None
    sec = os.path.join(e.dir, "hook.txt")
    with open(sec, "w", encoding="utf-8-sig") as fp:      # 带 BOM，模拟 PowerShell 写法
        fp.write("  https://example.invalid/from-file  \n")
    cfg = json.loads(json.dumps(e.cfg))
    cfg["notify"]["wecom"]["webhook_url"] = ""
    cfg["notify"]["wecom"]["webhook_url_file"] = "hook.txt"
    check("G1 从文件读到 URL（自动去空白/BOM）",
          resolve_webhook(cfg, e.dir) == "https://example.invalid/from-file",
          resolve_webhook(cfg, e.dir))
    cfg["notify"]["wecom"]["webhook_url"] = "https://example.invalid/inline"
    check("G2 inline 优先于文件",
          resolve_webhook(cfg, e.dir) == "https://example.invalid/inline")
    cfg["notify"]["wecom"]["webhook_url"] = ""
    cfg["notify"]["wecom"]["webhook_url_file"] = "missing.txt"
    check("G3 文件缺失 → 空串（不抛）", resolve_webhook(cfg, e.dir) == "", "ok")

    e2 = Env()
    e2.write_tele(override_active=False)
    e2.write_tele(override_active=True)
    ev = e2.n.tick_once()
    check("G4 未配 webhook 时 tick 不崩、仍产出事件", ev == ["override"], str(ev))


def main():
    print("=" * 74)
    print("C-357 企业微信旁路播报")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

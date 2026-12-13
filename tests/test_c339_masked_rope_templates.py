"""test_c339_masked_rope_templates.py —— C-339：Alpha 掩码模板 + 局部 ROI 匹配 + sensor 复用锚点

覆盖：
  A. 掩码模板在**纯白（雪地）**与**深色**背景下都能稳定检出同一绳/梯模板
  B. 局部 ROI（±120px）+ 5 尺度匹配耗时 < 5ms
  C. 索引加载：`index.json` → `templates_for(map_id)`
  D. RopeSensor 复用 VisionWorker 的 player_anchor 且把 map_id / expect_x 传给检测器
  E. 提取工具可跑（--list 读 ladderRope、--synthetic 产出带 Alpha 的 PNG + index）

运行：`.venv\\Scripts\\python.exe tests/test_c339_masked_rope_templates.py`
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import numpy as np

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


def _rope_tpl(w=22, h=180, color=(60, 70, 90)):
    """带 Alpha 的绳索模板：中间 6px 不透明竖条。"""
    img = np.zeros((h, w, 4), np.uint8)
    cx = w // 2
    img[:, cx - 3:cx + 3, :3] = color
    img[:, cx - 3:cx + 3, 3] = 255
    return img


def _scene(bg, x=700, y0=60, y1=600, tpl=None):
    """把模板"贴"到指定背景上（保留 Alpha 合成）。"""
    tpl = _rope_tpl() if tpl is None else tpl
    f = np.full((768, 1366, 3), bg[0] if isinstance(bg, (tuple, list)) else bg, np.uint8)
    if isinstance(bg, (tuple, list)):
        f[:, :] = bg
    th, tw = tpl.shape[:2]
    hh = min(th, max(0, y1 - y0))
    seg = tpl[:hh]
    alpha = (seg[:, :, 3:4].astype(np.float32)) / 255.0
    roi = f[y0:y0 + hh, x - tw // 2:x - tw // 2 + tw].astype(np.float32)
    f[y0:y0 + hh, x - tw // 2:x - tw // 2 + tw] = (
        seg[:, :, :3].astype(np.float32) * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return f


# ---------------------------------------------------------------- A / B
def group_ab():
    print("\n--- A/B. 掩码模板跨背景 + ROI 耗时 ---")
    from src.vision.masked_template import MaskedTemplate, match_best
    import cv2

    img = cv2.cvtColor(_rope_tpl()[:, :, :3], cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    alpha = _rope_tpl()[:, :, 3]
    mask01 = (alpha > 128).astype(np.uint8) * 255
    tpl = MaskedTemplate(path="mem", image=img, alpha=alpha,
                         mask=cv2.cvtColor(mask01, cv2.COLOR_GRAY2BGR))

    for label, bg in (("纯白雪地", 235), ("深色", 28), ("中灰", 128)):
        f = _scene(bg)
        hit = match_best(f, [tpl], expect_x=700, threshold=0.5)
        ok = hit is not None and abs(hit[1] - 700) <= 8
        check(f"A 背景={label} → 命中同一绳模板", ok,
              f"hit={None if hit is None else (round(hit[0], 2), hit[1], hit[2], hit[3])}")

    f = _scene(235)
    t0 = time.perf_counter()
    for _ in range(10):
        match_best(f, [tpl], expect_x=700, threshold=0.5)
    cost = (time.perf_counter() - t0) * 1000.0 / 10.0
    check("B1 局部 ROI ±120px 单次 <5ms", cost < 5.0, f"{cost:.2f}ms")

    # 远离 expect_x 的绳不应在局部 ROI 内命中（证明 ROI 真的收窄了）
    f2 = _scene(235, x=400)
    hit2 = match_best(f2, [tpl], expect_x=700, threshold=0.5)
    check("B2 局部 ROI 外的绳不命中（ROI 生效）", hit2 is None,
          f"hit={None if hit2 is None else hit2[1]}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 索引加载 ---")
    from src.vision.masked_template import load_index, templates_for
    idx_path = os.path.join(ROOT, "assets", "templates", "ropes", "index.json")
    if not os.path.exists(idx_path):
        print("  （跳过：还没跑过提取工具）")
        return
    idx = load_index()
    maps = (idx.get("maps") or {})
    check("C1 index.json 里有地图条目", len(maps) >= 1, f"maps={list(maps)[:3]}")
    mid = int(list(maps)[0])
    tpls = templates_for(mid)
    check("C2 按地图能加载到模板", len(tpls) >= 1,
          f"n={len(tpls)} names={[os.path.basename(t.path) for t in tpls]}")
    check("C3 模板带 Alpha 掩码（前景像素 ≥40）",
          all(int((t.alpha > 128).sum()) >= 40 for t in tpls))


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. RopeSensor 复用锚点 + 传 map_id ---")
    from src.engine.rope_sensor import RopeSensor

    class Snap:
        def __init__(self, anchor):
            self.player_anchor = anchor
            self.ts = time.perf_counter()

    calls = {"expect_x": [], "map_id": []}

    class FakeRC:
        world_fn = None
        frame_fn = None

        def _frame_anchor_rope(self, frame=None, use_prev=True):
            return frame, None, None

    rc = FakeRC()
    rc.frame_fn = lambda: np.zeros((768, 1366, 3), np.uint8)
    sens = RopeSensor(rc, rc.frame_fn, hz=10.0, log=lambda *a, **k: None,
                      snapshot_fn=lambda: Snap((640.0, 300.0)),
                      map_id_fn=lambda: 211040000)

    orig = RopeSensor._rope_near_anchor

    def spy(self, frame, anchor):
        calls["expect_x"].append(int(float(anchor[0])))
        try:
            calls["map_id"].append(int(self.map_id_fn()))
        except Exception:
            calls["map_id"].append(None)
        return None

    RopeSensor._rope_near_anchor = spy
    try:
        sens.start()
        time.sleep(0.3)
        sens.stop()
    finally:
        RopeSensor._rope_near_anchor = orig

    check("D1 复用 VisionWorker 锚点（不再跑 CV）",
          sens.latest is not None and sens.latest[1] == (640.0, 300.0),
          f"anchor={None if sens.latest is None else sens.latest[1]}")
    check("D2 检测器拿到局部 ROI 中心（expect_x=锚点 x）",
          bool(calls["expect_x"]) and calls["expect_x"][0] == 640,
          f"{calls['expect_x'][:3]}")
    check("D3 检测器拿到当前 map_id", bool(calls["map_id"]) and calls["map_id"][0] == 211040000,
          f"{calls['map_id'][:3]}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 提取工具 ---")
    import subprocess
    py = sys.executable
    tool = os.path.join(ROOT, "tools", "extract_rope_templates.py")
    r = subprocess.run([py, tool, "--map", "211040000", "--list"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=ROOT, timeout=180)
    check("E1 --list 能读出 ladderRope 落点",
          r.returncode == 0 and "ladderRope 落点" in (r.stdout or ""),
          (r.stdout or r.stderr or "")[-160:].replace("\n", " "))

    out_dir = os.path.join(os.environ.get("TEMP", "."), "_c339_tpl")
    r2 = subprocess.run([py, tool, "--map", "211040000", "--synthetic", "--out", out_dir],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        cwd=ROOT, timeout=180)
    idx = os.path.join(out_dir, "index.json")
    check("E2 --synthetic 产出 index.json", r2.returncode == 0 and os.path.exists(idx),
          (r2.stdout or r2.stderr or "")[-160:].replace("\n", " "))
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as fp:
            data = json.load(fp)
        # C-340 之后是 v2 分级索引：模板在 templates 表里，maps 下是 ropes/default_*
        tpls = data.get("templates") or {}
        m = (data.get("maps") or {}).get("211040000") or {}
        check("E3 v2 索引：templates 表 + maps 记录 default_*",
              bool(tpls) and all("path" in e and "is_ladder" in e for e in tpls.values())
              and "default_ladders" in m,
              f"templates={list(tpls)[:3]} maps_keys={list(m)[:3]}")

    r3 = subprocess.run([py, tool, "--verify", "--out", out_dir],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        cwd=ROOT, timeout=180)
    check("E4 --verify 校验通过（Alpha 前景 ≥40）", r3.returncode == 0,
          (r3.stdout or r3.stderr or "")[-160:].replace("\n", " "))


def main():
    print("=" * 74)
    print("C-339 绳梯透明模板 + 局部掩码匹配")
    print("=" * 74)
    group_ab()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

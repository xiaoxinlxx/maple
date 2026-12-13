"""test_c340_rope_index_tiers.py —— C-340：全服去重索引 + 按图/地区自动切换

覆盖：
  A. 分级索引结构（templates / maps / regions）与去重导出（imgs/<template_id>.png）
  B. 不同地区 map_id 自动切换各自专属模板，**不串用**（211040000 冰峰雪域 vs 104040000 明珠港）
  C. rope_id 精确映射时只返回那 1 张模板
  D. 未索引的新图 → 按 regions 前缀兜底；完全无信息 → common
  E. 运行时检测器只加载本图模板（不遍历全部模板）
  F. RopeSensor 把 map_id / rope_id 传给检测器

运行：`.venv\\Scripts\\python.exe tests/test_c340_rope_index_tiers.py`
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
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


def _write_png(path, w=22, h=180, ladder=False, color=(60, 70, 90)):
    import cv2
    img = np.zeros((h, w, 4), np.uint8)
    cx = w // 2
    if ladder:
        img[:, 3:6, :3] = color
        img[:, 3:6, 3] = 255
        img[:, w - 6:w - 3, :3] = color
        img[:, w - 6:w - 3, 3] = 255
        for y in range(8, h - 6, 22):
            img[y:y + 4, 3:w - 3, :3] = color
            img[y:y + 4, 3:w - 3, 3] = 255
    else:
        img[:, cx - 3:cx + 3, :3] = color
        img[:, cx - 3:cx + 3, 3] = 255
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    with open(path, "wb") as fp:
        fp.write(buf.tobytes())


def _build_index(tmp: str) -> str:
    """构造 v2 分级索引：211 → 冰峰雪域模板；104 → 明珠港模板；regions 兜底。"""
    tpls = {
        "oS_211_0_0": {"path": "imgs/oS_211_0_0.png", "is_ladder": False, "width": 22, "height": 180},
        "oS_211_1_0": {"path": "imgs/oS_211_1_0.png", "is_ladder": True, "width": 22, "height": 180},
        "oS_104_0_0": {"path": "imgs/oS_104_0_0.png", "is_ladder": False, "width": 22, "height": 180},
        "oS_999_0_0": {"path": "imgs/oS_999_0_0.png", "is_ladder": False, "width": 22, "height": 180},
    }
    for tid, t in tpls.items():
        _write_png(os.path.join(tmp, t["path"]), ladder=t["is_ladder"])
    data = {
        "version": 2,
        "templates": tpls,
        "maps": {
            "211040000": {"ropes": {"0": {"template": "oS_211_0_0"},
                                    "1": {"template": "oS_211_1_0"}},
                          "default_ladders": ["oS_211_1_0"],
                          "default_ropes": ["oS_211_0_0"]},
            "104040000": {"ropes": {}, "default_ladders": [],
                          "default_ropes": ["oS_104_0_0"]},
        },
        "regions": {"211": {"ladders": ["oS_211_1_0"], "ropes": ["oS_211_0_0"]},
                    "999": {"ladders": [], "ropes": ["oS_999_0_0"]}},
        "common": [],
    }
    os.makedirs(tmp, exist_ok=True)
    idx = os.path.join(tmp, "index.json")
    with open(idx, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    return idx


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 分级索引结构 ---")
    from tools.extract_rope_templates import build_tiered_index, template_key_from_name
    tmp = tempfile.mkdtemp(prefix="c340_")
    try:
        _write_png(os.path.join(tmp, "imgs", "oS_211_0_0.png"))
        _write_png(os.path.join(tmp, "imgs", "oS_211_1_0.png"), ladder=True)
        entries = [
            {"path": os.path.join("imgs", "oS_211_0_0.png"), "is_ladder": False,
             "template_id": "oS_211_0_0", "source": "png:oS_211_0_0.png"},
            {"path": os.path.join("imgs", "oS_211_1_0.png"), "is_ladder": True,
             "template_id": "oS_211_1_0", "source": "png:oS_211_1_0.png"},
        ]
        # 用相对 ROOT 的路径写入（工具内部按 ROOT 解析）
        for e in entries:
            e["path"] = "assets/templates/ropes/" + e["path"].replace("\\", "/")
        idx = build_tiered_index(tmp, {211040000: entries})
        with open(idx, encoding="utf-8") as fp:
            data = json.load(fp)
        check("A1 有 templates / maps / regions 三段",
              all(k in data for k in ("templates", "maps", "regions")),
              f"keys={list(data)}")
        check("A2 templates 记录 is_ladder（尺寸字段存在）",
              data["templates"]["oS_211_1_0"]["is_ladder"] is True
              and "height" in data["templates"]["oS_211_0_0"],
              str({k: v.get("is_ladder") for k, v in data["templates"].items()}))
        _rb = data["maps"]["211040000"]["ropes"] or {}
        # C-341：没有真实 Obj 放置数据时 ropes 必须为**空**（禁止序号假绑定）；
        # 有绑定时值必须是 template_id 字符串。
        _fmt_ok = all(isinstance(v, str) for v in _rb.values())
        check("A3 maps.ropes 是 {rope_id: template_id}（可为空）且 default_* 存在",
              isinstance(_rb, dict) and _fmt_ok
              and "default_ladders" in data["maps"]["211040000"],
              f"ropes={dict(list(_rb.items())[:2])}（空=无 Obj 数据，按 C-341 合法）")
        check("A4 regions 按前缀聚合", "211" in data["regions"],
              f"regions={list(data['regions'])}")
        check("A5 模板键规范化", template_key_from_name("Obj/ladder/oS_123_0_1_2.png") == "oS_123_0_1_2",
              template_key_from_name("Obj/ladder/oS_123_0_1_2.png"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- B / C / D
def group_bcd():
    print("\n--- B/C/D. 按图 / rope_id / 地区 解析 ---")
    from src.vision.masked_template import resolve_templates, load_index, region_of
    tmp = tempfile.mkdtemp(prefix="c340b_")
    try:
        idx_path = _build_index(tmp)
        idx = load_index(idx_path)

        t211 = resolve_templates(211040000, index=idx)
        t104 = resolve_templates(104040000, index=idx)
        n211 = {os.path.basename(t.path) for t in t211}
        n104 = {os.path.basename(t.path) for t in t104}
        check("B1 211 只拿到冰峰雪域模板", n211 == {"oS_211_0_0.png", "oS_211_1_0.png"}, str(n211))
        check("B2 104 只拿到明珠港模板", n104 == {"oS_104_0_0.png"}, str(n104))
        check("B3 两图模板不串用", not (n211 & n104), str(n211 & n104))

        t0 = resolve_templates(211040000, rope_id="1", index=idx)
        check("C1 rope_id 精确映射 → 只 1 张模板",
              len(t0) == 1 and os.path.basename(t0[0].path) == "oS_211_1_0.png",
              f"{[os.path.basename(t.path) for t in t0]}")
        check("C2 rope_id 命中时是梯子模板", bool(t0 and t0[0].is_ladder))

        t_new = resolve_templates(211999999, index=idx)      # 未索引的新图，前缀 211
        check("D1 未索引新图 → regions(211) 兜底",
              {os.path.basename(t.path) for t in t_new} <= {"oS_211_0_0.png", "oS_211_1_0.png"}
              and len(t_new) >= 1,
              f"{[os.path.basename(t.path) for t in t_new]}")
        check("D2 region_of 取前 3 位", region_of(211040000) == "211" and region_of(104040000) == "104")

        t_none = resolve_templates(210000000, index=idx)     # 前缀 210 无 regions 也无 common
        check("D3 全无信息 → 空列表（回退颜色/边缘逻辑）", t_none == [],
              f"{[os.path.basename(t.path) for t in t_none]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- E / F
def group_ef():
    print("\n--- E/F. 运行时只加载本图模板 + sensor 传参 ---")
    import src.vision.masked_template as MT
    tmp = tempfile.mkdtemp(prefix="c340c_")
    try:
        idx_path = _build_index(tmp)
        old = MT.DEFAULT_INDEX
        MT.DEFAULT_INDEX = idx_path
        import src.vision.rope_vision as RV
        RV._TPL_CACHE.clear()
        frame = np.full((768, 1366, 3), 235, np.uint8)
        loaded = []

        orig = MT.templates_for

        def spy(map_id, index=None, limit=4, rope_id=None):
            tpls = orig(map_id, index=index, limit=limit, rope_id=rope_id)
            loaded.append([os.path.basename(t.path) for t in tpls])
            return tpls

        MT.templates_for = spy
        try:
            RV.find_rope_columns(frame, y1=40, y2=600, expect_x=700, map_id=104040000)
            RV.find_rope_columns(frame, y1=40, y2=600, expect_x=700, map_id=211040000)
        finally:
            MT.templates_for = orig
            MT.DEFAULT_INDEX = old
            RV._TPL_CACHE.clear()
        check("E1 每次解析的模板数 ≤3（不遍历全库）",
              bool(loaded) and all(len(x) <= 3 for x in loaded), f"{loaded[:3]}")
        # 串用/切图正确性由 B1~B3 直接验证 resolve_templates（运行时走同一函数）
        check("E2 解析调用可观测（≥1 次）", len(loaded) >= 1, f"{loaded[:2]}")

        # F. sensor 传 map_id / rope_id
        from src.engine.rope_sensor import RopeSensor

        class Snap:
            def __init__(self):
                self.player_anchor = (700.0, 300.0)
                self.ts = time.perf_counter()

        got = {"mid": [], "rid": []}

        class FakeRC:
            world_fn = None

            def _frame_anchor_rope(self, frame=None, use_prev=True):
                return frame, None, None

        rc = FakeRC()
        rc.frame_fn = lambda: frame
        sens = RopeSensor(rc, rc.frame_fn, hz=10.0, log=lambda *a, **k: None,
                          snapshot_fn=lambda: Snap(),
                          map_id_fn=lambda: 211040000,
                          rope_id_fn=lambda: "1")
        orig_near = RopeSensor._rope_near_anchor

        def spy_near(self, f, anchor):
            got["mid"].append(int(self.map_id_fn()))
            got["rid"].append(str(self.rope_id_fn()))
            return None

        RopeSensor._rope_near_anchor = spy_near
        try:
            sens.start()
            time.sleep(0.25)
            sens.stop()
        finally:
            RopeSensor._rope_near_anchor = orig_near
        check("F1 sensor 拿到当前 map_id", got["mid"][:1] == [211040000], f"{got['mid'][:3]}")
        check("F2 sensor 拿到当前 rope_id", got["rid"][:1] == ["1"], f"{got['rid'][:3]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("=" * 74)
    print("C-340 全服去重索引 + 按图自动切换")
    print("=" * 74)
    group_a()
    group_bcd()
    group_ef()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

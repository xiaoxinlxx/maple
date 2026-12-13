"""test_c341_obj_binding_merge.py —— C-341：取消假绑定 + 索引安全合并

覆盖：
  A. 没有真实 Obj 放置数据时 `bind_ropes_to_templates()` **返回空**（绝不按序号假配）
  B. 只有 X 邻近 + Y 区间重叠且模板键存在时才绑定（真匹配语义）
  C. 默认 `build_tiered_index()` **安全合并**：不删已有地图/模板条目
  D. `overwrite=True` 才全量重建
  E. CLI 默认不采信未验证的 Obj（`--trust-obj` 才绑定）

运行：`.venv\\Scripts\\python.exe tests/test_c341_obj_binding_merge.py`
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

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


def _tpl(tid, ladder=False):
    return {"template_id": tid, "is_ladder": ladder,
            "path": f"imgs/{tid}.png", "source": "test"}


def group_a():
    print("\n--- A. 无 Obj 数据 → 不绑定 ---")
    from extract_rope_templates import bind_ropes_to_templates
    ropes = [{"x": 1408, "y1": -579, "y2": -419, "l": 0},
             {"x": 1463, "y1": -671, "y2": -510, "l": 0}]
    tpls = [_tpl("oS_211_0_0"), _tpl("oS_211_1_0", ladder=True)]
    check("A1 obj_list=None → 空映射（无假绑定）",
          bind_ropes_to_templates(211040000, ropes, tpls, obj_list=None) == {})
    check("A2 obj_list=[] → 空映射",
          bind_ropes_to_templates(211040000, ropes, tpls, obj_list=[]) == {})


def group_b():
    print("\n--- B. 真匹配语义（X 邻近 + Y 重叠 + 键存在）---")
    from extract_rope_templates import bind_ropes_to_templates
    ropes = [{"x": 1408, "y1": -579, "y2": -419, "l": 0}]
    tpls = [_tpl("oS_999_1_1_1")]
    ok_obj = [{"oS": "999", "l0": "1", "l1": "1", "l2": "1", "x": 1450, "y": -500}]
    m = bind_ropes_to_templates(211040000, ropes, tpls, obj_list=ok_obj)
    check("B1 命中：x 差 42px、y 落在区间内、键存在 → 绑定", m == {"0": "oS_999_1_1_1"}, str(m))

    far_x = [{"oS": "999", "l0": "1", "l1": "1", "l2": "1", "x": 1900, "y": -500}]
    check("B2 x 差 >120px → 不绑定",
          bind_ropes_to_templates(211040000, ropes, tpls, obj_list=far_x) == {})

    far_y = [{"oS": "999", "l0": "1", "l1": "1", "l2": "1", "x": 1450, "y": 300}]
    check("B3 y 不在绳梯区间 ±60px → 不绑定",
          bind_ropes_to_templates(211040000, ropes, tpls, obj_list=far_y) == {})

    miss_key = [{"oS": "111", "l0": "2", "l1": "3", "l2": "4", "x": 1450, "y": -500}]
    check("B4 贴图键没有对应模板 → 不绑定（不拿别的模板凑）",
          bind_ropes_to_templates(211040000, ropes, tpls, obj_list=miss_key) == {})


def group_cd():
    print("\n--- C/D. 安全合并 vs --overwrite ---")
    from extract_rope_templates import build_tiered_index
    tmp = tempfile.mkdtemp(prefix="c341_")
    try:
        idx = os.path.join(tmp, "index.json")
        with open(idx, "w", encoding="utf-8") as fp:
            json.dump({"version": 2,
                       "templates": {"old_tpl": {"path": "imgs/old_tpl.png",
                                                 "is_ladder": True, "width": 22, "height": 180}},
                       "maps": {"999999999": {"ropes": {"0": "old_tpl"},
                                              "default_ladders": ["old_tpl"],
                                              "default_ropes": []}},
                       "regions": {"999": {"ladders": ["old_tpl"], "ropes": []}},
                       "common": []}, fp, ensure_ascii=False)
        build_tiered_index(tmp, {211040000: [_tpl("oS_211_0_0")]}, objs_by_map={211040000: []})
        data = json.load(open(idx, encoding="utf-8"))
        check("C1 合并后保留旧地图 999999999", "999999999" in (data.get("maps") or {}),
              f"maps={list(data.get('maps') or {})[:4]}")
        check("C2 合并后保留旧模板 old_tpl", "old_tpl" in (data.get("templates") or {}))
        check("C3 合并写入新地图 211040000 且 ropes 为空（无假绑定）",
              "211040000" in (data.get("maps") or {})
              and (data["maps"]["211040000"].get("ropes") or {}) == {},
              str((data.get("maps") or {}).get("211040000")))
        check("C4 regions 里旧条目仍在", "999" in (data.get("regions") or {}))

        build_tiered_index(tmp, {104040000: [_tpl("oS_104_0_0")]},
                           overwrite=True, objs_by_map={104040000: []})
        data2 = json.load(open(idx, encoding="utf-8"))
        check("D1 --overwrite 全量重建（旧地图消失）",
              "999999999" not in (data2.get("maps") or {})
              and "104040000" in (data2.get("maps") or {}),
              f"maps={list(data2.get('maps') or {})}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def group_e():
    print("\n--- E. CLI 默认不采信未验证 Obj ---")
    import extract_rope_templates as ET
    objs, why = ET._obj_list_for(211040000, trust=False)
    # C-342 起：默认**优先真实 .wz**（WzMapReader.load_objects），拿不到才留空。
    # 因此这里只校验"要么真实 Obj、要么空+原因"，绝不允许假数据。
    check("E1 默认可得真实 .wz Obj 或空+原因（无假数据）",
          (why == "wz" and len(objs) > 0)
          or (objs == [] and why),
          f"n={len(objs)} why={why[:40]}")
    src = open(os.path.join(ROOT, "tools", "extract_rope_templates.py"), encoding="utf-8").read()
    check("E2 CLI 有 --trust-obj 与 --overwrite",
          '"--trust-obj"' in src and '"--overwrite"' in src)


def main():
    print("=" * 74)
    print("C-341 取消假绑定 + 索引安全合并")
    print("=" * 74)
    group_a()
    group_b()
    group_cd()
    group_e()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

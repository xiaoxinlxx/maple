"""test_mem_verify.py - 内存对账工具的离线单元测试（不需要游戏客户端）

覆盖：
  A. ZtlSecureTear 解码/编码互逆 + 校验位被篡改必须返回 None
  B. 指针链解析（伪造内存镜像，不调用任何 Windows API）
  C. 玩家真值读取（坐标 / 朝向 / 挂绳 / 地图 / 等级 / HP）
  D. 怪物链表遍历（含自环防护）
  E. 失败路径必须有清晰报错（NULL 指针 / 越界地址 / 进程不存在）
  F. 误差统计（describe / p95 / is_moving）
  G. 偏移建议（foot_offset_px / player_hat_to_feet）与样本不足提示
  H. 边界：对账脚本 import 不引入 cv2 等重依赖

用法：.venv\\Scripts\\python.exe tools\\test_mem_verify.py
"""
from __future__ import annotations

import json
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.beidou_mem_reader import (  # noqa: E402
    CD_EXP, CD_HP, CD_LEVEL, CD_MAP_ID, CD_MAX_HP_BASE, CD_MP, CD_NAME,
    CTX_CHAR_DATA, CTX_MAX_HP, DEFAULT_MODULE_BASE, MOB_HP_PCT, MOB_TEMPLATE,
    MOB_UID, MOB_X, MOB_Y, NODE_MOB, NODE_NEXT, POOL_COUNT, POOL_HEAD_ADJUST,
    POOL_HEAD_DATA, RVA_MOB_POOL, RVA_USER_LOCAL, RVA_WVS_CONTEXT,
    TMPL_ID, TMPL_LEVEL, TMPL_MAX_HP, UL_MOVE_ACTION, UL_POS_X, UL_POS_Y,
    BeiDouMemoryReader, MemError, ReadFailed, decode_ztl_i16_xor,
    decode_ztl_i32_rotl5, decode_ztl_u8_xor, encode_ztl_i16_xor,
    encode_ztl_i32_rotl5, encode_ztl_u8_xor, find_process_id,
)
import tools.verify_vision_with_memory as vv  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


# --------------------------------------------------------------------------
# 伪造的 32 位进程内存（分页字典，绝不触碰真实进程）
# --------------------------------------------------------------------------
class FakeMemory(BeiDouMemoryReader):
    PAGE = 0x1000

    def __init__(self, base: int = DEFAULT_MODULE_BASE):
        self.process_name = "Fake.exe"
        self.pid = 4242
        self.module_base = base
        self.handle = 1
        self.read_count = 0
        self.read_errors = 0
        self._base_warned = False
        self._pages = {}

    # ---- 构造工具 ----
    def poke(self, addr: int, data: bytes) -> None:
        for i, byte in enumerate(data):
            a = addr + i
            key = a - (a % self.PAGE)
            page = self._pages.get(key)
            if page is None:
                page = bytearray(self.PAGE)
                self._pages[key] = page
            page[a - key] = byte

    def poke_u32(self, addr: int, value: int) -> None:
        self.poke(addr, struct.pack("<I", value & 0xFFFFFFFF))

    def poke_i32(self, addr: int, value: int) -> None:
        self.poke(addr, struct.pack("<i", value))

    # ---- 覆盖低层读 ----
    def read_bytes(self, addr: int, size: int) -> bytes:
        if not (0 < addr < 0x1_0000_0000):
            raise ReadFailed(f"fake: 地址越界 0x{addr:X}")
        out = bytearray()
        for i in range(size):
            a = addr + i
            key = a - (a % self.PAGE)
            page = self._pages.get(key)
            if page is None:
                self.read_errors += 1
                raise ReadFailed(f"fake: 不可读地址 0x{a:X}（页 0x{key:X} 不存在）")
            out.append(page[a - key])
        self.read_count += 1
        return bytes(out)


def build_player_memory(base=DEFAULT_MODULE_BASE):
    f = FakeMemory(base)
    ul, ctx, cd = 0x1000_0000, 0x2000_0000, 0x3000_0000
    f.poke_u32(base + RVA_USER_LOCAL, ul)
    f.poke_i32(ul + UL_POS_X, 1234)
    f.poke_i32(ul + UL_POS_Y, -567)
    f.poke_i32(ul + UL_MOVE_ACTION, 3)          # 3 = 地面行走 + 朝左

    f.poke_u32(base + RVA_WVS_CONTEXT, ctx)
    f.poke_u32(ctx + CTX_CHAR_DATA, cd)
    f.poke(cd + CD_NAME, b"ZheC88888".ljust(13, b"\x00"))
    f.poke(cd + CD_LEVEL, encode_ztl_u8_xor(42))
    f.poke(cd + CD_HP, encode_ztl_i16_xor(1234))
    f.poke(cd + CD_MP, encode_ztl_i16_xor(321))
    f.poke(cd + CD_MAX_HP_BASE, encode_ztl_i16_xor(2500))
    f.poke(cd + CD_EXP, encode_ztl_i32_rotl5(98765))
    f.poke(cd + CD_MAP_ID, encode_ztl_i32_rotl5(104040000))
    f.poke(ctx + CTX_MAX_HP, encode_ztl_i32_rotl5(3000))
    return f, ul, ctx, cd


def build_mob_memory(f: FakeMemory, base=DEFAULT_MODULE_BASE, cycle=False):
    pool = 0x5000_0000
    f.poke_u32(base + RVA_MOB_POOL, pool)
    f.poke_i32(pool + POOL_COUNT, 2)
    hdr1, hdr2 = 0x6000_0000, 0x6000_1000
    mob1, mob2 = 0x7000_0000, 0x7000_1000
    f.poke_u32(pool + POOL_HEAD_DATA, hdr1 - POOL_HEAD_ADJUST)   # head_data = hdr + 0x10
    f.poke_u32(hdr1 + NODE_NEXT, hdr2)
    f.poke_u32(hdr1 + NODE_MOB, mob1)
    f.poke_u32(hdr2 + NODE_NEXT, hdr1 if cycle else 0)
    f.poke_u32(hdr2 + NODE_MOB, mob2)
    for mob, (x, y, hp, uid, tpl, lv, mhp) in (
            (mob1, (100, -80, 55, 9001, 3110100, 12, 400)),
            (mob2, (240, -78, 30, 9002, 2130103, 15, 900))):
        f.poke_i32(mob + MOB_X, x)
        f.poke_i32(mob + MOB_Y, y)
        f.poke_i32(mob + MOB_HP_PCT, hp)
        f.poke(mob + MOB_UID, encode_ztl_i32_rotl5(uid))
        tptr = mob + 0x40
        f.poke_u32(mob + MOB_TEMPLATE, tptr)
        f.poke(tptr + TMPL_ID, encode_ztl_i32_rotl5(tpl))
        f.poke(tptr + TMPL_LEVEL, encode_ztl_i32_rotl5(lv))
        f.poke(tptr + TMPL_MAX_HP, encode_ztl_i32_rotl5(mhp))
    return pool


# --------------------------------------------------------------------------
def group_a_decoders():
    print("\n[组 A] ZtlSecureTear 解码 / 编码互逆")
    for val in (0, 1, -1, 1234, -98765, 104040000, 0x7FFFFFFF, -0x80000000):
        raw = encode_ztl_i32_rotl5(val)
        check(f"i32 roundtrip {val}", decode_ztl_i32_rotl5(raw) == val,
              f"got={decode_ztl_i32_rotl5(raw)}")
    for val in (0, 1, -1, 255, -32768, 32767, 1234):
        raw = encode_ztl_i16_xor(val)
        check(f"i16 roundtrip {val}", decode_ztl_i16_xor(raw) == val,
              f"got={decode_ztl_i16_xor(raw)}")
    for val in (0, 1, 42, 255):
        raw = encode_ztl_u8_xor(val)
        check(f"u8 roundtrip {val}", decode_ztl_u8_xor(raw) == val)

    raw = bytearray(encode_ztl_i32_rotl5(12345))
    raw[8] ^= 0xFF
    check("i32 校验位被篡改 → None（撕裂读丢弃）", decode_ztl_i32_rotl5(bytes(raw)) is None)
    raw = bytearray(encode_ztl_i16_xor(999))
    raw[7] ^= 0x01
    check("i16 校验位被篡改 → None", decode_ztl_i16_xor(bytes(raw)) is None)
    check("长度不足 → None", decode_ztl_i32_rotl5(b"\x01\x02") is None
          and decode_ztl_i16_xor(b"\x01") is None and decode_ztl_u8_xor(b"") is None)


def group_b_chain():
    print("\n[组 B] 指针链解析（伪造内存）")
    f, ul, ctx, cd = build_player_memory()
    check("模块基址 = 0x400000", f.module_base == 0x400000, hex(f.module_base))
    addr = f.resolve(RVA_USER_LOCAL, [UL_POS_X])
    check("resolve([RVA, 0x116C]) 落在 ul+0x116C", addr == ul + UL_POS_X,
          f"0x{addr:X}")
    check("read_i32(pos) = 1234", f.read_i32(addr) == 1234, str(f.read_i32(addr)))
    addr = f.resolve(RVA_WVS_CONTEXT, [CTX_CHAR_DATA, CD_MAP_ID])
    check("两级链 ctx→cd→map_id 地址正确", addr == cd + CD_MAP_ID, f"0x{addr:X}")
    check("map_id 解码 = 104040000", decode_ztl_i32_rotl5(f.read_bytes(addr, 12)) == 104040000)

    # 换基址（模拟 ASLR）后仍能解到同一逻辑地址
    f2, ul2, _, _ = build_player_memory(base=0x0050_0000)
    check("基址变化后指针链仍可解（不硬编码绝对地址）",
          f2.read_i32(f2.resolve(RVA_USER_LOCAL, [UL_POS_X])) == 1234)


def group_c_player():
    print("\n[组 C] 玩家真值读取")
    f, _, _, _ = build_player_memory()
    p = f.read_player()
    check("ok=True", p.ok is True, "; ".join(p.errors))
    check("x=1234", p.x == 1234, str(p.x))
    check("y=-567", p.y == -567, str(p.y))
    check("move_action=3", p.move_action == 3, str(p.move_action))
    check("facing=left（bit0=1）", p.facing == "left", p.facing)
    check("climbing=False（<16）", p.climbing is False)
    check("map_id=104040000", p.map_id == 104040000, str(p.map_id))
    check("level=42（ztl_u8_xor）", p.level == 42, str(p.level))
    check("hp=1234（ztl_i16_xor）", p.hp == 1234, str(p.hp))
    check("max_hp=3000（走 ctx+0x211C 优先）", p.max_hp == 3000, str(p.max_hp))
    check("name 按 GBK 解码", p.name == "ZheC88888", p.name)
    check("as_dict 含 mem_x/mem_y/mem_map_id",
          {"mem_x", "mem_y", "mem_map_id"} <= set(p.as_dict()))

    # 挂绳态
    f, ul, _, _ = build_player_memory()
    f.poke_i32(ul + UL_MOVE_ACTION, 17)
    p = f.read_player()
    check("move_action=17 → climbing=True + facing=left", p.climbing and p.facing == "left")
    f.poke_i32(ul + UL_MOVE_ACTION, 4)
    check("move_action=4 → facing=right + 不在绳上",
          f.read_player().facing == "right" and not f.read_player().climbing)

    # 坐标越界 → 判为基址不匹配
    f, ul, _, _ = build_player_memory()
    f.poke_i32(ul + UL_POS_X, 999_999)
    p = f.read_player()
    check("坐标越界 → ok=False 且提示基址不匹配",
          p.ok is False and any("基址" in e for e in p.errors), "; ".join(p.errors))

    # map_id 撕裂读 → 字段为 None 但坐标仍 ok
    f, _, _, cd = build_player_memory()
    raw = bytearray(f.read_bytes(cd + CD_MAP_ID, 12))
    raw[3] ^= 0xFF
    f.poke(cd + CD_MAP_ID, bytes(raw))
    p = f.read_player()
    check("map_id 撕裂 → None 但坐标仍可用", p.map_id is None and p.ok is True,
          "; ".join(p.errors))


def group_d_mobs():
    print("\n[组 D] 怪物链表（含自环防护）")
    f, _, _, _ = build_player_memory()
    build_mob_memory(f)
    mobs = f.read_mobs()
    check("读到 2 只怪", len(mobs) == 2, f"n={len(mobs)}")
    if len(mobs) == 2:
        check("首怪坐标 (100,-80)", (mobs[0].x, mobs[0].y) == (100, -80),
              f"({mobs[0].x},{mobs[0].y})")
        check("首怪 template_id=3110100", mobs[0].template_id == 3110100,
              str(mobs[0].template_id))
        check("首怪 hp_pct=55", mobs[0].hp_pct == 55, str(mobs[0].hp_pct))
        check("次怪 uid=9002", mobs[1].uid == 9002, str(mobs[1].uid))
        check("次怪 max_hp=900", mobs[1].max_hp == 900, str(mobs[1].max_hp))

    f2, _, _, _ = build_player_memory()
    build_mob_memory(f2, cycle=True)
    mobs2 = f2.read_mobs(limit=50)
    check("链表自环不会死循环（visited 生效）", len(mobs2) == 2, f"n={len(mobs2)}")

    f3, _, _, _ = build_player_memory()
    check("空池（指针未初始化）→ 返回空列表不抛异常", f3.read_mobs() == [])


def group_e_errors():
    print("\n[组 E] 失败路径必须清晰报错")
    f = FakeMemory()                     # 什么都不写：首级指针读不到
    p = f.read_player()
    check("指针槽不可读 → ok=False", p.ok is False)
    check("错误信息点名 CUserLocal", any("CUserLocal" in e for e in p.errors),
          "; ".join(p.errors)[:120])

    f2, _, _, _ = build_player_memory()
    f2.poke_u32(DEFAULT_MODULE_BASE + RVA_USER_LOCAL, 0)
    p2 = f2.read_player()
    check("首级指针 NULL → 提示未进入游戏/角色未加载",
          p2.ok is False and any("NULL" in e for e in p2.errors), "; ".join(p2.errors)[:120])

    f3, _, _, _ = build_player_memory()
    raised = None
    try:
        f3.read_bytes(0x1_0000_0000, 4)
    except ReadFailed as exc:
        raised = str(exc)
    check("64 位越界地址 → ReadFailed（不静默）", raised is not None and "越界" in raised,
          str(raised)[:80])

    check("不存在的进程 → find_process_id 返回 None",
          find_process_id("__no_such_process_for_test__.exe") is None)
    try:
        BeiDouMemoryReader("__no_such_process_for_test__.exe").attach()
        ok = False
        msg = "没抛异常"
    except MemError as exc:
        ok = True
        msg = str(exc)
    check("attach 失败抛 MemError 且消息含进程名",
          ok and "no_such_process_for_test" in msg, msg[:90])


def group_f_stats():
    print("\n[组 F] 误差统计")
    d = vv.describe([1.0, 2.0, 3.0, 4.0])
    check("n=4", d["n"] == 4, str(d["n"]))
    check("均值=2.5", abs(d["mean"] - 2.5) < 1e-9, str(d["mean"]))
    check("中位=2.5", abs(d["median"] - 2.5) < 1e-9, str(d["median"]))
    check("最大=4", d["max"] == 4.0)
    check("空列表 → n=0", vv.describe([]) == {"n": 0})
    check("p95 单调且不超过最大值",
          1.0 <= vv.p95([5.0, 1.0, 3.0, 9.0, 7.0]) <= 9.0,
          str(vv.p95([5.0, 1.0, 3.0, 9.0, 7.0])))

    rows = [
        {"mem_x": 100, "mem_y": 0},
        {"mem_x": 100, "mem_y": 0},       # 不动
        {"mem_x": 102, "mem_y": 0},       # Δx=2 → 移动
        {"mem_x": 102, "mem_y": 3},       # Δy=3 → 移动
        {"mem_x": 102, "mem_y": 3},       # 不动
        {"mem_x": None, "mem_y": None},   # 内存读失败
    ]
    vv.compute_is_moving(rows)
    check("首样本 is_moving=None", rows[0]["is_moving"] is None)
    check("静止判 False", rows[1]["is_moving"] is False)
    check("Δx=2 > 1 → True", rows[2]["is_moving"] is True)
    check("Δy=3 > 1 → True", rows[3]["is_moving"] is True)
    check("回到原静止 → False", rows[4]["is_moving"] is False)
    check("内存失败样本 → None", rows[5]["is_moving"] is None)


def group_g_suggest():
    print("\n[组 G] 偏移建议")
    cfg = {"foot_offset_px": 45, "player_hat_to_feet": 38}
    rows = []
    for i in range(20):
        rows.append({"is_moving": False, "dx": 3.0, "dy": -38.0,
                     "mem_x": 1000.0, "mem_y": 1000.0, "vis_world_y": 962.0,
                     "vis_anchor_y": 1001.0, "anchor_source": "nametag"})
    vv.compute_is_moving(rows)
    sug = vv.suggest_offsets(rows, cfg)
    check("foot_offset 建议 = -median(dy) = 38",
          sug["foot_offset_px"]["suggest"] == 38.0, str(sug["foot_offset_px"]))
    check("delta = -7", abs(sug["foot_offset_px"]["delta"] + 7) < 1e-9,
          str(sug["foot_offset_px"]["delta"]))
    check("铭牌锚点残差中位 ≈ +1px",
          sug["nametag_anchor_residual_median"] is not None
          and abs(sug["nametag_anchor_residual_median"] - 1.0) < 1e-9,
          str(sug["nametag_anchor_residual_median"]))
    check("帽子样本不足 → 给出提示而不是瞎建议",
          sug["player_hat_to_feet"]["suggest"] is None
          and "不足" in sug["player_hat_to_feet"]["note"],
          sug["player_hat_to_feet"]["note"])

    rows_hat = [{"is_moving": False, "dx": 1.0, "dy": -38.0,
                 "mem_x": 1000.0, "mem_y": 1000.0, "vis_world_y": 962.0,
                 "vis_anchor_y": 1006.0,
                 "anchor_source": "hat"} for _ in range(10)]
    vv.compute_is_moving(rows_hat)
    sug2 = vv.suggest_offsets(rows_hat, cfg)
    # C-191：vis_anchor_y 是屏幕 y、mem_y 是世界 y，二者相减混着镜头常量，
    # 反推 hat_to_feet 会得到 0 这种荒谬值（真机 +242px 实证）→ 只诊断、不建议。
    check("帽子残差是「屏幕−世界」→ 不给 hat_to_feet 建议",
          sug2["player_hat_to_feet"]["suggest"] is None
          and "屏幕" in sug2["player_hat_to_feet"]["note"],
          str(sug2["player_hat_to_feet"]))
    check("帽子残差仍留作诊断值（6px）",
          abs((sug2["player_hat_to_feet"]["median_anchor_residual"] or 0) - 6.0) < 1e-9,
          str(sug2["player_hat_to_feet"]["median_anchor_residual"]))

    # 静止样本不足
    few = [{"is_moving": False, "dx": 1.0, "dy": -40.0,
            "mem_x": 10.0, "mem_y": 0.0, "vis_world_y": -40.0} for _ in range(2)]
    vv.compute_is_moving(few)
    sug3 = vv.suggest_offsets(few, cfg)
    check("静止样本 <5 → 不建议并提示",
          sug3["foot_offset_px"]["suggest"] is None
          and "不足" in sug3["foot_offset_px"]["note"], sug3["foot_offset_px"]["note"])

    # 量级异常（比如套错地图）
    wild = [{"is_moving": False, "dx": 1.0, "dy": -400.0,
             "mem_x": 10.0, "mem_y": 0.0, "vis_world_y": -400.0} for _ in range(10)]
    vv.compute_is_moving(wild)
    sug4 = vv.suggest_offsets(wild, cfg)
    check("dy 量级异常 → 提示先查地图/基址", "不合理" in sug4["foot_offset_px"]["note"]
          or "基址" in sug4["foot_offset_px"]["note"],
          sug4["foot_offset_px"]["note"])


def group_h_summary():
    print("\n[组 H] 汇总结构")
    rows = []
    for i in range(6):                       # 静止：dx=2, dy=-38
        rows.append({"mem_x": 1000 + i * 0, "mem_y": 500, "mem_ok": True,
                     "vis_world_x": 1002.0, "vis_world_y": 462.0,
                     "dx": 2.0, "dy": -38.0, "platform_id": 1,
                     "anchor_source": "nametag", "locate_path": "fast",
                     "mem_map_id": 104040000, "target_map": 104040000})
    for i in range(4):                       # 移动：dx=45（大跳变）
        rows.append({"mem_x": 1000 + (i + 1) * 40, "mem_y": 500, "mem_ok": True,
                     "vis_world_x": 1045 + (i + 1) * 40, "vis_world_y": 462.0,
                     "dx": 45.0, "dy": -38.0, "platform_id": None,
                     "anchor_source": "hat", "locate_path": "slow",
                     "mem_map_id": 104040000, "target_map": 104040000})
    rows.append({"mem_x": None, "mem_y": None, "mem_ok": False,
                 "vis_world_x": None, "vis_world_y": None,
                 "dx": None, "dy": None, "platform_id": None,
                 "anchor_source": "none", "locate_path": "none",
                 "mem_map_id": None, "target_map": 104040000})
    vv.compute_is_moving(rows)
    s = vv.summarize(rows)
    check("总样本 11", s["total"] == 11, str(s["total"]))
    check("可用 10（丢锁 1）", s["valid"] == 10 and s["lost"] == 1,
          f"valid={s['valid']} lost={s['lost']}")
    check("静态 5（首样本无前值）/ 移动 4",
          s["static"]["n"] == 5 and s["moving"]["n"] == 4,
          f"{s['static']['n']}/{s['moving']['n']}")
    check("运动未判定 1（首样本）", s["unknown_motion"] == 1, str(s["unknown_motion"]))
    check("平台 None 计数 4", s["platform_none"] == 4, str(s["platform_none"]))
    check("大跳变 4（|dx|>30；dy 固定偏移不算跳变）", s["big_jump"] == 4,
          f"big={s['big_jump']} dy_center={s.get('dy_center')}")
    check("内存失败 1", s["mem_bad"] == 1, str(s["mem_bad"]))
    check("地图不一致 0", s["map_mismatch"] == 0, str(s["map_mismatch"]))
    check("anchor_source 分两组",
          set(s["anchor_sources"]) == {"nametag", "hat"}, str(list(s["anchor_sources"])))
    check("locate_path 统计 fast=6 slow=4",
          s["locate_paths"].get("fast") == 6 and s["locate_paths"].get("slow") == 4,
          str(s["locate_paths"]))
    check("静止 |dx| 中位=2", abs(s["static"]["abs_dx"]["median"] - 2.0) < 1e-9,
          str(s["static"]["abs_dx"]))
    text = vv.format_report(s, vv.suggest_offsets(rows, {"foot_offset_px": 45}),
                            {"foot_offset_px": 45}, "logs/_t.jsonl")
    check("报告可渲染且含关键小节",
          "视觉 ↔ 内存真值对账报告" in text and "config.json 调参建议" in text
          and "anchor_source" in text, f"len={len(text)}")

    # 全程移动（无静止帧）→ dy 基准退回全体中位数，不能把所有帧都判成跳变
    only_move = [{"mem_x": 100 + i * 30, "mem_y": 500, "mem_ok": True,
                  "vis_world_x": 102 + i * 30, "vis_world_y": 462.0,
                  "dx": 2.0, "dy": -38.0, "platform_id": 1,
                  "anchor_source": "nametag", "locate_path": "fast",
                  "mem_map_id": 1, "target_map": 1} for i in range(8)]
    vv.compute_is_moving(only_move)
    s2 = vv.summarize(only_move)
    check("无静止帧 → dy 基准退回 [all]",
          s2["dy_center_source"] == "all" and abs(s2["dy_center"] + 38.0) < 1e-9,
          f"{s2.get('dy_center_source')} {s2.get('dy_center')}")
    check("无静止帧时 dy 的固定偏移不计入大跳变", s2["big_jump"] == 0, str(s2["big_jump"]))


def group_i_isolation():
    print("\n[组 I] 隔离性（不污染主链路）")
    check("对账脚本 import 不拉 cv2", not hasattr(vv, "cv2"))
    body = open(os.path.join(ROOT, "tools", "beidou_mem_reader.py"),
                encoding="utf-8").read()
    banned = [name for name in ("WriteProcessMemory(", "VirtualAllocEx", "CreateRemoteThread",
                                "SetWindowsHookEx", "DebugActiveProcess")
              if name in body]
    check("内存模块无任何写/注入类 API 调用", not banned, str(banned))
    src_hits = []
    for sub in ("src/vision", "src/engine"):
        for name in os.listdir(os.path.join(ROOT, sub)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(ROOT, sub, name)
            with open(path, encoding="utf-8", errors="ignore") as fh:
                body = fh.read()
            if "beidou_mem_reader" in body or "ReadProcessMemory" in body:
                src_hits.append(os.path.join(sub, name))
    check("src/ 下无任何读内存引用", not src_hits, str(src_hits))


def group_j_end_to_end():
    """伪造帧 + 桩定位 + 假内存：只验"对账链路"（采样→JSONL→统计），不验视觉算法。"""
    print("\n[组 J] 端到端对账链路（伪造帧 + 桩定位 + 假内存）")
    import types

    import numpy as np

    from src.vision.minimap_locator import LocateResult
    from src.vision.player_locator import AnchorResult

    frame = np.zeros((720, 1280, 3), np.uint8)
    box = (20, 20, 116, 130)

    class _Cap:
        def capture_frame(self):
            return frame

        def release(self):
            pass

    class _Tracker:
        def detect(self, _frame):
            return types.SimpleNamespace(inner_box=box, is_detected=True, pixel_pos=(58.0, 65.0))

    class _Loc:
        def __init__(self, out):
            self.out = list(out)

        def locate_from_dot(self, *a, **k):
            return self.out.pop(0) if self.out else None

        def locate_scrolled(self, *a, **k):
            return LocateResult(True, 1000.0, 410.0, 6, 0.52, (0.0, 0.0), box, 2.0,
                                margin=0.2)

        def filter_world_x(self, loc, **kw):
            return loc

    class _PL:
        def find(self, _frame, prev=None):
            return AnchorResult((640, 420), 0.91, True, "nametag", 0.0, 5, 1)

    hit = LocateResult(True, 1000.0, 410.0, 6, 0.77, (0.0, 0.0), box, 1.0)
    pipe = {"cap": _Cap(), "tracker": _Tracker(), "locator": _Loc([hit]),
            "player_locator": _PL(), "graph": types.SimpleNamespace(nodes={}),
            "map_id": 104040000}
    args = types.SimpleNamespace(no_scrolled=False, kalman=False, global_anchor=False)

    f, _, _, _ = build_player_memory()
    f.poke_i32(0x1000_0000 + UL_POS_X, 995)
    f.poke_i32(0x1000_0000 + UL_POS_Y, 455)
    row = vv.sample_once(pipe, f, {}, args)
    check("伪造帧可采样", row.get("frame_ok") is True)
    check("vis_world_x 来自定位结果", row["vis_world_x"] == 1000.0, str(row["vis_world_x"]))
    check("mem 真值读入", (row["mem_x"], row["mem_y"]) == (995, 455),
          f"({row['mem_x']},{row['mem_y']})")
    check("dx = vis - mem = 5", row["dx"] == 5.0, str(row["dx"]))
    check("dy = vis_y - mem_y = -45", row["dy"] == -45.0, str(row["dy"]))
    check("anchor_source=nametag", row["anchor_source"] == "nametag", row["anchor_source"])
    check("minimap_score=0.77", row["minimap_score"] == 0.77, str(row["minimap_score"]))
    check("locate_path=fast", row["locate_path"] == "fast", row["locate_path"])
    check("平台回退到小地图判定 (pid=6)", row["platform_id"] == 6, str(row["platform_id"]))
    check("字段齐全（必需 14 个）",
          {"ts", "mem_x", "mem_y", "mem_map_id", "vis_world_x", "vis_world_y",
           "vis_anchor_x", "vis_anchor_y", "anchor_source", "minimap_score",
           "platform_id", "dx", "dy", "is_moving"} <= set(row),
          str(sorted(set(row))))

    # 快路径失败 → 走滚动匹配（locate_path=slow）
    pipe2 = dict(pipe)
    pipe2["locator"] = _Loc([None])
    row2 = vv.sample_once(pipe2, f, {}, args)
    check("快路径 None → 慢路径接管", row2["locate_path"] == "slow", row2["locate_path"])
    check("慢路径结果仍写入 vis_world_x", row2["vis_world_x"] == 1000.0)

    # JSONL 往返 + 汇总可跑通
    rows = [row] * 6
    vv.compute_is_moving(rows)
    import io
    buf = io.StringIO()
    for r in rows:
        buf.write(json.dumps(r, ensure_ascii=False) + "\n")
    parsed = [json.loads(line) for line in buf.getvalue().strip().split("\n")]
    check("JSONL 可逐行解析且 6 行", len(parsed) == 6, str(len(parsed)))
    s = vv.summarize(parsed)
    check("端到端汇总 total=6 valid=6", s["total"] == 6 and s["valid"] == 6,
          f"{s['total']}/{s['valid']}")
    check("静止帧 |dy| 中位=45", abs(s["all"]["abs_dy"]["median"] - 45.0) < 1e-9,
          str(s["all"]["abs_dy"]))
    sug = vv.suggest_offsets(parsed, {"foot_offset_px": 45})
    check("端到端建议 foot_offset=45（与现值一致）",
          sug["foot_offset_px"]["suggest"] == 45.0, str(sug["foot_offset_px"]))


def main():
    print("=" * 60)
    print("内存对账工具离线单元测试（无需游戏客户端）")
    print("=" * 60)
    group_a_decoders()
    group_b_chain()
    group_c_player()
    group_d_mobs()
    group_e_errors()
    group_f_stats()
    group_g_suggest()
    group_h_summary()
    group_j_end_to_end()
    group_i_isolation()
    print("\n" + "=" * 60)
    print(f"通过 {PASS} / 失败 {FAIL}")
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

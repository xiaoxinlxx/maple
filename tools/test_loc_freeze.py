"""test_loc_freeze.py - 城镇 NPC 黄点导致的"定位锁死"护栏（C-203）

组 A  VisionWorker 的黄点冻结检测：只看指令 + 零位移，静止时不误判；
       命中后进 TTL 黑名单，并且同一个点 3px 内不重复入表。
组 B  VisionWorker 的重置请求消费：拉黑当前点、清 prev、清偏移缓存。
组 C  PathFSM 的"定位冻结"护栏：同一世界坐标上连续多条**不同**边失败
       → 判冻结、不记边失败、不拉黑，并回调上层重置定位；
       换位置 / 爬到绳（物理失败）时行为不变。
组 D  NPC 世界坐标提取（`WzMapReader._extract_life`）：保留 x/y 且按
       (id,x,y) 去重，不再只剩一个 id。

全部离线，不需要游戏窗口。

用法：python tools/test_loc_freeze.py
"""
from __future__ import annotations

import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.grind_bot import VisionWorker      # noqa: E402
from src.engine.path_fsm import PathFSM            # noqa: E402
from src.vision.player_dot import find_player_dot  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


# ---------------------------------------------------------------- 桩
class _Drv:
    def __init__(self):
        self.log = []

    def key_up(self, k):
        self.log.append(("up", k))

    def key_down(self, k):
        self.log.append(("down", k))


class _LocatorStub:
    def __init__(self, pts=None):
        self.pts = pts or []
        self.invalidated = 0

    def npc_exclude_points(self, box):
        return list(self.pts)

    def invalidate_offset_cache(self):
        self.invalidated += 1


def make_worker(logs, npc_pts=None, ncand=2):
    """不跑 `__init__`（会去读模板/开采集），只装测试需要的那几个字段。

    `ncand` 写进 `find_player_dot.last_candidate_count`（C-204 的独苗护栏依赖它）。
    """
    v = object.__new__(VisionWorker)
    v.log = logs.append
    v._frozen_dots = []
    v._dot_frozen_ttl = 8.0
    v._dot_still_since = 0.0
    v._dot_still_ref = None
    v._frozen_adds = 0
    v._cmd_active_ts = 0.0
    v._relocate_req = 0
    v._relocate_seen = 0
    v._relocate_reason = ""
    v._relocate_log_n = 0
    v._loc_cache = ("stale", None, None)
    v._loc_cache_ts = 123.0
    v._prefer_scrolled_until = 0.0
    v.cmd_dir = 0
    v.climbing = False
    v.locator = _LocatorStub(npc_pts)
    find_player_dot.last_candidate_count = int(ncand)
    return v


def make_fsm(world_fn, on_freeze=None, logs=None):
    rc = types.SimpleNamespace(drv=_Drv(), jump_key="alt")
    fsm = PathFSM(graph=None, climber=rc, world_fn=world_fn,
                  log=(logs.append if logs is not None else (lambda s: None)),
                  on_loc_freeze=on_freeze)
    return fsm


def edge(frm, to, action="JUMP_RIGHT"):
    return types.SimpleNamespace(from_id=frm, to_id=to, action=action, ladder_id=None)


# ---------------------------------------------------------------- 组 A
def group_a():
    print("\n[组 A] 黄点冻结检测：只有「有指令 + 零位移」才算（1 秒门槛）")
    logs = []
    v = make_worker(logs)

    check("没有移动指令 → 永不判冻结",
          v._track_dot_freeze(10.0, (40.0, 50.0)) is False)
    check("没有移动指令时不积累起点",
          v._dot_still_ref is None and v._dot_still_since == 0.0)

    v.cmd_dir = 1                          # 开始往右走
    check("首帧只记起点，不判冻结",
          v._track_dot_freeze(10.0, (40.0, 50.0)) is False
          and v._dot_still_ref == (40.0, 50.0))
    check("0.5s 还没到门槛 → 不判",
          v._track_dot_freeze(10.5, (40.4, 50.2)) is False)
    hit = v._track_dot_freeze(11.1, (40.4, 50.2))
    check("1.1s 零位移（<1.5px）→ 判为冻结", hit is True)
    check("冻结点已进 TTL 黑名单", len(v._frozen_dots) == 1, str(v._frozen_dots))
    check("TTL 是 8s", abs(v._frozen_dots[0][2] - (11.1 + 8.0)) < 1e-6,
          f"{v._frozen_dots[0][2]}")
    check("判定后清空本次起点（可立刻开始下一段）",
          v._dot_still_ref is None and v._dot_still_since == 0.0)

    # 黄点真的在动 → 不算冻结，并且起点跟着刷新
    v2 = make_worker([])
    v2.cmd_dir = -1
    v2._track_dot_freeze(20.0, (30.0, 30.0))
    check("黄点在动（每帧 >1.5px）→ 不判冻结",
          v2._track_dot_freeze(20.5, (34.0, 30.0)) is False)
    check("起点已跟着刷新", v2._dot_still_ref == (34.0, 30.0),
          str(v2._dot_still_ref))

    # 指令停了要复位：角色站着不动时不能把静止当成冻结
    v2.cmd_dir = 0
    v2._track_dot_freeze(21.0, (34.0, 30.0))
    check("指令消失 → 状态复位（静止不误判）",
          v2._dot_still_ref is None and v2._dot_still_since == 0.0)

    # C-204：整帧只有一个黄点 → 拉黑没有收益，只会白丢一帧定位
    v3 = make_worker([], ncand=1)
    v3.cmd_dir = 1
    v3._track_dot_freeze(30.0, (60.0, 90.0))
    check("独苗候选：1.1s 零位移也不判冻结",
          v3._track_dot_freeze(31.1, (60.0, 90.0)) is False)
    check("独苗候选不写黑名单", v3._frozen_dots == [], str(v3._frozen_dots))
    check("独苗候选也不积累起点（避免连坐下一帧）",
          v3._dot_still_ref is None and v3._dot_still_since == 0.0)

    v4 = make_worker([], ncand=0)
    v4.cmd_dir = 1
    v4._track_dot_freeze(40.0, (60.0, 90.0))
    check("候选数为 0（没检测到黄点）也不判冻结",
          v4._track_dot_freeze(41.1, (60.0, 90.0)) is False and v4._frozen_dots == [])

    # 多候选（2 个及以上）才允许拉黑
    v5 = make_worker([], ncand=3)
    v5.cmd_dir = -1
    v5._track_dot_freeze(50.0, (70.0, 90.0))
    check("多候选：1.1s 零位移 → 判冻结并拉黑",
          v5._track_dot_freeze(51.1, (70.0, 90.0)) is True and len(v5._frozen_dots) == 1)

    # 爬绳也算"有指令"
    v3 = make_worker([])
    v3.climbing = True
    v3._track_dot_freeze(30.0, (10.0, 10.0))
    check("爬绳期间同样会判冻结（climbing=True 视为有指令）",
          v3._track_dot_freeze(31.2, (10.2, 10.0)) is True)

    # 同一个点反复命中不重复入表
    v4 = make_worker([])
    v4.cmd_dir = 1
    for i in range(3):
        v4._dot_still_ref = None
        v4._dot_still_since = 0.0
        v4._track_dot_freeze(40.0 + i * 2, (12.0, 12.0))
        v4._track_dot_freeze(41.2 + i * 2, (12.0, 12.0))
    check("3px 内的重复命中只保留一条", len(v4._frozen_dots) == 1,
          str(v4._frozen_dots))


# ---------------------------------------------------------------- 组 B
def group_b():
    print("\n[组 B] 重置请求：拉黑当前点 + 清 prev + 清偏移缓存")
    logs = []
    v = make_worker(logs)
    prev, did = v._consume_relocate(50.0, (60.0, 70.0))
    check("没有请求时什么都不做", did is False and prev == (60.0, 70.0))

    v.request_relocate("测试：PathFSM 判冻结")
    prev, did = v._consume_relocate(51.0, (60.0, 70.0))
    check("消费后 prev 归零（强制下一帧全局挑选）", did is True and prev is None)
    check("当前咬住的点进了黑名单",
          any(abs(x - 60.0) < 1e-6 and abs(y - 70.0) < 1e-6
              for x, y, _e in v._frozen_dots), str(v._frozen_dots))
    check("偏移缓存被清（逼一次全局匹配）", v.locator.invalidated == 1,
          f"{v.locator.invalidated}")
    check("定位缓存内容已清（下一帧重算，不重算时间戳以免多跑一次匹配）",
          v._loc_cache is None, f"{v._loc_cache}")
    check("滚动匹配窗口被打开（交叉验证）", v._prefer_scrolled_until > 51.0,
          f"{v._prefer_scrolled_until}")

    prev, did = v._consume_relocate(52.0, (1.0, 2.0))
    check("同一个请求只消费一次", did is False and prev == (1.0, 2.0))
    check("日志里有可检索的重置记录", any("重置定位请求" in s for s in logs),
          logs[-1] if logs else "")

    # 没有 prev（首帧/刚丢点）时也不该崩
    v.request_relocate("无 prev")
    prev, did = v._consume_relocate(53.0, None)
    check("prev=None 时重置不抛异常", did is True and prev is None)


# ---------------------------------------------------------------- 组 C
def group_c():
    print("\n[组 C] PathFSM 定位冻结护栏：同位置多条边失败 → 不拉黑边")
    frozen = []
    logs = []
    fsm = make_fsm(lambda: (-152.0, 148.0), on_freeze=frozen.append, logs=logs)

    # 三条**不同**的边，全部在同一个世界坐标上失败
    for i, e in enumerate((edge(5, 4, "JUMP_RIGHT"), edge(5, 11, "JUMP_UP"),
                           edge(5, 6, "JUMP_LEFT"))):
        fsm.edge = e
        fsm._fail_edge(100.0 + i, "落点不符（期望 #4，实际 #5）")
    check("判出 1 次定位冻结", fsm.loc_freeze_hits == 1, f"{fsm.loc_freeze_hits}")
    check("把这几条边记下的「假失败」全部回滚", fsm._fails == {}, str(fsm._fails))
    check("统计里也不残留假失败",
          all(k in ("loc_freeze",) for k in fsm.stats.failures),
          str(fsm.stats.failures))
    check("没有拉黑任何边", fsm._blocked == set(), str(fsm._blocked))
    check("回调了上层（去换一个黄点）", len(frozen) == 1, str(frozen))
    check("日志里写明是定位冻结而不是边不可行",
          any("定位冻结" in s for s in logs), logs[-1] if logs else "")
    check("冻结后回到 PLAN 原地重试", fsm.state == "PLAN", fsm.state)

    # 前两条不算（未达 3 条不同边），仍按普通失败处理
    fsm2 = make_fsm(lambda: (0.0, 0.0))
    fsm2.edge = edge(1, 2, "WALK_RIGHT")
    fsm2._fail_edge(1.0, "走位超时")
    fsm2.edge = edge(1, 3, "WALK_LEFT")
    fsm2._fail_edge(2.0, "走位超时")
    check("只有 2 条不同边时按普通失败累计",
          sum(fsm2._fails.values()) == 2 and fsm2.loc_freeze_hits == 0,
          f"{fsm2._fails}")

    # 世界坐标变了 → 证据链断开，不会误判
    pos = {"v": (0.0, 0.0)}
    fsm3 = make_fsm(lambda: pos["v"])
    for i, e in enumerate((edge(1, 2), edge(3, 4), edge(5, 6))):
        fsm3.edge = e
        pos["v"] = (float(i * 50), 0.0)      # 每次都在不同位置失败
        fsm3._fail_edge(10.0 + i, "落点不符")
    check("换位置失败不判冻结（是真不可行）",
          fsm3.loc_freeze_hits == 0 and len(fsm3._fails) == 3, str(fsm3._fails))

    # 爬绳失败（物理失败）不参与冻结判定
    fsm4 = make_fsm(lambda: (-316.0, 200.0))
    for i, e in enumerate((edge(1, 5, "JUMP_CLIMB_ROPE_UP"),
                           edge(1, 5, "JUMP_CLIMB_ROPE_UP"),
                           edge(1, 5, "JUMP_CLIMB_ROPE_UP"))):
        fsm4.edge = e
        fsm4._fail_edge(20.0 + i, "爬升失败")
    check("爬绳物理失败不判定位冻结", fsm4.loc_freeze_hits == 0,
          f"{fsm4.loc_freeze_hits}")
    check("爬绳失败仍然记失败/可拉黑", sum(fsm4._fails.values()) == 3,
          str(fsm4._fails))

    # 成功一条边后证据清零
    fsm.loc_freeze_hits = 0
    fsm._fail_pos = [(-152.0, 148.0, ("a",)), (-152.0, 148.0, ("b",))]
    fsm._fail_pos = []
    fsm.edge = edge(9, 10)
    fsm._fail_edge(30.0, "落点不符")
    check("证据清零后重新按普通失败处理", sum(fsm._fails.values()) == 1,
          str(fsm._fails))


# ---------------------------------------------------------------- 组 D
def group_d():
    print("\n[组 D] 地图 life 节点：NPC 坐标必须保留（源头）")
    from src.vision.wz_map_reader import WzMapReader

    class _V:
        def __init__(self, name, value):
            self.name = name
            self.value = value

        def __len__(self):
            return 0

    class _Node:
        def __init__(self, name, items):
            self.name = name
            self._items = [_V(k, v) for k, v in items.items()]

        def children(self):
            return list(self._items)

        def __len__(self):
            return len(self._items)

    root = _Node("life", {})
    kids = [
        _Node("0", {"type": "n", "id": 1032000, "x": 117, "y": -37}),
        _Node("1", {"type": "n", "id": 1032000, "x": 900, "y": -37}),   # 同 id 不同点
        _Node("2", {"type": "n", "id": 1032000, "x": 117, "y": -37}),   # 完全重复
        _Node("3", {"type": "m", "id": 100100, "x": 5, "y": 6}),
    ]
    root._items = kids
    mobs, npcs = WzMapReader._extract_life(root)
    check("NPC 数量 = 2（同 id 不同坐标保留，完全重复的去掉）", len(npcs) == 2,
          str(npcs))
    check("NPC 坐标被保留", npcs[0] == {"id": 1032000, "x": 117, "y": -37},
          str(npcs[0]))
    check("怪物同样带坐标", mobs and mobs[0].get("x") == 5, str(mobs))


# ---------------------------------------------------------------- main
def main() -> int:
    print("=" * 66)
    print("城镇 NPC 黄点 → 定位锁死 护栏（C-203）")
    print("=" * 66)
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

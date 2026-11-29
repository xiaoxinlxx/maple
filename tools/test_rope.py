"""test_rope.py - 抓绳/爬绳/下绳 实测工具（对着参考 motion_controller 的机制验证）

参考结论（`src/engine/motion_controller.py`）：
  - `walk_and_grab_ladder`：平走接近绳梯时**提前 ~0.1s 按住 UP**，客户端在横向
    穿过绳梯判定线的瞬间吸附；
  - `jump_and_grab_ladder`：**原地起跳 + 空中按住 UP** 在上升顶点吸附；
  - 下绳：按住方向 + 跳跃键（方向键离开绳体）。

判定信号：小地图黄点 ny（上下爬会明显变化），nx 基本不动。

用法：
  python tools/test_rope.py sweep --span 40 --hold 0.7        # 沿平台扫一遍，找哪能抓
  python tools/test_rope.py walk  --x 560                     # 平走到屏幕x抓绳
  python tools/test_rope.py jump  --x 560                     # 原地起跳抓绳
  python tools/test_rope.py down                              # 从绳上跳下来
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot
from src.vision.player_locator import PlayerLocator


class Prober:
    def __init__(self, cfg_driver="interception"):
        self.wm = WindowManager()
        self.hwnd = self.wm.find_game_window()
        self.drv = InterceptionDriver(self.hwnd, window_mgr=self.wm)
        self.cap = ScreenCapture(self.wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
        self.tr = MinimapTracker()
        self.loc = PlayerLocator(os.path.join(ROOT, "assets", "templates"))
        self.drv.ensure_focus(force=True)

    def sample(self):
        f = self.cap.capture_frame()
        if f is None:
            return None, None, None
        res = self.tr.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None, None, self.loc.find(f).anchor
        bx, by, bw, bh = box
        d = find_player_dot(f[by:by + bh, bx:bx + bw])
        nx = round(d[0] / bw, 4) if d else None
        ny = round(d[1] / bh, 4) if d else None
        return nx, ny, self.loc.find(f).anchor

    def anchor_x(self):
        a = self.loc.find(self.cap.capture_frame())
        return a.anchor[0] if a.matched else None

    # ---------------- 动作 ----------------
    def hold(self, key, sec):
        self.drv.key_down(key)
        time.sleep(sec)
        self.drv.key_up(key)

    def walk_to_x(self, target_x, tol=14, timeout=6.0):
        t0 = time.time()
        direction = None
        while time.time() - t0 < timeout:
            ax = self.anchor_x()
            if ax is None:
                time.sleep(0.05)
                continue
            if abs(ax - target_x) <= tol:
                if direction:
                    self.drv.key_up(direction)
                return True
            need = "right" if target_x > ax else "left"
            if direction != need:
                if direction:
                    self.drv.key_up(direction)
                self.drv.key_down(need)
                direction = need
            time.sleep(0.03)
        if direction:
            self.drv.key_up(direction)
        return False

    def try_grab_walk(self, hold_sec=0.8):
        """平走吸附：一边按 up 一边小幅左右移动（穿过判定线）"""
        before = self.sample()
        self.drv.key_down("up")
        time.sleep(hold_sec)
        self.drv.key_up("up")
        time.sleep(0.25)
        after = self.sample()
        return self._climbed(before, after), before, after

    def try_grab_jump(self, direction=None, hold_sec=0.9):
        """起跳吸附：原地跳 + 空中按住 up"""
        before = self.sample()
        if direction:
            self.drv.key_down(direction)
            time.sleep(0.1)
        self.drv.press_key("alt", 80)
        self.drv.key_down("up")
        time.sleep(hold_sec)
        self.drv.key_up("up")
        if direction:
            self.drv.key_up(direction)
        time.sleep(0.3)
        after = self.sample()
        return self._climbed(before, after), before, after

    def try_down_jump(self, direction):
        """下绳：按住方向 + 跳跃"""
        before = self.sample()
        self.drv.key_down(direction)
        time.sleep(0.12)
        self.drv.press_key("alt", 90)
        time.sleep(0.45)
        self.drv.key_up(direction)
        time.sleep(0.3)
        after = self.sample()
        moved = (before[0] is not None and after[0] is not None
                 and abs(after[0] - before[0]) > 0.01)
        return moved, before, after

    @staticmethod
    def _climbed(before, after, dy=0.008):
        if not before or not after or before[1] is None or after[1] is None:
            return False
        return abs(after[1] - before[1]) > dy

    def close(self):
        self.drv.release_all_keys()
        self.cap.release()
        self.drv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "walk", "jump", "down"])
    ap.add_argument("--x", type=int, default=680, help="目标屏幕 x（walk/jump 用）")
    ap.add_argument("--span", type=int, default=40, help="sweep 步长 px")
    ap.add_argument("--hold", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--direction", default="right")
    args = ap.parse_args()

    p = Prober()
    try:
        nx, ny, anchor = p.sample()
        print(f"起点: nx={nx} ny={ny} anchor={anchor}")
        if args.mode == "walk":
            p.walk_to_x(args.x)
            ok, b, a = p.try_grab_walk(args.hold)
            print(f"平走抓绳 @x≈{args.x}: {'成功' if ok else '失败'} before={b[:2]} after={a[:2]}")
        elif args.mode == "jump":
            p.walk_to_x(args.x)
            ok, b, a = p.try_grab_jump(args.direction, args.hold)
            print(f"起跳抓绳 @x≈{args.x}: {'成功' if ok else '失败'} before={b[:2]} after={a[:2]}")
        elif args.mode == "down":
            moved, b, a = p.try_down_jump(args.direction)
            print(f"下绳（{args.direction}+跳）: {'成功' if moved else '未移动'} before={b[:2]} after={a[:2]}")
        else:  # sweep
            start = anchor[0] if anchor else 680
            hits = []
            for i in range(args.limit):
                tx = start + i * args.span * (1 if args.direction == "right" else -1)
                if not p.walk_to_x(tx, tol=10, timeout=3.0):
                    print(f"  x={tx} 走不到，跳过")
                    continue
                ok, b, a = p.try_grab_walk(args.hold)
                print(f"  x={tx}: {'抓到绳/梯' if ok else '-'} ny {b[1]} -> {a[1]}")
                if ok:
                    hits.append(tx)
                    p.try_down_jump(args.direction)   # 回到平台继续扫
            print(f"扫到可抓位置: {hits}")
    finally:
        p.close()


if __name__ == "__main__":
    main()

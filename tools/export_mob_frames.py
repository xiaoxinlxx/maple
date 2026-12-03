"""export_mob_frames.py - 从本地客户端 Mob IMG 导出怪物各动作帧（带 Alpha）

用途：
  1) 给双流模板检测器准备模板（替代联网 maplestory.io）
  2) 核对 YOLO 数据集里的怪物外观/帧是否与本客户端一致

用法：
  .venv\\Scripts\\python.exe tools\\export_mob_frames.py 1110100 2110200 --actions stand,move,hit1,die1
输出：
  assets/mob_frames/<mob_id>/<action>_<idx>.png  +  <mob_id>/meta.json（origin/lt/rb/延迟）
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402

import numpy as np
from PIL import Image

from wzpy.crypto import WzKey
from wzpy.wz_image import WzImage
from wzpy.canvas import decode_canvas

CLIENT = first_client_root()  # C-194：不再写死客户端路径
IV = bytes.fromhex("4D23C72B")
DEFAULT_ACTIONS = ("stand", "move", "hit1", "die1")


def load_img(path):
    return WzImage.from_bytes(open(path, "rb").read(), key=WzKey(IV))


def num(name):
    d = "".join(ch for ch in name if ch.isdigit())
    return int(d) if d else 0


def walk_frames(node, out, depth=0):
    """递归收集 <action>/<frame> 下的 canvas。"""
    for child in node.children():
        kids = child.children() if hasattr(child, "children") else []
        if kids and not child.name.startswith("0"):
            walk_frames(child, out, depth + 1)
        else:
            out.append(child)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mob_ids", nargs="+", type=int)
    ap.add_argument("--actions", default=",".join(DEFAULT_ACTIONS))
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "mob_frames"))
    args = ap.parse_args()
    actions = [a.strip() for a in args.actions.split(",") if a.strip()]

    for mob_id in args.mob_ids:
        path = os.path.join(CLIENT, "Data", "Mob", f"{mob_id:07d}.img")
        if not os.path.isfile(path):
            print(f"[跳过] 无 Mob IMG: {path}")
            continue
        img = load_img(path)
        root = img.root
        out_dir = os.path.join(args.out, str(mob_id))
        os.makedirs(out_dir, exist_ok=True)
        meta = {"mob_id": mob_id, "source": path, "actions": {}}
        total = 0
        for act in actions:
            node = root.child(act)
            if node is None:
                # 部分客户端用 hit1 / die1 之外的名字
                continue
            frames = []
            for fr in node.children():
                for canvas in ([fr] if hasattr(fr, "has_pixels") and fr.has_pixels else fr.children()):
                    if not (hasattr(canvas, "has_pixels") and canvas.has_pixels):
                        continue
                    try:
                        pil = decode_canvas(canvas)
                    except Exception as exc:
                        print(f"  解码失败 {mob_id}/{act}/{canvas.name}: {exc}")
                        continue
                    idx = num(fr.name) if fr is not canvas else num(canvas.name)
                    fname = f"{act}_{idx:02d}.png"
                    pil.save(os.path.join(out_dir, fname))
                    entry = {"file": fname, "size": list(pil.size)}
                    for key in ("origin", "lt", "rb", "delay"):
                        n = canvas.child(key) if hasattr(canvas, "child") else None
                        if n is None:
                            continue
                        try:
                            if hasattr(n, "x"):
                                entry[key] = [int(n.x), int(n.y)]
                            else:
                                entry[key] = n.value
                        except Exception:
                            pass
                    frames.append(entry)
                    total += 1
            meta["actions"][act] = frames
        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        counts = {k: len(v) for k, v in meta["actions"].items()}
        print(f"[{mob_id}] 导出 {total} 帧 {counts} -> {out_dir}")


if __name__ == "__main__":
    main()

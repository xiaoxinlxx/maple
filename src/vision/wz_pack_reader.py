"""读取"打包式"客户端的地图数据（C-273）。

为什么需要这一层
----------------
同一套项目要面对两种客户端布局：

1. **散装 img**（测试客户端 `BeiDou-Client`）：
   `Data/Map/Map/Map2/211040000.img` —— `WzMapReader` 直接读，GMS 四字节字符串密钥。
2. **打包 wz**（实际运行客户端 `D:/MXD/mxd`，v229）：
   ```
   Data/Map/Map/Map2/
       Map2.wz       # 只有目录项的结构文件
       Map2_000.wz   # 真正的 img 数据（1742 张）
       _Canvas/      # 小地图等画布的外链目标
   ```
   一个散装 `.img` 都没有，`WzMapReader.map_path()` 必然 `FileNotFoundError`；
   而且该客户端用 **BMS 字符串密钥**（用 GMS 键读出来是乱码），
   所以不能靠"改个路径"绕过。

实现
----
用 `wzpy.WzPackage` 把 `MapN` 目录拼成虚拟目录树（结构文件 + 编号兄弟文件 + 子目录），
按 `BMS → GMS → EMS` 顺序探测哪把字符串密钥能把 img 名解成 9 位数字，
再复用 `WzMapReader._adapt_tree()` 输出**与散装 img 完全一致**的地图字典。

小地图画布
----------
打包客户端里 `miniMap/canvas` 是 1×1 占位 + `_outlink`：

    Map/Map/Map2/_Canvas/211040000.img/miniMap/canvas

`resolve_canvas_link()` 只会剥掉**一层**顶层前缀，对这条四段前缀无效（实测仍返回 1×1），
所以这里自己按段剥前缀导航，找到真正带像素的 canvas 再 `decode_canvas(..., region="BMS")`。

与 `WzMapReader` 的关系
----------------------
不是替代，而是并列：`CombinedMapReader` 先试散装 img（快、免开包），
失败再落打包读取。两者对外接口一致（`has_map/map_path/load_map/list_map_ids/source_signature`），
调用方（`offline_maps._make_reader` / `tools/extract_retro_maps.py`）不需要分支。
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.vision.wz_map_reader import WzMapReadError, WzMapReader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 探测顺序：国服/台服（BMS）→ GMS → EMS。实际运行客户端(229)是 BMS。
REGION_ORDER: Tuple[str, ...] = ("BMS", "GMS", "EMS")


class PackMapReadError(RuntimeError):
    """打包客户端存在但读不出该地图时抛出。"""


def _map_filename(map_id: int) -> str:
    return f"{int(map_id):09d}.img"


def _is_map_filename(name: Any) -> bool:
    text = str(name)
    return len(text) == 13 and text.endswith(".img") and text[:9].isdigit()


class PackMapReader:
    """读 `Data/Map/Map/MapN/{MapN.wz, MapN_000.wz, _Canvas}` 打包布局的地图。"""

    def __init__(
        self,
        map_root: str,
        parser_root: Optional[str] = None,
        region: str = "auto",
    ) -> None:
        self.map_root = os.path.abspath(map_root)
        self.parser_root = os.path.abspath(
            parser_root or os.path.join(PROJECT_ROOT, "wz_python_tool")
        )
        self.region = str(region or "auto").strip() or "auto"
        self._region_cache: Dict[str, str] = {}
        self._cache: Dict[int, Tuple[Tuple[int, int], Dict[str, Any]]] = {}
        self._ids_cache: Optional[List[int]] = None
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- 内部
    def _load_backend(self) -> Tuple[Any, Any]:
        if not os.path.isdir(self.parser_root):
            raise PackMapReadError(
                f"缺少 WZ 解析器目录：{self.parser_root}（将回退到地图 JSON）"
            )
        import sys

        if self.parser_root not in sys.path:
            sys.path.insert(0, self.parser_root)
        try:
            from wzpy.canvas import decode_canvas
            from wzpy.wz_package import WzPackage
        except Exception as exc:  # noqa: BLE001
            raise PackMapReadError(f"WZ 解析器加载失败：{exc}") from exc
        return WzPackage, decode_canvas

    def pack_dir(self, map_id: int) -> str:
        """`<map_root>/Map/MapN` 或 `<map_root>/MapN`；不存在返回候选首项。"""
        category = _map_filename(map_id)[0]
        base = f"Map{category}"
        for candidate in (
            os.path.join(self.map_root, "Map", base),
            os.path.join(self.map_root, base),
        ):
            if os.path.isdir(candidate):
                return candidate
        return os.path.join(self.map_root, "Map", base)

    def _pack_files(self, pack_dir: str) -> List[str]:
        if not os.path.isdir(pack_dir):
            return []
        try:
            return [
                os.path.join(pack_dir, name)
                for name in sorted(os.listdir(pack_dir))
                if name.lower().endswith(".wz")
            ]
        except OSError:
            return []

    def _resolve_region(self, pack_dir: str) -> str:
        """探测能把 img 名解成 9 位数字的字符串密钥区域。"""
        if self.region != "auto":
            return self.region
        cached = self._region_cache.get(pack_dir)
        if cached:
            return cached
        WzPackage, _ = self._load_backend()
        files = self._pack_files(pack_dir)
        if not files:
            raise PackMapReadError(f"不是打包目录（无 .wz）：{pack_dir}")
        for region in REGION_ORDER:
            try:
                pkg = WzPackage.open(pack_dir, region=region)
            except Exception:  # noqa: BLE001
                continue
            try:
                names = list(getattr(pkg.root, "images", {}) or {})
                if any(_is_map_filename(name) for name in names[:50]):
                    self._region_cache[pack_dir] = region
                    return region
            finally:
                try:
                    pkg.close()
                except Exception:  # noqa: BLE001
                    pass
        raise PackMapReadError(
            f"打包目录 {pack_dir} 的字符串密钥无法识别（试过 {', '.join(REGION_ORDER)}）"
        )

    @staticmethod
    def _navigate(root_dir: Any, parts: Sequence[str]) -> Any:
        """从虚拟根按段导航；遇到 img 先 parse 再进属性树。"""
        node: Any = root_dir
        for part in parts:
            if node is None:
                return None
            if hasattr(node, "child") and not hasattr(node, "subdirs"):
                node = node.child(part)      # 属性树节点
            elif hasattr(node, "parse") and not hasattr(node, "child"):
                node = node.parse()          # WzImage → 属性树根
                node = node.child(part) if node is not None else None
            else:
                node = node.child(part)      # WzDirectory
            if node is None:
                return None
        return node

    def _resolve_canvas(self, canvas: Any, pkg_root: Any, region: str) -> Any:
        """把 1×1 占位 canvas 顺着 `_outlink` 换成带像素的那张。

        注意：占位 canvas **自带 1 个像素**，`has_pixels()` 会返回 True，
        所以必须先看外链再看像素，不能反过来（否则永远拿到 1×1）。
        """
        if canvas is None:
            return None
        link = None
        for key in ("_outlink", "_inlink"):
            node = WzMapReader._child(canvas, key)
            value = getattr(node, "value", None)
            if value:
                link = str(value)
                break
        if link:
            parts = [p for p in link.replace("\\", "/").split("/") if p]
            for skip in range(len(parts)):
                node = self._navigate(pkg_root, parts[skip:])
                if node is None:
                    continue
                try:
                    if hasattr(node, "parse") and not hasattr(node, "child"):
                        node = node.parse()
                    if node is not None and node.has_pixels():
                        return node
                except Exception:  # noqa: BLE001
                    continue
        try:
            if canvas.has_pixels() and int(getattr(canvas, "width", 0) or 0) > 1:
                return canvas
        except Exception:  # noqa: BLE001
            pass
        return None

    # ---------------------------------------------------------------- 对外
    def has_map(self, map_id: int) -> bool:
        pack_dir = self.pack_dir(map_id)
        if not self._pack_files(pack_dir):
            return False
        WzPackage, _ = self._load_backend()
        region = self._resolve_region(pack_dir)
        try:
            pkg = WzPackage.open(pack_dir, region=region)
        except Exception:  # noqa: BLE001
            return False
        try:
            return _map_filename(map_id) in (getattr(pkg.root, "images", {}) or {})
        finally:
            try:
                pkg.close()
            except Exception:  # noqa: BLE001
                pass

    def map_path(self, map_id: int) -> str:
        return os.path.join(self.pack_dir(map_id), _map_filename(map_id))

    def source_signature(self, map_id: int) -> Dict[str, Optional[int]]:
        pack_dir = self.pack_dir(map_id)
        mtime = 0
        size = 0
        for path in self._pack_files(pack_dir):
            try:
                stat = os.stat(path)
            except OSError:
                continue
            mtime = max(mtime, int(stat.st_mtime_ns))
            size += int(stat.st_size)
        return {"wz_pack_mtime_ns": mtime or None, "wz_pack_size": size or None}

    def list_map_ids(self) -> Sequence[int]:
        with self._lock:
            if self._ids_cache is not None:
                return tuple(self._ids_cache)
            ids: List[int] = []
            WzPackage, _ = self._load_backend()
            for category in range(10):
                pack_dir = self.pack_dir(int(f"{category}00000000"))
                if not self._pack_files(pack_dir):
                    continue
                try:
                    region = self._resolve_region(pack_dir)
                    pkg = WzPackage.open(pack_dir, region=region)
                except Exception:  # noqa: BLE001
                    continue
                try:
                    for name in (getattr(pkg.root, "images", {}) or {}):
                        if _is_map_filename(name):
                            ids.append(int(str(name)[:9]))
                finally:
                    try:
                        pkg.close()
                    except Exception:  # noqa: BLE001
                        pass
            self._ids_cache = sorted(set(ids))
            return tuple(self._ids_cache)

    def load_map(self, map_id: int) -> Dict[str, Any]:
        map_id = int(map_id)
        pack_dir = self.pack_dir(map_id)
        files = self._pack_files(pack_dir)
        if not files:
            raise FileNotFoundError(f"不是打包目录（无 .wz）：{pack_dir}")
        signature = self.source_signature(map_id)
        cache_key = (int(signature.get("wz_pack_mtime_ns") or 0),
                     int(signature.get("wz_pack_size") or 0))
        with self._lock:
            cached = self._cache.get(map_id)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
            WzPackage, decode_canvas = self._load_backend()
            region = self._resolve_region(pack_dir)
            filename = _map_filename(map_id)
            try:
                pkg = WzPackage.open(pack_dir, region=region)
            except Exception as exc:  # noqa: BLE001
                raise PackMapReadError(f"打开打包目录失败 {pack_dir}：{exc}") from exc
            try:
                image = (getattr(pkg.root, "images", {}) or {}).get(filename)
                if image is None:
                    raise FileNotFoundError(f"打包目录里没有 {filename}：{pack_dir}")
                root = image.parse()

                def _decoder(canvas_node: Any, _region: str = region, **_: Any) -> Any:
                    # `_adapt_tree` 会把 region 显式传成 "GMS"，这里一律用本包
                    # 探测出来的真实区域（打包客户端是 BMS），否则像素解码会错。
                    target = self._resolve_canvas(canvas_node, pkg.root, _region)
                    if target is None:
                        raise ValueError("canvas 外链无法解析")
                    return decode_canvas(target, region=_region)

                payload = WzMapReader._adapt_tree(
                    root, map_id, self.map_path(map_id), canvas_decoder=_decoder
                )
                # 打包客户端的 `miniMap/canvas` 是 1×1 占位节点，`_adapt_tree`
                # 会先按节点读 canvasWidth/Height（得到 1×1）再去解码真实像素，
                # 所以这里用解码后的实际尺寸把它纠正回来。
                real_canvas = self._resolve_canvas(
                    WzMapReader._child(WzMapReader._child(root, "miniMap"), "canvas"),
                    pkg.root, region,
                )
                if real_canvas is not None:
                    width = int(getattr(real_canvas, "width", 0) or 0)
                    height = int(getattr(real_canvas, "height", 0) or 0)
                    if width > 1 and height > 1:
                        payload.setdefault("miniMap", {})
                        payload["miniMap"]["canvasWidth"] = width
                        payload["miniMap"]["canvasHeight"] = height
            except (PackMapReadError, FileNotFoundError):
                raise
            except Exception as exc:  # noqa: BLE001
                raise PackMapReadError(f"打包地图解析失败 {pack_dir}/{filename}：{exc}") from exc
            finally:
                try:
                    pkg.close()
                except Exception:  # noqa: BLE001
                    pass
            payload["_source"] = "wz_pack"
            payload["_source_region"] = region
            self._cache[map_id] = (cache_key, payload)
            return payload


class CombinedMapReader:
    """散装 img 优先、打包 wz 兜底的统一读取器（接口与 WzMapReader 一致）。"""

    def __init__(
        self,
        map_root: str,
        iv_hex: str = "4D23C72B",
        parser_root: Optional[str] = None,
        pack_region: str = "auto",
    ) -> None:
        self.map_root = os.path.abspath(map_root)
        self._loose = WzMapReader(map_root, iv_hex=iv_hex, parser_root=parser_root)
        self._pack = PackMapReader(map_root, parser_root=parser_root, region=pack_region)

    def has_map(self, map_id: int) -> bool:
        if self._loose.has_map(map_id):
            return True
        try:
            return self._pack.has_map(map_id)
        except Exception:  # noqa: BLE001
            return False

    def map_path(self, map_id: int) -> str:
        loose = self._loose.map_path(map_id)
        if os.path.isfile(loose):
            return loose
        return self._pack.map_path(map_id)

    def source_signature(self, map_id: int) -> Dict[str, Optional[int]]:
        loose = self._loose.map_path(map_id)
        if os.path.isfile(loose):
            return self._loose.source_signature(map_id)
        return self._pack.source_signature(map_id)

    def list_map_ids(self) -> Sequence[int]:
        ids = set(self._loose.list_map_ids())
        try:
            ids.update(self._pack.list_map_ids())
        except Exception:  # noqa: BLE001
            pass
        return tuple(sorted(ids))

    def load_map(self, map_id: int) -> Dict[str, Any]:
        if self._loose.has_map(map_id):
            return self._loose.load_map(map_id)
        payload = self._pack.load_map(map_id)
        if not payload:
            raise WzMapReadError(f"地图 {map_id} 读取结果为空")
        return payload

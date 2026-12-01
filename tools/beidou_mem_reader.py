"""beidou_mem_reader.py - 北斗客户端（`BeiDou.exe`）**只读**内存真值读取器

用途
----
仅用于**本地校准与验收**：把内存里的真实世界坐标当作 ground truth，
与视觉解算结果做误差对账（见 `tools/verify_vision_with_memory.py`）。

> 严格边界（D-132）：本模块**只**在 `tools/` 下、只被验收脚本使用。
> **禁止**被 `src/vision/` 或 `src/engine/grind_bot.py` 主挂机链路 import——
> 主链路必须保持纯视觉，不依赖任何读内存能力。

安全约束
--------
只调用三个 Windows API：
  * `OpenProcess`  —— 仅申请 `PROCESS_VM_READ | PROCESS_QUERY_INFORMATION`
  * `ReadProcessMemory`
  * `CloseHandle`
外加只读的 `CreateToolhelp32Snapshot`（枚举 PID / 模块基址）。
**没有任何写入内存、创建远程线程、注入或调试附加行为。**

偏移来源
--------
`BeiDou_Shapes_v4_Release/beidou_memory_offsets.md`（32 位 x86，默认镜像基址 0x00400000）。

命令行自检
----------
    .venv\\Scripts\\python.exe tools\\beidou_mem_reader.py --seconds 3 --hz 5
    .venv\\Scripts\\python.exe tools\\beidou_mem_reader.py --pid 13052 --mobs
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# 1. 偏移常量（全部来自 beidou_memory_offsets.md，改客户端版本必须重新核对）
# --------------------------------------------------------------------------
MODULE_NAME = "BeiDou.exe"
DEFAULT_MODULE_BASE = 0x00400000     # 无 ASLR 的固定镜像基址（偏移表明示）

# 三大单例的静态 RVA（模块基址 + RVA = 指针槽地址）
RVA_USER_LOCAL = 0x7EBF98            # TSingleton<CUserLocal>*
RVA_WVS_CONTEXT = 0x7E7918           # TSingleton<CWvsContext>*
RVA_MOB_POOL = 0x7EBFA4              # TSingleton<CMobPool>*

# CUserLocal 字段偏移
UL_MOVE_ACTION = 0x0570
UL_POS_X = 0x116C                    # 脚底世界 x（int32）
UL_POS_Y = 0x1170                    # 脚底世界 y（int32）

# CWvsContext 字段偏移
CTX_MAX_HP = 0x211C                  # ztl_i32_rotl5
CTX_MAX_MP = 0x2128                  # ztl_i32_rotl5
CTX_CHAR_DATA = 0x20B8               # CharacterData*

# CharacterData 字段偏移（#pragma pack(1)，有 1 字节未对齐字段）
CD_NAME = 0x004                       # char[13] GBK
CD_LEVEL = 0x033                      # ztl_u8_xor
CD_JOB = 0x039                        # ztl_i16_xor
CD_HP = 0x061                         # ztl_i16_xor
CD_MAX_HP_BASE = 0x069                # ztl_i16_xor
CD_MP = 0x071                         # ztl_i16_xor
CD_MAX_MP_BASE = 0x079                # ztl_i16_xor
CD_EXP = 0x091                        # ztl_i32_rotl5
CD_MAP_ID = 0x0D1                     # ztl_i32_rotl5

# CMobPool 字段偏移
POOL_COUNT = 0x24
POOL_HEAD_DATA = 0x28                # 必须 -0x10 才是节点头
POOL_HEAD_ADJUST = -0x10
NODE_NEXT = 0x04
NODE_MOB = 0x14

# CMob 字段偏移
MOB_UID = 0x17C                      # ztl_i32_rotl5
MOB_TEMPLATE = 0x188
MOB_X = 0x510
MOB_Y = 0x514
MOB_HP_PCT = 0x520

# CMobTemplate 字段偏移
TMPL_ID = 0x0C                       # ztl_i32_rotl5
TMPL_LEVEL = 0x70                    # ztl_i32_rotl5
TMPL_MAX_HP = 0x7C                   # ztl_i32_rotl5

# 坐标合理范围（用于识别"基址不对/版本不符/读到垃圾"）
POS_MIN = -100_000
POS_MAX = 100_000
MAX_MOBS = 512

# --------------------------------------------------------------------------
# 2. Win32 常量与结构
# --------------------------------------------------------------------------
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000   # 仅用于诊断"进程在但 VM_READ 被拒"
TH32CS_SNAPPROCESS = 0x00000002
TH32CS_SNAPMODULE = 0x00000008
TH32CS_SNAPMODULE32 = 0x00000010
MAX_PATH = 260

ERROR_ACCESS_DENIED = 5
ERROR_INVALID_PARAMETER = 87
ERROR_PARTIAL_COPY = 299


class MemError(RuntimeError):
    """读内存失败基类（消息面向用户，可直接打印）。"""


class ProcessNotFound(MemError):
    pass


class AccessDenied(MemError):
    pass


class ReadFailed(MemError):
    pass


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * MAX_PATH),
    ]


class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("th32ModuleID", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("GlblcntUsage", wintypes.DWORD),
        ("ProccntUsage", wintypes.DWORD),
        ("modBaseAddr", ctypes.c_void_p),
        ("modBaseSize", wintypes.DWORD),
        ("hModule", wintypes.HMODULE),
        ("szModule", wintypes.WCHAR * 256),
        ("szExePath", wintypes.WCHAR * MAX_PATH),
    ]


_K32 = None


def _k32():
    """惰性绑定 kernel32（不设置 argtypes 会在 64 位下截断句柄）。"""
    global _K32
    if _K32 is not None:
        return _K32
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    lib.OpenProcess.restype = wintypes.HANDLE
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    lib.CloseHandle.restype = wintypes.BOOL
    lib.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.ReadProcessMemory.restype = wintypes.BOOL
    lib.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    lib.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    lib.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    lib.Process32FirstW.restype = wintypes.BOOL
    lib.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    lib.Process32NextW.restype = wintypes.BOOL
    lib.Module32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MODULEENTRY32W)]
    lib.Module32FirstW.restype = wintypes.BOOL
    lib.Module32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MODULEENTRY32W)]
    lib.Module32NextW.restype = wintypes.BOOL
    _K32 = lib
    return lib


def _err_text(code: Optional[int] = None) -> str:
    code = ctypes.get_last_error() if code is None else code
    try:
        return f"{code} {ctypes.FormatError(code)}".strip()
    except Exception:
        return str(code)


def _snapshot_handle(flags: int, pid: int = 0):
    k32 = _k32()
    handle = k32.CreateToolhelp32Snapshot(flags, pid)
    # INVALID_HANDLE_VALUE == (HANDLE)-1
    if handle in (None, ctypes.c_void_p(-1).value, 0xFFFFFFFFFFFFFFFF):
        raise MemError(f"CreateToolhelp32Snapshot 失败（err={_err_text()}）")
    return handle


def probe_access(pid: int) -> Dict[str, bool]:
    """逐个访问掩码试开（不读任何内存），用于给出可操作的失败原因。

    典型结论：
      * 只有 QUERY_LIMITED 成功 → 进程存在但拒绝 VM_READ：
        客户端多半以管理员权限运行，或带反读取保护 → 需要用管理员身份跑本工具；
      * 全部失败且错误码 87 → PID 已不存在。
    """
    k32 = _k32()
    out: Dict[str, bool] = {}
    for label, access in (("QUERY_LIMITED", PROCESS_QUERY_LIMITED_INFORMATION),
                          ("QUERY_INFORMATION", PROCESS_QUERY_INFORMATION),
                          ("VM_READ", PROCESS_VM_READ),
                          ("VM_READ|QUERY_INFORMATION",
                           PROCESS_VM_READ | PROCESS_QUERY_INFORMATION)):
        h = k32.OpenProcess(access, False, int(pid))
        out[label] = bool(h)
        if h:
            k32.CloseHandle(h)
    return out



# --------------------------------------------------------------------------
# 3. 进程 / 模块枚举（只读）
# --------------------------------------------------------------------------
def list_processes() -> List[Tuple[int, str]]:
    """返回 [(pid, exe_name)]，仅枚举，不打开进程。"""
    k32 = _k32()
    h = _snapshot_handle(TH32CS_SNAPPROCESS)
    out: List[Tuple[int, str]] = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(h, ctypes.byref(entry))
        while ok:
            out.append((int(entry.th32ProcessID), str(entry.szExeFile)))
            ok = k32.Process32NextW(h, ctypes.byref(entry))
    finally:
        k32.CloseHandle(h)
    return out


def find_process_id(name: str = MODULE_NAME) -> Optional[int]:
    """按可执行文件名（大小写不敏感，可省略 .exe）查 PID；找不到返回 None。"""
    want = name.strip().lower()
    if not want.endswith(".exe"):
        want += ".exe"
    hits = [pid for pid, exe in list_processes() if exe.lower() == want]
    if not hits:
        # 同名多开时优先取 PID 最大（最近启动）的那个
        return None
    return max(hits)


def module_base(pid: int, module: str = MODULE_NAME) -> Optional[int]:
    """读取模块基址（无 ASLR 时应为 0x00400000）；失败返回 None。"""
    k32 = _k32()
    want = module.strip().lower()
    try:
        h = _snapshot_handle(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
    except MemError:
        return None
    try:
        entry = MODULEENTRY32W()
        entry.dwSize = ctypes.sizeof(MODULEENTRY32W)
        ok = k32.Module32FirstW(h, ctypes.byref(entry))
        while ok:
            if str(entry.szModule).lower() == want:
                return int(entry.modBaseAddr or 0)
            ok = k32.Module32NextW(h, ctypes.byref(entry))
    finally:
        k32.CloseHandle(h)
    return None


# --------------------------------------------------------------------------
# 4. Nexon ZtlSecureTear 解码（12 / 8 / 6 字节，带 0xBAADF00D 校验）
# --------------------------------------------------------------------------
def _rotl32(v: int, n: int) -> int:
    v &= 0xFFFFFFFF
    n &= 31
    return ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF if n else v


def _rotr32(v: int, n: int) -> int:
    v &= 0xFFFFFFFF
    n &= 31
    return ((v >> n) | (v << (32 - n))) & 0xFFFFFFFF if n else v


def decode_ztl_i32_rotl5(raw12: bytes, signed: bool = True) -> Optional[int]:
    """12 bytes: <key:u32, enc:u32, checksum:u32>；校验失败（撕裂读）返回 None。"""
    if raw12 is None or len(raw12) < 12:
        return None
    key, enc, csum = struct.unpack_from("<III", raw12, 0)
    expected = (_rotr32(key ^ 0xBAADF00D, 5) + enc) & 0xFFFFFFFF
    if expected != csum:
        return None
    val = (_rotl32(enc, 5) ^ key) & 0xFFFFFFFF
    return int(val - 0x100000000) if (signed and val >= 0x80000000) else int(val)


def decode_ztl_i16_xor(raw8: bytes, signed: bool = True) -> Optional[int]:
    """8 bytes: <b0:u8, b1:u8, c0:u8, c1:u8, checksum:u32>"""
    if raw8 is None or len(raw8) < 8:
        return None
    b0, b1, c0, c1 = raw8[0], raw8[1], raw8[2], raw8[3]
    csum = struct.unpack_from("<I", raw8, 4)[0]
    cs = (_rotr32(b0 ^ 0xBAADF00D, 5) + c0) & 0xFFFFFFFF
    cs = (_rotr32(b1 ^ cs, 5) + c1) & 0xFFFFFFFF
    if cs != csum:
        return None
    raw16 = (b0 ^ c0) | ((b1 ^ c1) << 8)
    return int(raw16 - 0x10000) if (signed and raw16 >= 0x8000) else int(raw16)


def decode_ztl_u8_xor(raw6: bytes) -> Optional[int]:
    """6 bytes: <b0:u8, c0:u8, checksum:u32>"""
    if raw6 is None or len(raw6) < 6:
        return None
    b0, c0 = raw6[0], raw6[1]
    csum = struct.unpack_from("<I", raw6, 2)[0]
    cs = (_rotr32(b0 ^ 0xBAADF00D, 5) + c0) & 0xFFFFFFFF
    if cs != csum:
        return None
    return int((b0 ^ c0) & 0xFF)


def encode_ztl_i32_rotl5(value: int, key: int = 0x1234ABCD) -> bytes:
    """解码的逆运算（仅供离线测试构造样本，不读取任何内存）。"""
    val = value & 0xFFFFFFFF
    enc = _rotr32(val ^ (key & 0xFFFFFFFF), 5)
    csum = (_rotr32((key & 0xFFFFFFFF) ^ 0xBAADF00D, 5) + enc) & 0xFFFFFFFF
    return struct.pack("<III", key & 0xFFFFFFFF, enc, csum)


def encode_ztl_i16_xor(value: int, key: int = 0x5A) -> bytes:
    """解码的逆运算（仅供离线测试）。"""
    raw16 = value & 0xFFFF
    b0 = (raw16 & 0xFF) ^ (key & 0xFF)
    b1 = ((raw16 >> 8) & 0xFF) ^ ((key >> 8) & 0xFF)
    c0 = key & 0xFF
    c1 = (key >> 8) & 0xFF
    cs = (_rotr32(b0 ^ 0xBAADF00D, 5) + c0) & 0xFFFFFFFF
    cs = (_rotr32(b1 ^ cs, 5) + c1) & 0xFFFFFFFF
    return bytes([b0, b1, c0, c1]) + struct.pack("<I", cs)


def encode_ztl_u8_xor(value: int, key: int = 0x37) -> bytes:
    """解码的逆运算（仅供离线测试）。"""
    b0 = (value & 0xFF) ^ (key & 0xFF)
    c0 = key & 0xFF
    cs = (_rotr32(b0 ^ 0xBAADF00D, 5) + c0) & 0xFFFFFFFF
    return bytes([b0, c0]) + struct.pack("<I", cs)


# --------------------------------------------------------------------------
# 5. 数据结构
# --------------------------------------------------------------------------
@dataclass
class PlayerTruth:
    """一帧玩家真值；读不到的字段为 None，`errors` 记录原因。"""
    x: Optional[int] = None
    y: Optional[int] = None
    move_action: Optional[int] = None
    facing: str = ""
    climbing: bool = False
    map_id: Optional[int] = None
    level: Optional[int] = None
    job: Optional[int] = None
    hp: Optional[int] = None
    mp: Optional[int] = None
    max_hp: Optional[int] = None
    max_mp: Optional[int] = None
    exp: Optional[int] = None
    name: str = ""
    ok: bool = False
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mem_x": self.x,
            "mem_y": self.y,
            "mem_move_action": self.move_action,
            "mem_facing": self.facing,
            "mem_climbing": self.climbing,
            "mem_map_id": self.map_id,
            "mem_level": self.level,
            "mem_job": self.job,
            "mem_hp": self.hp,
            "mem_mp": self.mp,
            "mem_max_hp": self.max_hp,
            "mem_max_mp": self.max_mp,
            "mem_exp": self.exp,
            "mem_name": self.name,
            "mem_ok": self.ok,
            "mem_error": "; ".join(self.errors),
        }


@dataclass
class MobTruth:
    uid: Optional[int]
    template_id: Optional[int]
    x: Optional[int]
    y: Optional[int]
    hp_pct: Optional[int]
    level: Optional[int] = None
    max_hp: Optional[int] = None

    def as_dict(self) -> dict:
        return {
            "uid": self.uid, "template_id": self.template_id,
            "x": self.x, "y": self.y, "hp_pct": self.hp_pct,
            "level": self.level, "max_hp": self.max_hp,
        }


# --------------------------------------------------------------------------
# 6. 读取器
# --------------------------------------------------------------------------
class BeiDouMemoryReader:
    """只读句柄 + 指针链解析。类内只读不写：没有任何写入类 API 调用。"""

    def __init__(self, process_name: str = MODULE_NAME, pid: Optional[int] = None,
                 base: Optional[int] = None):
        self.process_name = process_name
        self.pid = int(pid) if pid else None
        self.module_base = int(base) if base else None
        self.handle = None
        self.read_count = 0
        self.read_errors = 0
        self._base_warned = False

    # ---------- 生命周期 ----------
    def attach(self) -> "BeiDouMemoryReader":
        if not sys.platform.startswith("win"):
            raise MemError("只读内存读取仅支持 Windows（当前平台：%s）" % sys.platform)
        if self.pid is None:
            self.pid = find_process_id(self.process_name)
            if self.pid is None:
                raise ProcessNotFound(
                    f"未找到进程 {self.process_name}：请先启动北斗客户端，"
                    f"或用 --pid 指定进程号（可用 tasklist | findstr BeiDou 查看）")
        k32 = _k32()
        handle = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, self.pid)
        if not handle:
            code = ctypes.get_last_error()
            diag = {}
            try:
                diag = probe_access(self.pid)
            except Exception:
                pass
            if not diag.get("QUERY_LIMITED", True):
                raise ProcessNotFound(
                    f"PID={self.pid} 已不存在（OpenProcess err={_err_text(code)}）——"
                    f"客户端可能刚重启，请重新确认进程号")
            only_limited = diag.get("QUERY_LIMITED") and not diag.get("VM_READ")
            if code == ERROR_ACCESS_DENIED:
                hint = (
                    "诊断：QUERY_LIMITED 可打开、VM_READ 被拒绝 → 进程存在但禁止读取，"
                    "通常是客户端以管理员权限运行或带反读取保护。"
                    "请右键『以管理员身份运行』终端后重跑本工具。"
                    if only_limited else
                    "诊断：VM_READ 与 QUERY_INFORMATION 均被拒。请以管理员身份重试。")
                raise AccessDenied(
                    f"OpenProcess 被拒绝（PID={self.pid}, err={_err_text(code)}）。{hint}"
                    f"（本工具只申请 PROCESS_VM_READ | PROCESS_QUERY_INFORMATION，不写内存）")
            raise AccessDenied(
                f"OpenProcess 失败（PID={self.pid}, err={_err_text(code)}）："
                f"进程可能已退出或权限不足。诊断={diag}")
        self.handle = handle
        if self.module_base is None:
            self.module_base = module_base(self.pid, self.process_name) or DEFAULT_MODULE_BASE
            if self.module_base == DEFAULT_MODULE_BASE and not module_base(self.pid, self.process_name):
                self._base_warned = True
        return self

    def close(self) -> None:
        if self.handle:
            try:
                _k32().CloseHandle(self.handle)
            except Exception:
                pass
            self.handle = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def attached(self) -> bool:
        return bool(self.handle)

    def _require(self) -> None:
        if not self.handle:
            raise MemError("读取器尚未 attach（请先调用 attach() 或用 with 语法）")

    # ---------- 低层读 ----------
    def read_bytes(self, addr: int, size: int) -> bytes:
        """读原始字节；失败抛 ReadFailed（带地址与错误码，绝不静默返回空）。"""
        self._require()
        if not (0 < addr < 0x1_0000_0000):
            raise ReadFailed(f"地址越界（32 位进程应为 0~0xFFFFFFFF）：0x{addr:X}")
        buf = ctypes.create_string_buffer(size)
        nread = ctypes.c_size_t(0)
        ok = _k32().ReadProcessMemory(self.handle, ctypes.c_void_p(addr), buf,
                                     ctypes.c_size_t(size), ctypes.byref(nread))
        self.read_count += 1
        if not ok:
            self.read_errors += 1
            code = ctypes.get_last_error()
            raise ReadFailed(
                f"ReadProcessMemory 失败 @0x{addr:X} size={size} "
                f"err={_err_text(code)}（PID={self.pid}，可能地址失效或基址不匹配）")
        if nread.value < size:
            self.read_errors += 1
            raise ReadFailed(
                f"ReadProcessMemory 只读到 {nread.value}/{size} 字节 @0x{addr:X}"
                f"（err={ERROR_PARTIAL_COPY} 部分拷贝，常见于切图瞬间）")
        return buf.raw[:size]

    def try_read(self, addr: int, size: int) -> Optional[bytes]:
        try:
            return self.read_bytes(addr, size)
        except ReadFailed:
            return None

    def read_u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read_bytes(addr, 4))[0]

    def read_i32(self, addr: int) -> int:
        return struct.unpack("<i", self.read_bytes(addr, 4))[0]

    def read_ptr(self, addr: int) -> int:
        return self.read_u32(addr)

    # ---------- 指针链 ----------
    def resolve(self, base_offset: int, offsets: Sequence[int]) -> int:
        """解 `[模块+RVA] -> +off1 -> +off2 ...`，返回**最后一个字段的地址**。

        offsets 的全部元素都按"逐级解引用"处理，最后一级返回的是地址本身，
        由调用方决定读什么类型（与偏移表的写法一致）。
        """
        self._require()
        if self.module_base is None:
            raise MemError("模块基址未知（attach() 未完成）")
        addr = self.read_ptr(self.module_base + int(base_offset))
        if addr == 0:
            raise ReadFailed(
                f"指针链首级为空：[{self.process_name}+0x{base_offset:X}] = NULL"
                f"（可能还没进入游戏/角色未加载）")
        for off in offsets[:-1]:
            addr = self.read_ptr(addr + int(off))
            if addr == 0:
                raise ReadFailed(f"指针链中断：+0x{int(off):X} 处为 NULL")
        return addr + int(offsets[-1]) if offsets else addr

    def _safe(self, fn, errors: List[str], label: str):
        try:
            return fn()
        except MemError as exc:
            errors.append(f"{label}: {exc}")
            return None

    # ---------- 玩家真值 ----------
    def read_player(self) -> PlayerTruth:
        p = PlayerTruth()
        if not self.attached:
            p.errors.append("读取器未 attach")
            return p

        ul = self._safe(lambda: self.read_ptr(self.module_base + RVA_USER_LOCAL),
                        p.errors, "CUserLocal")
        if not ul:
            if not p.errors:
                p.errors.append(
                    f"CUserLocal: 指针为 NULL（[{self.process_name}+0x{RVA_USER_LOCAL:X}] = 0）"
                    f"—— 还没进入游戏 / 角色未加载 / 模块基址不匹配")
            return p
        p.x = self._safe(lambda: self.read_i32(ul + UL_POS_X), p.errors, "pos_x")
        p.y = self._safe(lambda: self.read_i32(ul + UL_POS_Y), p.errors, "pos_y")
        p.move_action = self._safe(lambda: self.read_i32(ul + UL_MOVE_ACTION),
                                   p.errors, "move_action")

        if p.x is not None and p.y is not None:
            if not (POS_MIN <= p.x <= POS_MAX and POS_MIN <= p.y <= POS_MAX):
                p.errors.append(
                    f"坐标越界（x={p.x}, y={p.y}）：基址 0x{(self.module_base or 0):X} "
                    f"可能不匹配当前客户端版本")
                p.x = p.y = None
        if p.move_action is not None:
            p.facing = "left" if (p.move_action & 1) else "right"
            p.climbing = p.move_action >= 16
        p.ok = p.x is not None and p.y is not None

        # ---- 角色属性 / 地图（CWvsContext -> CharacterData）----
        ctx = self._safe(lambda: self.read_ptr(self.module_base + RVA_WVS_CONTEXT),
                         p.errors, "CWvsContext")
        if ctx:
            cd = self._safe(lambda: self.read_ptr(ctx + CTX_CHAR_DATA), p.errors, "CharacterData")
            if cd:
                raw = self._safe(lambda: self.read_bytes(cd + CD_NAME, 13), p.errors, "name")
                if raw:
                    p.name = raw.split(b"\x00", 1)[0].decode("gbk", errors="replace")
                raw = self._safe(lambda: self.read_bytes(cd + CD_LEVEL, 6), p.errors, "level")
                if raw:
                    p.level = decode_ztl_u8_xor(raw)
                raw = self._safe(lambda: self.read_bytes(cd + CD_JOB, 8), p.errors, "job")
                if raw:
                    p.job = decode_ztl_i16_xor(raw)
                raw = self._safe(lambda: self.read_bytes(cd + CD_HP, 8), p.errors, "hp")
                if raw:
                    p.hp = decode_ztl_i16_xor(raw)
                raw = self._safe(lambda: self.read_bytes(cd + CD_MP, 8), p.errors, "mp")
                if raw:
                    p.mp = decode_ztl_i16_xor(raw)
                raw = self._safe(lambda: self.read_bytes(cd + CD_EXP, 12), p.errors, "exp")
                if raw:
                    p.exp = decode_ztl_i32_rotl5(raw)
                raw = self._safe(lambda: self.read_bytes(cd + CD_MAP_ID, 12), p.errors, "map_id")
                if raw:
                    p.map_id = decode_ztl_i32_rotl5(raw)
                if p.map_id is None and raw:
                    p.errors.append("map_id: Ztl 校验失败（撕裂读，本帧跳过）")
            raw = self._safe(lambda: self.read_bytes(ctx + CTX_MAX_HP, 12), p.errors, "max_hp")
            if raw:
                p.max_hp = decode_ztl_i32_rotl5(raw)
            raw = self._safe(lambda: self.read_bytes(ctx + CTX_MAX_MP, 12), p.errors, "max_mp")
            if raw:
                p.max_mp = decode_ztl_i32_rotl5(raw)
            if p.max_hp is None and cd:
                raw = self._safe(lambda: self.read_bytes(cd + CD_MAX_HP_BASE, 8),
                                 p.errors, "max_hp_base")
                if raw:
                    p.max_hp = decode_ztl_i16_xor(raw)
            if p.max_mp is None and cd:
                raw = self._safe(lambda: self.read_bytes(cd + CD_MAX_MP_BASE, 8),
                                 p.errors, "max_mp_base")
                if raw:
                    p.max_mp = decode_ztl_i16_xor(raw)
        return p

    # ---------- 怪物（可选，仅观测用）----------
    def read_mobs(self, limit: int = 64) -> List[MobTruth]:
        out: List[MobTruth] = []
        if not self.attached:
            return out
        try:
            pool = self.read_ptr(self.module_base + RVA_MOB_POOL)
            if not pool:
                return out
            count = self.read_i32(pool + POOL_COUNT)
            count = max(0, min(MAX_MOBS, count))
            if count == 0:
                return out
            head_data = self.read_ptr(pool + POOL_HEAD_DATA)
            if not head_data:
                return out
            hdr = (head_data + POOL_HEAD_ADJUST) & 0xFFFFFFFF
        except MemError:
            return out
        visited = set()
        for _ in range(min(int(limit), MAX_MOBS)):
            if not hdr or hdr in visited:
                break
            visited.add(hdr)
            try:
                mob = self.read_ptr(hdr + NODE_MOB)
                nxt = self.read_ptr(hdr + NODE_NEXT)
            except MemError:
                break
            if mob:
                m = MobTruth(uid=None, template_id=None, x=None, y=None, hp_pct=None)
                try:
                    m.x = self.read_i32(mob + MOB_X)
                    m.y = self.read_i32(mob + MOB_Y)
                    m.hp_pct = self.read_i32(mob + MOB_HP_PCT)
                except MemError:
                    m.x = m.y = m.hp_pct = None
                try:
                    raw = self.read_bytes(mob + MOB_UID, 12)
                    m.uid = decode_ztl_i32_rotl5(raw)
                except MemError:
                    pass
                try:
                    tptr = self.read_ptr(mob + MOB_TEMPLATE)
                    if tptr:
                        raw = self.read_bytes(tptr + TMPL_ID, 12)
                        m.template_id = decode_ztl_i32_rotl5(raw)
                        raw = self.read_bytes(tptr + TMPL_LEVEL, 12)
                        m.level = decode_ztl_i32_rotl5(raw)
                        raw = self.read_bytes(tptr + TMPL_MAX_HP, 12)
                        m.max_hp = decode_ztl_i32_rotl5(raw)
                except MemError:
                    pass
                if m.x is not None:
                    out.append(m)
            hdr = nxt
        return out

    # ---------- 采样（给对账脚本用）----------
    def read_state(self) -> dict:
        t0 = time.perf_counter()
        ts = time.time()                    # 墙钟时间戳：离线两段式对账靠它对齐
        p = self.read_player()
        row = p.as_dict()
        row["ts"] = round(ts, 3)
        row["mem_read_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        row["mem_pid"] = self.pid
        row["mem_base"] = self.module_base
        return row


# --------------------------------------------------------------------------
# 7. CLI 自检
# --------------------------------------------------------------------------
def _fmt(value, width: int = 0) -> str:
    s = "-" if value is None else str(value)
    return s.rjust(width) if width else s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="北斗只读内存真值自检（不写内存、不注入）")
    ap.add_argument("--process", default=MODULE_NAME, help="可执行文件名，默认 BeiDou.exe")
    ap.add_argument("--pid", type=int, default=None, help="直接指定 PID（跳过按名查找）")
    ap.add_argument("--seconds", type=float, default=0.0, help="连续采样秒数（0=只读一次）")
    ap.add_argument("--hz", type=float, default=5.0, help="采样频率")
    ap.add_argument("--mobs", action="store_true", help="附带读取怪物列表")
    ap.add_argument("--json", action="store_true", help="输出 JSON 行")
    args = ap.parse_args(argv)

    try:
        reader = BeiDouMemoryReader(args.process, pid=args.pid).attach()
    except ProcessNotFound as exc:
        print(f"[失败] {exc}")
        print("[提示] 当前可见进程：")
        for pid, exe in sorted(list_processes(), key=lambda t: t[1].lower()):
            if "dou" in exe.lower() or "maple" in exe.lower():
                print(f"        PID={pid}  {exe}")
        return 2
    except AccessDenied as exc:
        print(f"[失败] {exc}")
        return 3

    print(f"[附着] {args.process} PID={reader.pid} 模块基址=0x{reader.module_base:X}"
          + ("（未取到模块基址，按默认 0x400000 读取）" if reader._base_warned else ""))
    print("[说明] 只读：OpenProcess(PROCESS_VM_READ|PROCESS_QUERY_INFORMATION) + ReadProcessMemory")

    period = 1.0 / max(0.2, float(args.hz))
    deadline = time.perf_counter() + max(0.0, float(args.seconds))
    samples = 0
    try:
        while True:
            t0 = time.perf_counter()
            row = reader.read_state()
            if args.mobs:
                row["mobs"] = [m.as_dict() for m in reader.read_mobs()]
            if args.json:
                print(json.dumps(row, ensure_ascii=False))
            else:
                print(f"[真值] x={_fmt(row['mem_x'], 7)} y={_fmt(row['mem_y'], 7)} "
                      f"map={_fmt(row['mem_map_id'])} lv={_fmt(row['mem_level'])} "
                      f"facing={_fmt(row['mem_facing'])} action={_fmt(row['mem_move_action'])} "
                      f"rope={'Y' if row['mem_climbing'] else 'N'} "
                      f"name={row['mem_name'] or '-'} ok={int(bool(row['mem_ok']))} "
                      f"({row['mem_read_ms']:.2f}ms)"
                      + (f" err={row['mem_error']}" if row["mem_error"] else ""))
                if args.mobs:
                    for m in row["mobs"][:8]:
                        print(f"        mob uid={m['uid']} tpl={m['template_id']} "
                              f"({m['x']},{m['y']}) hp={m['hp_pct']}%")
            samples += 1
            if args.seconds <= 0:
                break
            if time.perf_counter() >= deadline:
                break
            wait = period - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
    finally:
        print(f"[统计] 采样={samples} 读取={reader.read_count} 失败={reader.read_errors}")
        reader.close()
    return 0 if samples else 1


if __name__ == "__main__":
    sys.exit(main())

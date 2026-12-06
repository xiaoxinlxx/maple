"""双机协议：长度前缀封包 + 帧/命令编解码。

只做字节搬运与校验，不碰 socket 生命周期，便于纯单测。

包结构（网络字节序）::

    magic(4B) | ver(1B) | kind(1B) | payload_len(4B) | payload

payload 按 kind 区分：
    HELLO        token(utf-8)
    FRAME        ts_us(8B) | w(4B) | h(4B) | fmt(1B) | data
    CMD          op(1B) | arglen(2B) | key(utf-8) | dur_ms(4B) | x(4B) | y(4B)
    ACK          ok(1B) | note(utf-8)
    BYE          无

设计约束（与 AGENTS §5 对齐）：
  - 读包必须是"有界"的：长度超过 ``MAX_PAYLOAD`` 直接判定流已损坏，避免内存被撑爆；
  - 对端半包/断流返回 ``None``，调用方自己决定重连，不在这里 raise；
  - 命令里只带**逻辑键名**，扫描码/扩展键由游戏机侧驱动翻译（本机键表不外泄）。
"""

from __future__ import annotations

import struct
from typing import Optional, Tuple, Dict, Any

MAGIC = b"MPL1"
PROTO_VERSION = 1
HEADER = struct.Struct("!4sBBL")
HEADER_SIZE = HEADER.size  # 10

MSG_HELLO = 0x01
MSG_FRAME = 0x02
MSG_CMD = 0x03
MSG_ACK = 0x04
MSG_BYE = 0x05

FMT_JPEG = 1
FMT_BGRA = 2          # 原始 BGRA（2560*1440*4 约 14MB，只作无 JPEG 时的兜底）

OP_KEY_DOWN = 1
OP_KEY_UP = 2
OP_PRESS = 3
OP_RELEASE_ALL = 4
OP_CLICK = 5
OP_SET_MODE = 6
OP_MOVE = 7

MAX_PAYLOAD = 32 * 1024 * 1024      # 单包上限：1440p BGRA 约 14MB，留一倍余量
MAX_FRAME_W = 4096
MAX_FRAME_H = 4096

_FRAME_HEAD = struct.Struct("!QIIB")   # ts_us, w, h, fmt
_CMD_HEAD = struct.Struct("!BH4sII")   # op, keylen, dur_ms, x, y —— key 变长不好定长，见下


class ProtocolError(ValueError):
    """包不合法（magic/版本/长度异常）。"""


def pack_packet(kind: int, payload: bytes = b"") -> bytes:
    payload = bytes(payload or b"")
    if len(payload) > MAX_PAYLOAD:
        raise ProtocolError(f"payload 过大：{len(payload)} > {MAX_PAYLOAD}")
    return HEADER.pack(MAGIC, PROTO_VERSION, int(kind) & 0xFF, len(payload)) + payload


def parse_header(raw: bytes) -> Tuple[int, int]:
    """校验并解析 10 字节包头，返回 (kind, payload_len)。"""
    if len(raw) != HEADER_SIZE:
        raise ProtocolError(f"包头长度异常：{len(raw)}")
    magic, ver, kind, plen = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ProtocolError(f"magic 不符：{magic!r}")
    if ver != PROTO_VERSION:
        raise ProtocolError(f"协议版本不符：{ver} != {PROTO_VERSION}")
    if plen > MAX_PAYLOAD:
        raise ProtocolError(f"payload 长度异常：{plen}")
    return kind, plen


# ---------------- 帧 ----------------
def pack_frame(data: bytes, width: int, height: int, ts_us: int = 0,
               fmt: int = FMT_JPEG) -> bytes:
    w = int(width)
    h = int(height)
    if not (0 < w <= MAX_FRAME_W and 0 < h <= MAX_FRAME_H):
        raise ProtocolError(f"帧尺寸异常：{w}x{h}")
    payload = _FRAME_HEAD.pack(int(ts_us), w, h, int(fmt)) + bytes(data)
    return pack_packet(MSG_FRAME, payload)


def unpack_frame(payload: bytes) -> Dict[str, Any]:
    if len(payload) < _FRAME_HEAD.size:
        raise ProtocolError("帧负载过短")
    ts_us, w, h, fmt = _FRAME_HEAD.unpack_from(payload, 0)
    if not (0 < w <= MAX_FRAME_W and 0 < h <= MAX_FRAME_H):
        raise ProtocolError(f"帧尺寸异常：{w}x{h}")
    return {"ts_us": ts_us, "width": w, "height": h, "fmt": fmt,
            "data": payload[_FRAME_HEAD.size:]}


# ---------------- 命令 ----------------
def pack_cmd(op: int, key: str = "", dur_ms: int = 0, x: int = 0, y: int = 0) -> bytes:
    kb = (key or "").encode("utf-8")
    if len(kb) > 32:
        raise ProtocolError(f"键名过长：{key!r}")
    payload = struct.pack("!BH", int(op) & 0xFF, len(kb)) + kb + \
        struct.pack("!III", max(0, int(dur_ms)), int(x), int(y))
    return pack_packet(MSG_CMD, payload)


def unpack_cmd(payload: bytes) -> Dict[str, Any]:
    if len(payload) < 3:
        raise ProtocolError("命令负载过短")
    op, klen = struct.unpack_from("!BH", payload, 0)
    off = 3
    if len(payload) < off + klen + 12:
        raise ProtocolError("命令负载截断")
    key = payload[off:off + klen].decode("utf-8", "replace")
    dur_ms, x, y = struct.unpack_from("!III", payload, off + klen)
    return {"op": op, "key": key, "dur_ms": dur_ms, "x": x, "y": y}


def pack_hello(token: str) -> bytes:
    return pack_packet(MSG_HELLO, (token or "").encode("utf-8"))


def unpack_hello(payload: bytes) -> str:
    return payload.decode("utf-8", "replace")


def pack_ack(ok: bool, note: str = "") -> bytes:
    return pack_packet(MSG_ACK, struct.pack("!B", 1 if ok else 0) + (note or "").encode("utf-8"))


def unpack_ack(payload: bytes) -> Tuple[bool, str]:
    if not payload:
        return False, ""
    return bool(payload[0]), payload[1:].decode("utf-8", "replace")


def recv_exact(sock, n: int) -> Optional[bytes]:
    """读满 n 字节；对端关闭或超时未读到任何字节 → None。"""
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except (TimeoutError, OSError):
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def read_packet(sock) -> Optional[Tuple[int, bytes]]:
    """读一个完整包；流断开/半包/坏包一律返回 None（由调用方重连）。"""
    head = recv_exact(sock, HEADER_SIZE)
    if head is None:
        return None
    try:
        kind, plen = parse_header(head)
    except ProtocolError:
        return None
    payload = b""
    if plen:
        payload = recv_exact(sock, plen)
        if payload is None:
            return None
    return kind, payload

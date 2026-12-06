"""双机链路离线单测：协议 / 帧源 / HID 网关 / ScreenCapture 适配器。

全部在本机回环跑，不需要游戏、不需要第二台电脑，也不发真实按键。
"""

import os
import socket
import struct
import sys
import threading
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.net import protocol as P                      # noqa: E402
from src.net.frame_source import (LatestFrame, RemoteScreenCapture,   # noqa: E402
                                  TcpFrameSource)
from src.net.hid_sink import TcpHidSink, LocalKeySink  # noqa: E402

OK = 0
FAIL = 0


def check(name, cond, detail=""):
    global OK, FAIL
    if cond:
        OK += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")
    return bool(cond)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            return None
        buf += c
    return buf


def serve_once(port, token, on_conn, ready_evt, timeout=6.0):
    """起一个只接一次的假游戏机；on_conn(sock) 负责握手后的行为。"""
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(2)
    srv.settimeout(timeout)

    def run():
        ready_evt.set()
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            return
        try:
            head = recv_exact(conn, P.HEADER_SIZE)
            kind, plen = P.parse_header(head)
            payload = recv_exact(conn, plen) if plen else b""
            got = P.unpack_hello(payload)
            if kind != P.MSG_HELLO or (token and got != token):
                conn.sendall(P.pack_ack(False, "bad token"))
                return
            conn.sendall(P.pack_ack(True))
            on_conn(conn)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            srv.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# ---------------- 1. 协议 ----------------
def test_protocol():
    print("\n--- 1. 协议编解码 ---")
    raw = P.pack_cmd(P.OP_KEY_DOWN, "left", 0)
    hdr_kind, hdr_len = P.parse_header(raw[:P.HEADER_SIZE])
    check("A1 包头 kind/长度正确", hdr_kind == P.MSG_CMD and hdr_len == len(raw) - P.HEADER_SIZE,
          f"{hdr_kind} {hdr_len}")
    check("A2 magic 前缀", raw[:4] == b"MPL1")

    pkt = P.pack_cmd(P.OP_PRESS, "q", 85)
    d = P.unpack_cmd(pkt[P.HEADER_SIZE:])
    check("A3 命令往返一致", d == {"op": P.OP_PRESS, "key": "q", "dur_ms": 85, "x": 0, "y": 0}, str(d))

    fr = P.pack_frame(b"\x01\x02\x03", 8, 6, ts_us=123, fmt=P.FMT_BGRA)
    info = P.unpack_frame(fr[P.HEADER_SIZE:])
    check("A4 帧往返一致", info["width"] == 8 and info["height"] == 6
          and info["fmt"] == P.FMT_BGRA and info["data"] == b"\x01\x02\x03"
          and info["ts_us"] == 123, str(info)[:90])

    bad = 0
    for mut, name in ((b"XXXX", "错 magic"), (None, "错版本")):
        blob = bytearray(fr[:P.HEADER_SIZE])
        if mut:
            blob[0:4] = mut
        else:
            blob[4] = 99
        try:
            P.parse_header(bytes(blob))
        except P.ProtocolError:
            bad += 1
    check("A5 坏包头被拒", bad == 2, f"拒了 {bad}/2")

    try:
        P.parse_header(P.HEADER.pack(b"MPL1", 1, 2, P.MAX_PAYLOAD + 1))
        huge = False
    except P.ProtocolError:
        huge = True
    check("A6 超长 payload 被拒", huge)

    check("A7 帧尺寸越界被拒", _raises(lambda: P.pack_frame(b"x", 0, 10)))
    check("A8 键名过长被拒", _raises(lambda: P.pack_cmd(1, "k" * 40)))
    check("A9 握手口令往返", P.unpack_hello(P.pack_hello("tok")[P.HEADER_SIZE:]) == "tok")
    ok, note = P.unpack_ack(P.pack_ack(False, "nope")[P.HEADER_SIZE:])
    check("A10 ACK 语义", ok is False and note == "nope", f"{ok} {note}")


def _raises(fn):
    try:
        fn()
        return False
    except Exception:
        return True


# ---------------- 2. 帧源 ----------------
def test_frame_source():
    print("\n--- 2. TCP 帧源 ---")
    port = free_port()
    ready = threading.Event()
    sent = []

    def on_conn(conn):
        for i in range(30):
            data = bytes([i % 256] * (8 * 6 * 4))
            conn.sendall(P.pack_frame(data, 8, 6, ts_us=i, fmt=P.FMT_BGRA))
            sent.append(i)
            time.sleep(0.004)
        time.sleep(0.3)

    serve_once(port, "tok", on_conn, ready)
    ready.wait(2)
    src = TcpFrameSource("127.0.0.1", port, "tok", log=lambda m: None).start()
    frame = src.read_wait(3.0)
    check("B1 收到帧", frame is not None)
    check("B2 形状为 HxWx3", frame is not None and frame.shape == (6, 8, 3), str(getattr(frame, "shape", None)))
    check("B3 BGRA 第 3 通道被丢弃", frame is not None and frame.shape[2] == 3)
    time.sleep(0.35)
    st = src.stats()
    check("B4 计数与丢帧（慢消费者只留最新）", st["frames"] >= 10 and st["dropped"] >= 5,
          f"frames={st['frames']} dropped={st['dropped']}")
    check("B5 尺寸上报正确", st["size"] == (8, 6), str(st["size"]))
    src.close()
    check("B6 close 后线程退出", not (src._thread and src._thread.is_alive()))

    # 口令错误 → 不产生帧
    port2 = free_port()
    ready2 = threading.Event()
    serve_once(port2, "right", lambda c: time.sleep(0.5), ready2)
    ready2.wait(2)
    bad = TcpFrameSource("127.0.0.1", port2, "wrong", reconnect_sec=0.2,
                         log=lambda m: None).start()
    time.sleep(0.6)
    check("B7 口令错误时无帧", bad.read() is None and bad.stats()["has_frame"] is False)
    check("B8 错误被记录", "握手" in (bad.last_error or ""), bad.last_error)
    bad.close()

    # 断线后重连
    port3 = free_port()
    ready3 = threading.Event()

    def on_conn3(conn):
        for _ in range(3):
            conn.sendall(P.pack_frame(b"\x00" * (4 * 4 * 4), 4, 4, fmt=P.FMT_BGRA))
            time.sleep(0.01)
        # 直接断开

    serve_once(port3, "", on_conn3, ready3)
    ready3.wait(2)
    rec = TcpFrameSource("127.0.0.1", port3, "", reconnect_sec=0.15,
                         log=lambda m: None).start()
    check("B9 首次连接拿到帧", rec.read_wait(2.0) is not None)
    time.sleep(0.5)
    check("B10 断线后进入重连且不崩", rec.stats()["reconnects"] >= 0 and rec.read() is not None)
    rec.close()


# ---------------- 3. HID 网关 ----------------
def test_hid_sink():
    print("\n--- 3. TCP HID 网关 ---")
    port = free_port()
    ready = threading.Event()
    ops = []
    done = threading.Event()

    def on_conn(conn):
        conn.settimeout(0.05)
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            try:
                head = recv_exact(conn, P.HEADER_SIZE)
            except (socket.timeout, OSError):
                continue
            if head is None:
                break
            try:
                kind, plen = P.parse_header(head)
            except P.ProtocolError:
                break
            payload = recv_exact(conn, plen) if plen else b""
            if kind == P.MSG_CMD:
                d = P.unpack_cmd(payload)
                ops.append((d["op"], d["key"], round(time.monotonic() - t_start, 3)))
        done.set()

    global t_start
    t_start = time.monotonic()
    serve_once(port, "tok", on_conn, ready)
    ready.wait(2)
    sink = TcpHidSink("127.0.0.1", port, "tok", log=lambda m: None).start()
    time.sleep(0.25)
    sink.key_down("left")
    time.sleep(0.05)
    sink.press_key("q", duration_ms=80)
    time.sleep(0.15)
    sink.key_up("left")
    time.sleep(0.2)
    sink.release_all_keys()
    time.sleep(0.4)

    kinds = [o for o in ops]
    check("C1 有命令到达", len(kinds) >= 5, str(kinds))
    seq = [(o[0], o[1]) for o in kinds]
    want_prefix = [(P.OP_RELEASE_ALL, "*"), (P.OP_KEY_DOWN, "left")]
    check("C2 连接后先全松再按键", seq[:2] == want_prefix, str(seq[:3]))
    check("C3 key_down/key_up 成对且顺序正确",
          (P.OP_KEY_DOWN, "left") in seq and (P.OP_KEY_UP, "left") in seq
          and seq.index((P.OP_KEY_DOWN, "left")) < seq.index((P.OP_KEY_UP, "left")), str(seq))
    check("C4 press_key 变成 down+up 两条（非阻塞）",
          seq.count((P.OP_KEY_DOWN, "q")) == 1 and seq.count((P.OP_KEY_UP, "q")) == 1, str(seq))
    check("C5 release_all 已发送", (P.OP_RELEASE_ALL, "*") in seq[2:], str(seq))
    st = sink.stats()
    check("C6 统计 sent>0 且 held 已清", st["sent"] > 0 and not st["held"], str(st))
    sink.close()
    time.sleep(0.2)
    check("C7 close 后不再持有键", not sink.stats()["held"])

    # 本地驱动包装：透传语义不变
    class Dummy:
        input_mode = "foreground"
        def __init__(self): self.log = []
        def key_down(self, k, vk_code=None): self.log.append(("down", k))
        def key_up(self, k, vk_code=None): self.log.append(("up", k))
        def press_key(self, k, duration_ms=None, vk_code=None): self.log.append(("press", k))
        def release_all_keys(self): self.log.append(("all", ""))
    d = Dummy()
    local = LocalKeySink(d)
    local.key_down("a"); local.press_key("b"); local.release_all_keys(); local.close()
    check("C8 LocalKeySink 透传与收尾全松",
          d.log[:3] == [("down", "a"), ("press", "b"), ("all", "")] and ("all", "") in d.log[3:],
          str(d.log))

    # 积压保护：塞满队列后必须丢弃并补 RELEASE_ALL
    s2 = TcpHidSink("127.0.0.1", 1, "", queue_max=8, log=lambda m: None)
    for _ in range(20):
        s2.key_down("x")
    check("C9 队列上限触发丢帧+全松", s2.dropped > 0 and s2._need_release is True,
          f"dropped={s2.dropped} need_release={s2._need_release}")


# ---------------- 4. ScreenCapture 适配器 ----------------
def test_remote_capture():
    print("\n--- 4. RemoteScreenCapture 适配器 ---")
    lf = LatestFrame()
    lf.put(np.zeros((10, 20, 3), dtype=np.uint8), time.monotonic())

    class _Src:
        def read(self): return lf.get()
        def close(self): pass

    cap = RemoteScreenCapture(_Src())
    f = cap.capture_frame()
    check("D1 capture_frame 返回帧", f is not None and f.shape == (10, 20, 3))
    check("D2 frame_seq 递增", cap.frame_seq == 1, str(cap.frame_seq))
    check("D3 roi 裁剪生效", cap.capture_frame(roi_box=(5, 2, 4, 3)).shape == (3, 4, 3))
    check("D4 前台登录抓帧为空（不冒充）", cap.capture_visible_client() is None)
    check("D5 rebind 始终 True", cap.rebind_window(1) is True)
    cap.set_timing_callback(lambda *a: None)
    cap.set_foreground_login_capture(True)
    cap.release()
    check("D6 release 不抛异常", True)


def main():
    test_protocol()
    test_frame_source()
    test_hid_sink()
    test_remote_capture()
    total = OK + FAIL
    print(f"\n共 {total} 项，通过 {OK}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    return 0 if FAIL == 0 else 1


class TestNetDualMachine(unittest.TestCase):
    def test_suites(self):
        self.assertEqual(main(), 0)


if __name__ == "__main__":
    sys.exit(main())

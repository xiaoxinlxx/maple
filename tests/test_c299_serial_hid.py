"""test_c299_serial_hid.py —— C-299（D-247）：ESP32-S3 HID 桥 + 串口 HID 输出

对照：
  * `SKILL.md` Step 1「双机边界」——运行时代码零本地 Win32 合成输入，键鼠必须经
    HID 网关/硬件桥出去；
  * `firmware/esp32s3_hid/`（ESP32-S3-N16R8，ESP-IDF 5.5 + esp_tinyusb）；
  * `src/net/serial_hid.py` + `tools/run_grind.py --input-sink serial`。

覆盖：
  A. 固件静态配置：16MB Flash / OPI PSRAM / 只开 HID 两接口（无 CDC/MSC）；
     伪装身份宏（VID/PID/三个字符串）、配置描述符结构、`idf.cmd` 纯 ASCII。
  B. 串口协议层（`SerialHidSink` + 假串口）：KD/KU/KP/RA、键名规范化、
     press_key 的"按下→延时松开"、心跳、积压丢弃→全松、close 全松、鼠标、统计。
  C. 安全：`src/net/serial_hid.py` 不得出现任何 Win32 合成输入 API 名。

全部离线（不碰硬件）。实机验证见 `tools/hid_serial_test.py`。

运行：`.venv/Scripts/python.exe -m unittest tests.test_c299_serial_hid -v`
"""
from __future__ import annotations

import os
import re
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FW = os.path.join(ROOT, "firmware", "esp32s3_hid")

from src.net.serial_hid import SerialHidSink, normalize_key   # noqa: E402


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fp:
        return fp.read()


# ================================================================ A
class FirmwareConfigTest(unittest.TestCase):
    """A. 固件静态配置（不编译、不接板）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.defaults = _read(os.path.join(FW, "sdkconfig.defaults"))
        cls.hid_c = _read(os.path.join(FW, "main", "hid_dev.c"))
        cls.hid_h = _read(os.path.join(FW, "main", "hid_dev.h"))
        cls.main_c = _read(os.path.join(FW, "main", "main.c"))
        cls.uart_c = _read(os.path.join(FW, "main", "uart_proto.c"))

    def test_a1_flash_and_psram(self):
        d = self.defaults
        self.assertIn('CONFIG_ESPTOOLPY_FLASHSIZE_16MB=y', d, "N16R8 必须按 16MB Flash 配")
        self.assertIn("CONFIG_SPIRAM=y", d)
        self.assertIn("CONFIG_SPIRAM_MODE_OCT=y", d, "8MB OPI PSRAM 必须用 Octal 模式")
        self.assertIn("CONFIG_IDF_TARGET=\"esp32s3\"", d)

    def test_a2_only_hid_no_cdc_no_msc(self):
        d = self.defaults
        self.assertIn("CONFIG_TINYUSB_HID_COUNT=1", d, "单接口 Report-ID 复合 HID（键盘+鼠标共用 EP 0x81）")
        self.assertIn("CONFIG_TINYUSB_MODE_SLAVE=y", d, "DWC2 Slave 模式避免小包 DMA FIFO 异常")
        self.assertIn("CONFIG_TINYUSB_CDC_ENABLED=n", d, "OTG 口绝不开虚拟串口")
        self.assertIn("CONFIG_TINYUSB_MSC_ENABLED=n", d, "OTG 口绝不开 U 盘")
        self.assertIn("CONFIG_TINYUSB_NET_MODE_NONE=y", d)
        # 固件里也不许引用 CDC/MSC 的初始化
        for bad in ("tusb_cdc_", "tinyusb_config_cdcacm", "tusb_msc_", "esp_tusb_init_msc"):
            self.assertNotIn(bad, self.hid_c + self.main_c)

    def test_a3_spoofed_identity(self):
        h = self.hid_h
        self.assertIn("#define HID_VID 0x046D", h)
        self.assertIn("#define HID_PID 0xC534", h)
        self.assertIn('"Logitech"', h)
        self.assertIn('"USB Receiver"', h)
        self.assertIn('"9B41E72C04A2"', h)
        # 宏定义可替换（需求：抽成宏方便后续更换）
        self.assertIn("#ifndef HID_VID", h)
        self.assertIn("#ifndef HID_PID", h)

    def test_a4_no_vendor_leak_in_descriptors(self):
        # 只在"会进 USB 描述符"的字符串里查，注释里提到 TinyUSB/ESP32 属正常
        h = self.hid_h
        for macro in ("HID_MANUFACTURER", "HID_PRODUCT", "HID_SERIAL"):
            m = re.search(rf'#define {macro} "([^"]*)"', h)
            self.assertIsNotNone(m, f"{macro} 必须是字符串宏")
            val = m.group(1)
            for bad in ("Espressif", "espressif", "TinyUSB", "tinyusb", "ESP32", "esp32"):
                self.assertNotIn(bad, val, f"{macro} 不得出现 {bad}")
        # 设备描述符里 iManufacturer/iProduct/iSerial 必须是 1/2/3
        self.assertIn(".iManufacturer = 0x01", self.hid_c)
        self.assertIn(".iProduct = 0x02", self.hid_c)
        self.assertIn(".iSerialNumber = 0x03", self.hid_c)
        # 字符串数组第 0 项是 LANGID，其后才是三个身份串
        self.assertIn('"\\x09\\x04"', self.hid_c)

    def test_a5_config_descriptor_structure(self):
        # 单接口复合 HID：总长 9 + (9+9+7) = 34，Report ID 1=键盘 / Report ID 2=鼠标共用 EP 0x81
        self.assertIn("#define HID_CFG_TOTAL_LEN 34", self.hid_c)
        self.assertIn("0x09, 0x02, 0x22, 0x00", self.hid_c, "wTotalLength 必须是 0x0022=34")
        self.assertIn("0x01,                               // bNumInterfaces = 1", self.hid_c)
        self.assertIn("0x03, 0x00, 0x00,", self.hid_c)
        self.assertIn("0x07, 0x05, 0x81, 0x03, HID_EP_PACKET_SIZE, 0x00, 0x01", self.hid_c)
        # 报告描述符复用 TinyUSB 标准宏，包含键盘与鼠标双 Report ID 顶层集合
        self.assertIn("TUD_HID_REPORT_DESC_KEYBOARD(HID_REPORT_ID(HID_REPORT_ID_KB))", self.hid_c)
        self.assertIn("TUD_HID_REPORT_DESC_MOUSE(HID_REPORT_ID(HID_REPORT_ID_MS))", self.hid_c)
        self.assertIn("(uint8_t)(sizeof(hid_report_desc) & 0xFF)", self.hid_c)

    def test_a6_hid_callbacks_implemented(self):
        # 自定义配置描述符时 TinyUSB 要求实现这三个回调（否则链接期 undefined）
        for fn in ("tud_hid_descriptor_report_cb", "tud_hid_get_report_cb", "tud_hid_set_report_cb"):
            self.assertIn(fn, self.hid_c, f"缺 {fn}")
        self.assertIn("tud_mount_cb", self.hid_c)
        self.assertIn("tud_umount_cb", self.hid_c)

    def test_a7_watchdog_and_1ms_loop(self):
        self.assertIn("HID_WDT_MS 1500", _read(os.path.join(FW, "main", "uart_proto.h")),
                      "看门狗 1500ms 未收到指令必须全松")
        self.assertIn("uart_proto_emergency_release()", self.main_c)
        self.assertIn("vTaskDelay(pdMS_TO_TICKS(1))", self.main_c, "主循环 1ms 节拍")
        # 主循环顺序：先吃串口 → 再推 USB（否则指令要等下一拍）
        i_poll = self.main_c.index("uart_proto_poll();")
        i_hid = self.main_c.index("hid_dev_poll();")
        self.assertLess(i_poll, i_hid)

    def test_a8_idf_cmd_is_ascii(self):
        # cmd.exe 按 OEM 代码页解析 .cmd，中文注释会把脚本打断（C-54 的历史教训）
        with open(os.path.join(FW, "idf.cmd"), "rb") as fp:
            raw = fp.read()
        bad = [b for b in raw if b > 127]
        self.assertEqual(bad, [], "idf.cmd 必须纯 ASCII")

    def test_a9_keymap_matches_host_names(self):
        km = _read(os.path.join(FW, "main", "keymap.c"))
        for name in ('"left"', '"right"', '"up"', '"down"', '"alt"', '"space"'):
            self.assertIn(name, km)
        # 字母/数字按公式算，不逐个列表（space 之后是标点、不是 q）
        self.assertIn("0x04 + (c - 'a')", km, "a..z 必须按 0x04 起算")
        self.assertIn("0x1E + (c - '1')", km, "1..9 必须按 0x1E 起算")
        # 修饰键必须落在 0xE0..0xE7 段（hid_dev.c 的 mods 处理依赖这个）
        self.assertIn('{"alt", 0xE2}', km)
        self.assertIn('{"ctrl", 0xE0}', km)


# ================================================================ B
class _FakeTransport:
    """只记录写出的字节，不碰硬件。"""

    def __init__(self):
        self.chunks = []
        self.opened = 0
        self.closed = False
        self.fail_write = False

    def open(self):
        self.opened += 1
        self.closed = False
        return self

    def is_open(self):
        return not self.closed

    def write(self, data):
        if self.fail_write:
            raise RuntimeError("write boom")
        self.chunks.append((time.monotonic(), bytes(data)))
        return len(data)

    def read(self, n=256):
        return b""

    def close(self):
        self.closed = True

    def lines(self):
        out = []
        for _, raw in self.chunks:
            out.extend(x for x in raw.decode("utf-8", "replace").split("\n") if x.strip())
        return out


def _sink(**kw):
    tr = _FakeTransport()
    kw.setdefault("heartbeat_sec", 0.10)
    s = SerialHidSink("COM_TEST", 921600, transport=tr, log=lambda *_: None, **kw)
    return s, tr


class SerialSinkProtocolTest(unittest.TestCase):
    """B. 串口协议层（假串口）。"""

    def test_b1_key_down_up(self):
        s, tr = _sink()
        s.start()
        try:
            s.key_down("a")
            s.key_up("a")
            time.sleep(0.15)
        finally:
            s.close()
        lines = tr.lines()
        self.assertIn("KD a", lines)
        self.assertIn("KU a", lines)
        self.assertLess(lines.index("KD a"), lines.index("KU a"))

    def test_b2_key_aliases(self):
        self.assertEqual(normalize_key("Escape"), "esc")
        self.assertEqual(normalize_key("control"), "ctrl")
        self.assertEqual(normalize_key("PgUp"), "pageup")
        self.assertEqual(normalize_key("altgr"), "ralt")
        self.assertEqual(normalize_key("Return"), "enter")
        s, tr = _sink()
        s.start()
        try:
            s.key_down("left")
            s.key_down("alt")          # down + alt 组合
            s.key_up("alt")
            s.key_up("left")
            time.sleep(0.15)
        finally:
            s.close()
        lines = tr.lines()
        self.assertEqual([x for x in lines if x.startswith(("KD", "KU"))],
                         ["KD left", "KD alt", "KU alt", "KU left"],
                         "组合键必须按顺序原样下发")

    def test_b3_press_key_holds_then_releases(self):
        s, tr = _sink()
        s.start()
        try:
            s.press_key("q", 120)
            time.sleep(0.30)
        finally:
            s.close()
        kd = [t for t, raw in tr.chunks if raw == b"KD q\n"]
        ku = [t for t, raw in tr.chunks if raw == b"KU q\n"]
        self.assertTrue(kd and ku, tr.lines())
        self.assertGreaterEqual(ku[0] - kd[0], 0.10, "press_key 必须真的按住再松")

    def test_b4_release_all_and_close(self):
        s, tr = _sink()
        s.start()
        try:
            s.key_down("right")
            time.sleep(0.05)
            s.release_all_keys()
            time.sleep(0.10)
        finally:
            s.close()
        lines = tr.lines()
        self.assertIn("RA", lines)
        self.assertIn("RA", lines[lines.index("KD right"):], "全松必须在按下之后")
        self.assertEqual(s.stats()["held"], [])

    def test_b5_heartbeat_when_idle(self):
        s, tr = _sink(heartbeat_sec=0.08)
        s.start()
        try:
            time.sleep(0.45)
        finally:
            s.close()
        hb = [x for x in tr.lines() if x == "HB"]
        self.assertGreaterEqual(len(hb), 2, "空闲时必须持续补心跳，否则固件看门狗会全松")

    def test_b6_backlog_drops_and_releases(self):
        s, tr = _sink(queue_max=4, max_backlog_sec=0.0)
        s.start()
        try:
            for i in range(50):
                s.key_down(f"k{i % 3}")
            time.sleep(0.30)
        finally:
            s.close()
        self.assertGreater(s.dropped, 0, "积压必须被丢弃而不是无限排队")
        self.assertIn("RA", tr.lines(), "丢弃后必须补一次全松")

    def test_b7_mouse(self):
        s, tr = _sink()
        s.start()
        try:
            s.mouse_move(12, -7)
            s.mouse_button("left", True)
            s.mouse_button("left", False)
            s.mouse_wheel(1)
            time.sleep(0.15)
        finally:
            s.close()
        lines = tr.lines()
        self.assertIn("MM 12 -7", lines)
        self.assertIn("MB left", lines)
        self.assertIn("MU left", lines)
        self.assertIn("MW 1", lines)

    def test_b8_click_client_relative_mode(self):
        s, tr = _sink()
        s.start()
        try:
            s.click_client(680, 400)
            time.sleep(0.15)
        finally:
            s.close()
        lines = tr.lines()
        self.assertIn("MB left", lines)
        self.assertIn("MU left", lines)
        self.assertFalse(any(x.startswith("MX") for x in lines),
                         "相对鼠标固件不该收到 MX（那是绝对模式的指令）")
        self.assertTrue(s._warned_abs, "只提示一次'无法精确定位'")

    def test_b9_stats(self):
        s, tr = _sink()
        s.start()
        try:
            s.key_down("a")
            time.sleep(s.heartbeat_sec + 0.25)
            st = s.stats()
        finally:
            s.close()
        self.assertEqual(st["port"], "COM_TEST")
        self.assertEqual(st["baud"], 921600)
        self.assertGreater(st["sent"], 0)
        self.assertIn("a", st["held"])

    def test_b10_write_failure_triggers_reconnect_path(self):
        s, tr = _sink()
        s.start()
        try:
            time.sleep(0.15)
            tr.fail_write = True
            s.key_down("a")
            time.sleep(0.35)
            self.assertGreaterEqual(s.reconnects, 1, "写失败必须走重连/重开路径")
        finally:
            s.close()


# ================================================================ C
class BoundaryTest(unittest.TestCase):
    """C. 安全：串口 HID 仍属"外部硬件输出"，本机不得有任何合成输入。"""

    @staticmethod
    def _code_only(path: str) -> str:
        """抹掉注释与字符串字面量（docstring 里提到禁用 API 名不算使用）。"""
        import io
        import tokenize
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        out = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type in (tokenize.COMMENT, tokenize.STRING):
                    out.append(" " * len(tok.string))
                else:
                    out.append(tok.string)
        except (tokenize.TokenError, IndentationError):
            return src
        return "".join(out)

    def test_c1_no_local_injection_api(self):
        src = self._code_only(os.path.join(ROOT, "src", "net", "serial_hid.py"))
        for bad in ("SendInput", "PostMessage", "SetCursorPos", "keybd_event", "mouse_event"):
            self.assertNotIn(bad, src, f"serial_hid.py 不得使用 {bad}（只走串口）")

    def test_c2_run_grind_wires_serial_sink(self):
        src = _read(os.path.join(ROOT, "tools", "run_grind.py"))
        self.assertIn('choices=("", "local", "tcp", "serial")', src)
        self.assertIn("--serial-port", src)
        self.assertIn("--serial-baud", src)
        self.assertIn("SerialHidSink", src)
        # serial 与 tcp 一样跳过 UIPI 检查（键不经过本机窗口）
        self.assertIn('driver_kind not in ("interception", "tcp", "serial")', src)

    def test_c3_config_has_serial_section(self):
        import json
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fp:
            cfg = json.load(fp)
        self.assertIn("serial", cfg)
        self.assertEqual(cfg["serial"]["port"], "COM3")
        self.assertEqual(int(cfg["serial"]["baud"]), 921600)

    def test_c4_sync_whitelist_covers_firmware(self):
        src = _read(os.path.join(ROOT, "tools", "sync_github.py"))
        self.assertIn('"firmware"', src, "固件源码必须进仓库白名单")
        self.assertIn("firmware/esp32s3_hid/build/", src, "构建产物必须跳过")


if __name__ == "__main__":
    unittest.main(verbosity=2)

# ESP32-S3-N16R8：USB HID 键鼠转发桥（maple 双机脚本专用）

```
[控制机 run_grind] --USB-UART(CH343, COMx, 921600)--> [本板] --USB OTG HID--> [游戏机]
```

板子只做一件事：**把上位机的文本指令变成标准 USB HID 报告**。寻路、识别、状态机全部在
控制机（`tools/run_grind.py`）侧，固件保持"零业务逻辑"，换固件不影响 maple 主链路。

---

## 1. 硬件与接线

| 位置 | 用途 | 说明 |
| :--- | :--- | :--- |
| 板子右侧 **UART/COM**（CH343） | 接**控制机** | 实测 `USB-Enhanced-SERIAL CH343` = `COM3`；UART0，GPIO43/44，默认 921600 |
| 板子左侧 **USB/OTG** | 接**游戏机** | 只枚举 HID 键盘 + 鼠标；不枚举 CDC/MSC/JTAG |

> **打开串口时 DTR/RTS 必须保持释放**。ESP32-S3 开发板普遍用"两管自动复位"电路
> （RTS→EN、DTR→IO0），驱动若把这两根线拉成 asserted，芯片会被按在复位/下载模式里，
> 表现为"固件明明烧进去了，一插上就没反应"。`src/net/serial_hid.py` 已经把
> `fDtrControl`/`fRtsControl` 置为 disable；用别的串口工具时也要注意这一点。

## 2. 关键配置（已固化在 `sdkconfig.defaults`）

| 项 | 值 |
| :--- | :--- |
| 目标芯片 | `esp32s3` |
| Flash | **16MB**（`CONFIG_ESPTOOLPY_FLASHSIZE_16MB`） |
| PSRAM | **OPI / Octal 80MHz**（`CONFIG_SPIRAM_MODE_OCT`） |
| USB | `CONFIG_TINYUSB_HID_COUNT=1`（单接口 Report ID 1=键盘 / Report ID 2=鼠标，共走 EP `0x81`，`CONFIG_TINYUSB_MODE_SLAVE=y`）；**CDC / MSC / NET 全关** |
| 日志 | `LOG_DEFAULT_LEVEL_ERROR`（UART0 是指令通道，不能刷屏） |
| 主循环 | 1ms 节拍：先吃串口 → 再推 HID |

固件体积：`0x3e430` ≈ **254KB**（分区 1.5MB，余量 83%）。

## 3. 伪装身份（宏定义，改这里即可换设备）

在 `main/hid_dev.h`：

```c
#define HID_VID 0x046D                        // Logitech
#define HID_PID 0xC534                        // USB Receiver 键鼠套装
#define HID_MANUFACTURER "Logitech"
#define HID_PRODUCT      "USB Receiver"
#define HID_SERIAL       "9B41E72C04A2"
```

换其它免驱办公键鼠时的参考组合（注释里也写了）：

| 厂商 | VID / PID |
| :--- | :--- |
| Dell（KB216） | `0x413C / 0x2113` |
| Logitech（K120） | `0x046D / 0xC31C` |
| Lenovo（Calliope） | `0x17EF / 0x6089` |
| HP 有线办公键盘 | `0x03F0 / 0x2F4A` |

改完必须 **重新编译 + 烧录**；`tests/test_c299_serial_hid.py` 会守住"描述符里不得出现
Espressif / TinyUSB / ESP32 字样"。

## 4. 串口协议（ASCII 行，`\n` 结尾）

| 指令 | 作用 | 回包 |
| :--- | :--- | :--- |
| `HB` | 心跳（同时喂看门狗） | `PONG <ms>` |
| `KD <key>` | 按下 | — |
| `KU <key>` | 抬起 | — |
| `KP <key>` | 点按（同 tick 按下+抬起） | — |
| `RA` | 全部松开（键盘+鼠标） | — |
| `MM <dx> <dy>` | 鼠标相对移动（int，固件按 ±127 拆包） | — |
| `MX <x> <y>` | 鼠标绝对定位（0..32767，需 `HID_MOUSE_ABSOLUTE=1` 编译） | — |
| `MB <left\|right\|middle>` | 鼠标按下 | — |
| `MU <...>` | 鼠标抬起 | — |
| `MW <n>` | 滚轮 | — |
| `ST` | 统计 | `ST mounted=…held=…tx=…wdt=…bad=…cmd=…baud=…` |
| `DBG` | USB 端点诊断 | `DBG desc=… done=… fail=… proto=…` |
| `ID` | 身份 | `ID MAPLEHID 1.0 046D:C534 9B41E72C04A2` |
| `BAUD <rate>` | 改波特率（9600..3M） | `OK <rate>` |

键名口径与 `tools/host_agent.py` 的 `_KEY_TABLE` 一致：`a-z`、`0-9`、
`esc/enter/space/tab/backspace`、`shift/ctrl/alt`（+`l*/r*`）、方向键、`f1..f12`、
`insert/delete/home/end/pageup/pagedown`；别名 `escape/return/control/pgup/pgdn/del/ins/altgr/win` 也接受。

**安全**：超过 **1500ms** 没有收到任何合法指令 → 固件立刻 `release_all`（键盘清零、
鼠标按钮清零、位移清空），并只打一条 `wdt: no cmd for …` 错误日志。误码行只计数
（`ST bad=`）不执行，超长行整行丢弃。

## 5. 编译与烧录

```bat
cd firmware\esp32s3_hid

idf.cmd set-target esp32s3          :: 只需一次
idf.cmd build
idf.cmd -p COM3 -b 921600 flash
idf.cmd -p COM3 monitor             :: 可选；波特率 921600
```

`idf.cmd` 会自动找 ESP-IDF（`IDF_PATH`/`IDF_TOOLS_PATH`，否则回落 `C:\Espressif`，
版本目录通配），把 `idf-git` 与 `python_env` 补进 PATH，再调 `export.bat`。
脚本**故意纯 ASCII**：cmd.exe 按 OEM 代码页解析 `.cmd`，中文注释会把脚本打断（项目 C-54 的老坑）。

实测（本机 ESP-IDF v5.5.6 + esp_tinyusb 1.7.6）：

```
Successfully created esp32s3 image.
maple_hid_bridge.bin binary size 0x3e430 bytes. Smallest app partition is 0x177000 bytes.
Project build complete.
```

## 6. 验证：链路是否通、游戏机是否被识别成普通键鼠

### 6.1 只验板子（不需要游戏机、不需要游戏窗口）

```powershell
.venv\Scripts\python.exe tools\hid_serial_test.py --port COM3
.venv\Scripts\python.exe tools\hid_serial_test.py --port COM3 --keys --watchdog
```

成功的判据（本机实测输出）：

```
< ID MAPLEHID 1.0 413C:2113 7C92A4E108B5
< ST mounted=0 held=0 tx=0 wdt=0 bad=0 cmd=2 baud=921600
< PONG 114850
[ok] 结束后 held=0
< E (249285) hidbridge: wdt: no cmd for 1501ms, released all     ← 看门狗真的动手了
```

> 没插游戏机时 `mounted=0`、`tx=0` 是**正常**的：USB 没有 host，报告不会真正发出。

### 6.2 插到游戏机上

1. 板子 OTG 口插游戏机（或临时插本机 USB 口做验证），等 2~3 秒；
2. 游戏机 → 设备管理器 → **键盘**：应出现 `Dell KB216 Wired Keyboard`；
   **鼠标**：同名的 HID 兼容鼠标；**通用串行总线控制器** 下应能看到该设备的 VID/PID
   `VID_413C&PID_2113`，且**没有** COM 口、没有大容量存储设备；
3. 在游戏机记事本里跑：
   ```powershell
   # 控制机侧
   .venv\Scripts\python.exe tools\hid_serial_test.py --port COM3 --keys
   ```
   记事本里应出现 `a`、`q`（`down+alt` 只按下不产生字符，属正常）；
4. **看门狗实测**：`--watchdog` 会按下 `left` 然后停手 1.8s，
   `ST held=` 必须回到 0（游戏机侧不会出现"方向键卡住一直跑"）。

### 6.3 接进主链路

```powershell
# 游戏机跑 host_agent（帧源），控制机用串口 HID 输出
.venv\Scripts\python.exe tools\run_grind.py `
    --capture-source tcp --net-host <游戏机IP> --net-port 8765 --net-token <口令> `
    --input-sink serial --serial-port COM3 --serial-baud 921600 `
    --map 101000000 --seconds 120 --preview
```

日志里应出现：

```
[双机] 帧源=tcp 10.0.0.5:8765 首帧=1366x768 输出=serial
[输入] 串口 HID 桥 → COM3 @ 921600（游戏机侧应识别为普通键盘/鼠标；固件 firmware/esp32s3_hid）
[输入] driver=serial mode=serial-hid dry_run=False
```

## 7. 已知限制（写清楚，免得当成 bug）

1. **鼠标是相对位移**：`click_client(x, y)` 只能在光标当前位置点击，无法"精确点某个按钮"
   （死亡复活弹窗的"确定"）。需要精确定位时用 `HID_MOUSE_ABSOLUTE=1` 重编固件，
   并在 `SerialHidSink(absolute_click=True)` 下用 `MX`。
2. **UART0 同时是日志口**：日志已压到 ERROR 级；如果换成更吵的日志级别，指令流里会混进
   文本行（上位机解析器会忽略非指令行，但会浪费带宽）。
3. **只有 HID**：没有 CDC/MSC 是**故意**的（游戏机侧只应看到键鼠）。要调试请用板子右侧
   UART 口，别指望 OTG 口出现串口。
4. **波特率改了要两边一起改**：固件默认 921600；`BAUD` 指令改的是固件侧，
   上位机下次要按新速率打开（`--serial-baud`）。

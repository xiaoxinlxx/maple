// hid_dev.h —— USB HID 复合设备（6KRO 键盘 + 鼠标），只走标准 HID，不开 CDC/MSC
#pragma once

#include <stdbool.h>
#include <stdint.h>

// ============================================================================
//  伪装身份（宏定义，换设备只改这里）
//  默认：Logitech USB Receiver（0x046D:0xC534，真实世界即为单口键鼠套装接收器）
//  注：此前默认 0x413C:0x2113（Dell KB216 纯键盘）在从双接口切换为单接口 Report-ID
//      复合 HID 时易触发游戏机 Windows PnP 旧注册表缓存导致鼠标 COL02 不生效，故升级
//      为键鼠套装 VID/PID 与新序列号强制全新枚举。
//  其它常用免驱办公键鼠，供替换时参考：
//      Logitech 0x046D / 0xC534   （USB Receiver 键鼠套装）
//      Dell     0x413C / 0x2113   （KB216 有线键盘）
//      Logitech 0x046D / 0xC31C   （K120 有线键盘）
//      Lenovo   0x17EF / 0x6089   （Calliope USB 键盘）
//      HP       0x03F0 / 0x2F4A   （有线办公键盘）
// ============================================================================
#ifndef HID_VID
#define HID_VID 0x046D
#endif
#ifndef HID_PID
#define HID_PID 0xC534
#endif
#ifndef HID_BCD_DEVICE
#define HID_BCD_DEVICE 0x0200
#endif
#ifndef HID_MANUFACTURER
#define HID_MANUFACTURER "Logitech"
#endif
#ifndef HID_PRODUCT
#define HID_PRODUCT "USB Receiver"
#endif
#ifndef HID_SERIAL
#define HID_SERIAL "9B41E72C04A2"
#endif

// 鼠标模式：0 = 相对位移（默认，游戏不需要鼠标也能用）；1 = 绝对坐标（0..32767）
#ifndef HID_MOUSE_ABSOLUTE
#define HID_MOUSE_ABSOLUTE 0
#endif

// 单接口复合 HID（共走 Interface 0 / EP 0x81），用 Report ID 区分键盘与鼠标
#define HID_ITF_MAIN 0
#define HID_REPORT_ID_KB 1
#define HID_REPORT_ID_MS 2

void hid_dev_init(void);

// USB 是否已挂载（游戏机枚举成功）
bool hid_dev_ready(void);

// 键盘：usage 用 HID Usage ID（0x04=a ... 0x1D=z，0xE0..0xE7=修饰键）
void hid_key_down(uint8_t usage);
void hid_key_up(uint8_t usage);
bool hid_key_is_down(uint8_t usage);

// 鼠标
void hid_mouse_move(int dx, int dy);                     // 相对
void hid_mouse_absolute(uint16_t x, uint16_t y);         // 绝对（仅 HID_MOUSE_ABSOLUTE=1 时发送）
void hid_mouse_button(uint8_t mask, bool down);          // mask: 1=左 2=右 4=中
void hid_mouse_wheel(int steps);

// 全松（键盘 + 鼠标按钮 + 清累积位移）
void hid_release_all(void);

// 是否有键/按钮处于按下状态（看门狗用）
bool hid_any_held(void);
uint32_t hid_held_count(void);

// 把"脏"报告推给 USB（主循环 1ms 调用一次；USB 没就绪时保留待发状态）
void hid_dev_poll(void);

// 统计（可选，串口 `ST` / `DBG` 命令返回）
uint32_t hid_dev_tx_reports(void);
bool hid_dev_last_tx_ok(void);
void hid_dev_diag(uint32_t desc_req[2], uint32_t done[2], uint32_t fail[2], uint8_t proto[2]);

// hid_dev.c —— 自定义 USB 描述符 + HID 报告状态机
//
// 关键点：
//   * 设备描述符/字符串/配置全部自己给（esp_tinyusb 的 string_descriptor 数组里
//     第 0 项是 LANGID，其后的 1/2/3 才对应 iManufacturer/iProduct/iSerial）。
//   * 只声明 HID 类接口，不开 CDC/MSC/DFU，游戏机侧只会看到"键盘 + 鼠标"。
//   * 所有发送都走 `tud_hid_n_report()`；USB 未挂载或端点忙时置 dirty，由
//     `hid_dev_poll()` 每 1ms 重试 —— 松开键的包绝不能丢（否则会粘键）。
#include "hid_dev.h"

#include <string.h>

#include "esp_log.h"
#include "tinyusb.h"
#include "tusb.h"

static const char *TAG = "hid";

// ============================================================================
//  HID 报告描述符（单接口复合：Report ID 1 = 6KRO 键盘，Report ID 2 = 鼠标）
//  采用 TinyUSB 官方标准宏 + 共用已验证稳定的 EP 0x81，避免双接口 usbccgp/EP2 兼容问题
// ============================================================================
#if HID_MOUSE_ABSOLUTE
// 绝对鼠标报告描述符（Report ID 2：buttons + X(0..32767) + Y(0..32767) + wheel = 6B）
static const uint8_t hid_report_desc[] = {
    TUD_HID_REPORT_DESC_KEYBOARD(HID_REPORT_ID(HID_REPORT_ID_KB)),
    0x05, 0x01,        // Usage Page (Generic Desktop)
    0x09, 0x02,        // Usage (Mouse)
    0xA1, 0x01,        // Collection (Application)
    0x85, HID_REPORT_ID_MS, // Report ID (2)
    0x09, 0x01,        //   Usage (Pointer)
    0xA1, 0x00,        //   Collection (Physical)
    0x05, 0x09,        //     Usage Page (Buttons)
    0x19, 0x01,        //     Usage Minimum (1)
    0x29, 0x03,        //     Usage Maximum (3)
    0x15, 0x00,        //     Logical Minimum (0)
    0x25, 0x01,        //     Logical Maximum (1)
    0x95, 0x03,        //     Report Count (3)
    0x75, 0x01,        //     Report Size (1)
    0x81, 0x02,        //     Input (Data,Var,Abs)
    0x95, 0x01,        //     Report Count (1)
    0x75, 0x05,        //     Report Size (5)
    0x81, 0x01,        //     Input (Const)
    0x05, 0x01,        //     Usage Page (Generic Desktop)
    0x09, 0x30,        //     Usage (X)
    0x09, 0x31,        //     Usage (Y)
    0x16, 0x00, 0x00,  //     Logical Minimum (0)
    0x26, 0xFF, 0x7F,  //     Logical Maximum (32767)
    0x75, 0x10,        //     Report Size (16)
    0x95, 0x02,        //     Report Count (2)
    0x81, 0x02,        //     Input (Data,Var,Abs)
    0x09, 0x38,        //     Usage (Wheel)
    0x15, 0x81,        //     Logical Minimum (-127)
    0x25, 0x7F,        //     Logical Maximum (127)
    0x75, 0x08,        //     Report Size (8)
    0x95, 0x01,        //     Report Count (1)
    0x81, 0x06,        //     Input (Data,Var,Rel)
    0xC0, 0xC0,        //   End Collection / End Collection
};
#define MS_REPORT_LEN 6
#else
static const uint8_t hid_report_desc[] = {
    TUD_HID_REPORT_DESC_KEYBOARD(HID_REPORT_ID(HID_REPORT_ID_KB)),
    TUD_HID_REPORT_DESC_MOUSE(HID_REPORT_ID(HID_REPORT_ID_MS)),
};
#define MS_REPORT_LEN 5
#endif
#define HID_EP_PACKET_SIZE 16

// ============================================================================
//  设备 / 配置 / 字符串描述符
// ============================================================================
static const tusb_desc_device_t desc_device = {
    .bLength = sizeof(tusb_desc_device_t),
    .bDescriptorType = TUSB_DESC_DEVICE,
    .bcdUSB = 0x0200,
    .bDeviceClass = 0x00,               // 复合设备：类在接口上声明
    .bDeviceSubClass = 0x00,
    .bDeviceProtocol = 0x00,
    .bMaxPacketSize0 = CFG_TUD_ENDPOINT0_SIZE,
    .idVendor = HID_VID,
    .idProduct = HID_PID,
    .bcdDevice = HID_BCD_DEVICE,
    .iManufacturer = 0x01,
    .iProduct = 0x02,
    .iSerialNumber = 0x03,
    .bNumConfigurations = 0x01,
};

// 配置描述符总长 = 9 + (接口 9 + HID 9 + 端点 7) = 34
#define HID_CFG_TOTAL_LEN 34

static const uint8_t desc_configuration[HID_CFG_TOTAL_LEN] = {
    // ---- Configuration ----
    0x09, 0x02, 0x22, 0x00,             // bLength, CONFIG, wTotalLength=34
    0x01,                               // bNumInterfaces = 1
    0x01,                               // bConfigurationValue
    0x00,                               // iConfiguration（无字符串）
    0xA0,                               // bmAttributes = bus powered + remote wakeup（防止笔记本 USB 选择性挂起后叫不醒）
    0x32,                               // bMaxPower = 100mA

    // ---- Interface 0: 单接口复合 HID（Report ID 1=键盘, Report ID 2=鼠标）----
    0x09, 0x04, 0x00, 0x00, 0x01,       // bLength/type/ifnum 0/alt 0/1 EP
    0x03, 0x00, 0x00,                   // HID / no subclass / none protocol
    0x00,                               // iInterface
    // ---- HID descriptor ----
    0x09, 0x21, 0x11, 0x01, 0x00,       // bcdHID 1.11, country 0
    0x01, 0x22,                         // 1 个报告描述符（type 0x22）
    (uint8_t)(sizeof(hid_report_desc) & 0xFF),
    (uint8_t)((sizeof(hid_report_desc) >> 8) & 0xFF),
    // ---- Endpoint IN (EP1 IN, interrupt, 16B, 1ms) ----
    0x07, 0x05, 0x81, 0x03, HID_EP_PACKET_SIZE, 0x00, 0x01,
};

// 注意：索引 0 是 LANGID（esp_tinyusb 会把前两个字节原样放进字符串描述符）
static const char *desc_strings[] = {
    "\x09\x04",                  // 0: LANGID = 0x0409 (en-US)
    HID_MANUFACTURER,            // 1: iManufacturer
    HID_PRODUCT,                 // 2: iProduct
    HID_SERIAL,                  // 3: iSerialNumber
};

// ============================================================================
//  设备状态
// ============================================================================
#define HID_MAX_USAGE 256
#define HID_MOD_MIN 0xE0
#define HID_MOD_MAX 0xE7

static uint8_t s_mods;                       // 修饰键位图（bit0 = 左 Ctrl）
static uint8_t s_held[HID_MAX_USAGE / 8];    // 普通键位图
static uint32_t s_held_count;
static uint8_t s_buttons;                    // 鼠标按钮位图
static int s_dx, s_dy, s_wheel;              // 待发位移/滚轮
#if HID_MOUSE_ABSOLUTE
static uint16_t s_abs_x, s_abs_y;            // 绝对坐标（仅绝对模式使用）
#endif
static bool s_kb_dirty, s_ms_dirty;
static uint32_t s_tx_reports;
static bool s_last_tx_ok = true;
static volatile bool s_mounted;
static volatile bool s_suspended;
static volatile bool s_remote_wakeup_en;
static uint32_t s_desc_req[2];
static uint32_t s_xfer_done[2];
static uint32_t s_xfer_fail[2];
static uint8_t s_proto_mode[2] = {1, 1};

// ============================================================================
//  发送
// ============================================================================
static void kb_flush(void) {
    uint8_t rep[8] = {s_mods, 0, 0, 0, 0, 0, 0, 0};
    int slot = 2;
    uint32_t n = 0;
    for (int u = 0; u < HID_MAX_USAGE && slot < 8; u++) {
        if (u >= HID_MOD_MIN && u <= HID_MOD_MAX) {
            continue;
        }
        if (s_held[u >> 3] & (1u << (u & 7))) {
            n++;
            if (slot < 8) {
                rep[slot++] = (uint8_t)u;
            }
        }
    }
    if (n > 6) {
        // 超过 6 键：按启动协议报 ErrorRollOver，避免主机拿到自相矛盾的槽位
        memset(&rep[2], 0x01, 6);
    }
    if (tud_hid_n_report(HID_ITF_MAIN, HID_REPORT_ID_KB, rep, sizeof(rep))) {
        s_kb_dirty = false;
        s_tx_reports++;
        s_last_tx_ok = true;
    } else {
        s_last_tx_ok = false;
    }
}

static void ms_flush(void) {
#if HID_MOUSE_ABSOLUTE
    uint8_t rep[MS_REPORT_LEN];
    rep[0] = s_buttons;
    rep[1] = (uint8_t)(s_abs_x & 0xFF);
    rep[2] = (uint8_t)((s_abs_x >> 8) & 0xFF);
    rep[3] = (uint8_t)(s_abs_y & 0xFF);
    rep[4] = (uint8_t)((s_abs_y >> 8) & 0xFF);
    rep[5] = (uint8_t)(int8_t)(s_wheel > 127 ? 127 : (s_wheel < -127 ? -127 : s_wheel));
    if (tud_hid_n_report(HID_ITF_MAIN, HID_REPORT_ID_MS, rep, sizeof(rep))) {
        s_ms_dirty = false;
        s_tx_reports++;
        s_last_tx_ok = true;
    } else {
        s_last_tx_ok = false;
    }
#else
    // 相对位移：一次最多 ±127，超出就拆成多包（Report ID 2，5 字节负载：buttons/dx/dy/wheel/pan）
    int dx = s_dx;
    int dy = s_dy;
    dx = dx > 127 ? 127 : (dx < -127 ? -127 : dx);
    dy = dy > 127 ? 127 : (dy < -127 ? -127 : dy);
    int wh = s_wheel;
    wh = wh > 127 ? 127 : (wh < -127 ? -127 : wh);
    if (dx == 0 && dy == 0 && wh == 0 && s_buttons == 0 && !s_ms_dirty) {
        return;
    }
    if (tud_hid_n_mouse_report(HID_ITF_MAIN, HID_REPORT_ID_MS,
                               (uint8_t)s_buttons, (int8_t)dx, (int8_t)dy,
                               (int8_t)wh, 0)) {
        s_dx -= dx;
        s_dy -= dy;
        s_wheel -= wh;
        s_ms_dirty = (s_dx != 0 || s_dy != 0 || s_wheel != 0);
        s_tx_reports++;
        s_last_tx_ok = true;
    } else {
        s_last_tx_ok = false;
    }
#endif
}

void hid_dev_poll(void) {
    bool want = s_kb_dirty || s_ms_dirty || s_dx || s_dy || s_wheel;
    if (s_suspended) {
        if (want && s_remote_wakeup_en) {
            tud_remote_wakeup();
        }
        return;
    }
    if (!s_mounted) {
        return;
    }
    if (s_kb_dirty) {
        kb_flush();
        if (!tud_hid_n_ready(HID_ITF_MAIN)) {
            return;
        }
    }
    if ((s_ms_dirty || s_dx || s_dy || s_wheel) && tud_hid_n_ready(HID_ITF_MAIN)) {
        ms_flush();
    }
}

// ============================================================================
//  TinyUSB HID 类回调（自定义配置描述符时必须自己给报告描述符）
// ============================================================================
uint8_t const *tud_hid_descriptor_report_cb(uint8_t instance) {
    if (instance < 2) {
        s_desc_req[instance]++;
    }
    return hid_report_desc;
}

void tud_hid_set_protocol_cb(uint8_t instance, uint8_t protocol) {
    if (instance < 2) {
        s_proto_mode[instance] = protocol;
    }
}

void tud_hid_report_complete_cb(uint8_t instance, uint8_t const *report, uint16_t len) {
    (void)report;
    (void)len;
    if (instance < 2) {
        s_xfer_done[instance]++;
    }
}

void tud_hid_report_failed_cb(uint8_t instance, hid_report_type_t report_type,
                              uint8_t const *report, uint16_t xferred_bytes) {
    (void)report_type;
    (void)report;
    (void)xferred_bytes;
    if (instance < 2) {
        s_xfer_fail[instance]++;
    }
}

uint16_t tud_hid_get_report_cb(uint8_t instance, uint8_t report_id,
                               hid_report_type_t report_type, uint8_t *buffer,
                               uint16_t reqlen) {
    (void)report_id;
    (void)report_type;
    if (buffer != NULL) {
        memset(buffer, 0, reqlen);
    }
    return reqlen;
}

void tud_hid_set_report_cb(uint8_t instance, uint8_t report_id,
                           hid_report_type_t report_type, uint8_t const *buffer,
                           uint16_t bufsize) {
    // 主机发来的 LED 状态（CapsLock 等）这里不处理：键盘是可编程转发器，
    // 不维护本地 LED 状态；只要不 ACK 失败即可。
    (void)instance;
    (void)report_id;
    (void)report_type;
    (void)buffer;
    (void)bufsize;
}

// ============================================================================
//  对外接口
// ============================================================================
void hid_key_down(uint8_t usage) {
    if (usage >= HID_MOD_MIN && usage <= HID_MOD_MAX) {
        uint8_t bit = (uint8_t)(1u << (usage - HID_MOD_MIN));
        if (!(s_mods & bit)) {
            s_mods |= bit;
            s_kb_dirty = true;
        }
        return;
    }
    uint8_t mask = (uint8_t)(1u << (usage & 7));
    if (!(s_held[usage >> 3] & mask)) {
        s_held[usage >> 3] |= mask;
        s_held_count++;
        s_kb_dirty = true;
    }
}

void hid_key_up(uint8_t usage) {
    if (usage >= HID_MOD_MIN && usage <= HID_MOD_MAX) {
        uint8_t bit = (uint8_t)(1u << (usage - HID_MOD_MIN));
        if (s_mods & bit) {
            s_mods &= (uint8_t)~bit;
            s_kb_dirty = true;
        }
        return;
    }
    uint8_t mask = (uint8_t)(1u << (usage & 7));
    if (s_held[usage >> 3] & mask) {
        s_held[usage >> 3] &= (uint8_t)~mask;
        if (s_held_count) {
            s_held_count--;
        }
        s_kb_dirty = true;
    }
}

bool hid_key_is_down(uint8_t usage) {
    if (usage >= HID_MOD_MIN && usage <= HID_MOD_MAX) {
        return (s_mods & (1u << (usage - HID_MOD_MIN))) != 0;
    }
    return (s_held[usage >> 3] & (1u << (usage & 7))) != 0;
}

void hid_mouse_move(int dx, int dy) {
    if (!dx && !dy) {
        return;
    }
    int nx = s_dx + dx;
    int ny = s_dy + dy;
    // 夹一下，避免 USB 断链时无限累积
    s_dx = nx > 4096 ? 4096 : (nx < -4096 ? -4096 : nx);
    s_dy = ny > 4096 ? 4096 : (ny < -4096 ? -4096 : ny);
    s_ms_dirty = true;
}

void hid_mouse_absolute(uint16_t x, uint16_t y) {
#if HID_MOUSE_ABSOLUTE
    s_abs_x = x > 32767 ? 32767 : x;
    s_abs_y = y > 32767 ? 32767 : y;
    s_ms_dirty = true;
#else
    (void)x;
    (void)y;
#endif
}

void hid_mouse_button(uint8_t mask, bool down) {
    uint8_t next = down ? (uint8_t)(s_buttons | (mask & 0x07))
                        : (uint8_t)(s_buttons & ~(mask & 0x07));
    if (next != s_buttons) {
        s_buttons = next;
        s_ms_dirty = true;
    }
}

void hid_mouse_wheel(int steps) {
    if (!steps) {
        return;
    }
    int nv = s_wheel + steps;
    s_wheel = nv > 1024 ? 1024 : (nv < -1024 ? -1024 : nv);
    s_ms_dirty = true;
}

void hid_release_all(void) {
    bool was = s_mods || s_held_count || s_buttons || s_dx || s_dy || s_wheel;
    memset(s_held, 0, sizeof(s_held));
    s_held_count = 0;
    s_mods = 0;
    s_buttons = 0;
    s_dx = s_dy = s_wheel = 0;
    if (was) {
        s_kb_dirty = true;
        s_ms_dirty = true;
    }
}

bool hid_any_held(void) {
    return s_mods != 0 || s_held_count != 0 || s_buttons != 0;
}

uint32_t hid_held_count(void) { return s_held_count + (s_mods ? 1 : 0); }

uint32_t hid_dev_tx_reports(void) { return s_tx_reports; }
bool hid_dev_last_tx_ok(void) { return s_last_tx_ok; }
bool hid_dev_ready(void) { return s_mounted; }
void hid_dev_diag(uint32_t desc_req[2], uint32_t done[2], uint32_t fail[2], uint8_t proto[2]) {
    for (int i = 0; i < 2; i++) {
        desc_req[i] = s_desc_req[i];
        done[i] = s_xfer_done[i];
        fail[i] = s_xfer_fail[i];
        proto[i] = s_proto_mode[i];
    }
}

// ============================================================================
//  TinyUSB 回调
// ============================================================================
void tud_mount_cb(void) {
    s_mounted = true;
    s_suspended = false;
    // 重新枚举后主机侧是干净状态，本地也全松，避免"以为是按着的"
    hid_release_all();
}

void tud_umount_cb(void) {
    s_mounted = false;
    s_suspended = false;
    hid_release_all();
}

void tud_suspend_cb(bool remote_wakeup_en) {
    s_suspended = true;
    s_remote_wakeup_en = remote_wakeup_en;
    hid_release_all();
}

void tud_resume_cb(void) {
    s_suspended = false;
    s_mounted = true;
}

void hid_dev_init(void) {
    const tinyusb_config_t cfg = {
        .device_descriptor = &desc_device,
        .string_descriptor = desc_strings,
        .string_descriptor_count = (int)(sizeof(desc_strings) / sizeof(desc_strings[0])),
        .external_phy = false,
        .configuration_descriptor = desc_configuration,
    };
    esp_err_t err = tinyusb_driver_install(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "tinyusb_driver_install failed: %d", (int)err);
    }
}

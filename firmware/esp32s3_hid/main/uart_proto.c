// uart_proto.c —— 行协议解析（ASCII，`\n` 结尾）
//
// 设计取舍：
//   * 行文本而不是二进制帧：所有者用任意串口终端就能手测（`HB`/`KD q`），
//     921600 下一行 8~16 字节 ≈ 0.1~0.2ms，远低于控制环 25ms 预算。
//   * 不做回显/逐条 ACK：ACK 只会占用同一条 UART 并抬高时延；只有需要
//     确认的指令（HB/ID/ST/BAUD）才回一行。
//   * 解析失败只计数不打印：UART0 同时是日志口，刷屏会污染指令流。
#include "uart_proto.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "hid_dev.h"
#include "keymap.h"

#define UART_PORT UART_NUM_0
#define UART_TX_PIN 43          // ESP32-S3 默认 U0TXD（接板载 CH343 的 RX）
#define UART_RX_PIN 44          // ESP32-S3 默认 U0RXD（接板载 CH343 的 TX）
#define UART_LINE_MAX 64

static const char *TAG = "uart";

static char s_line[UART_LINE_MAX];
static size_t s_len;
static uint32_t s_last_cmd_ms;
static bool s_have_cmd;
static uint32_t s_bad_lines;
static uint32_t s_cmds;
static uint32_t s_wdt_fires;
static int s_baud = HID_UART_BAUD;

// ---------------------------------------------------------------------------
//  小工具
// ---------------------------------------------------------------------------
static void reply(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

static void reply(const char *fmt, ...) {
    char buf[96];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) {
        if (n > (int)sizeof(buf) - 1) {
            n = (int)sizeof(buf) - 1;
        }
        uart_write_bytes(UART_PORT, buf, (size_t)n);
    }
}

static uint32_t now_ms(void) {
    return (uint32_t)(esp_timer_get_time() / 1000);
}

static int parse_int(const char *s, int *out) {
    if (s == NULL || *s == '\0') {
        return 0;
    }
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s) {
        return 0;
    }
    while (*end && isspace((unsigned char)*end)) {
        end++;
    }
    if (*end != '\0') {
        return 0;
    }
    *out = (int)v;
    return 1;
}

// "left"/"right"/"middle"/"1"/"2"/"3" → 按钮掩码；0 表示不认识
static uint8_t button_mask(const char *name) {
    if (name == NULL) {
        return 0;
    }
    if (strcmp(name, "left") == 0 || strcmp(name, "l") == 0 || strcmp(name, "1") == 0) {
        return 0x01;
    }
    if (strcmp(name, "right") == 0 || strcmp(name, "r") == 0 || strcmp(name, "2") == 0) {
        return 0x02;
    }
    if (strcmp(name, "middle") == 0 || strcmp(name, "mid") == 0 || strcmp(name, "3") == 0) {
        return 0x04;
    }
    return 0;
}

// ---------------------------------------------------------------------------
//  指令分发
// ---------------------------------------------------------------------------
static void handle_line(char *line) {
    // 去首尾空白（串口终端常带 \r 或空格）
    while (*line && isspace((unsigned char)*line)) {
        line++;
    }
    size_t n = strlen(line);
    while (n && isspace((unsigned char)line[n - 1])) {
        line[--n] = '\0';
    }
    if (n == 0 || line[0] == '#') {
        return;
    }

    char *cmd = line;
    char *arg1 = NULL;
    char *arg2 = NULL;
    char *sp = strchr(line, ' ');
    if (sp != NULL) {
        *sp = '\0';
        arg1 = sp + 1;
        while (*arg1 == ' ') {
            arg1++;
        }
        char *sp2 = strchr(arg1, ' ');
        if (sp2 != NULL) {
            *sp2 = '\0';
            arg2 = sp2 + 1;
            while (*arg2 == ' ') {
                arg2++;
            }
        }
    }

    for (char *p = cmd; *p; p++) {
        *p = (char)toupper((unsigned char)*p);
    }

    bool ok = true;
    if (strcmp(cmd, "HB") == 0) {
        reply("PONG %u\n", (unsigned)now_ms());
    } else if (strcmp(cmd, "KD") == 0) {
        uint8_t u = arg1 ? keymap_lookup(arg1) : 0;
        if (u) {
            hid_key_down(u);
        } else {
            ok = false;
        }
    } else if (strcmp(cmd, "KU") == 0) {
        uint8_t u = arg1 ? keymap_lookup(arg1) : 0;
        if (u) {
            hid_key_up(u);
        } else {
            ok = false;
        }
    } else if (strcmp(cmd, "KP") == 0) {
        // KP <key> —— 点按（同一 tick 内按下+抬起；精确时长仍应发 KD/KU）
        uint8_t u = arg1 ? keymap_lookup(arg1) : 0;
        if (u) {
            hid_key_down(u);
            hid_key_up(u);
        } else {
            ok = false;
        }
    } else if (strcmp(cmd, "RA") == 0) {
        hid_release_all();
    } else if (strcmp(cmd, "MM") == 0) {
        int dx = 0, dy = 0;
        if (!parse_int(arg1, &dx) || !parse_int(arg2, &dy)) {
            ok = false;
        } else {
            hid_mouse_move(dx, dy);
        }
    } else if (strcmp(cmd, "MX") == 0) {
        int x = 0, y = 0;
        if (!parse_int(arg1, &x) || !parse_int(arg2, &y)) {
            ok = false;
        } else {
            hid_mouse_absolute((uint16_t)x, (uint16_t)y);
        }
    } else if (strcmp(cmd, "MB") == 0 || strcmp(cmd, "MU") == 0) {
        uint8_t mask = button_mask(arg1);
        if (!mask) {
            ok = false;
        } else {
            hid_mouse_button(mask, cmd[1] == 'B');
        }
    } else if (strcmp(cmd, "MW") == 0) {
        int steps = 0;
        if (!parse_int(arg1, &steps)) {
            ok = false;
        } else {
            hid_mouse_wheel(steps);
        }
    } else if (strcmp(cmd, "ST") == 0) {
        reply("ST mounted=%d held=%u tx=%u wdt=%u bad=%u cmd=%u baud=%d\n",
              hid_dev_ready() ? 1 : 0, (unsigned)hid_held_count(),
              (unsigned)hid_dev_tx_reports(), (unsigned)s_wdt_fires,
              (unsigned)s_bad_lines, (unsigned)s_cmds, s_baud);
    } else if (strcmp(cmd, "DBG") == 0) {
        uint32_t dq[2], dn[2], fl[2];
        uint8_t pr[2];
        hid_dev_diag(dq, dn, fl, pr);
        reply("DBG desc=%u,%u done=%u,%u fail=%u,%u proto=%u,%u\n",
              (unsigned)dq[0], (unsigned)dq[1],
              (unsigned)dn[0], (unsigned)dn[1],
              (unsigned)fl[0], (unsigned)fl[1],
              (unsigned)pr[0], (unsigned)pr[1]);
    } else if (strcmp(cmd, "ID") == 0) {
        reply("ID MAPLEHID 1.0 %04X:%04X %s\n", HID_VID, HID_PID, HID_SERIAL);
    } else if (strcmp(cmd, "BAUD") == 0) {
        int rate = 0;
        if (!parse_int(arg1, &rate) || rate < 9600 || rate > 3000000) {
            ok = false;
        } else {
            s_baud = rate;
            uart_set_baudrate(UART_PORT, rate);
            reply("OK %d\n", rate);
        }
    } else {
        ok = false;                   // 未知指令：只计数，不回包（不污染指令流）
    }

    if (ok) {
        s_cmds++;
        s_last_cmd_ms = now_ms();
        s_have_cmd = true;
    } else {
        s_bad_lines++;
    }
}

// ---------------------------------------------------------------------------
//  对外接口
// ---------------------------------------------------------------------------
void uart_proto_init(int baud) {
    s_baud = baud > 0 ? baud : HID_UART_BAUD;
    uart_config_t cfg = {
        .baud_rate = s_baud,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    esp_err_t err = uart_driver_install(UART_PORT, 2048, 0, 0, NULL, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "uart_driver_install: %d", (int)err);
    }
    uart_param_config(UART_PORT, &cfg);
    uart_set_pin(UART_PORT, UART_TX_PIN, UART_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    uart_flush_input(UART_PORT);
    s_last_cmd_ms = now_ms();
    s_len = 0;
    ESP_LOGI(TAG, "uart ready @%d", s_baud);
}

void uart_proto_poll(void) {
    uint8_t buf[64];
    while (true) {
        int n = uart_read_bytes(UART_PORT, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        for (int i = 0; i < n; i++) {
            char c = (char)buf[i];
            if (c == '\n' || c == '\r') {
                if (s_len > 0) {
                    s_line[s_len] = '\0';
                    handle_line(s_line);
                    s_len = 0;
                }
                continue;
            }
            if (s_len < UART_LINE_MAX - 1) {
                s_line[s_len++] = c;
            } else {
                // 超长行：整行丢弃并计数（绝不把半截指令当合法指令执行）
                s_len = 0;
                s_bad_lines++;
            }
        }
    }
}

uint32_t uart_proto_last_cmd_ms(void) { return s_last_cmd_ms; }
bool uart_proto_have_cmd(void) { return s_have_cmd; }
uint32_t uart_proto_bad_lines(void) { return s_bad_lines; }
uint32_t uart_proto_cmds(void) { return s_cmds; }
int uart_proto_baud(void) { return s_baud; }

void uart_proto_note_wdt(void) { s_wdt_fires++; }
uint32_t uart_proto_wdt_fires(void) { return s_wdt_fires; }

void uart_proto_emergency_release(void) {
    hid_release_all();
    // 立刻推两帧（键盘 + 鼠标全零），不等主循环下一次 poll
    hid_dev_poll();
    hid_dev_poll();
}

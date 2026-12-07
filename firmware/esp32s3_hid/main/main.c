// main.c —— ESP32-S3-N16R8：UART → USB HID 键鼠转发桥
//
//   [控制机] --UART0(921600, CH343/COMx)--> [本板] --USB OTG HID--> [游戏机]
//
// 只做一件事：把上位机的指令变成标准 HID 报告。所有业务逻辑（寻路/识别/状态机）
// 都在控制机侧，板子保持"零逻辑"，这样换固件不会影响 maple 主链路。
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "hid_dev.h"
#include "uart_proto.h"

static const char *TAG = "hidbridge";

// 看门狗：这么久没收到任何合法指令 → 全松（宁可漏一次移动，也不能粘键）
#define WDT_MS HID_WDT_MS

// 主机来一条指令就置位；用于"没接主机时不要刷日志"
static bool s_link_seen;

void app_main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    hid_dev_init();
    uart_proto_init(HID_UART_BAUD);

    // 单行横幅：主机侧的解析器会忽略一切非指令行，这里只为人眼服务。
    printf("\nMAPLEHID 1.0 %04X:%04X uart=%d\n", HID_VID, HID_PID, uart_proto_baud());

    uint32_t last_cmd = uart_proto_last_cmd_ms();
    bool wdt_armed = false;
    uint32_t wdt_log_at = 0;

    while (true) {
        // 1) 先吃掉串口指令（决定本 tick 的 HID 状态）
        uart_proto_poll();
        // 2) 再把状态推给 USB（未挂载时保留 dirty，挂载后立刻补发）
        hid_dev_poll();

        const uint32_t now = (uint32_t)(esp_timer_get_time() / 1000);
        const uint32_t cmd_ms = uart_proto_last_cmd_ms();
        if (cmd_ms != last_cmd) {
            last_cmd = cmd_ms;
            wdt_armed = true;
            s_link_seen = true;
        }
        if (!s_link_seen && uart_proto_have_cmd()) {
            s_link_seen = true;
            wdt_armed = true;
        }

        // 3) 看门狗：超时 → 全松（只打一条日志，且 5s 内不重复打）
        if (wdt_armed && (now - last_cmd) > (uint32_t)WDT_MS) {
            const bool held = hid_any_held();
            uart_proto_emergency_release();
            uart_proto_note_wdt();
            wdt_armed = false;
            if (held && (now - wdt_log_at) > 5000u) {
                wdt_log_at = now;
                ESP_LOGE(TAG, "wdt: no cmd for %ums, released all", (unsigned)(now - last_cmd));
            }
        }

        // 1ms 节拍：把"指令 → HID 报告"的固件侧延迟压到 ≤1ms
        vTaskDelay(pdMS_TO_TICKS(1));
    }
}

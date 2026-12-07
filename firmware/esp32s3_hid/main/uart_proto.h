// uart_proto.h —— UART0 指令协议（行文本，最快 921600）
#pragma once

#include <stdbool.h>
#include <stdint.h>

// 心跳/看门狗：超过这么久没收到任何合法指令 → 全松
#ifndef HID_WDT_MS
#define HID_WDT_MS 1500
#endif
// 默认波特率（主机可用 BAUD 指令改）
#ifndef HID_UART_BAUD
#define HID_UART_BAUD 921600
#endif

void uart_proto_init(int baud);

// 非阻塞：把 UART 里已到达的字节全部解析掉（主循环每 1ms 调一次）
void uart_proto_poll(void);

// 最近一次合法指令的毫秒时间戳（esp_timer 口径），未收到过返回 0
uint32_t uart_proto_last_cmd_ms(void);
bool uart_proto_have_cmd(void);

// 统计
uint32_t uart_proto_bad_lines(void);
uint32_t uart_proto_cmds(void);
int uart_proto_baud(void);

// 主动全松（看门狗用；同时清固件侧的按键状态）
void uart_proto_emergency_release(void);

// 看门狗计数（`ST` 里回显，便于上位机判断链路是否抖）
void uart_proto_note_wdt(void);
uint32_t uart_proto_wdt_fires(void);

// keymap.h —— 逻辑键名 → HID Usage ID（与 maple 仓库 host_agent 的键名保持一致）
#pragma once

#include <stdint.h>

// 返回 0 表示不认识这个键名
uint8_t keymap_lookup(const char *name);

// 常用键（给内部/自检用；值都是 HID Usage ID）
#define KEY_LEFT 0x50
#define KEY_RIGHT 0x4F
#define KEY_UP 0x52
#define KEY_DOWN 0x51
#define KEY_ALT 0xE2
#define KEY_CTRL 0xE0
#define KEY_SHIFT 0xE1
#define KEY_SPACE 0x2C
#define KEY_ENTER 0x28
#define KEY_ESC 0x29

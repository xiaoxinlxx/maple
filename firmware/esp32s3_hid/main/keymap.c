// keymap.c —— 逻辑键名 → HID Usage ID
//
// 键名口径与 maple 仓库 `tools/host_agent.py` 的 `_KEY_TABLE` 对齐：
//   字母 a-z、数字 0-9、esc/enter/space/tab/backspace、shift/ctrl/alt、
//   方向键、f1..f12、insert/delete/home/end/pageup/pagedown。
// 另外接受一批别名（return/escape/pgup/pgdn/del/ins/control/win 等），
// 避免上位机换一套写法就"键名不认识"。
#include "keymap.h"

#include <ctype.h>
#include <string.h>

typedef struct {
    const char *name;
    uint8_t usage;
} key_entry_t;

// 修饰键
static const key_entry_t k_mods[] = {
    {"ctrl", 0xE0}, {"control", 0xE0}, {"lctrl", 0xE0}, {"leftctrl", 0xE0},
    {"rctrl", 0xE4}, {"rightctrl", 0xE4},
    {"shift", 0xE1}, {"lshift", 0xE1}, {"leftshift", 0xE1},
    {"rshift", 0xE5}, {"rightshift", 0xE5},
    {"alt", 0xE2}, {"lalt", 0xE2}, {"leftalt", 0xE2},
    {"ralt", 0xE6}, {"rightalt", 0xE6}, {"altgr", 0xE6},
    {"win", 0xE3}, {"gui", 0xE3}, {"lwin", 0xE3}, {"lgui", 0xE3},
    {"rwin", 0xE7}, {"rgui", 0xE7},
};

// 功能键 / 特殊键
static const key_entry_t k_special[] = {
    {"esc", 0x29}, {"escape", 0x29},
    {"enter", 0x28}, {"return", 0x28},
    {"space", 0x2C}, {"spacebar", 0x2C},
    {"tab", 0x2B}, {"backspace", 0x2A}, {"bksp", 0x2A},
    {"capslock", 0x39}, {"caps", 0x39},
    {"up", 0x52}, {"down", 0x51}, {"left", 0x50}, {"right", 0x4F},
    {"insert", 0x49}, {"ins", 0x49},
    {"delete", 0x4C}, {"del", 0x4C},
    {"home", 0x4A}, {"end", 0x4D},
    {"pageup", 0x4B}, {"pgup", 0x4B},
    {"pagedown", 0x4E}, {"pgdn", 0x4E},
    {"printscreen", 0x46}, {"prtsc", 0x46},
    {"scrolllock", 0x47}, {"pause", 0x48},
    {"menu", 0x65}, {"apps", 0x65},
    {"numlock", 0x53},
    {"minus", 0x2D}, {"equal", 0x2E},
    {"comma", 0x36}, {"period", 0x37}, {"slash", 0x38},
    {"semicolon", 0x33}, {"quote", 0x34},
    {"backslash", 0x31}, {"grave", 0x35},
    {"f1", 0x3A}, {"f2", 0x3B}, {"f3", 0x3C}, {"f4", 0x3D},
    {"f5", 0x3E}, {"f6", 0x3F}, {"f7", 0x40}, {"f8", 0x41},
    {"f9", 0x42}, {"f10", 0x43}, {"f11", 0x44}, {"f12", 0x45},
};

static int eq_ci(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return 0;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

uint8_t keymap_lookup(const char *name) {
    if (name == NULL || name[0] == '\0') {
        return 0;
    }
    for (size_t i = 0; i < sizeof(k_mods) / sizeof(k_mods[0]); i++) {
        if (eq_ci(name, k_mods[i].name)) {
            return k_mods[i].usage;
        }
    }
    for (size_t i = 0; i < sizeof(k_special) / sizeof(k_special[0]); i++) {
        if (eq_ci(name, k_special[i].name)) {
            return k_special[i].usage;
        }
    }
    if (name[1] == '\0') {
        char c = (char)tolower((unsigned char)name[0]);
        if (c >= 'a' && c <= 'z') {
            return (uint8_t)(0x04 + (c - 'a'));      // a=0x04 ... z=0x1D
        }
        if (c >= '1' && c <= '9') {
            return (uint8_t)(0x1E + (c - '1'));      // 1=0x1E ... 9=0x26
        }
        if (c == '0') {
            return 0x27;
        }
    }
    return 0;
}

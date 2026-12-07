cmake_minimum_required(VERSION 3.16)

# ESP32-S3-N16R8：双机冒险岛脚本的 USB HID 键鼠转发桥
# 板载 UART/COM 口（CH343）接控制机，OTG 口接游戏机，只枚举标准 HID 键鼠。
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(maple_hid_bridge)

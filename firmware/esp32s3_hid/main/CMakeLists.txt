idf_component_register(
    SRCS "main.c" "hid_dev.c" "keymap.c" "uart_proto.c"
    INCLUDE_DIRS "."
    REQUIRES esp_tinyusb driver esp_timer
)

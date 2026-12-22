idf_component_register(SRCS "main.c" "imu_driver.c" "tiny_cl.c" "net_ota.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES driver esp_driver_uart esp_driver_i2c esp_timer
                                     esp_wifi esp_netif esp_event nvs_flash
                                     esp_http_server esp_http_client app_update
                                     esp_app_format esp_websocket_client)

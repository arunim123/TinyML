#ifndef NET_OTA_H
#define NET_OTA_H

#include <stdbool.h>
#include <stddef.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*net_label_cb_t)(int label);

/**
 * @brief Initialize Wi-Fi STA, WebSocket dashboard client, auto-closing SoftAP
 *        fallback portal, and OTA update handlers.
 * @param on_label Callback invoked when a label command arrives over WebSocket.
 */
esp_err_t net_ota_init(net_label_cb_t on_label);

/**
 * @brief Confirm the running OTA image is valid (cancels bootloader rollback).
 */
void net_ota_mark_app_valid(void);

/**
 * @brief Send a telemetry JSON string to the dashboard over WebSocket if connected.
 *        Safe to call from any task; returns immediately if disconnected or OTA active.
 */
void net_ota_send_telemetry(const char *json, size_t len);

/**
 * @brief Returns true when connected to the dashboard WebSocket server.
 */
bool net_ota_is_ws_connected(void);

/**
 * @brief Returns true when the fallback SoftAP provisioning portal is active.
 */
bool net_ota_is_softap_active(void);

#ifdef __cplusplus
}
#endif

#endif // NET_OTA_H

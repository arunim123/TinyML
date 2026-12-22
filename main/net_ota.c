#include "net_ota.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include "esp_app_desc.h"
#include "esp_event.h"
#include "esp_http_client.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_ota_ops.h"
#include "esp_system.h"
#include "esp_websocket_client.h"
#include "esp_wifi.h"
#include "nvs.h"
#include "nvs_flash.h"

static const char *TAG = "NET_OTA";

#define NVS_NAMESPACE          "tinyml_net"
#define TINYML_SSID_BUF_LEN    33
#define TINYML_PASS_BUF_LEN    65
#define TINYML_WS_URL_BUF_LEN  160
#define TINYML_OTA_URL_BUF_LEN 192
#define OTA_BUF_SIZE           1024

typedef struct {
    char ssid[TINYML_SSID_BUF_LEN];
    char pass[TINYML_PASS_BUF_LEN];
    char ws_url[TINYML_WS_URL_BUF_LEN];
} NetConfig;

static NetConfig s_cfg;
static net_label_cb_t s_label_cb = NULL;

static esp_netif_t *s_sta_netif = NULL;
static esp_netif_t *s_ap_netif = NULL;
static esp_websocket_client_handle_t s_ws_client = NULL;
static httpd_handle_t s_httpd = NULL;
static SemaphoreHandle_t s_ws_mutex = NULL;

static volatile bool s_sta_associated = false;
static volatile bool s_sta_connected = false;
static volatile bool s_ws_connected = false;
static volatile bool s_softap_active = false;
static volatile bool s_ota_in_progress = false;
static volatile int s_disconnected_secs = 0;
static char s_sta_ip[16] = "0.0.0.0";
static char s_ota_url[TINYML_OTA_URL_BUF_LEN] = {0};

/* -------------------------------------------------------------------------
 * NVS Configuration Helpers
 * ------------------------------------------------------------------------- */
static void load_config_from_nvs(void)
{
    memset(&s_cfg, 0, sizeof(s_cfg));
    strncpy(s_cfg.ssid, CONFIG_TINYML_WIFI_SSID, sizeof(s_cfg.ssid) - 1);
    strncpy(s_cfg.pass, CONFIG_TINYML_WIFI_PASSWORD, sizeof(s_cfg.pass) - 1);
    strncpy(s_cfg.ws_url, CONFIG_TINYML_DASHBOARD_WS_URL, sizeof(s_cfg.ws_url) - 1);

    nvs_handle_t h;
    if (nvs_open(NVS_NAMESPACE, NVS_READONLY, &h) == ESP_OK) {
        size_t len = sizeof(s_cfg.ssid);
        nvs_get_str(h, "ssid", s_cfg.ssid, &len);
        len = sizeof(s_cfg.pass);
        nvs_get_str(h, "pass", s_cfg.pass, &len);
        len = sizeof(s_cfg.ws_url);
        nvs_get_str(h, "ws_url", s_cfg.ws_url, &len);
        nvs_close(h);
    }

    ESP_LOGI(TAG, "Loaded config: SSID='%s', WS_URL='%s'",
             s_cfg.ssid[0] ? s_cfg.ssid : "(unset)", s_cfg.ws_url);
}

static esp_err_t save_config_to_nvs(const char *ssid, const char *pass, const char *ws_url)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NAMESPACE, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;

    if (ssid) nvs_set_str(h, "ssid", ssid);
    if (pass) nvs_set_str(h, "pass", pass);
    if (ws_url) nvs_set_str(h, "ws_url", ws_url);

    err = nvs_commit(h);
    nvs_close(h);
    return err;
}

/* -------------------------------------------------------------------------
 * URL / Form Decoding Helpers
 * ------------------------------------------------------------------------- */
static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void url_decode(const char *src, char *dst, size_t dst_size)
{
    size_t di = 0;
    for (size_t si = 0; src[si] != '\0' && di + 1 < dst_size; ++si) {
        if (src[si] == '+') {
            dst[di++] = ' ';
        } else if (src[si] == '%' && src[si + 1] && src[si + 2]) {
            int hi = hex_val(src[si + 1]);
            int lo = hex_val(src[si + 2]);
            if (hi >= 0 && lo >= 0) {
                dst[di++] = (char)((hi << 4) | lo);
                si += 2;
            } else {
                dst[di++] = src[si];
            }
        } else {
            dst[di++] = src[si];
        }
    }
    dst[di] = '\0';
}

static bool extract_form_field(const char *body, const char *key, char *out, size_t out_size)
{
    size_t key_len = strlen(key);
    const char *p = body;
    while (p && *p) {
        if (strncmp(p, key, key_len) == 0 && p[key_len] == '=') {
            const char *val_start = p + key_len + 1;
            const char *amp = strchr(val_start, '&');
            size_t raw_len = amp ? (size_t)(amp - val_start) : strlen(val_start);
            char raw[256];
            if (raw_len >= sizeof(raw)) raw_len = sizeof(raw) - 1;
            memcpy(raw, val_start, raw_len);
            raw[raw_len] = '\0';
            url_decode(raw, out, out_size);
            return true;
        }
        p = strchr(p, '&');
        if (p) p++;
    }
    return false;
}

/* -------------------------------------------------------------------------
 * WebSocket Helper: Send JSON safely
 * ------------------------------------------------------------------------- */
static void ws_send_text_safe(const char *msg, size_t len)
{
    if (!s_ws_mutex || !s_ws_connected || !s_ws_client) return;
    if (xSemaphoreTake(s_ws_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
        if (s_ws_client && s_ws_connected && esp_websocket_client_is_connected(s_ws_client)) {
            esp_websocket_client_send_text(s_ws_client, msg, (int)len, pdMS_TO_TICKS(100));
        }
        xSemaphoreGive(s_ws_mutex);
    }
}

static void send_ota_status(const char *status, int progress_pct, const char *detail)
{
    char buf[256];
    int n = snprintf(buf, sizeof(buf),
                     "{\"type\":\"ota_status\",\"status\":\"%s\",\"progress\":%d,\"detail\":\"%s\"}",
                     status, progress_pct, detail ? detail : "");
    if (n > 0) {
        ws_send_text_safe(buf, (size_t)n);
    }
}

static void send_hello_packet(void)
{
    const esp_app_desc_t *app = esp_app_get_description();
    const esp_partition_t *running = esp_ota_get_running_partition();
    char buf[320];
    int n = snprintf(buf, sizeof(buf),
                     "{\"type\":\"hello\",\"board\":\"ESP32\",\"chip\":\"%s\","
                     "\"app_version\":\"%s\",\"sdk_version\":\"%s\","
                     "\"ip\":\"%s\",\"partition\":\"%s\"}",
                     CONFIG_IDF_TARGET,
                     app ? app->version : "1.0",
                     app ? app->idf_ver : "ESP-IDF",
                     s_sta_ip,
                     running ? running->label : "unknown");
    if (n > 0) {
        ws_send_text_safe(buf, (size_t)n);
    }
}

/* -------------------------------------------------------------------------
 * OTA Download Task (Triggered over WebSocket)
 * ------------------------------------------------------------------------- */
static void ota_download_task(void *pvParameters)
{
    ESP_LOGI(TAG, "Starting OTA download from: %s", s_ota_url);
    send_ota_status("downloading", 0, "Connecting to dashboard OTA endpoint");

    esp_http_client_config_t http_cfg = {
        .url = s_ota_url,
        .timeout_ms = 10000,
        .keep_alive_enable = false,
    };

    esp_http_client_handle_t client = esp_http_client_init(&http_cfg);
    if (!client) {
        send_ota_status("error", 0, "Failed to init HTTP client");
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    esp_err_t err = esp_http_client_open(client, 0);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "HTTP open failed: %s", esp_err_to_name(err));
        send_ota_status("error", 0, "HTTP connection failed");
        esp_http_client_cleanup(client);
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    int64_t content_len = esp_http_client_fetch_headers(client);
    int status_code = esp_http_client_get_status_code(client);
    if (status_code != 200) {
        ESP_LOGE(TAG, "OTA HTTP status %d", status_code);
        send_ota_status("error", 0, "Unexpected HTTP status");
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    const esp_partition_t *update_part = esp_ota_get_next_update_partition(NULL);
    if (!update_part) {
        ESP_LOGE(TAG, "No OTA update partition found");
        send_ota_status("error", 0, "No OTA partition");
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    esp_ota_handle_t ota_handle = 0;
    err = esp_ota_begin(update_part, OTA_WITH_SEQUENTIAL_WRITES, &ota_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_begin failed: %s", esp_err_to_name(err));
        send_ota_status("error", 0, "esp_ota_begin failed");
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    uint8_t *buf = malloc(OTA_BUF_SIZE);
    if (!buf) {
        esp_ota_abort(ota_handle);
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        send_ota_status("error", 0, "Out of memory");
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    int total_read = 0;
    int last_pct = -1;
    bool ok = true;

    while (1) {
        int r = esp_http_client_read(client, (char *)buf, OTA_BUF_SIZE);
        if (r < 0) {
            ESP_LOGE(TAG, "HTTP read error");
            ok = false;
            break;
        }
        if (r == 0) {
            break;
        }
        err = esp_ota_write(ota_handle, buf, (size_t)r);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "esp_ota_write failed: %s", esp_err_to_name(err));
            ok = false;
            break;
        }
        total_read += r;
        if (content_len > 0) {
            int pct = (int)((total_read * 100LL) / content_len);
            if (pct >= last_pct + 10 || pct == 100) {
                last_pct = pct;
                send_ota_status("flashing", pct, "Writing firmware to flash");
            }
        }
    }

    free(buf);
    esp_http_client_close(client);
    esp_http_client_cleanup(client);

    if (!ok || total_read == 0) {
        esp_ota_abort(ota_handle);
        send_ota_status("error", 0, "Download or flash write failed");
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    err = esp_ota_end(ota_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_end failed: %s", esp_err_to_name(err));
        send_ota_status("error", 0, "Image validation failed");
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    err = esp_ota_set_boot_partition(update_part);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_set_boot_partition failed: %s", esp_err_to_name(err));
        send_ota_status("error", 0, "Failed to set boot partition");
        s_ota_in_progress = false;
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG, "OTA succeeded (%d bytes written to %s). Rebooting...", total_read, update_part->label);
    send_ota_status("rebooting", 100, "OTA complete, rebooting ESP32");
    vTaskDelay(pdMS_TO_TICKS(500));
    esp_restart();
}

/* -------------------------------------------------------------------------
 * SoftAP Provisioning & Emergency OTA HTTP Server (192.168.4.1)
 * ------------------------------------------------------------------------- */
static void delayed_restart_task(void *arg)
{
    vTaskDelay(pdMS_TO_TICKS(1000));
    esp_restart();
}

static esp_err_t portal_get_handler(httpd_req_t *req)
{
    const size_t page_size = 2560;
    char *page = malloc(page_size);
    if (!page) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "OOM");
        return ESP_FAIL;
    }
    snprintf(page, page_size,
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>TinyML ESP32 Setup</title>"
        "<style>body{font-family:sans-serif;background:#0b0e17;color:#e5e7eb;max-width:460px;margin:24px auto;padding:16px}"
        "h2{color:#00e5ff;margin-top:0}label{display:block;margin-top:12px;font-size:13px;color:#9ca3af}"
        "input{width:100%%;padding:8px;margin-top:4px;border-radius:6px;border:1px solid #374151;background:#111827;color:#fff;box-sizing:border-box}"
        "button{margin-top:14px;width:100%%;padding:10px;border:none;border-radius:6px;background:#00e5ff;color:#000;font-weight:700;cursor:pointer}"
        ".card{background:#111520;border:1px solid #1f2937;border-radius:10px;padding:16px;margin-bottom:16px}"
        ".meta{font-size:12px;color:#9ca3af}</style></head><body>"
        "<h2>TinyML ESP32 Setup Portal</h2>"
        "<div class='card'><div class='meta'>STA Connected: <b>%s</b> | Dashboard WS: <b>%s</b><br>"
        "SoftAP auto-closes once Wi-Fi &amp; Dashboard connect.</div></div>"
        "<div class='card'><form method='POST' action='/config'>"
        "<label>Wi-Fi SSID</label><input name='ssid' value='%s' required>"
        "<label>Wi-Fi Password</label><input name='pass' type='password' value='%s'>"
        "<label>Dashboard WebSocket URL</label><input name='ws_url' value='%s' required>"
        "<button type='submit'>Save &amp; Reconnect</button></form></div>"
        "<div class='card'><h3 style='margin:0 0 8px 0;color:#00ff9d'>Direct OTA Flash (.bin)</h3>"
        "<input type='file' id='fw' accept='.bin'>"
        "<button onclick='uploadOta()'>Upload &amp; Flash Firmware</button>"
        "<div id='st' class='meta' style='margin-top:8px'></div></div>"
        "<script>async function uploadOta(){const f=document.getElementById('fw').files[0];if(!f)return;"
        "const st=document.getElementById('st');st.innerText='Uploading '+f.size+' bytes...';"
        "const r=await fetch('/ota',{method:'POST',body:f});st.innerText=await r.text();}</script>"
        "</body></html>",
        s_sta_connected ? "YES" : "NO",
        s_ws_connected ? "YES" : "NO",
        s_cfg.ssid, s_cfg.pass, s_cfg.ws_url);

    httpd_resp_set_type(req, "text/html");
    esp_err_t res = httpd_resp_send(req, page, HTTPD_RESP_USE_STRLEN);
    free(page);
    return res;
}

static esp_err_t portal_config_post_handler(httpd_req_t *req)
{
    char body[512];
    int total = req->content_len;
    if (total <= 0 || total >= (int)sizeof(body)) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Invalid form size");
        return ESP_FAIL;
    }

    int received = 0;
    while (received < total) {
        int r = httpd_req_recv(req, body + received, total - received);
        if (r <= 0) {
            httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Receive error");
            return ESP_FAIL;
        }
        received += r;
    }
    body[received] = '\0';

    char new_ssid[TINYML_SSID_BUF_LEN] = {0};
    char new_pass[TINYML_PASS_BUF_LEN] = {0};
    char new_ws[TINYML_WS_URL_BUF_LEN] = {0};

    extract_form_field(body, "ssid", new_ssid, sizeof(new_ssid));
    extract_form_field(body, "pass", new_pass, sizeof(new_pass));
    extract_form_field(body, "ws_url", new_ws, sizeof(new_ws));

    if (new_ssid[0] == '\0' || new_ws[0] == '\0') {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "SSID and WebSocket URL required");
        return ESP_FAIL;
    }

    save_config_to_nvs(new_ssid, new_pass, new_ws);
    ESP_LOGI(TAG, "Saved new Wi-Fi/WS config to NVS (SSID='%s', WS='%s'). Rebooting...", new_ssid, new_ws);

    httpd_resp_set_type(req, "text/html");
    httpd_resp_sendstr(req, "<html><body style='font-family:sans-serif;background:#0b0e17;color:#00ff9d;padding:24px'>"
                            "<h3>Saved! Rebooting ESP32 to connect...</h3></body></html>");
    xTaskCreate(delayed_restart_task, "delayed_reboot", 2048, NULL, 2, NULL);
    return ESP_OK;
}

static esp_err_t portal_ota_post_handler(httpd_req_t *req)
{
    if (s_ota_in_progress) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "OTA already running");
        return ESP_FAIL;
    }
    if (req->content_len <= 0) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Empty firmware body");
        return ESP_FAIL;
    }

    const esp_partition_t *update_part = esp_ota_get_next_update_partition(NULL);
    if (!update_part) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "No OTA partition");
        return ESP_FAIL;
    }

    s_ota_in_progress = true;
    esp_ota_handle_t ota_handle = 0;
    esp_err_t err = esp_ota_begin(update_part, OTA_WITH_SEQUENTIAL_WRITES, &ota_handle);
    if (err != ESP_OK) {
        s_ota_in_progress = false;
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "esp_ota_begin failed");
        return ESP_FAIL;
    }

    uint8_t *buf = malloc(OTA_BUF_SIZE);
    if (!buf) {
        esp_ota_abort(ota_handle);
        s_ota_in_progress = false;
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "OOM");
        return ESP_FAIL;
    }

    int remaining = req->content_len;
    while (remaining > 0) {
        int to_read = remaining > OTA_BUF_SIZE ? OTA_BUF_SIZE : remaining;
        int r = httpd_req_recv(req, (char *)buf, to_read);
        if (r <= 0) {
            if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
            free(buf);
            esp_ota_abort(ota_handle);
            s_ota_in_progress = false;
            httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Upload interrupted");
            return ESP_FAIL;
        }
        err = esp_ota_write(ota_handle, buf, (size_t)r);
        if (err != ESP_OK) {
            free(buf);
            esp_ota_abort(ota_handle);
            s_ota_in_progress = false;
            httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Flash write error");
            return ESP_FAIL;
        }
        remaining -= r;
    }
    free(buf);

    if (esp_ota_end(ota_handle) != ESP_OK || esp_ota_set_boot_partition(update_part) != ESP_OK) {
        s_ota_in_progress = false;
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "OTA validation failed");
        return ESP_FAIL;
    }

    ESP_LOGI(TAG, "Direct SoftAP OTA complete! Rebooting...");
    httpd_resp_sendstr(req, "OTA flashed successfully! Rebooting ESP32...");
    xTaskCreate(delayed_restart_task, "delayed_reboot", 2048, NULL, 2, NULL);
    return ESP_OK;
}

static void start_softap_portal(void)
{
    if (s_softap_active) return;

    wifi_config_t ap_cfg = {0};
    strncpy((char *)ap_cfg.ap.ssid, CONFIG_TINYML_SOFTAP_SSID, sizeof(ap_cfg.ap.ssid) - 1);
    ap_cfg.ap.ssid_len = (uint8_t)strlen(CONFIG_TINYML_SOFTAP_SSID);
    ap_cfg.ap.channel = 0; // Auto-match STA channel in APSTA mode
    ap_cfg.ap.max_connection = 4;

    if (strlen(CONFIG_TINYML_SOFTAP_PASSWORD) >= 8) {
        strncpy((char *)ap_cfg.ap.password, CONFIG_TINYML_SOFTAP_PASSWORD, sizeof(ap_cfg.ap.password) - 1);
        ap_cfg.ap.authmode = WIFI_AUTH_WPA2_PSK;
    } else {
        ap_cfg.ap.authmode = WIFI_AUTH_OPEN;
    }

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_APSTA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap_cfg));

    if (!s_httpd) {
        httpd_config_t config = HTTPD_DEFAULT_CONFIG();
        config.stack_size = 6144;
        if (httpd_start(&s_httpd, &config) == ESP_OK) {
            httpd_uri_t get_root = {.uri = "/", .method = HTTP_GET, .handler = portal_get_handler};
            httpd_uri_t post_cfg = {.uri = "/config", .method = HTTP_POST, .handler = portal_config_post_handler};
            httpd_uri_t post_ota = {.uri = "/ota", .method = HTTP_POST, .handler = portal_ota_post_handler};
            httpd_register_uri_handler(s_httpd, &get_root);
            httpd_register_uri_handler(s_httpd, &post_cfg);
            httpd_register_uri_handler(s_httpd, &post_ota);
        }
    }

    s_softap_active = true;
    ESP_LOGW(TAG, "SoftAP fallback OPEN: SSID='%s' (http://192.168.4.1)", CONFIG_TINYML_SOFTAP_SSID);
}

static void stop_softap_portal(void)
{
    if (!s_softap_active) return;

    if (s_httpd) {
        httpd_stop(s_httpd);
        s_httpd = NULL;
    }
    esp_wifi_set_mode(WIFI_MODE_STA);
    s_softap_active = false;
    ESP_LOGI(TAG, "Connected to Wi-Fi & Dashboard — SoftAP fallback AUTO-CLOSED.");
}

/* -------------------------------------------------------------------------
 * WebSocket Client Event Handling
 * ------------------------------------------------------------------------- */
static void handle_ws_command(const char *data, int len)
{
    char msg[256];
    int copy_len = len < (int)sizeof(msg) - 1 ? len : (int)sizeof(msg) - 1;
    memcpy(msg, data, (size_t)copy_len);
    msg[copy_len] = '\0';

    if (strstr(msg, "\"cmd\":\"label\"") || strstr(msg, "\"cmd\": \"label\"")) {
        int val = -1;
        if (strstr(msg, "\"val\":1") || strstr(msg, "\"val\": 1")) val = 1;
        else if (strstr(msg, "\"val\":0") || strstr(msg, "\"val\": 0")) val = 0;
        if (val >= 0 && s_label_cb) {
            s_label_cb(val);
        }
    } else if (strstr(msg, "\"cmd\":\"ota\"") || strstr(msg, "\"cmd\": \"ota\"")) {
        if (s_ota_in_progress) return;
        const char *u = strstr(msg, "\"url\"");
        if (u) {
            const char *colon = strchr(u + 5, ':');
            const char *q1 = colon ? strchr(colon, '"') : NULL;
            const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
            if (q1 && q2 && q2 > q1 + 1) {
                size_t ulen = (size_t)(q2 - q1 - 1);
                if (ulen < sizeof(s_ota_url)) {
                    memcpy(s_ota_url, q1 + 1, ulen);
                    s_ota_url[ulen] = '\0';
                    s_ota_in_progress = true;
                    xTaskCreate(ota_download_task, "ota_dl", 6144, NULL, 5, NULL);
                }
            }
        }
    }
}

static void ws_event_handler(void *handler_args, esp_event_base_t base, int32_t event_id, void *event_data)
{
    esp_websocket_event_data_t *data = (esp_websocket_event_data_t *)event_data;
    switch (event_id) {
    case WEBSOCKET_EVENT_CONNECTED:
        ESP_LOGI(TAG, "WebSocket connected to dashboard: %s", s_cfg.ws_url);
        s_ws_connected = true;
        s_disconnected_secs = 0;
        send_hello_packet();
        break;
    case WEBSOCKET_EVENT_DISCONNECTED:
        if (s_ws_connected) {
            ESP_LOGW(TAG, "WebSocket disconnected from dashboard");
        }
        s_ws_connected = false;
        break;
    case WEBSOCKET_EVENT_DATA:
        if (data && data->data_ptr && data->data_len > 0 && (data->op_code == 0x01 || data->op_code == 0x02)) {
            handle_ws_command(data->data_ptr, data->data_len);
        }
        break;
    case WEBSOCKET_EVENT_ERROR:
        s_ws_connected = false;
        break;
    default:
        break;
    }
}

static void start_ws_client(void)
{
    if (s_ws_client || s_cfg.ws_url[0] == '\0') return;

    esp_websocket_client_config_t ws_cfg = {
        .uri = s_cfg.ws_url,
        .reconnect_timeout_ms = 5000,
        .network_timeout_ms = 5000,
    };

    s_ws_client = esp_websocket_client_init(&ws_cfg);
    if (s_ws_client) {
        esp_websocket_register_events(s_ws_client, WEBSOCKET_EVENT_ANY, ws_event_handler, NULL);
        esp_websocket_client_start(s_ws_client);
        ESP_LOGI(TAG, "WebSocket client started -> %s", s_cfg.ws_url);
    }
}

/* -------------------------------------------------------------------------
 * Wi-Fi & IP Event Handlers
 * ------------------------------------------------------------------------- */
static void wifi_event_handler(void *arg, esp_event_base_t event_base, int32_t event_id, void *event_data)
{
    if (event_base == WIFI_EVENT) {
        if (event_id == WIFI_EVENT_STA_START) {
            if (s_cfg.ssid[0] != '\0') {
                esp_wifi_connect();
            }
        } else if (event_id == WIFI_EVENT_STA_CONNECTED) {
            wifi_event_sta_connected_t *ev = (wifi_event_sta_connected_t *)event_data;
            s_sta_associated = true;
            ESP_LOGI(TAG, "Wi-Fi STA associated with '%s' (ch %d), waiting for DHCP IP...",
                     s_cfg.ssid, ev ? ev->channel : 0);
        } else if (event_id == WIFI_EVENT_STA_DISCONNECTED) {
            wifi_event_sta_disconnected_t *ev = (wifi_event_sta_disconnected_t *)event_data;
            s_sta_associated = false;
            s_sta_connected = false;
            s_ws_connected = false;
            strncpy(s_sta_ip, "0.0.0.0", sizeof(s_sta_ip));
            ESP_LOGW(TAG, "Wi-Fi STA disconnected (reason=%d)", ev ? ev->reason : -1);
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        snprintf(s_sta_ip, sizeof(s_sta_ip), IPSTR, IP2STR(&event->ip_info.ip));
        ESP_LOGI(TAG, "Wi-Fi STA got IP: %s", s_sta_ip);
        s_sta_associated = true;
        s_sta_connected = true;
        start_ws_client();
    }
}

/* -------------------------------------------------------------------------
 * Supervisor Task: Manages SoftAP Fallback & Auto-Close
 * ------------------------------------------------------------------------- */
static void net_supervisor_task(void *pvParameters)
{
    int retry_counter = 0;

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));

        if (s_ota_in_progress) {
            continue;
        }

        if (s_sta_connected && s_ws_connected) {
            s_disconnected_secs = 0;
            retry_counter = 0;
            if (s_softap_active) {
                stop_softap_portal();
            }
        } else {
            s_disconnected_secs++;

            // Open SoftAP immediately if no SSID configured, or after timeout
            if (!s_softap_active &&
                (s_cfg.ssid[0] == '\0' || s_disconnected_secs >= CONFIG_TINYML_FALLBACK_TIMEOUT_SEC)) {
                start_softap_portal();
            }

            // Periodically retry STA / DHCP while no IP has been obtained
            if (!s_sta_connected && s_cfg.ssid[0] != '\0') {
                retry_counter++;
                if (retry_counter >= 12) {
                    retry_counter = 0;
                    if (s_sta_associated) {
                        ESP_LOGW(TAG, "Associated to '%s' but no DHCP IP; disconnecting to retry...", s_cfg.ssid);
                        esp_wifi_disconnect();
                    } else {
                        ESP_LOGI(TAG, "Retrying Wi-Fi STA connection to '%s'...", s_cfg.ssid);
                        esp_wifi_connect();
                    }
                }
            }
        }
    }
}

static void ensure_valid_base_mac(void)
{
    uint8_t mac[6] = {0};
    esp_err_t err = esp_efuse_mac_get_default(mac);
    bool all_zero = true;
    for (int i = 0; i < 6; ++i) {
        if (mac[i] != 0) {
            all_zero = false;
            break;
        }
    }
    if (err != ESP_OK || all_zero) {
        /* Locally-administered unicast MAC fallback for chips with unburned eFuse MAC */
        const uint8_t fallback_mac[6] = {0x02, 0x13, 0x37, 0xAB, 0xCD, 0x01};
        ESP_LOGW(TAG, "eFuse MAC is 00:00:00:00:00:00 — setting fallback MAC 02:13:37:ab:cd:01");
        esp_base_mac_addr_set(fallback_mac);
    }
}

/* -------------------------------------------------------------------------
 * Public API
 * ------------------------------------------------------------------------- */
esp_err_t net_ota_init(net_label_cb_t on_label)
{
    s_label_cb = on_label;
    s_ws_mutex = xSemaphoreCreateMutex();

    ensure_valid_base_mac();

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    load_config_from_nvs();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    s_sta_netif = esp_netif_create_default_wifi_sta();
    s_ap_netif = esp_netif_create_default_wifi_ap();

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t sta_cfg = {0};
    strncpy((char *)sta_cfg.sta.ssid, s_cfg.ssid, sizeof(sta_cfg.sta.ssid) - 1);
    strncpy((char *)sta_cfg.sta.password, s_cfg.pass, sizeof(sta_cfg.sta.password) - 1);

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());

    xTaskCreate(net_supervisor_task, "net_sup", 4096, NULL, 2, NULL);
    return ESP_OK;
}

void net_ota_mark_app_valid(void)
{
    const esp_partition_t *running = esp_ota_get_running_partition();
    esp_ota_img_states_t state;
    if (running && esp_ota_get_state_partition(running, &state) == ESP_OK) {
        if (state == ESP_OTA_IMG_PENDING_VERIFY) {
            ESP_LOGI(TAG, "OTA image verified on boot — cancelling rollback.");
            esp_ota_mark_app_valid_cancel_rollback();
        }
    }
}

void net_ota_send_telemetry(const char *json, size_t len)
{
    if (s_ota_in_progress) return;
    ws_send_text_safe(json, len);
}

bool net_ota_is_ws_connected(void)
{
    return s_ws_connected;
}

bool net_ota_is_softap_active(void)
{
    return s_softap_active;
}

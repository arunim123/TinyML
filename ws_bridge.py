import asyncio
import hashlib
import json
import logging
import queue
import socket
import threading
import time

try:
    import uvicorn
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse, Response
    from starlette.routing import Route, WebSocketRoute
    from starlette.websockets import WebSocket, WebSocketDisconnect
    WS_SERVER_AVAILABLE = True
except ImportError:
    WS_SERVER_AVAILABLE = False

logger = logging.getLogger("WSBridge")


def detect_lan_ip() -> str:
    """Best-effort detection of the host machine's LAN IPv4 address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class ESP32WebSocketBridge:
    """
    Embedded WebSocket + OTA HTTP server running in a background daemon thread
    inside Streamlit (no separate server codebase needed).

    Endpoints on port `port` (default 8765):
      - ws://<HOST_IP>:8765/ws               : ESP32 telemetry & command channel
      - GET http://<HOST_IP>:8765/ota/firmware.bin : Serves staged OTA .bin from RAM
      - GET http://<HOST_IP>:8765/health     : Health check
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8765):
        self.host = host
        self.port = port
        self.lan_ip = detect_lan_ip()
        self.lock = threading.Lock()

        self.latest_telemetry = {
            "count": 0,
            "pred": 0,
            "conf": 0.95,
            "mag": 1.0,
            "sparsity": 0.05,
            "buffer": 0,
            "static_ram_kb": 34.09,
            "latency_ms": 1.8,
            "connected": False,
        }

        self.history_queue = queue.Queue(maxsize=100)
        self.serial_logs = []
        self.last_received_time = 0.0
        self.connection_start_time = 0.0

        # Hardware info populated by ESP32 hello packet
        self.board_name = "ESP32 (WebSocket)"
        self.chip_family = "Unavailable"
        self.firmware_version = "Unavailable"
        self.build_version = "Unavailable"
        self.app_version = "Unavailable"
        self.sdk_version = "Unavailable"
        self.running_partition = "Unavailable"
        self.device_ip = "Unavailable"

        # Active WebSocket client & event loop
        self._loop = None
        self._active_ws = None
        self._thread = None
        self._started = False

        # In-memory staged OTA binary & live status
        self._ota_firmware_bytes = None
        self._ota_filename = ""
        self._ota_sha256 = ""
        self.ota_status = {
            "status": "idle",
            "progress": 0,
            "detail": "Ready for OTA upload",
            "updated_at": 0.0,
        }

    def start(self) -> bool:
        if not WS_SERVER_AVAILABLE:
            logger.warning("starlette/uvicorn not installed; WebSocket bridge disabled.")
            return False
        if self._started:
            return True

        self._started = True
        self._thread = threading.Thread(target=self._run_server, daemon=True)
        self._thread.start()
        logger.info("WebSocket + OTA bridge listening on %s", self.get_ws_url())
        return True

    def get_ws_url(self) -> str:
        return f"ws://{self.lan_ip}:{self.port}/ws"

    def get_ota_url(self) -> str:
        return f"http://{self.lan_ip}:{self.port}/ota/firmware.bin"

    def _append_log(self, line: str):
        now = time.time()
        milli = int((now % 1) * 1000)
        ts = time.strftime("%H:%M:%S", time.localtime(now)) + f".{milli:03d}"
        with self.lock:
            self.serial_logs.append(f"[{ts}] {line}")
            if len(self.serial_logs) > 1000:
                self.serial_logs.pop(0)

    def _run_server(self):
        bridge = self

        async def ws_endpoint(websocket: WebSocket):
            await websocket.accept()
            bridge._loop = asyncio.get_running_loop()
            with bridge.lock:
                bridge._active_ws = websocket
                bridge.connection_start_time = time.time()
                bridge.last_received_time = time.time()
                bridge.latest_telemetry["connected"] = True
                if websocket.client:
                    bridge.device_ip = websocket.client.host

            bridge._append_log(f"[WS] ESP32 connected from {bridge.device_ip}")
            try:
                while True:
                    text = await websocket.receive_text()
                    bridge.last_received_time = time.time()
                    bridge._append_log(text)
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError:
                        continue

                    msg_type = data.get("type")
                    if msg_type == "telemetry":
                        with bridge.lock:
                            bridge.latest_telemetry.update(data)
                            bridge.latest_telemetry["connected"] = True
                        if bridge.history_queue.full():
                            try:
                                bridge.history_queue.get_nowait()
                            except queue.Empty:
                                pass
                        bridge.history_queue.put(data)
                    elif msg_type == "hello":
                        with bridge.lock:
                            bridge.board_name = data.get("board", "ESP32 (WebSocket)")
                            bridge.chip_family = str(data.get("chip", "ESP32")).upper()
                            bridge.app_version = data.get("app_version", "Unavailable")
                            bridge.firmware_version = bridge.app_version
                            bridge.sdk_version = data.get("sdk_version", "Unavailable")
                            bridge.running_partition = data.get("partition", "Unavailable")
                            if data.get("ip"):
                                bridge.device_ip = data["ip"]
                    elif msg_type == "ota_status":
                        with bridge.lock:
                            bridge.ota_status = {
                                "status": data.get("status", "unknown"),
                                "progress": int(data.get("progress", 0)),
                                "detail": data.get("detail", ""),
                                "updated_at": time.time(),
                            }
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                logger.warning("WebSocket loop ended: %s", exc)
            finally:
                with bridge.lock:
                    if bridge._active_ws is websocket:
                        bridge._active_ws = None
                        bridge.latest_telemetry["connected"] = False
                bridge._append_log("[WS] ESP32 disconnected")

        async def ota_firmware_endpoint(request):
            with bridge.lock:
                payload = bridge._ota_firmware_bytes
            if not payload:
                return PlainTextResponse("No OTA firmware staged", status_code=404)
            return Response(
                content=payload,
                media_type="application/octet-stream",
                headers={"Content-Length": str(len(payload))},
            )

        async def health_endpoint(request):
            return PlainTextResponse("ok")

        app = Starlette(
            routes=[
                WebSocketRoute("/ws", ws_endpoint),
                Route("/ota/firmware.bin", ota_firmware_endpoint, methods=["GET"]),
                Route("/health", health_endpoint, methods=["GET"]),
            ]
        )

        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Prevent uvicorn from installing signal handlers in a non-main thread
        server.install_signal_handlers = lambda: None
        asyncio.run(server.serve())

    def _send_json(self, payload: dict) -> bool:
        with self.lock:
            ws = self._active_ws
            loop = self._loop
        if not ws or not loop or not self.is_connected():
            return False
        text = json.dumps(payload)
        try:
            fut = asyncio.run_coroutine_threadsafe(ws.send_text(text), loop)
            fut.result(timeout=2.0)
            self._append_log(f"[WS TX] {text}")
            return True
        except Exception as exc:
            logger.error("Failed to send WS command: %s", exc)
            return False

    def is_connected(self) -> bool:
        with self.lock:
            if not self._active_ws:
                return False
            if time.time() - self.last_received_time > 5.0:
                self.latest_telemetry["connected"] = False
                return False
            return bool(self.latest_telemetry.get("connected", False))

    def send_label(self, label: int) -> bool:
        return self._send_json({"cmd": "label", "val": int(label)})

    def stage_and_trigger_ota(self, firmware_bytes: bytes, filename: str = "firmware.bin"):
        if not firmware_bytes:
            return False, "Firmware file is empty."
        sha = hashlib.sha256(firmware_bytes).hexdigest()[:12]
        with self.lock:
            self._ota_firmware_bytes = firmware_bytes
            self._ota_filename = filename
            self._ota_sha256 = sha
            self.ota_status = {
                "status": "triggered",
                "progress": 0,
                "detail": f"Staged {filename} ({len(firmware_bytes)} B, sha256:{sha})",
                "updated_at": time.time(),
            }
        ok = self._send_json({"cmd": "ota", "url": self.get_ota_url()})
        if not ok:
            with self.lock:
                self.ota_status["status"] = "error"
                self.ota_status["detail"] = "ESP32 not connected over WebSocket"
            return False, "ESP32 is not connected over WebSocket."
        return True, f"OTA triggered ({len(firmware_bytes)} bytes -> {self.get_ota_url()})"

    def get_ota_status(self) -> dict:
        with self.lock:
            return dict(self.ota_status)

    def get_latest_telemetry(self) -> dict:
        with self.lock:
            return dict(self.latest_telemetry)

    def get_all_queued_telemetry(self):
        items = []
        while not self.history_queue.empty():
            try:
                items.append(self.history_queue.get_nowait())
            except queue.Empty:
                break
        return items

    def get_connection_info(self) -> dict:
        connected = self.is_connected()
        with self.lock:
            uptime_str = "Unavailable"
            if connected and self.connection_start_time > 0.0:
                uptime_str = f"{int(time.time() - self.connection_start_time)}s"
            return {
                "connected": connected,
                "board_name": self.board_name,
                "chip_family": self.chip_family,
                "port": f"WS ({self.device_ip})" if connected else f"Listening :{self.port}",
                "baudrate": "Wi-Fi WebSocket",
                "firmware_version": self.firmware_version,
                "build_version": self.running_partition,
                "app_version": self.app_version,
                "sdk_version": self.sdk_version,
                "uptime": uptime_str,
            }

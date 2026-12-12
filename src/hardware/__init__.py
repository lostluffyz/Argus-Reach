"""Hardware motor driver abstraction and dry-run simulation sink."""

from .base import DryRunMotorDriver, MotorDriver
from .esp32_protocol import (
    DEFAULT_TTL_MS,
    MAX_TTL_MS,
    PROTOCOL_VERSION,
    ESP32SerialFrame,
    MockESP32SerialDevice,
    SerialESP32MotorDriver,
    compute_crc16_hex,
)
from .esp32_wifi import (
    DEFAULT_ESP32_AP_IP,
    DEFAULT_ESP32_UDP_PORT,
    WIFI_PROTOCOL_VERSION,
    ESP32WiFiConfig,
    ESP32WiFiTelemetrySender,
)

__all__ = [
    "DEFAULT_ESP32_AP_IP",
    "DEFAULT_ESP32_UDP_PORT",
    "DEFAULT_TTL_MS",
    "DryRunMotorDriver",
    "ESP32SerialFrame",
    "ESP32WiFiConfig",
    "ESP32WiFiTelemetrySender",
    "MAX_TTL_MS",
    "MockESP32SerialDevice",
    "MotorDriver",
    "PROTOCOL_VERSION",
    "SerialESP32MotorDriver",
    "WIFI_PROTOCOL_VERSION",
    "compute_crc16_hex",
]
"""ARGUS ESP32 WiFi AP + UDP Vehicle Controller (MicroPython).

Creates WiFi AP:
  SSID: ARGUS_ESP32_CAR
  PASS: Argus1234
  IP  : 192.168.4.1
  UDP : 4210

Expects JSON lines from ARGUS Drive simulator:
  {"proto":"argus_wifi_v1","seq":1,"ts_ms":...,"ttl_ms":400,"cmd":"STOP","state":"DISARMED","estop":false,"speed_mps":0.0}
"""

import json
import network
import socket
import time
from machine import Pin, PWM

AP_SSID = "ARGUS_ESP32_CAR"
AP_PASS = "Argus1234"
UDP_PORT = 4210
DEFAULT_TTL_MS = 400

# Standard 4-pin L298N / H-bridge + PWM enable pins (adjust to match your wiring)
PIN_LEFT_IN1 = 26
PIN_LEFT_IN2 = 27
PIN_RIGHT_IN3 = 14
PIN_RIGHT_IN4 = 12
PIN_LED = 2  # Onboard ESP32 blue LED

in1 = Pin(PIN_LEFT_IN1, Pin.OUT, value=0)
in2 = Pin(PIN_LEFT_IN2, Pin.OUT, value=0)
in3 = Pin(PIN_RIGHT_IN3, Pin.OUT, value=0)
in4 = Pin(PIN_RIGHT_IN4, Pin.OUT, value=0)
led = Pin(PIN_LED, Pin.OUT, value=0)


def apply_motor_command(cmd, state, estop):
    if estop or state != "ARMED" or cmd == "STOP":
        in1.value(0)
        in2.value(0)
        in3.value(0)
        in4.value(0)
        led.value(0)
        return "STOP"

    led.value(1)
    if cmd == "FORWARD":
        in1.value(1)
        in2.value(0)
        in3.value(1)
        in4.value(0)
    elif cmd == "BACKWARD":
        in1.value(0)
        in2.value(1)
        in3.value(0)
        in4.value(1)
    elif cmd == "LEFT":
        in1.value(0)
        in2.value(1)
        in3.value(1)
        in4.value(0)
    elif cmd == "RIGHT":
        in1.value(1)
        in2.value(0)
        in3.value(0)
        in4.value(1)
    else:
        in1.value(0)
        in2.value(0)
        in3.value(0)
        in4.value(0)
        led.value(0)
        return "STOP"
    return cmd


def start_ap():
    ap = network.WLAN(network.AP_IF)
    ap.active(True)
    ap.config(essid=AP_SSID, password=AP_PASS, authmode=network.AUTH_WPA_WPA2_PSK)
    while not ap.active():
        time.sleep_ms(50)
    print("[ARGUS_ESP32] WiFi AP ready:", ap.ifconfig(), "SSID:", AP_SSID)
    return ap


def main():
    apply_motor_command("STOP", "DISARMED", False)
    start_ap()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(0.05)
    print("[ARGUS_ESP32] Listening UDP port", UDP_PORT)

    last_rx_ms = time.ticks_ms()
    last_ttl_ms = DEFAULT_TTL_MS
    last_seq = -1
    last_applied = "STOP"

    while True:
        try:
            data, addr = sock.recvfrom(512)
            msg = json.loads(data.decode("utf-8").strip())
            if msg.get("proto") != "argus_wifi_v1":
                continue
            seq = int(msg.get("seq", 0))
            if seq <= last_seq and (last_seq - seq) < 1000:
                continue
            last_seq = seq
            last_rx_ms = time.ticks_ms()
            last_ttl_ms = min(1000, max(100, int(msg.get("ttl_ms", DEFAULT_TTL_MS))))
            cmd = str(msg.get("cmd", "STOP"))
            state = str(msg.get("state", "DISARMED"))
            estop = bool(msg.get("estop", False))
            applied = apply_motor_command(cmd, state, estop)
            if applied != last_applied:
                print("[ARGUS_ESP32] RX", addr[0], "seq=", seq, "state=", state, "cmd=", applied, "estop=", estop)
                last_applied = applied
        except OSError:
            pass
        except Exception as exc:
            print("[ARGUS_ESP32] Parse error:", exc)

        if time.ticks_diff(time.ticks_ms(), last_rx_ms) > last_ttl_ms:
            if last_applied != "STOP":
                print("[ARGUS_ESP32] Watchdog timeout -> STOP")
                last_applied = apply_motor_command("STOP", "DISARMED", False)


main()

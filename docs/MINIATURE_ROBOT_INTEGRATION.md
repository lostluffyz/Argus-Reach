# NRL_ARGUS Miniature Metal-Chassis Robot Integration Guide (Pi 4B + ESP32)

> [!CAUTION]
> **Physical Actuation Remains Strictly Disabled in Software (`hardware_enabled=False`)**
> Until physical hardware wiring, power isolation, NC emergency-stop switch, and raised-wheel bench tests pass supervised verification, `SerialESP32MotorDriver` enforces `WheelchairCommand.STOP` only and raises `PermissionError` if instantiated with `hardware_enabled=True`.

---

## 1. Unspecified Hardware Parameters (Do Not Assume Until Measured)

The following component specifications for the upcoming miniature metal-chassis prototype have **not yet been finalized/provided** and must be verified on the physical bench before choosing fuse values, wire gauges, or PWM limits:

| Parameter | Status | Why Required Before Live Actuation |
|---|---|---|
| Motor driver board (e.g. BTS7960 / L298N / Cytron MD10C / VESC) | **Not provided** | Determines logic levels (3.3V vs 5V), PWM/DIR pins, enable/brake pin polarity, and thermal limits |
| DC gearmotor rated voltage, no-load RPM & stall current | **Not provided** | Determines PSU voltage, fuse sizing, current limiting, and acceleration ramp limits |
| Motor battery chemistry, cell count & BMS cutoff | **Not provided** | Determines bulk fuse rating, low-voltage cutoff, and charger safety |
| Wheel diameter, track width & chassis mass | **Not provided** | Determines true linear/angular kinematics (`SimulatorConfig` defaults are software-only values) |
| Wheel encoders / IMU feedback | **Not provided** | Determines whether closed-loop velocity PID or open-loop PWM testing applies |

---

## 2. Electrical & Safety Architecture

### 2.1 Separate Regulated Power Rails & Logic Isolation
1. **Logic Rail (Compute):** Dedicated 5V/3A+ USB-C regulated supply (or isolated buck converter) powering **Raspberry Pi 4 Model B** + USB webcam; ESP32 DevKit powered via Pi USB (5V USB VBUS -> onboard 3.3V LDO) so UART-over-USB (`/dev/ttyUSB0`) operates directly without floating grounds.
2. **Actuator Rail (Motors):** Separate motor battery supply connected exclusively to the motor driver high-current `VM+/VM-` terminals through an inline **main blade fuse**, main power switch, and **Physical NC E-STOP contactor/switch**.
3. **Ground Reference:** Star-point signal ground tie between ESP32 logic GND and motor driver logic GND only (never route high motor return current through Pi or ESP32 GND pins). Keep heavy motor leads twisted and physically separated from USB camera cables to minimize EMI resets.

### 2.2 Hardware Normally-Closed (NC) Emergency Stop
- Wire a latching **Normally-Closed (NC)** push-button E-STOP directly in series with the motor driver **Hardware Enable (`EN`/`SD`)** AND/OR main actuator rail relay coil so pressing E-STOP (or a broken E-STOP wire) cuts motor torque **independently of Raspberry Pi or ESP32 firmware**.
- Map a secondary digital input on ESP32 (`GPIO_ESTOP_SENSE` with internal pull-up) to report E-STOP state back to the Pi (`estop=true`).

---

## 3. Pi 4B <-> ESP32 UART-over-USB Protocol (`nrl_argus_uart_v1`)

Implemented and verified in [esp32_protocol.py](https://github.com/lostluffyz/Argus-Reach/blob/main/src/hardware/esp32_protocol.py):

- **Transport:** USB-UART (`/dev/ttyUSB0` or stable udev symlink `/dev/argus_esp32`), **115200 baud**, 8N1, newline-delimited canonical JSON lines.
- **Fields:**
  - `"proto"`: `"nrl_argus_uart_v1"`
  - `"type"`: `"CMD"` or `"HEARTBEAT"`
  - `"seq"`: strictly monotonic integer sequence counter (firmware rejects out-of-order/stale replays)
  - `"ts_ms"`: Pi monotonic timestamp (ms)
  - `"ttl_ms"`: command time-to-live (default `250 ms`, hard-capped at `MAX_TTL_MS = 500 ms`)
  - `"cmd"`: `"STOP" | "FORWARD" | "BACKWARD" | "LEFT" | "RIGHT"`
  - `"estop"`: boolean software E-STOP flag
  - `"crc16"`: uppercase 4-hex-digit CRC-16 (`zlib.crc32(...) & 0xFFFF` over canonical sorted JSON without `"crc16"`)

### ESP32 Firmware Watchdog & Fail-Safe Rules
1. Maintain a hardware/RTOS watchdog timer refreshed **only** when a valid `crc16`, `proto == "nrl_argus_uart_v1"`, monotonic `seq`, `ttl_ms <= 500` packet arrives.
2. If elapsed time since last valid frame exceeds `min(last_ttl_ms, 500 ms)` -> **immediately zero PWM / assert brake** and hold `STOP` until explicit `"STOP"` reset packet.
3. If `estop == true` OR physical NC E-STOP pin reads open -> force outputs LOW (`STOP`) regardless of `cmd`.
4. Only execute motion on `cmd` after Pi explicitly sends healthy `HEARTBEAT` frames and software `SafetyStateMachine` is in `ARMED` (never auto-arm on boot or reconnect).
5. On every frame received, ESP32 returns compact status JSON (`{"seq_ack":..., "applied_cmd":..., "hw_estop":..., "watchdog_ok":...}`) for Pi logging.

---

## 4. Supervised Bench & Raised-Wheel Pre-Floor Verification Checklist

Complete every item in order **with all drive wheels elevated off the workbench** before ever placing the chassis on the floor:

1. **Software Stub Verification (Done):** Run `python -m unittest tests.test_simulator_iot_and_esp32` verifying CRC-16 integrity, `ttl_ms` bounds checking, `hardware_enabled=True` rejection, and `STOP` enforcement.
2. **Power & Polarity Check (Motors Disconnected):** Verify 5V Pi rail and separate motor rail voltages/polarities with multimeter; verify NC E-STOP open resistance cuts motor driver enable cleanly.
3. **USB-UART Echo Test (No Motor Power):** Connect ESP32 to Pi `/dev/ttyUSB0` at `115200` baud; verify Pi `SerialESP32MotorDriver` heartbeat/CMD frames pass firmware CRC-16 & `ttl_ms` parser without packet loss.
4. **Watchdog Timeout Test (Raised Wheels):** Verify unplugging USB UART or pausing `send_heartbeat()` stops wheel spin in **<= 300–500 ms** (`<= ttl_ms`).
5. **NC E-STOP Cut Test (Raised Wheels):** Trigger both physical NC switch and `[E]` software `closed_fist` E-STOP; verify wheels halt immediately and remain stopped on `[R]` reset until explicit `[K]` arm.
6. **Wheel Direction & Thermal Soak (Raised Wheels):** Verify `FORWARD / BACKWARD / LEFT / RIGHT` spin polarity matches differential-drive convention and check motor driver temperature at low duty cycle (`<= 30%`) before any tethered floor test.

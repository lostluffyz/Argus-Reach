# P25 Before vs After Benchmarks

| Metric | Before P25 | After P25 | Target |
|---|---|---|---|
| Default `assist` loaded models | FaceLandmarker + GazeNet V4 + HandLandmarker (2-hand) + Hand V2 + Watch + Companion | FaceLandmarker + GazeNet V4 ONNX only (`--communication-only`) | Eye-only in Assist |
| Default `drive` loaded models | HandLandmarker + Hand V2 + Motion V4 | HandLandmarker + Hand V2 + Motion V4 | Hand-only in Drive |
| Camera/window identity polling | Every frame (+ render query) | Rate-limited every `0.5 s` + cached geometry | Minimal overhead |
| Calibration duplicate-frame filter | `duplicate_eps=0.0` (disabled) | `frame_id` check + `duplicate_eps=1e-6` | Zero duplicate samples |
| Camera capture FPS (`640x480 MJPG`) | ~30.0 FPS | `30.1 FPS` measured | ~30 FPS |
| Unique gaze updates (`threads=2`) | 26.7 Hz | `26.7 Hz` (`28.4 Hz` at `threads=1`) | >= 20 Hz |
| Observation age (`med / p95`, `threads=2`) | 46.4 / 63.4 ms | `46.4 / 63.4 ms` | p95 < 100 ms |
| `BLINK_HOLD` dwell preservation | Wiped when `cursor_xy is None` | Preserved before `cursor_xy is None` guard | Blink-safe dwell |
| Care IoT 9-request HTTP delivery (`med / max`) | Measured in P25 | `3.39 ms / 23.66 ms` | < 1000 ms |
| Hand controller step (`V2-only` vs `MotionV4`) | `0.151 ms` vs `0.056 ms` | `0.056 ms` (`MotionV4` default) | Low-latency STOP |

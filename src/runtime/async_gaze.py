"""Asynchronous latest-frame gaze inference worker for smooth 30+ FPS UI."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Optional

import numpy as np

from src.camera import CameraFrame
from src.eye import EyeState, TimestampBlinkDetector
from src.gaze.inference import extract_screen_feature_vector


@dataclass(frozen=True)
class GazeObservation:
    frame: CameraFrame
    face_result: Any
    eye_metrics: Any
    gaze_output: Any
    feat_vec: Optional[np.ndarray]
    gaze_latency_ms: float
    face_latency_ms: float
    timestamp_s: float


class AsyncGazeInferenceWorker:
    """Runs FaceLandmarker + GazeNet V4 off the UI thread on latest frames only."""

    def __init__(
        self,
        slot: Any,
        face_landmarker: Any,
        gaze_engine: Any,
        blink_detector: TimestampBlinkDetector,
        *,
        max_hz: float = 30.0,
    ) -> None:
        self._slot = slot
        self._face_lm = face_landmarker
        self._gaze_eng = gaze_engine
        self._blink_det = blink_detector
        self._min_period_s = 1.0 / max(1.0, float(max_hz))
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._active.set()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: Optional[GazeObservation] = None
        self._processed_count = 0
        self._last_frame_id = -1

    def set_active(self, active: bool) -> None:
        if active:
            self._active.set()
        else:
            self._active.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="argus-async-gaze", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def get_latest(self, *, max_age_s: float = 0.35, now_s: Optional[float] = None) -> Optional[GazeObservation]:
        now = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            obs = self._latest
        if obs is None:
            return None
        if (now - obs.timestamp_s) > max_age_s:
            return None
        return obs

    @property
    def processed_count(self) -> int:
        with self._lock:
            return self._processed_count

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._active.is_set():
                time.sleep(0.02)
                continue
            t_start = time.monotonic()
            frame: Optional[CameraFrame] = self._slot.take_latest()
            if frame is None or not frame.is_valid or frame.frame_id == self._last_frame_id:
                time.sleep(0.004)
                continue
            self._last_frame_id = frame.frame_id

            tf0 = time.perf_counter()
            f_res = self._face_lm.process_frame(frame)
            face_ms = (time.perf_counter() - tf0) * 1000.0
            now_s = time.monotonic()
            eye_m = self._blink_det.update_from_face_result(f_res, now_s)

            tg0 = time.perf_counter()
            g_out = self._gaze_eng.predict(
                frame.data,
                f_res,
                eye_state=eye_m.state,
                timestamp_s=now_s,
                raw_face_landmarks=getattr(self._face_lm, "last_raw_landmarks", None),
            )
            gaze_ms = (time.perf_counter() - tg0) * 1000.0
            fv = extract_screen_feature_vector(f_res, g_out, include_geom_with_neural=True)
            obs = GazeObservation(
                frame=frame,
                face_result=f_res,
                eye_metrics=eye_m,
                gaze_output=g_out,
                feat_vec=fv,
                gaze_latency_ms=gaze_ms,
                face_latency_ms=face_ms,
                timestamp_s=now_s,
            )
            with self._lock:
                self._latest = obs
                self._processed_count += 1

            elapsed = time.monotonic() - t_start
            if elapsed < self._min_period_s:
                time.sleep(min(0.01, self._min_period_s - elapsed))

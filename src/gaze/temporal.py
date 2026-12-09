"""Temporal gaze filtering (One Euro, Kalman, Velocity-Fixation, EMA) and Pi-ready experimental RNN/TCN."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.gaze.screen_calibration import GazeCursorSmoother


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


class _BlinkTrackingGuard:
    """Shared natural-blink hold and prolonged-closure/tracking-loss guard."""

    def __init__(self, blink_hold_max_s: float = 0.45) -> None:
        self.blink_hold_max_s = float(blink_hold_max_s)
        self._closed_since_s: Optional[float] = None
        self._last_pos: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._closed_since_s = None
        self._last_pos = None

    def pre_check(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
    ) -> Tuple[bool, Optional[Tuple[float, float]], str]:
        """Return `(should_update, current_output_or_None, tracking_state)`."""
        if not face_detected:
            self.reset()
            return False, None, "TRACKING_LOST"
        if not eyes_open or raw_xy is None:
            if self._closed_since_s is None:
                self._closed_since_s = float(now_s)
            if (float(now_s) - self._closed_since_s) >= self.blink_hold_max_s:
                self.reset()
                return False, None, "TRACKING_LOST"
            return False, self._last_pos, ("BLINK_HOLD" if self._last_pos is not None else "TRACKING_LOST")
        self._closed_since_s = None
        return True, self._last_pos, "ACTIVE"

    def commit(self, pos: Tuple[float, float]) -> Tuple[float, float]:
        self._last_pos = (_clamp01(pos[0]), _clamp01(pos[1]))
        return self._last_pos


class AdaptiveEMAFilter:
    """Wrapper around GazeCursorSmoother matching uniform temporal filter interface."""

    name = "adaptive_ema"

    def __init__(self, **kwargs: Any) -> None:
        self._inner = GazeCursorSmoother(**kwargs)

    def reset(self) -> None:
        self._inner.reset()

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        del confidence
        return self._inner.update(
            raw_xy, face_detected=face_detected, eyes_open=eyes_open, now_s=now_s
        )


class OneEuroGazeFilter:
    """Casiez et al. 1-Euro velocity-adaptive low-pass filter for jitter-free fast saccades."""

    name = "one_euro"

    def __init__(
        self,
        *,
        min_cutoff: float = 1.2,
        beta: float = 3.5,
        d_cutoff: float = 1.0,
        blink_hold_max_s: float = 0.45,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._guard = _BlinkTrackingGuard(blink_hold_max_s=blink_hold_max_s)
        self._last_t: Optional[float] = None
        self._x_prev: Optional[Tuple[float, float]] = None
        self._dx_prev: Tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._guard.reset()
        self._last_t = None
        self._x_prev = None
        self._dx_prev = (0.0, 0.0)

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        ok, held, st = self._guard.pre_check(
            raw_xy, face_detected=face_detected, eyes_open=eyes_open, now_s=now_s
        )
        if not ok:
            if st == "TRACKING_LOST":
                self.reset()
            return held, st

        rx, ry = _clamp01(raw_xy[0]), _clamp01(raw_xy[1])  # type: ignore[index]
        if self._last_t is None or self._x_prev is None:
            self._last_t = float(now_s)
            self._x_prev = (rx, ry)
            self._dx_prev = (0.0, 0.0)
            return self._guard.commit(self._x_prev), "ACTIVE"

        dt = max(1e-3, min(float(now_s) - self._last_t, 0.25))
        self._last_t = float(now_s)

        a_d = self._alpha(self.d_cutoff, dt)
        vx = (rx - self._x_prev[0]) / dt
        vy = (ry - self._x_prev[1]) / dt
        dx_hat = a_d * vx + (1.0 - a_d) * self._dx_prev[0]
        dy_hat = a_d * vy + (1.0 - a_d) * self._dx_prev[1]
        self._dx_prev = (dx_hat, dy_hat)

        speed = math.hypot(dx_hat, dy_hat)
        # Scale responsiveness gently by confidence while preserving fast saccades
        eff_min = self.min_cutoff * max(0.35, min(1.0, float(confidence)))
        cutoff = eff_min + self.beta * speed
        a = self._alpha(cutoff, dt)
        nx = a * rx + (1.0 - a) * self._x_prev[0]
        ny = a * ry + (1.0 - a) * self._x_prev[1]
        self._x_prev = (_clamp01(nx), _clamp01(ny))
        return self._guard.commit(self._x_prev), "ACTIVE"


class OneEuroConfidenceGazeFilter:
    """Hybrid 1-Euro filter with confidence-aware outlier rejection and fixation deadzone."""

    name = "one_euro_confidence"

    def __init__(
        self,
        *,
        min_cutoff: float = 1.1,
        beta: float = 4.0,
        d_cutoff: float = 1.0,
        deadzone_norm: float = 0.005,
        low_conf_reject: float = 0.40,
        outlier_jump_norm: float = 0.28,
        blink_hold_max_s: float = 0.45,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.deadzone_norm = float(deadzone_norm)
        self.low_conf_reject = float(low_conf_reject)
        self.outlier_jump_norm = float(outlier_jump_norm)
        self._guard = _BlinkTrackingGuard(blink_hold_max_s=blink_hold_max_s)
        self._last_t: Optional[float] = None
        self._x_prev: Optional[Tuple[float, float]] = None
        self._dx_prev: Tuple[float, float] = (0.0, 0.0)

    def reset(self) -> None:
        self._guard.reset()
        self._last_t = None
        self._x_prev = None
        self._dx_prev = (0.0, 0.0)

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        ok, held, st = self._guard.pre_check(
            raw_xy, face_detected=face_detected, eyes_open=eyes_open, now_s=now_s
        )
        if not ok:
            if st == "TRACKING_LOST":
                self.reset()
            return held, st

        rx, ry = _clamp01(raw_xy[0]), _clamp01(raw_xy[1])  # type: ignore[index]
        conf = max(0.0, min(1.0, float(confidence)))

        if self._last_t is None or self._x_prev is None:
            if conf < self.low_conf_reject:
                return None, "TRACKING_LOST"
            self._last_t = float(now_s)
            self._x_prev = (rx, ry)
            self._dx_prev = (0.0, 0.0)
            return self._guard.commit(self._x_prev), "ACTIVE"

        # Reject low-confidence bursts without corrupting velocity or position state
        if conf < self.low_conf_reject:
            self._last_t = float(now_s)
            return self._guard.commit(self._x_prev), "ACTIVE"

        dist = math.hypot(rx - self._x_prev[0], ry - self._x_prev[1])
        if dist < self.deadzone_norm:
            self._last_t = float(now_s)
            return self._guard.commit(self._x_prev), "ACTIVE"

        dt = max(1e-3, min(float(now_s) - self._last_t, 0.25))
        self._last_t = float(now_s)

        a_d = OneEuroGazeFilter._alpha(self.d_cutoff, dt)
        vx = (rx - self._x_prev[0]) / dt
        vy = (ry - self._x_prev[1]) / dt
        dx_hat = a_d * vx + (1.0 - a_d) * self._dx_prev[0]
        dy_hat = a_d * vy + (1.0 - a_d) * self._dx_prev[1]
        self._dx_prev = (dx_hat, dy_hat)

        speed = math.hypot(dx_hat, dy_hat)
        eff_min = self.min_cutoff * max(0.35, conf)
        cutoff = eff_min + self.beta * speed
        a = OneEuroGazeFilter._alpha(cutoff, dt)
        if conf < 0.70 and dist > self.outlier_jump_norm:
            a *= 0.25
        nx = a * rx + (1.0 - a) * self._x_prev[0]
        ny = a * ry + (1.0 - a) * self._x_prev[1]
        self._x_prev = (_clamp01(nx), _clamp01(ny))
        return self._guard.commit(self._x_prev), "ACTIVE"


class Kalman2DGazeFilter:
    """Constant-velocity 2D linear Kalman filter [x, y, vx, vy] with confidence-scaled R."""

    name = "kalman_2d"

    def __init__(
        self,
        *,
        process_noise: float = 0.08,
        meas_noise: float = 0.0025,
        blink_hold_max_s: float = 0.45,
    ) -> None:
        self.process_noise = float(process_noise)
        self.meas_noise = float(meas_noise)
        self._guard = _BlinkTrackingGuard(blink_hold_max_s=blink_hold_max_s)
        self._last_t: Optional[float] = None
        self._state: Optional[np.ndarray] = None  # shape (4,)
        self._cov: Optional[np.ndarray] = None  # shape (4, 4)

    def reset(self) -> None:
        self._guard.reset()
        self._last_t = None
        self._state = None
        self._cov = None

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        ok, held, st = self._guard.pre_check(
            raw_xy, face_detected=face_detected, eyes_open=eyes_open, now_s=now_s
        )
        if not ok:
            if st == "TRACKING_LOST":
                self.reset()
            return held, st

        rx, ry = _clamp01(raw_xy[0]), _clamp01(raw_xy[1])  # type: ignore[index]
        if self._state is None or self._cov is None or self._last_t is None:
            self._last_t = float(now_s)
            self._state = np.array([rx, ry, 0.0, 0.0], dtype=np.float64)
            self._cov = np.eye(4, dtype=np.float64) * 0.01
            return self._guard.commit((rx, ry)), "ACTIVE"

        dt = max(1e-3, min(float(now_s) - self._last_t, 0.25))
        self._last_t = float(now_s)

        F = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 0.85, 0.0], [0.0, 0.0, 0.0, 0.85]],
            dtype=np.float64,
        )
        Q = np.diag([0.05 * dt, 0.05 * dt, self.process_noise, self.process_noise]) * dt
        x_pred = F @ self._state
        P_pred = F @ self._cov @ F.T + Q

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        conf_scale = 1.0 / max(0.20, min(1.0, float(confidence))) ** 2
        R = np.eye(2, dtype=np.float64) * (self.meas_noise * conf_scale)
        z = np.array([rx, ry], dtype=np.float64)
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self._state = x_pred + K @ y
        self._cov = (np.eye(4) - K @ H) @ P_pred
        return self._guard.commit((float(self._state[0]), float(self._state[1]))), "ACTIVE"


class VelocityFixationFilter:
    """Dual-mode velocity-gated filter: heavy damping in fixation, fast pass during saccades."""

    name = "velocity_fixation"

    def __init__(
        self,
        *,
        fixation_alpha: float = 0.14,
        saccade_alpha: float = 0.80,
        saccade_speed_norm_s: float = 0.55,
        deadzone_norm: float = 0.005,
        blink_hold_max_s: float = 0.45,
    ) -> None:
        self.fixation_alpha = float(fixation_alpha)
        self.saccade_alpha = float(saccade_alpha)
        self.saccade_speed_norm_s = float(saccade_speed_norm_s)
        self.deadzone_norm = float(deadzone_norm)
        self._guard = _BlinkTrackingGuard(blink_hold_max_s=blink_hold_max_s)
        self._last_t: Optional[float] = None
        self._pos: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._guard.reset()
        self._last_t = None
        self._pos = None

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        ok, held, st = self._guard.pre_check(
            raw_xy, face_detected=face_detected, eyes_open=eyes_open, now_s=now_s
        )
        if not ok:
            if st == "TRACKING_LOST":
                self.reset()
            return held, st

        rx, ry = _clamp01(raw_xy[0]), _clamp01(raw_xy[1])  # type: ignore[index]
        if self._pos is None or self._last_t is None:
            self._last_t = float(now_s)
            self._pos = (rx, ry)
            return self._guard.commit(self._pos), "ACTIVE"

        dt = max(1e-3, min(float(now_s) - self._last_t, 0.25))
        self._last_t = float(now_s)
        dist = math.hypot(rx - self._pos[0], ry - self._pos[1])
        speed = dist / dt
        if confidence < 0.25:
            return self._guard.commit(self._pos), "BLINK_HOLD"
        if dist < self.deadzone_norm and speed < self.saccade_speed_norm_s:
            return self._guard.commit(self._pos), "ACTIVE"

        conf_scale = max(0.4, min(1.0, float(confidence)))
        base_alpha = self.saccade_alpha if speed >= self.saccade_speed_norm_s else self.fixation_alpha
        alpha = max(0.08, min(0.95, base_alpha * conf_scale))
        self._pos = (
            _clamp01(self._pos[0] + alpha * (rx - self._pos[0])),
            _clamp01(self._pos[1] + alpha * (ry - self._pos[1])),
        )
        return self._guard.commit(self._pos), "ACTIVE"


class ConfidenceAdaptiveGazeFilter:
    """Confidence-weighted adaptive 1-Euro/EMA filter avoiding excessive vertical lag."""

    name = "confidence_adaptive"

    def __init__(
        self,
        *,
        min_confidence: float = 0.40,
        alpha_low: float = 0.14,
        alpha_high: float = 0.78,
        vertical_responsiveness: float = 1.15,
        deadzone_norm: float = 0.005,
        blink_hold_max_s: float = 0.45,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.alpha_low = float(alpha_low)
        self.alpha_high = float(alpha_high)
        self.vertical_responsiveness = float(vertical_responsiveness)
        self.deadzone_norm = float(deadzone_norm)
        self._guard = _BlinkTrackingGuard(blink_hold_max_s=blink_hold_max_s)
        self._last_t: Optional[float] = None
        self._pos: Optional[Tuple[float, float]] = None
        self._low_conf_since_s: Optional[float] = None

    def reset(self) -> None:
        self._guard.reset()
        self._last_t = None
        self._pos = None
        self._low_conf_since_s = None

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        ok, held, st = self._guard.pre_check(
            raw_xy, face_detected=face_detected, eyes_open=eyes_open, now_s=now_s
        )
        if not ok:
            if st == "TRACKING_LOST":
                self.reset()
            return held, st

        conf = max(0.0, min(1.0, float(confidence)))
        if conf < self.min_confidence:
            if self._low_conf_since_s is None:
                self._low_conf_since_s = float(now_s)
            if (float(now_s) - self._low_conf_since_s) >= self._guard.blink_hold_max_s:
                self.reset()
                return None, "TRACKING_LOST"
            return self._pos, ("BLINK_HOLD" if self._pos is not None else "TRACKING_LOST")

        self._low_conf_since_s = None
        rx, ry = _clamp01(raw_xy[0]), _clamp01(raw_xy[1])  # type: ignore[index]
        if self._pos is None or self._last_t is None:
            self._last_t = float(now_s)
            self._pos = (rx, ry)
            return self._guard.commit(self._pos), "ACTIVE"

        dt = max(1e-3, min(float(now_s) - self._last_t, 0.25))
        self._last_t = float(now_s)
        dx = rx - self._pos[0]
        dy = ry - self._pos[1]
        dist = math.hypot(dx, dy)
        if dist < self.deadzone_norm:
            return self._guard.commit(self._pos), "ACTIVE"
        vel_gain = min(1.0, (dist / dt) / 0.65)
        ax = (self.alpha_low + (self.alpha_high - self.alpha_low) * vel_gain) * max(0.5, conf)
        ay = min(0.92, ax * self.vertical_responsiveness)
        self._pos = (_clamp01(self._pos[0] + ax * dx), _clamp01(self._pos[1] + ay * dy))
        return self._guard.commit(self._pos), "ACTIVE"


class TinyGazeGRU(nn.Module):
    """Lightweight Pi-4B-ready GRU sequence denoiser over [x, y, dx, dy] gaze sequences."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 24) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        # Residual smoothing offset added to input (x, y)
        return x[..., :2] + 0.5 * torch.tanh(self.head(out))


class TinyGazeTCN(nn.Module):
    """Causal 1D depthwise temporal CNN over short gaze windows (PyTorch CPU / Pi-4B ready)."""

    def __init__(self, in_dim: int = 4, channels: int = 24) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size=3, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=2)
        self.proj = nn.Conv1d(channels, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, D)
        t_len = x.shape[1]
        h = torch.relu(self.conv1(x.transpose(1, 2))[..., :t_len])
        h = torch.relu(self.conv2(h)[..., :t_len])
        res = self.proj(h).transpose(1, 2)
        return x[..., :2] + 0.5 * torch.tanh(res)


@dataclass(frozen=True)
class TemporalSequenceSample:
    """One strictly temporally-ordered numeric gaze trajectory frame (no biometric images)."""

    participant_id: str
    session_id: str
    seq_idx: int
    timestamp_s: float
    raw_x: float
    raw_y: float
    yaw_rad: float
    pitch_rad: float
    target_x: Optional[float]
    target_y: Optional[float]
    confidence: float


class TemporalSequenceRecorder:
    """Consent-gated ordered numeric sequence logger for future genuine temporal training."""

    def __init__(
        self,
        out_dir: Path = Path("data/temporal_gaze_sequences"),
        *,
        participant_id: str = "p001",
        session_id: Optional[str] = None,
        consent_granted: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.participant_id = participant_id
        self.session_id = session_id or time.strftime("%Y%m%d_%H%M%S")
        self.consent_granted = bool(consent_granted)
        self.samples: List[TemporalSequenceSample] = []

    def append(
        self,
        *,
        timestamp_s: float,
        raw_xy: Tuple[float, float],
        yaw_rad: float,
        pitch_rad: float,
        confidence: float,
        target_xy: Optional[Tuple[float, float]] = None,
    ) -> bool:
        if not self.consent_granted:
            return False
        if self.samples and timestamp_s <= self.samples[-1].timestamp_s:
            return False
        self.samples.append(
            TemporalSequenceSample(
                participant_id=self.participant_id,
                session_id=self.session_id,
                seq_idx=len(self.samples),
                timestamp_s=float(timestamp_s),
                raw_x=float(raw_xy[0]),
                raw_y=float(raw_xy[1]),
                yaw_rad=float(yaw_rad),
                pitch_rad=float(pitch_rad),
                target_x=float(target_xy[0]) if target_xy else None,
                target_y=float(target_xy[1]) if target_xy else None,
                confidence=float(confidence),
            )
        )
        return True

    def flush_jsonl(self) -> Optional[Path]:
        if not self.consent_granted or not self.samples:
            return None
        dest = self.out_dir / self.participant_id / f"{self.session_id}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(json.dumps(asdict(s)) for s in self.samples) + "\n", encoding="utf-8")
        return dest


def benchmark_temporal_gaze_filters(
    *,
    fps: float = 25.0,
    noise_std_norm: float = 0.018,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare raw & temporal filters on step-saccade (H & V), fixation, blink, drop, & low-confidence bursts."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    # 6.0 seconds total = 150 frames:
    # 0.0-0.8s fixate Water (0.25, 0.25);
    # 0.8-1.0s short natural BLINK;
    # 1.0-1.6s Water fixation + low-conf noise spike (1.2-1.35s conf=0.22);
    # 1.6-2.8s HORIZONTAL saccade & dwell Meal (0.75, 0.25);
    # 2.8-4.2s VERTICAL saccade & dwell Help (0.75, 0.78);
    # 4.2-4.75s sustained TRACKING_LOST;
    # 4.75-6.0s recover at Washroom (0.25, 0.78)
    n_frames = int(6.0 * fps)
    gt_xy: List[Tuple[float, float]] = []
    noisy_xy: List[Optional[Tuple[float, float]]] = []
    face_ok: List[bool] = []
    eyes_ok: List[bool] = []
    confs: List[float] = []
    ts: List[float] = []

    for i in range(n_frames):
        t = i * dt
        ts.append(t)
        if t < 1.6:
            gx, gy = 0.25, 0.25
        elif t < 2.8:
            gx, gy = 0.75, 0.25
        elif t < 4.75:
            gx, gy = 0.75, 0.78
        else:
            gx, gy = 0.25, 0.78
        gt_xy.append((gx, gy))

        is_blink = 0.8 <= t < 1.0
        is_lost = 4.2 <= t < 4.75
        is_low_conf = 1.2 <= t < 1.35
        face_ok.append(not is_lost)
        eyes_ok.append(not is_blink and not is_lost)
        confs.append(0.22 if is_low_conf else 0.92)
        if is_lost or is_blink:
            noisy_xy.append(None)
        elif is_low_conf:
            # Wild corrupted burst during low confidence
            noisy_xy.append((_clamp01(0.85 + float(rng.normal(0.0, 0.03))), _clamp01(0.85)))
        else:
            nx = _clamp01(gx + float(rng.normal(0.0, noise_std_norm)))
            ny = _clamp01(gy + float(rng.normal(0.0, noise_std_norm)))
            noisy_xy.append((nx, ny))

    fix_raw = [xy for t, xy in zip(ts, noisy_xy) if t < 0.75 and xy is not None]
    raw_arr = np.asarray(fix_raw, dtype=np.float64)
    unfiltered_jitter = float(np.sqrt(np.mean(np.sum((raw_arr - np.mean(raw_arr, axis=0)) ** 2, axis=1))))

    filters: Dict[str, Any] = {
        "adaptive_ema": AdaptiveEMAFilter(),
        "one_euro": OneEuroGazeFilter(),
        "one_euro_confidence": OneEuroConfidenceGazeFilter(),
        "kalman_2d": Kalman2DGazeFilter(),
        "confidence_adaptive": ConfidenceAdaptiveGazeFilter(),
        "velocity_fixation": VelocityFixationFilter(),
    }

    results: Dict[str, Any] = {
        "evaluation_type": "DETERMINISTIC_SYNTHETIC_TRAJECTORY",
        "unfiltered_static_jitter_norm": round(unfiltered_jitter, 5),
        "unfiltered_static_jitter_px": round(unfiltered_jitter * math.hypot(1200, 900) / math.sqrt(2.0), 2),
        "filters": {},
    }

    h_saccade_t = 1.60
    v_saccade_t = 2.80
    recov_t = 4.75
    for fname, flt in filters.items():
        flt.reset()
        outputs: List[Optional[Tuple[float, float]]] = []
        states: List[str] = []
        t_cpu0 = time.perf_counter()
        for t, rxy, fok, eok, cf in zip(ts, noisy_xy, face_ok, eyes_ok, confs):
            out, st = flt.update(rxy, face_detected=fok, eyes_open=eok, now_s=t, confidence=cf)
            outputs.append(out)
            states.append(st)
        us_per_step = ((time.perf_counter() - t_cpu0) * 1e6) / n_frames

        fix_pts = [o for t, o in zip(ts, outputs) if 0.1 <= t < 0.75 and o is not None]
        fa = np.asarray(fix_pts, dtype=np.float64)
        jitter = float(np.sqrt(np.mean(np.sum((fa - np.mean(fa, axis=0)) ** 2, axis=1))))
        jitter_red_pct = ((unfiltered_jitter - jitter) / max(unfiltered_jitter, 1e-8)) * 100.0

        h_delay_ms = None
        max_x_after = 0.0
        for t, o in zip(ts, outputs):
            if h_saccade_t <= t < v_saccade_t and o is not None:
                max_x_after = max(max_x_after, o[0])
                if h_delay_ms is None and math.hypot(o[0] - 0.75, o[1] - 0.25) <= 0.08:
                    h_delay_ms = (t - h_saccade_t) * 1000.0
        overshoot_pct = max(0.0, (max_x_after - 0.75) / 0.50 * 100.0)

        v_delay_ms = None
        for t, o in zip(ts, outputs):
            if v_saccade_t <= t < 4.2 and o is not None:
                if v_delay_ms is None and math.hypot(o[0] - 0.75, o[1] - 0.78) <= 0.08:
                    v_delay_ms = (t - v_saccade_t) * 1000.0

        settling_ms = None
        post_saccade = [(t, o) for t, o in zip(ts, outputs) if h_saccade_t <= t <= 2.75]
        for idx_s, (t_s, _) in enumerate(post_saccade):
            tail = post_saccade[idx_s:]
            if tail and all(o is not None and math.hypot(o[0] - 0.75, o[1] - 0.25) <= 0.06 for _, o in tail):
                settling_ms = (t_s - h_saccade_t) * 1000.0
                break

        recov_ms = None
        for t, o, st in zip(ts, outputs, states):
            if t >= recov_t and st == "ACTIVE" and o is not None and math.hypot(o[0] - 0.25, o[1] - 0.78) <= 0.08:
                recov_ms = (t - recov_t) * 1000.0
                break

        false_dwell_activations = 0
        e2e_selection_ms = None
        hover_elapsed = 0.0
        for t, o, st, cf in zip(ts, outputs, states, confs):
            if st == "TRACKING_LOST" or o is None:
                hover_elapsed = 0.0
                continue
            if st == "BLINK_HOLD" or cf < 0.40:
                continue
            in_meal = (0.55 <= o[0] <= 0.95) and (0.05 <= o[1] <= 0.45)
            if in_meal:
                hover_elapsed += dt
                if hover_elapsed >= 0.80:
                    if t < h_saccade_t or t >= v_saccade_t + 0.15:
                        false_dwell_activations += 1
                    elif e2e_selection_ms is None:
                        e2e_selection_ms = (t - h_saccade_t) * 1000.0
                    hover_elapsed = 0.0
            else:
                hover_elapsed = 0.0

        lost_active = sum(1 for fok, st in zip(face_ok, states) if (not fok) and st == "ACTIVE")
        low_conf_shift = max(
            (math.hypot(o[0] - 0.25, o[1] - 0.25) for t, o in zip(ts, outputs) if 1.2 <= t < 1.35 and o is not None),
            default=0.0,
        )
        jitter_px = round(jitter * math.hypot(1200, 900) / math.sqrt(2.0), 2)
        results["filters"][fname] = {
            "static_jitter_norm": round(jitter, 5),
            "static_jitter_px": jitter_px,
            "jitter_reduction_pct": round(jitter_red_pct, 2),
            "response_delay_ms": round(h_delay_ms, 1) if h_delay_ms is not None else None,
            "target_acquisition_ms": round(h_delay_ms, 1) if h_delay_ms is not None else None,
            "horizontal_response_delay_ms": round(h_delay_ms, 1) if h_delay_ms is not None else None,
            "vertical_response_delay_ms": round(v_delay_ms, 1) if v_delay_ms is not None else None,
            "overshoot_pct": round(overshoot_pct, 2),
            "settling_time_ms": round(settling_ms, 1) if settling_ms is not None else None,
            "tracking_recovery_ms": round(recov_ms, 1) if recov_ms is not None else None,
            "false_dwell_activations": false_dwell_activations,
            "end_to_end_selection_ms": round(e2e_selection_ms, 1) if e2e_selection_ms is not None else None,
            "lost_tracking_leaks": lost_active,
            "low_conf_burst_drift_norm": round(low_conf_shift, 4),
            "cpu_us_per_step": round(us_per_step, 2),
        }

    # Include Pi-4B-compatible GRU/TCN parameter & forward-pass microbenchmark
    gru = TinyGazeGRU().eval()
    tcn = TinyGazeTCN().eval()
    seq = torch.randn(1, 12, 4)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(20):
            _ = gru(seq)
        gru_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
        t0 = time.perf_counter()
        for _ in range(20):
            _ = tcn(seq)
        tcn_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
    results["neural_temporal_architectures"] = {
        "tiny_gaze_gru": {
            "params": sum(p.numel() for p in gru.parameters()),
            "cpu_window12_ms": round(gru_ms, 3),
            "trained_on_genuine_sequences": False,
        },
        "tiny_gaze_tcn": {
            "params": sum(p.numel() for p in tcn.parameters()),
            "cpu_window12_ms": round(tcn_ms, 3),
            "trained_on_genuine_sequences": False,
        },
    }
    return results

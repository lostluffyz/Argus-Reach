"""Real-time hand gesture classifier wrapper with confidence, margin & stability gating."""

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional, Tuple

import torch

from src.hand.base import HandGestureLabel, HandPrediction
from src.hand.geometry_features import extract_feature_vector
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.model import (
    HandGestureMLP,
    apply_checkpoint_standardization,
    load_hand_checkpoint,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HandClassifierConfig:
    """Inference and rejection configuration for trained hand gesture models."""

    checkpoint_path: Path = Path("models/hand/hand_mlp_selected.pt")
    min_confidence: Optional[float] = None
    min_margin: Optional[float] = None
    stability_window: int = 4
    stability_required: int = 3
    max_prediction_age_s: float = 0.5
    min_handedness_confidence: float = 0.65
    max_wrist_jump_norm: float = 0.28


@dataclass(frozen=True)
class HandClassificationOutput:
    """Detailed runtime classification outcome including rejection diagnostics."""

    prediction: HandPrediction
    probabilities: Dict[str, float]
    top_margin: float
    raw_label: HandGestureLabel
    stable_label: HandGestureLabel
    rejected_reason: Optional[str] = None
    inference_latency_ms: float = 0.0
    top3_probabilities: Tuple[Tuple[str, float], ...] = ()
    handedness: str = "UNKNOWN"
    handedness_confidence: float = 0.0
    tracking_consistent: bool = True


class HandGestureClassifier:
    """Safe wrapper over HandGestureMLP with confidence, margin, and temporal gating."""

    def __init__(self, config: Optional[HandClassifierConfig] = None) -> None:
        self.config = config or HandClassifierConfig()
        self._model: Optional[HandGestureMLP] = None
        self._metadata: Dict = {}
        self._schema_version: str = ""
        self._class_names: list[str] = []
        self._min_confidence: float = 0.75
        self._min_margin: float = 0.15
        self._last_error: Optional[str] = None
        self._history: Deque[HandGestureLabel] = deque(maxlen=self.config.stability_window)
        self._handedness_history: Deque[str] = deque(maxlen=max(4, self.config.stability_window))
        self._prev_wrist_xy: Optional[Tuple[float, float]] = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def feature_schema_version(self) -> str:
        return self._schema_version

    def initialize(self) -> bool:
        """Load trained checkpoint safely; returns False instead of crashing if missing."""
        self._model = None
        self._last_error = None
        self._history.clear()
        try:
            from src.runtime.paths import resolve_model_path

            model, payload = load_hand_checkpoint(resolve_model_path(self.config.checkpoint_path))
            self._model = model
            self._metadata = payload
            self._schema_version = str(payload["feature_schema_version"])
            self._class_names = [str(c) for c in payload["class_names"]]

            thresholds = payload.get("rejection_thresholds", {})
            self._min_confidence = (
                float(self.config.min_confidence)
                if self.config.min_confidence is not None
                else float(thresholds.get("min_confidence", 0.75))
            )
            self._min_margin = (
                float(self.config.min_margin)
                if self.config.min_margin is not None
                else float(thresholds.get("min_margin", 0.15))
            )
            return True
        except Exception as exc:
            self._last_error = f"Hand classifier unavailable: {exc}"
            logger.warning(self._last_error)
            return False

    def reset_temporal_state(self) -> None:
        """Immediately clear temporal stability buffer (e.g. on tracking loss)."""
        self._history.clear()
        self._handedness_history.clear()
        self._prev_wrist_xy = None

    def _stabilize_handedness(self, landmark_result: HandLandmarkResult) -> Tuple[str, float, bool]:
        """Stabilize Left/Right handedness without guessing when confidence is insufficient."""
        raw_h = str(getattr(landmark_result, "handedness", None) or "UNKNOWN")
        h_score = float(getattr(landmark_result, "handedness_score", 0.0) or 0.0)
        # Allow trusted label when explicit test fixture omits handedness_score cleanly
        has_score = getattr(landmark_result, "handedness_score", None) is not None
        min_h = float(getattr(self.config, "min_handedness_confidence", 0.65))
        if raw_h in ("Left", "Right") and ((not has_score) or h_score >= min_h):
            cand_h = raw_h
        else:
            cand_h = "UNKNOWN"

        consistent = True
        pts = getattr(landmark_result, "landmarks", None)
        if pts is not None and len(pts) >= 1:
            wx, wy = float(pts[0, 0]), float(pts[0, 1])
            if self._prev_wrist_xy is not None:
                dist = ((wx - self._prev_wrist_xy[0]) ** 2 + (wy - self._prev_wrist_xy[1]) ** 2) ** 0.5
                if dist > float(getattr(self.config, "max_wrist_jump_norm", 0.28)):
                    consistent = False
                    self._handedness_history.clear()
            self._prev_wrist_xy = (wx, wy)

        if cand_h in ("Left", "Right"):
            self._handedness_history.append(cand_h)
            l_cnt = self._handedness_history.count("Left")
            r_cnt = self._handedness_history.count("Right")
            if l_cnt > r_cnt and (l_cnt >= 2 or len(self._handedness_history) == 1):
                return "Left", (h_score if has_score else 1.0), consistent
            if r_cnt > l_cnt and (r_cnt >= 2 or len(self._handedness_history) == 1):
                return "Right", (h_score if has_score else 1.0), consistent
            if l_cnt == r_cnt and len(self._handedness_history) > 1:
                return "UNKNOWN", h_score, consistent
            return cand_h, (h_score if has_score else 1.0), consistent
        return "UNKNOWN", h_score, consistent

    def classify(
        self,
        landmark_result: Optional[HandLandmarkResult],
        *,
        image_width: int = 640,
        image_height: int = 480,
        now_s: Optional[float] = None,
    ) -> HandClassificationOutput:
        """Classify a HandLandmarkResult or safely emit NO_HAND / UNKNOWN."""
        ts_now = time.monotonic() if now_s is None else now_s

        if not self.is_ready:
            self.reset_temporal_state()
            return HandClassificationOutput(
                prediction=HandPrediction(
                    gesture=HandGestureLabel.UNKNOWN,
                    confidence=0.0,
                    timestamp_s=ts_now,
                    hand_detected=False,
                    valid=False,
                ),
                probabilities={},
                top_margin=0.0,
                raw_label=HandGestureLabel.UNKNOWN,
                stable_label=HandGestureLabel.UNKNOWN,
                rejected_reason="model_not_loaded",
            )

        if landmark_result is None or not landmark_result.valid:
            self.reset_temporal_state()
            return HandClassificationOutput(
                prediction=HandPrediction(
                    gesture=HandGestureLabel.UNKNOWN,
                    confidence=0.0,
                    timestamp_s=ts_now,
                    hand_detected=False,
                    valid=False,
                ),
                probabilities={},
                top_margin=0.0,
                raw_label=HandGestureLabel.UNKNOWN,
                stable_label=HandGestureLabel.UNKNOWN,
                rejected_reason="invalid_landmark_result",
            )

        if getattr(landmark_result, "hand_count", 1) > 1:
            # Ambiguous multiple hands in view -> fail safely to UNKNOWN/STOP.
            self.reset_temporal_state()
            return HandClassificationOutput(
                prediction=HandPrediction(
                    gesture=HandGestureLabel.UNKNOWN,
                    confidence=0.0,
                    timestamp_s=ts_now,
                    hand_detected=True,
                    valid=True,
                ),
                probabilities={},
                top_margin=0.0,
                raw_label=HandGestureLabel.UNKNOWN,
                stable_label=HandGestureLabel.UNKNOWN,
                rejected_reason="multi_hand_ambiguity_stop",
            )

        if not landmark_result.hand_detected or landmark_result.landmarks is None:
            # Immediate invalidation on tracking loss.
            self.reset_temporal_state()
            return HandClassificationOutput(
                prediction=HandPrediction(
                    gesture=HandGestureLabel.NO_HAND,
                    confidence=0.0,
                    timestamp_s=ts_now,
                    hand_detected=False,
                    valid=True,
                ),
                probabilities={},
                top_margin=0.0,
                raw_label=HandGestureLabel.NO_HAND,
                stable_label=HandGestureLabel.NO_HAND,
                rejected_reason="no_hand_detected",
            )

        # Reject stale predictions based on frame timestamp if clock shares monotonic origin.
        frame_ts_s = landmark_result.timestamp_ms / 1000.0
        if (ts_now - frame_ts_s) > self.config.max_prediction_age_s and frame_ts_s > 0:
            # Note: callers using wall-clock timestamp_ms can pass matching now_s;
            # OpenCVCamera uses monotonic seconds, so ts_now - frame_ts_s is exact age.
            self.reset_temporal_state()
            return HandClassificationOutput(
                prediction=HandPrediction(
                    gesture=HandGestureLabel.UNKNOWN,
                    confidence=0.0,
                    timestamp_s=ts_now,
                    hand_detected=True,
                    valid=False,
                ),
                probabilities={},
                top_margin=0.0,
                raw_label=HandGestureLabel.UNKNOWN,
                stable_label=HandGestureLabel.UNKNOWN,
                rejected_reason="stale_prediction",
            )

        stab_handedness, handed_conf, track_consistent = self._stabilize_handedness(landmark_result)
        feat_handed = stab_handedness if stab_handedness in ("Left", "Right") else landmark_result.handedness
        try:
            feat = extract_feature_vector(
                landmark_result.landmarks,
                self._schema_version,
                handedness=feat_handed,
                image_width=image_width,
                image_height=image_height,
            )
            feat = apply_checkpoint_standardization(feat, self._metadata)
            tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self.reset_temporal_state()
            return HandClassificationOutput(
                prediction=HandPrediction(
                    gesture=HandGestureLabel.UNKNOWN,
                    confidence=0.0,
                    timestamp_s=ts_now,
                    hand_detected=True,
                    valid=False,
                ),
                probabilities={},
                top_margin=0.0,
                raw_label=HandGestureLabel.UNKNOWN,
                stable_label=HandGestureLabel.UNKNOWN,
                rejected_reason=f"feature_or_inference_error:{exc}",
            )

        prob_map = {name: float(probs[i]) for i, name in enumerate(self._class_names)}
        sorted_idx = probs.argsort()[::-1]
        top3 = tuple(
            (self._class_names[int(idx)], round(float(probs[int(idx)]), 4))
            for idx in sorted_idx[:3]
        )
        top1_idx = int(sorted_idx[0])
        top1_conf = float(probs[top1_idx])
        top2_conf = float(probs[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
        margin = top1_conf - top2_conf
        raw_label = HandGestureLabel(self._class_names[top1_idx])

        rejected_reason: Optional[str] = None
        if top1_conf < self._min_confidence:
            rejected_reason = f"low_confidence:{top1_conf:.3f}<{self._min_confidence:.3f}"
            accepted_label = HandGestureLabel.UNKNOWN
        elif margin < self._min_margin:
            rejected_reason = f"low_margin:{margin:.3f}<{self._min_margin:.3f}"
            accepted_label = HandGestureLabel.UNKNOWN
        else:
            accepted_label = raw_label

        self._history.append(accepted_label)
        if (
            accepted_label != HandGestureLabel.UNKNOWN
            and self._history.count(accepted_label) >= self.config.stability_required
        ):
            stable_label = accepted_label
        else:
            stable_label = HandGestureLabel.UNKNOWN
            if rejected_reason is None:
                rejected_reason = "awaiting_temporal_stability"

        return HandClassificationOutput(
            prediction=HandPrediction(
                gesture=stable_label,
                confidence=top1_conf if stable_label != HandGestureLabel.UNKNOWN else 0.0,
                timestamp_s=ts_now,
                hand_detected=True,
                valid=True,
            ),
            probabilities=prob_map,
            top_margin=margin,
            raw_label=raw_label,
            stable_label=stable_label,
            rejected_reason=rejected_reason,
            inference_latency_ms=infer_ms,
            top3_probabilities=top3,
            handedness=stab_handedness,
            handedness_confidence=round(float(handed_conf), 4),
            tracking_consistent=track_consistent,
        )

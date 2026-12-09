"""Discrete four-target gaze classification for the Reach3 2x2 patient interface.

Evaluates five lightweight classifiers on independent validation samples using the
actual rendered Reach3 tile centers and boundaries, with ambiguity rejection and
zero weakening of the 90% per-target approval gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.iot.patient_ui import REACH_2D_BOUNDS

REACH3_TILE_LABELS: Tuple[str, ...] = ("TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")
REACH3_TILE_CENTERS: Tuple[Tuple[float, float], ...] = tuple(
    (round(0.5 * (x1 + x2), 4), round(0.5 * (y1 + y2), 4))
    for (x1, y1, x2, y2) in REACH_2D_BOUNDS
)
REACH3_QUADRANT_TARGETS: Tuple[Tuple[str, float, float], ...] = tuple(
    (lbl, cx, cy) for lbl, (cx, cy) in zip(REACH3_TILE_LABELS, REACH3_TILE_CENTERS)
)


@dataclass(frozen=True)
class DiscreteFourTargetPrediction:
    target_idx: Optional[int]
    label: str
    confidence: float
    margin: float
    accepted: bool
    center_xy: Optional[Tuple[float, float]]
    reason: str


def label_from_xy(xy: Sequence[float]) -> int:
    """Map normalized (x, y) coordinates to quadrant index 0..3."""
    x, y = float(xy[0]), float(xy[1])
    col = 0 if x < 0.5 else 1
    row = 0 if y < 0.5 else 1
    return row * 2 + col


def _standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(X, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    std = np.where(std < 1e-4, 1.0, std)
    return (arr - mean) / std, mean, std


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _fit_logistic_l2(
    Z: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    *,
    l2: float = 0.25,
    steps: int = 250,
    lr: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = Z.shape
    W = np.zeros((d, num_classes), dtype=np.float64)
    b = np.zeros(num_classes, dtype=np.float64)
    Y_onehot = np.eye(num_classes, dtype=np.float64)[y]
    for _ in range(steps):
        probs = _softmax(Z @ W + b)
        diff = (probs - Y_onehot) / max(1, n)
        W -= lr * (Z.T @ diff + l2 * W)
        b -= lr * np.sum(diff, axis=0)
    return W, b


class _BaseDiscreteFourTarget:
    name: str = "base"

    def __init__(self, *, min_confidence: float = 0.52, min_margin: float = 0.12) -> None:
        self.min_confidence = float(min_confidence)
        self.min_margin = float(min_margin)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.input_dim: int = 0

    def _transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        return (arr - self.mean) / self.std

    def _probs_to_prediction(
        self, probs: np.ndarray, *, input_confidence: float = 1.0
    ) -> DiscreteFourTargetPrediction:
        if input_confidence < 0.45:
            return DiscreteFourTargetPrediction(
                None, "AMBIGUOUS", float(input_confidence), 0.0, False, None, "low_input_confidence"
            )
        order = np.argsort(probs)[::-1]
        best_idx = int(order[0])
        p1 = float(probs[best_idx])
        p2 = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        margin = p1 - p2
        if p1 < self.min_confidence or margin < self.min_margin:
            return DiscreteFourTargetPrediction(
                None, "AMBIGUOUS", p1, margin, False, None,
                f"ambiguous(p={p1:.2f},m={margin:.2f})",
            )
        return DiscreteFourTargetPrediction(
            best_idx,
            REACH3_TILE_LABELS[best_idx],
            p1,
            margin,
            True,
            REACH3_TILE_CENTERS[best_idx],
            "accepted",
        )

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_one(self, feat: np.ndarray, *, input_confidence: float = 1.0) -> DiscreteFourTargetPrediction:
        probs = self.predict_probs(np.asarray(feat, dtype=np.float64).reshape(1, -1))[0]
        return self._probs_to_prediction(probs, input_confidence=input_confidence)

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError


class NearestCentroidFourTargetClassifier(_BaseDiscreteFourTarget):
    name = "nearest_centroid"

    def __init__(self, *, min_confidence: float = 0.42, min_margin: float = 0.08) -> None:
        super().__init__(min_confidence=min_confidence, min_margin=min_margin)
        self.centroids: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NearestCentroidFourTargetClassifier":
        Z, self.mean, self.std = _standardize_fit(X)
        self.input_dim = int(Z.shape[1])
        self.centroids = np.vstack([np.mean(Z[y == c], axis=0) for c in range(4)])
        return self

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform(X)
        assert self.centroids is not None
        dists = np.linalg.norm(Z[:, None, :] - self.centroids[None, :, :], axis=2)
        return _softmax(-dists)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.name,
            "input_dim": self.input_dim,
            "min_confidence": self.min_confidence,
            "min_margin": self.min_margin,
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "centroids": self.centroids.tolist() if self.centroids is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "NearestCentroidFourTargetClassifier":
        obj = cls(min_confidence=payload.get("min_confidence", 0.42), min_margin=payload.get("min_margin", 0.08))
        obj.input_dim = int(payload["input_dim"])
        obj.mean = np.asarray(payload["mean"], dtype=np.float64)
        obj.std = np.asarray(payload["std"], dtype=np.float64)
        obj.centroids = np.asarray(payload["centroids"], dtype=np.float64)
        return obj


class MahalanobisFourTargetClassifier(_BaseDiscreteFourTarget):
    name = "mahalanobis"

    def __init__(self, *, min_confidence: float = 0.48, min_margin: float = 0.10, reg: float = 0.35) -> None:
        super().__init__(min_confidence=min_confidence, min_margin=min_margin)
        self.reg = float(reg)
        self.centroids: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MahalanobisFourTargetClassifier":
        Z, self.mean, self.std = _standardize_fit(X)
        self.input_dim = int(Z.shape[1])
        self.centroids = np.vstack([np.mean(Z[y == c], axis=0) for c in range(4)])
        residuals = np.vstack([Z[y == c] - self.centroids[c] for c in range(4)])
        cov = (residuals.T @ residuals) / max(1, len(residuals) - 4) + self.reg * np.eye(self.input_dim)
        self.inv_cov = np.linalg.pinv(cov)
        return self

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform(X)
        assert self.centroids is not None and self.inv_cov is not None
        dists = np.zeros((Z.shape[0], 4), dtype=np.float64)
        for c in range(4):
            diff = Z - self.centroids[c]
            dists[:, c] = np.sqrt(np.maximum(0.0, np.sum((diff @ self.inv_cov) * diff, axis=1)))
        return _softmax(-dists)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.name,
            "input_dim": self.input_dim,
            "min_confidence": self.min_confidence,
            "min_margin": self.min_margin,
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "centroids": self.centroids.tolist() if self.centroids is not None else [],
            "inv_cov": self.inv_cov.tolist() if self.inv_cov is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "MahalanobisFourTargetClassifier":
        obj = cls(min_confidence=payload.get("min_confidence", 0.48), min_margin=payload.get("min_margin", 0.10))
        obj.input_dim = int(payload["input_dim"])
        obj.mean = np.asarray(payload["mean"], dtype=np.float64)
        obj.std = np.asarray(payload["std"], dtype=np.float64)
        obj.centroids = np.asarray(payload["centroids"], dtype=np.float64)
        obj.inv_cov = np.asarray(payload["inv_cov"], dtype=np.float64)
        return obj


class LogisticL2FourTargetClassifier(_BaseDiscreteFourTarget):
    name = "logistic_l2"

    def __init__(self, *, min_confidence: float = 0.50, min_margin: float = 0.12, l2: float = 0.25) -> None:
        super().__init__(min_confidence=min_confidence, min_margin=min_margin)
        self.l2 = float(l2)
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticL2FourTargetClassifier":
        Z, self.mean, self.std = _standardize_fit(X)
        self.input_dim = int(Z.shape[1])
        self.W, self.b = _fit_logistic_l2(Z, y, 4, l2=self.l2)
        return self

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform(X)
        assert self.W is not None and self.b is not None
        return _softmax(Z @ self.W + self.b)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.name,
            "input_dim": self.input_dim,
            "min_confidence": self.min_confidence,
            "min_margin": self.min_margin,
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "W": self.W.tolist() if self.W is not None else [],
            "b": self.b.tolist() if self.b is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "LogisticL2FourTargetClassifier":
        obj = cls(min_confidence=payload.get("min_confidence", 0.50), min_margin=payload.get("min_margin", 0.12))
        obj.input_dim = int(payload["input_dim"])
        obj.mean = np.asarray(payload["mean"], dtype=np.float64)
        obj.std = np.asarray(payload["std"], dtype=np.float64)
        obj.W = np.asarray(payload["W"], dtype=np.float64)
        obj.b = np.asarray(payload["b"], dtype=np.float64)
        return obj


class IndependentHVFourTargetClassifier(_BaseDiscreteFourTarget):
    """Independent horizontal (L/R) and vertical (T/B) binary logistic classifiers."""

    name = "independent_hv"

    def __init__(self, *, min_confidence: float = 0.50, min_margin: float = 0.10, l2: float = 0.30) -> None:
        super().__init__(min_confidence=min_confidence, min_margin=min_margin)
        self.l2 = float(l2)
        self.Wx: Optional[np.ndarray] = None
        self.bx: Optional[np.ndarray] = None
        self.Wy: Optional[np.ndarray] = None
        self.by: Optional[np.ndarray] = None
        self.x_cols: List[int] = []
        self.y_cols: List[int] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IndependentHVFourTargetClassifier":
        Z, self.mean, self.std = _standardize_fit(X)
        self.input_dim = int(Z.shape[1])
        # 7D layout: [yaw_rad(0), pitch_rad(1), iris_x(2), iris_y(3), head_yaw(4), head_pitch(5), head_roll(6)]
        self.x_cols = [0, 2, 4] if self.input_dim >= 7 else [0]
        self.y_cols = [1, 3, 5] if self.input_dim >= 7 else ([1] if self.input_dim >= 2 else [0])
        yx = (y % 2).astype(np.int64)
        yy = (y // 2).astype(np.int64)
        self.Wx, self.bx = _fit_logistic_l2(Z[:, self.x_cols], yx, 2, l2=self.l2)
        self.Wy, self.by = _fit_logistic_l2(Z[:, self.y_cols], yy, 2, l2=self.l2)
        return self

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform(X)
        assert self.Wx is not None and self.bx is not None and self.Wy is not None and self.by is not None
        px = _softmax(Z[:, self.x_cols] @ self.Wx + self.bx)
        py = _softmax(Z[:, self.y_cols] @ self.Wy + self.by)
        # Joint quadrant probabilities P(row, col) = P(row) * P(col)
        return np.column_stack([py[:, 0] * px[:, 0], py[:, 0] * px[:, 1], py[:, 1] * px[:, 0], py[:, 1] * px[:, 1]])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.name,
            "input_dim": self.input_dim,
            "min_confidence": self.min_confidence,
            "min_margin": self.min_margin,
            "x_cols": self.x_cols,
            "y_cols": self.y_cols,
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "Wx": self.Wx.tolist() if self.Wx is not None else [],
            "bx": self.bx.tolist() if self.bx is not None else [],
            "Wy": self.Wy.tolist() if self.Wy is not None else [],
            "by": self.by.tolist() if self.by is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "IndependentHVFourTargetClassifier":
        obj = cls(min_confidence=payload.get("min_confidence", 0.50), min_margin=payload.get("min_margin", 0.10))
        obj.input_dim = int(payload["input_dim"])
        obj.x_cols = list(payload["x_cols"])
        obj.y_cols = list(payload["y_cols"])
        obj.mean = np.asarray(payload["mean"], dtype=np.float64)
        obj.std = np.asarray(payload["std"], dtype=np.float64)
        obj.Wx = np.asarray(payload["Wx"], dtype=np.float64)
        obj.bx = np.asarray(payload["bx"], dtype=np.float64)
        obj.Wy = np.asarray(payload["Wy"], dtype=np.float64)
        obj.by = np.asarray(payload["by"], dtype=np.float64)
        return obj


class GeometricOnlyHVFourTargetClassifier(IndependentHVFourTargetClassifier):
    """Independent horizontal/vertical classifier using geometric iris + head-pose features only."""

    name = "geom_only_hv"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GeometricOnlyHVFourTargetClassifier":
        Z, self.mean, self.std = _standardize_fit(X)
        self.input_dim = int(Z.shape[1])
        # 7D layout: [yaw_rad(0), pitch_rad(1), iris_x(2), iris_y(3), head_yaw(4), head_pitch(5), head_roll(6)]
        self.x_cols = [2, 4] if self.input_dim >= 7 else [0]
        self.y_cols = [3, 5] if self.input_dim >= 7 else ([1] if self.input_dim >= 2 else [0])
        yx = (y % 2).astype(np.int64)
        yy = (y // 2).astype(np.int64)
        self.Wx, self.bx = _fit_logistic_l2(Z[:, self.x_cols], yx, 2, l2=self.l2)
        self.Wy, self.by = _fit_logistic_l2(Z[:, self.y_cols], yy, 2, l2=self.l2)
        return self


class GeomNeuralFusionFourTargetClassifier(_BaseDiscreteFourTarget):
    """Confidence-weighted fusion of GazeNet V4 neural and geometric eye-landmark classifiers."""

    name = "geom_neural_fusion"

    def __init__(self, *, min_confidence: float = 0.50, min_margin: float = 0.10, l2: float = 0.25) -> None:
        super().__init__(min_confidence=min_confidence, min_margin=min_margin)
        self.l2 = float(l2)
        self.Wn: Optional[np.ndarray] = None
        self.bn: Optional[np.ndarray] = None
        self.Wg: Optional[np.ndarray] = None
        self.bg: Optional[np.ndarray] = None
        self.neural_cols: List[int] = []
        self.geom_cols: List[int] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GeomNeuralFusionFourTargetClassifier":
        Z, self.mean, self.std = _standardize_fit(X)
        self.input_dim = int(Z.shape[1])
        self.neural_cols = [0, 1] if self.input_dim >= 2 else [0]
        self.geom_cols = [2, 3, 4, 5] if self.input_dim >= 6 else self.neural_cols
        self.Wn, self.bn = _fit_logistic_l2(Z[:, self.neural_cols], y, 4, l2=self.l2)
        self.Wg, self.bg = _fit_logistic_l2(Z[:, self.geom_cols], y, 4, l2=self.l2)
        return self

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform(X)
        assert self.Wn is not None and self.bn is not None and self.Wg is not None and self.bg is not None
        pn = _softmax(Z[:, self.neural_cols] @ self.Wn + self.bn)
        pg = _softmax(Z[:, self.geom_cols] @ self.Wg + self.bg)
        # Weight each branch by its own max-probability confidence
        wn = np.max(pn, axis=1, keepdims=True)
        wg = np.max(pg, axis=1, keepdims=True)
        return (wn * pn + wg * pg) / np.maximum(1e-6, wn + wg)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.name,
            "input_dim": self.input_dim,
            "min_confidence": self.min_confidence,
            "min_margin": self.min_margin,
            "neural_cols": self.neural_cols,
            "geom_cols": self.geom_cols,
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "Wn": self.Wn.tolist() if self.Wn is not None else [],
            "bn": self.bn.tolist() if self.bn is not None else [],
            "Wg": self.Wg.tolist() if self.Wg is not None else [],
            "bg": self.bg.tolist() if self.bg is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "GeomNeuralFusionFourTargetClassifier":
        obj = cls(min_confidence=payload.get("min_confidence", 0.50), min_margin=payload.get("min_margin", 0.10))
        obj.input_dim = int(payload["input_dim"])
        obj.neural_cols = list(payload["neural_cols"])
        obj.geom_cols = list(payload["geom_cols"])
        obj.mean = np.asarray(payload["mean"], dtype=np.float64)
        obj.std = np.asarray(payload["std"], dtype=np.float64)
        obj.Wn = np.asarray(payload["Wn"], dtype=np.float64)
        obj.bn = np.asarray(payload["bn"], dtype=np.float64)
        obj.Wg = np.asarray(payload["Wg"], dtype=np.float64)
        obj.bg = np.asarray(payload["bg"], dtype=np.float64)
        return obj


def discrete_classifier_from_dict(payload: Dict[str, Any]) -> _BaseDiscreteFourTarget:
    kind = str(payload.get("type", ""))
    mapping = {
        "nearest_centroid": NearestCentroidFourTargetClassifier,
        "mahalanobis": MahalanobisFourTargetClassifier,
        "logistic_l2": LogisticL2FourTargetClassifier,
        "independent_hv": IndependentHVFourTargetClassifier,
        "geom_only_hv": GeometricOnlyHVFourTargetClassifier,
        "geom_neural_fusion": GeomNeuralFusionFourTargetClassifier,
    }
    cls = mapping.get(kind)
    if cls is None:
        raise ValueError(f"Unknown discrete four-target classifier type: {kind!r}")
    return cls.from_dict(payload)


def evaluate_four_target_classifier(
    clf: _BaseDiscreteFourTarget,
    val_X: np.ndarray,
    val_y: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a discrete four-target classifier on independent validation samples."""
    cm = [[0 for _ in range(4)] for _ in range(4)]
    rejected_per_class = [0, 0, 0, 0]
    total_per_class = [0, 0, 0, 0]
    correct_per_class = [0, 0, 0, 0]

    for feat, true_idx_raw in zip(val_X, val_y):
        true_idx = int(true_idx_raw)
        total_per_class[true_idx] += 1
        pred = clf.predict_one(feat, input_confidence=1.0)
        if not pred.accepted or pred.target_idx is None:
            rejected_per_class[true_idx] += 1
            continue
        cm[true_idx][pred.target_idx] += 1
        if pred.target_idx == true_idx:
            correct_per_class[true_idx] += 1

    per_target_acc = {
        REACH3_TILE_LABELS[i]: round(correct_per_class[i] / max(1, total_per_class[i]), 4)
        for i in range(4)
    }
    total = sum(total_per_class)
    correct = sum(correct_per_class)
    rejected = sum(rejected_per_class)
    accepted_wrong = sum(
        cm[r][c] for r in range(4) for c in range(4) if r != c
    )
    overall_acc = round(correct / max(1, total), 4)
    min_target_acc = round(min(per_target_acc.values()), 4)
    return {
        "classifier": clf.name,
        "overall_accuracy": overall_acc,
        "min_per_target_accuracy": min_target_acc,
        "per_target_accuracy": per_target_acc,
        "confusion_matrix": cm,
        "ambiguous_rejection_rate": round(rejected / max(1, total), 4),
        "accepted_coverage": round(1.0 - (rejected / max(1, total)), 4),
        "false_activation_rate": round(accepted_wrong / max(1, total), 4),
        "approved": bool(min_target_acc >= 0.90 and all(t >= 1 for t in total_per_class)),
    }


def compare_four_target_classifiers(
    fit_X: np.ndarray,
    fit_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
) -> Dict[str, Any]:
    """Fit all five discrete classifiers and select the best on independent validation."""
    candidates: List[_BaseDiscreteFourTarget] = [
        IndependentHVFourTargetClassifier(),
        GeomNeuralFusionFourTargetClassifier(),
        LogisticL2FourTargetClassifier(),
        MahalanobisFourTargetClassifier(),
        NearestCentroidFourTargetClassifier(),
    ]
    evaluations: List[Tuple[_BaseDiscreteFourTarget, Dict[str, Any]]] = []
    for clf in candidates:
        clf.fit(fit_X, fit_y)
        ev = evaluate_four_target_classifier(clf, val_X, val_y)
        evaluations.append((clf, ev))

    ranked = sorted(
        evaluations,
        key=lambda item: (
            1 if item[1]["approved"] else 0,
            item[1]["min_per_target_accuracy"],
            item[1]["overall_accuracy"],
            -item[1]["false_activation_rate"],
        ),
        reverse=True,
    )
    best_clf, best_ev = ranked[0]
    return {
        "selected_classifier": best_clf,
        "selected_metrics": best_ev,
        "all_evaluations": [ev for _, ev in ranked],
    }


def select_and_evaluate_four_target_classifiers(
    fit_X: np.ndarray,
    fit_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
    *,
    n_folds: int = 3,
) -> Dict[str, Any]:
    """Select best classifier via internal CV on FIT only, then evaluate once on untouched VAL."""
    factories = (
        IndependentHVFourTargetClassifier,
        GeometricOnlyHVFourTargetClassifier,
        GeomNeuralFusionFourTargetClassifier,
        LogisticL2FourTargetClassifier,
        MahalanobisFourTargetClassifier,
        NearestCentroidFourTargetClassifier,
    )
    n = len(fit_X)
    folds = max(2, min(int(n_folds), n // 4))
    cv_scores: List[Tuple[Any, float, float]] = []
    for cls_factory in factories:
        fold_mins: List[float] = []
        fold_accs: List[float] = []
        for f in range(folds):
            mask_val = np.arange(n) % folds == f
            mask_tr = ~mask_val
            if len(np.unique(fit_y[mask_tr])) < 4 or len(np.unique(fit_y[mask_val])) < 4:
                continue
            c_fold = cls_factory().fit(fit_X[mask_tr], fit_y[mask_tr])
            ev_fold = evaluate_four_target_classifier(c_fold, fit_X[mask_val], fit_y[mask_val])
            fold_mins.append(ev_fold["min_per_target_accuracy"])
            fold_accs.append(ev_fold["overall_accuracy"])
        mean_min = float(np.mean(fold_mins)) if fold_mins else 0.0
        mean_acc = float(np.mean(fold_accs)) if fold_accs else 0.0
        cv_scores.append((cls_factory, mean_min, mean_acc))

    cv_scores.sort(key=lambda item: (item[1], item[2]), reverse=True)
    best_factory = cv_scores[0][0]
    selected_clf = best_factory().fit(fit_X, fit_y)
    heldout_metrics = evaluate_four_target_classifier(selected_clf, val_X, val_y)
    return {
        "selected_classifier": selected_clf,
        "selected_metrics": heldout_metrics,
        "cv_selection": [
            {"classifier": f.name, "cv_min_target": round(mn, 4), "cv_overall": round(oa, 4)}
            for f, mn, oa in cv_scores
        ],
    }


class DiscreteTargetStabilizer:
    """Lightweight target-level majority/hysteresis stabilizer for discrete 4-target selection."""

    def __init__(self, *, confirm_frames: int = 2, max_history: int = 5) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_history = max(self.confirm_frames, int(max_history))
        self.drop_frames = max(2, self.max_history - 1)
        self._history: List[Optional[int]] = []
        self._active_target: Optional[int] = None

    def reset(self) -> None:
        self._history.clear()
        self._active_target = None

    def update(self, pred: Optional[DiscreteFourTargetPrediction]) -> Optional[Tuple[float, float]]:
        if pred is None or not pred.accepted or pred.target_idx is None:
            self._history.append(None)
            if len(self._history) > self.max_history:
                self._history.pop(0)
            # Cancel focus promptly if recent frames are consistently ambiguous/lost
            if self._history.count(None) >= self.drop_frames:
                self._active_target = None
            return REACH3_TILE_CENTERS[self._active_target] if self._active_target is not None else None

        self._history.append(pred.target_idx)
        if len(self._history) > self.max_history:
            self._history.pop(0)

        if self._active_target == pred.target_idx:
            return REACH3_TILE_CENTERS[self._active_target]

        if self._history.count(pred.target_idx) >= self.confirm_frames:
            self._active_target = pred.target_idx
            return REACH3_TILE_CENTERS[self._active_target]

        return REACH3_TILE_CENTERS[self._active_target] if self._active_target is not None else None

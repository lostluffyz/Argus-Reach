"""9/16-point personalized screen calibration, Ridge vs Learned comparison, and large-target fallback."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.gaze.calibration import CURRENT_GAZE_CALIBRATION_SCHEMA, backup_calibration_file
from src.iot.protocol import SUPPORTED_CAREGIVER_REQUESTS

DEFAULT_SCREEN_CALIBRATION_PATH = Path("models/gaze/screen_calibration.json")
MIN_RELIABLE_FOUR_QUADRANT_ACC = 0.90
MIN_MLP_CALIBRATION_SAMPLES = 36

# Quadrant centers matching PatientCommunicationController simple 2x2 grid:
# Water (TL), Meal (TR), Washroom (BL), Help (BR)
FOUR_QUADRANT_CENTERS: Dict[str, Tuple[float, float]] = {
    "Water": (0.27, 0.34),
    "Meal": (0.73, 0.34),
    "Washroom": (0.27, 0.69),
    "Help": (0.73, 0.69),
}

FIVE_POINT_SCREEN_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("P5_C", 0.50, 0.50),
    ("P5_TL", 0.16, 0.16),
    ("P5_TR", 0.84, 0.16),
    ("P5_BL", 0.16, 0.84),
    ("P5_BR", 0.84, 0.84),
)

NINE_POINT_SCREEN_TARGETS: Tuple[Tuple[str, float, float], ...] = tuple(
    (f"P9_{r}_{c}", x, y)
    for r, y in enumerate((0.15, 0.50, 0.85))
    for c, x in enumerate((0.15, 0.50, 0.85))
)

SIXTEEN_POINT_SCREEN_TARGETS: Tuple[Tuple[str, float, float], ...] = tuple(
    (f"P16_{r}_{c}", x, y)
    for r, y in enumerate((0.12, 0.37, 0.63, 0.88))
    for c, x in enumerate((0.12, 0.37, 0.63, 0.88))
)

TWENTY_FIVE_POINT_SCREEN_TARGETS: Tuple[Tuple[str, float, float], ...] = tuple(
    (f"P25_{r}_{c}", round(x, 3), round(y, 3))
    for r, y in enumerate((0.10, 0.30, 0.50, 0.70, 0.90))
    for c, x in enumerate((0.10, 0.30, 0.50, 0.70, 0.90))
)


def get_screen_calibration_targets(
    num_points: int = 9,
    *,
    randomize: bool = False,
    seed: Optional[int] = None,
) -> Tuple[Tuple[str, float, float], ...]:
    """Return 5, 9, 16, or 25-point normalized calibration targets, optionally randomized."""
    import random

    mapping = {
        5: FIVE_POINT_SCREEN_TARGETS,
        9: NINE_POINT_SCREEN_TARGETS,
        16: SIXTEEN_POINT_SCREEN_TARGETS,
        25: TWENTY_FIVE_POINT_SCREEN_TARGETS,
    }
    if int(num_points) not in mapping:
        raise ValueError(f"Unsupported calibration point count: {num_points}; expected 5, 9, 16, or 25")
    pts = list(mapping[int(num_points)])
    if randomize:
        random.Random(seed).shuffle(pts)
    return tuple(pts)

# Independent off-grid validation targets never used for fitting Ridge or Learned layers.
INDEPENDENT_VALIDATION_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("VAL_TL", 0.28, 0.28),
    ("VAL_TR", 0.72, 0.28),
    ("VAL_BL", 0.28, 0.72),
    ("VAL_BR", 0.72, 0.72),
)


def screen_calibration_path_for_backend(
    backend_name: str,
    base_dir: Path = Path("models/gaze"),
) -> Path:
    """Return a backend-scoped persistent calibration file path."""
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(backend_name).strip().lower())
    return Path(base_dir) / f"screen_calibration_{safe or 'geometric'}.json"


def expand_gaze_linear_features(features: np.ndarray) -> np.ndarray:
    """Expand (N, D) gaze features into [1, f_0, ..., f_{D-1}]."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return np.column_stack((np.ones((len(arr), 1), dtype=np.float64), arr))


def expand_gaze_poly_features(yaw_pitch: np.ndarray) -> np.ndarray:
    """Expand (N, 2) -> [1, y, p, y^2, y*p, p^2], or (N, D>2) -> [1, f..., f^2]."""
    arr = np.asarray(yaw_pitch, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 2:
        y = arr[:, 0]
        p = arr[:, 1]
        return np.column_stack((np.ones_like(y), y, p, y * y, y * p, p * p))
    return np.column_stack((np.ones((len(arr), 1), dtype=np.float64), arr, arr * arr))


class _StandardizedRidgeBase:
    """Shared training-standardized closed-form Ridge regression mapper."""

    calibrator_type = "ridge_regression"
    use_poly = True

    def __init__(self, alpha: float = 1e-2) -> None:
        self.alpha = float(alpha)
        self._weights: Optional[np.ndarray] = None
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self.input_dim: int = 2
        self.schema_version: str = CURRENT_GAZE_CALIBRATION_SCHEMA
        self.gaze_backend: str = "geometric"

    @property
    def is_fitted(self) -> bool:
        return self._weights is not None and self._feat_mean is not None and self._feat_std is not None

    def _expand(self, features: np.ndarray) -> np.ndarray:
        return expand_gaze_poly_features(features) if self.use_poly else expand_gaze_linear_features(features)

    def _standardize(self, X: np.ndarray, *, fit: bool = False) -> np.ndarray:
        feats = X[:, 1:]
        if fit or self._feat_mean is None or self._feat_std is None:
            self._feat_mean = np.mean(feats, axis=0)
            self._feat_std = np.maximum(np.std(feats, axis=0), 1e-6)
        norm_feats = (feats - self._feat_mean) / self._feat_std
        return np.column_stack((X[:, 0], norm_feats))

    def fit(self, yaw_pitch: np.ndarray, screen_xy: np.ndarray) -> Any:
        arr = np.asarray(yaw_pitch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        self.input_dim = int(arr.shape[1])
        X = self._standardize(self._expand(arr), fit=True)
        Y = np.asarray(screen_xy, dtype=np.float64)
        reg = self.alpha * np.eye(X.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        self._weights = np.linalg.solve(X.T @ X + reg, X.T @ Y)
        return self

    def predict(self, yaw_pitch: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before predict()")
        X = self._standardize(self._expand(yaw_pitch), fit=False)
        preds = X @ self._weights  # type: ignore[operator]
        return np.clip(preds, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError(f"Cannot serialize unfitted {self.__class__.__name__}")
        return {
            "calibrator_type": self.calibrator_type,
            "schema_version": self.schema_version,
            "gaze_backend": self.gaze_backend,
            "input_dim": int(self.input_dim),
            "alpha": self.alpha,
            "weights": self._weights.tolist(),  # type: ignore[union-attr]
            "feat_mean": self._feat_mean.tolist(),  # type: ignore[union-attr]
            "feat_std": self._feat_std.tolist(),  # type: ignore[union-attr]
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> Any:
        obj = cls(alpha=float(payload.get("alpha", 1e-2)))
        obj._weights = np.asarray(payload["weights"], dtype=np.float64)
        obj._feat_mean = np.asarray(payload["feat_mean"], dtype=np.float64)
        obj._feat_std = np.asarray(payload["feat_std"], dtype=np.float64)
        obj.input_dim = int(payload.get("input_dim", 2))
        obj.schema_version = str(payload.get("schema_version", "unknown"))
        obj.gaze_backend = str(payload.get("gaze_backend", "geometric"))
        return obj


class LinearRidgeScreenCalibrator(_StandardizedRidgeBase):
    """Standardized linear Ridge calibrator [1, f...] -> (x, y)."""

    calibrator_type = "linear_ridge"
    use_poly = False


class RidgeScreenCalibrator(_StandardizedRidgeBase):
    """Standardized 2nd-order polynomial Ridge calibrator -> (x, y)."""

    calibrator_type = "ridge_regression"
    use_poly = True


class RobustHuberScreenCalibrator(_StandardizedRidgeBase):
    """Iteratively Reweighted Least Squares (Huber loss) Ridge calibrator resistant to outliers."""

    calibrator_type = "robust_regression"
    use_poly = True

    def __init__(self, alpha: float = 5e-2, delta: float = 0.05, n_iters: int = 8) -> None:
        super().__init__(alpha=alpha)
        self.delta = float(delta)
        self.n_iters = int(n_iters)

    def fit(self, yaw_pitch: np.ndarray, screen_xy: np.ndarray) -> "RobustHuberScreenCalibrator":
        arr = np.asarray(yaw_pitch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        self.input_dim = int(arr.shape[1])
        X = self._standardize(self._expand(arr), fit=True)
        Y = np.asarray(screen_xy, dtype=np.float64)
        reg = self.alpha * np.eye(X.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        w = np.linalg.solve(X.T @ X + reg, X.T @ Y)
        for _ in range(self.n_iters):
            res = np.linalg.norm(X @ w - Y, axis=1)
            weights = np.where(res <= self.delta, 1.0, self.delta / np.maximum(res, 1e-8))
            Xw = X * weights[:, None]
            w = np.linalg.solve(Xw.T @ X + reg, Xw.T @ Y)
        self._weights = w
        return self


class IndependentXYRidgeCalibrator:
    """Grouped-target CV calibrator fitting horizontal X and vertical Y independently."""

    calibrator_type = "independent_xy_ridge"

    def __init__(self, alpha_x: float = 0.1, alpha_y: float = 0.5) -> None:
        self.alpha_x = float(alpha_x)
        self.alpha_y = float(alpha_y)
        self.poly_x: bool = True
        self.poly_y: bool = False
        self._wx: Optional[np.ndarray] = None
        self._wy: Optional[np.ndarray] = None
        self._lin_mean: Optional[np.ndarray] = None
        self._lin_std: Optional[np.ndarray] = None
        self._poly_mean: Optional[np.ndarray] = None
        self._poly_std: Optional[np.ndarray] = None
        self.input_dim: int = 2
        self.schema_version: str = CURRENT_GAZE_CALIBRATION_SCHEMA
        self.gaze_backend: str = "geometric"

    @property
    def is_fitted(self) -> bool:
        return self._wx is not None and self._wy is not None

    def _design(self, features: np.ndarray, *, use_poly: bool, fit: bool = False) -> np.ndarray:
        raw_x = expand_gaze_poly_features(features) if use_poly else expand_gaze_linear_features(features)
        feats = raw_x[:, 1:]
        if use_poly:
            if fit or self._poly_mean is None or self._poly_std is None:
                self._poly_mean = np.mean(feats, axis=0)
                self._poly_std = np.maximum(np.std(feats, axis=0), 1e-6)
            m, s = self._poly_mean, self._poly_std
        else:
            if fit or self._lin_mean is None or self._lin_std is None:
                self._lin_mean = np.mean(feats, axis=0)
                self._lin_std = np.maximum(np.std(feats, axis=0), 1e-6)
            m, s = self._lin_mean, self._lin_std
        return np.column_stack((raw_x[:, 0], (feats - m) / s))

    @staticmethod
    def _solve_1d(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        reg = float(alpha) * np.eye(X.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ y)

    def _select_axis_hyperparams(
        self,
        arr: np.ndarray,
        y_col: np.ndarray,
        groups: np.ndarray,
        *,
        default_alpha: float,
    ) -> Tuple[bool, float]:
        unique_groups = np.unique(groups)
        if len(unique_groups) < 4:
            return False, default_alpha
        best_err = float("inf")
        best_cfg = (False, default_alpha)
        for use_poly in (False, True):
            for alpha in (0.05, 0.25, 1.0, 4.0):
                sq_errs: List[float] = []
                for gid in unique_groups:
                    tr_mask = groups != gid
                    va_mask = groups == gid
                    X_tr_raw = expand_gaze_poly_features(arr[tr_mask]) if use_poly else expand_gaze_linear_features(arr[tr_mask])
                    X_va_raw = expand_gaze_poly_features(arr[va_mask]) if use_poly else expand_gaze_linear_features(arr[va_mask])
                    f_tr = X_tr_raw[:, 1:]
                    m = np.mean(f_tr, axis=0)
                    s = np.maximum(np.std(f_tr, axis=0), 1e-6)
                    X_tr = np.column_stack((X_tr_raw[:, 0], (f_tr - m) / s))
                    X_va = np.column_stack((X_va_raw[:, 0], (X_va_raw[:, 1:] - m) / s))
                    w = self._solve_1d(X_tr, y_col[tr_mask], alpha)
                    preds = np.clip(X_va @ w, 0.0, 1.0)
                    sq_errs.extend(((preds - y_col[va_mask]) ** 2).tolist())
                mse = float(np.mean(sq_errs)) if sq_errs else float("inf")
                if mse < best_err:
                    best_err = mse
                    best_cfg = (use_poly, alpha)
        return best_cfg

    def fit(self, yaw_pitch: np.ndarray, screen_xy: np.ndarray) -> "IndependentXYRidgeCalibrator":
        arr = np.asarray(yaw_pitch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        Y = np.asarray(screen_xy, dtype=np.float64)
        self.input_dim = int(arr.shape[1])
        keys = [f"{round(float(x), 3)}_{round(float(y), 3)}" for x, y in Y]
        _, groups = np.unique(keys, return_inverse=True)

        self.poly_x, self.alpha_x = self._select_axis_hyperparams(arr, Y[:, 0], groups, default_alpha=self.alpha_x)
        self.poly_y, self.alpha_y = self._select_axis_hyperparams(arr, Y[:, 1], groups, default_alpha=self.alpha_y)

        X_lin = self._design(arr, use_poly=False, fit=True)
        X_poly = self._design(arr, use_poly=True, fit=True)
        self._wx = self._solve_1d(X_poly if self.poly_x else X_lin, Y[:, 0], self.alpha_x)
        self._wy = self._solve_1d(X_poly if self.poly_y else X_lin, Y[:, 1], self.alpha_y)
        return self

    def predict(self, yaw_pitch: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("IndependentXYRidgeCalibrator must be fitted before predict()")
        arr = np.asarray(yaw_pitch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        Xx = self._design(arr, use_poly=self.poly_x, fit=False)
        Xy = self._design(arr, use_poly=self.poly_y, fit=False)
        px = np.clip(Xx @ self._wx, 0.0, 1.0)  # type: ignore[operator]
        py = np.clip(Xy @ self._wy, 0.0, 1.0)  # type: ignore[operator]
        return np.column_stack((px, py)).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize unfitted IndependentXYRidgeCalibrator")
        return {
            "calibrator_type": self.calibrator_type,
            "schema_version": self.schema_version,
            "gaze_backend": self.gaze_backend,
            "input_dim": int(self.input_dim),
            "alpha_x": self.alpha_x,
            "alpha_y": self.alpha_y,
            "poly_x": self.poly_x,
            "poly_y": self.poly_y,
            "wx": self._wx.tolist(),  # type: ignore[union-attr]
            "wy": self._wy.tolist(),  # type: ignore[union-attr]
            "lin_mean": self._lin_mean.tolist() if self._lin_mean is not None else [],
            "lin_std": self._lin_std.tolist() if self._lin_std is not None else [],
            "poly_mean": self._poly_mean.tolist() if self._poly_mean is not None else [],
            "poly_std": self._poly_std.tolist() if self._poly_std is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "IndependentXYRidgeCalibrator":
        obj = cls(alpha_x=float(payload.get("alpha_x", 0.1)), alpha_y=float(payload.get("alpha_y", 0.5)))
        obj.poly_x = bool(payload.get("poly_x", True))
        obj.poly_y = bool(payload.get("poly_y", False))
        obj._wx = np.asarray(payload["wx"], dtype=np.float64)
        obj._wy = np.asarray(payload["wy"], dtype=np.float64)
        obj._lin_mean = np.asarray(payload["lin_mean"], dtype=np.float64) if payload.get("lin_mean") else None
        obj._lin_std = np.asarray(payload["lin_std"], dtype=np.float64) if payload.get("lin_std") else None
        obj._poly_mean = np.asarray(payload["poly_mean"], dtype=np.float64) if payload.get("poly_mean") else None
        obj._poly_std = np.asarray(payload["poly_std"], dtype=np.float64) if payload.get("poly_std") else None
        obj.input_dim = int(payload.get("input_dim", 2))
        obj.schema_version = str(payload.get("schema_version", "unknown"))
        obj.gaze_backend = str(payload.get("gaze_backend", "geometric"))
        return obj


class ResidualPersonalizedCalibrator:
    """Linear Ridge base + lightweight regularized nonlinear residual personalization."""

    calibrator_type = "residual_personalization"

    def __init__(self, base_alpha: float = 5e-2, residual_alpha: float = 2e-1) -> None:
        self.base_alpha = float(base_alpha)
        self.residual_alpha = float(residual_alpha)
        self._base = LinearRidgeScreenCalibrator(alpha=base_alpha)
        self._res_weights: Optional[np.ndarray] = None
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self.input_dim: int = 2
        self.schema_version: str = CURRENT_GAZE_CALIBRATION_SCHEMA
        self.gaze_backend: str = "geometric"

    @property
    def is_fitted(self) -> bool:
        return self._base.is_fitted and self._res_weights is not None

    def _standardize_poly(self, features: np.ndarray, *, fit: bool = False) -> np.ndarray:
        Xp = expand_gaze_poly_features(features)
        feats = Xp[:, 1:]
        if fit or self._feat_mean is None or self._feat_std is None:
            self._feat_mean = np.mean(feats, axis=0)
            self._feat_std = np.maximum(np.std(feats, axis=0), 1e-6)
        return np.column_stack((Xp[:, 0], (feats - self._feat_mean) / self._feat_std))

    def fit(self, yaw_pitch: np.ndarray, screen_xy: np.ndarray) -> "ResidualPersonalizedCalibrator":
        arr = np.asarray(yaw_pitch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        self.input_dim = int(arr.shape[1])
        Y = np.asarray(screen_xy, dtype=np.float64)
        self._base.fit(arr, Y)
        base_pred = self._base.predict(arr).astype(np.float64)
        residual_y = Y - base_pred
        Xp = self._standardize_poly(arr, fit=True)
        reg = self.residual_alpha * np.eye(Xp.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        self._res_weights = np.linalg.solve(Xp.T @ Xp + reg, Xp.T @ residual_y)
        return self

    def predict(self, yaw_pitch: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("ResidualPersonalizedCalibrator must be fitted before predict()")
        base_pred = self._base.predict(yaw_pitch).astype(np.float64)
        Xp = self._standardize_poly(yaw_pitch, fit=False)
        res_pred = Xp @ self._res_weights  # type: ignore[operator]
        return np.clip(base_pred + res_pred, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize unfitted ResidualPersonalizedCalibrator")
        return {
            "calibrator_type": self.calibrator_type,
            "schema_version": self.schema_version,
            "gaze_backend": self.gaze_backend,
            "input_dim": int(self.input_dim),
            "base_alpha": self.base_alpha,
            "residual_alpha": self.residual_alpha,
            "base_payload": self._base.to_dict(),
            "res_weights": self._res_weights.tolist(),  # type: ignore[union-attr]
            "feat_mean": self._feat_mean.tolist(),  # type: ignore[union-attr]
            "feat_std": self._feat_std.tolist(),  # type: ignore[union-attr]
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ResidualPersonalizedCalibrator":
        obj = cls(
            base_alpha=float(payload.get("base_alpha", 5e-2)),
            residual_alpha=float(payload.get("residual_alpha", 2e-1)),
        )
        obj._base = LinearRidgeScreenCalibrator.from_dict(payload["base_payload"])
        obj._res_weights = np.asarray(payload["res_weights"], dtype=np.float64)
        obj._feat_mean = np.asarray(payload["feat_mean"], dtype=np.float64)
        obj._feat_std = np.asarray(payload["feat_std"], dtype=np.float64)
        obj.input_dim = int(payload.get("input_dim", 2))
        obj.schema_version = str(payload.get("schema_version", "unknown"))
        obj.gaze_backend = str(payload.get("gaze_backend", "geometric"))
        return obj


class LearnedScreenCalibrationLayer(nn.Module):
    """Lightweight learned residual MLP screen calibrator over expanded gaze features."""

    def __init__(self, in_features: int = 6, hidden_dim: int = 24) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.linear = nn.Linear(in_features, 2)
        self.residual = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + 0.5 * self.residual(x)


class LearnedScreenCalibrator:
    """PyTorch trainer/predictor wrapper for standardized LearnedScreenCalibrationLayer."""

    def __init__(self, epochs: int = 250, lr: float = 2e-2, weight_decay: float = 1e-3, seed: int = 42) -> None:
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.model: Optional[LearnedScreenCalibrationLayer] = None
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self.input_dim: int = 2
        self.expanded_dim: int = 6
        self.schema_version: str = CURRENT_GAZE_CALIBRATION_SCHEMA
        self.gaze_backend: str = "geometric"

    @property
    def is_fitted(self) -> bool:
        return self.model is not None and self._feat_mean is not None and self._feat_std is not None

    def _standardize(self, X: np.ndarray, *, fit: bool = False) -> np.ndarray:
        feats = X[:, 1:]
        if fit or self._feat_mean is None or self._feat_std is None:
            self._feat_mean = np.mean(feats, axis=0)
            self._feat_std = np.maximum(np.std(feats, axis=0), 1e-6)
        return np.column_stack((X[:, 0], (feats - self._feat_mean) / self._feat_std))

    def fit(self, yaw_pitch: np.ndarray, screen_xy: np.ndarray) -> "LearnedScreenCalibrator":
        torch.manual_seed(self.seed)
        arr = np.asarray(yaw_pitch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        self.input_dim = int(arr.shape[1])
        X_np = self._standardize(expand_gaze_poly_features(arr), fit=True)
        self.expanded_dim = int(X_np.shape[1])
        X = torch.tensor(X_np, dtype=torch.float32)
        Y = torch.tensor(np.asarray(screen_xy, dtype=np.float32), dtype=torch.float32)
        model = LearnedScreenCalibrationLayer(in_features=self.expanded_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs), eta_min=1e-4)
        model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(X), Y, beta=0.005)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        self.model = model
        return self

    def predict(self, yaw_pitch: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LearnedScreenCalibrator must be fitted before predict()")
        X_np = self._standardize(expand_gaze_poly_features(yaw_pitch), fit=False)
        X = torch.tensor(X_np, dtype=torch.float32)
        with torch.no_grad():
            preds = self.model(X).numpy()  # type: ignore[misc]
        return np.clip(preds, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize unfitted LearnedScreenCalibrator")
        return {
            "calibrator_type": "learned_calibration_layer",
            "schema_version": self.schema_version,
            "gaze_backend": self.gaze_backend,
            "input_dim": int(self.input_dim),
            "expanded_dim": int(self.expanded_dim),
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "feat_mean": self._feat_mean.tolist(),  # type: ignore[union-attr]
            "feat_std": self._feat_std.tolist(),  # type: ignore[union-attr]
            "state_dict": {k: v.cpu().tolist() for k, v in self.model.state_dict().items()},  # type: ignore[union-attr]
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "LearnedScreenCalibrator":
        obj = cls(
            epochs=int(payload.get("epochs", 250)),
            lr=float(payload.get("lr", 2e-2)),
            weight_decay=float(payload.get("weight_decay", 1e-3)),
            seed=int(payload.get("seed", 42)),
        )
        obj._feat_mean = np.asarray(payload["feat_mean"], dtype=np.float64)
        obj._feat_std = np.asarray(payload["feat_std"], dtype=np.float64)
        obj.input_dim = int(payload.get("input_dim", 2))
        obj.expanded_dim = int(payload.get("expanded_dim", int(obj._feat_mean.shape[0]) + 1))
        obj.schema_version = str(payload.get("schema_version", "unknown"))
        obj.gaze_backend = str(payload.get("gaze_backend", "geometric"))
        model = LearnedScreenCalibrationLayer(in_features=obj.expanded_dim)
        sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in payload["state_dict"].items()}
        model.load_state_dict(sd)
        model.eval()
        obj.model = model
        return obj


@dataclass(frozen=True)
class CursorEvaluationMetrics:
    """Comprehensive evaluation of screen calibration, jitter, selection, and fallback mode."""

    calibrator_name: str
    screen_rmse_norm: float
    screen_rmse_px: float
    estimated_angular_error_deg: float
    cursor_jitter_norm: float
    cursor_jitter_px: float
    selection_success_rate: float
    accidental_selection_rate: float
    tracking_loss_safe_rate: float
    use_large_target_fallback: bool
    recommended_mode: str
    horizontal_rmse_norm: float = 0.0
    vertical_rmse_norm: float = 0.0
    per_region_error: Optional[Dict[str, float]] = None
    valid_sample_ratio: float = 1.0
    calibration_coverage: float = 1.0
    axis_dynamic_range: Optional[Tuple[float, float]] = None
    calibration_confidence: float = 0.0
    failure_reasons: Tuple[str, ...] = ()


def validate_calibration_diversity(
    features: np.ndarray,
    screen_xy: np.ndarray,
    *,
    expected_targets_count: int = 9,
    min_std_x: float = 0.006,
    min_std_y: float = 0.004,
    horizontal_only: bool = False,
) -> Tuple[bool, float, float, float, Tuple[str, ...]]:
    """Verify minimum dynamic range and target coverage across calibration targets."""
    f_arr = np.asarray(features, dtype=np.float64)
    xy_arr = np.asarray(screen_xy, dtype=np.float64)
    if len(f_arr) == 0 or len(xy_arr) == 0:
        return False, 0.0, 0.0, 0.0, ("empty_calibration_samples",)
    std_x = float(np.std(f_arr[:, 0]))
    std_y = float(np.std(f_arr[:, 1])) if f_arr.shape[1] >= 2 else 0.0
    eff_min_std_y = 0.0 if horizontal_only else float(min_std_y)
    unique_t = len({(round(float(x), 3), round(float(y), 3)) for x, y in xy_arr})
    coverage = min(1.0, unique_t / float(max(1, int(expected_targets_count))))
    reasons: List[str] = []
    if std_x < min_std_x:
        reasons.append(f"low_horizontal_range({std_x:.4f}<{min_std_x:.4f})")
    if std_y < eff_min_std_y:
        reasons.append(f"low_vertical_range({std_y:.4f}<{eff_min_std_y:.4f})")
    if coverage < 0.75:
        reasons.append(f"incomplete_target_coverage({coverage:.0%})")
    return len(reasons) == 0, std_x, std_y, round(coverage, 4), tuple(reasons)


def compute_per_region_error(preds: np.ndarray, gt_xy: np.ndarray) -> Dict[str, float]:
    """Compute quadrant-wise normalized Euclidean RMSE (`TOP_LEFT`..`BOTTOM_RIGHT`)."""
    p = np.asarray(preds, dtype=np.float64)
    gt = np.asarray(gt_xy, dtype=np.float64)
    if len(p) == 0 or len(gt) == 0:
        return {}
    euclid = np.linalg.norm(p - gt, axis=1)
    region_buckets: Dict[str, List[float]] = {"TOP_LEFT": [], "TOP_RIGHT": [], "BOTTOM_LEFT": [], "BOTTOM_RIGHT": []}
    for (gx, gy), err in zip(gt, euclid):
        r_name = ("TOP_" if float(gy) < 0.5 else "BOTTOM_") + ("LEFT" if float(gx) < 0.5 else "RIGHT")
        region_buckets[r_name].append(float(err))
    return {
        k: round(float(np.sqrt(np.mean(np.square(v)))), 4)
        for k, v in region_buckets.items()
        if v
    }


def evaluate_screen_calibrator(
    calibrator_name: str,
    calibrator: Any,
    val_yaw_pitch: np.ndarray,
    val_screen_xy: np.ndarray,
    *,
    display_size: Tuple[int, int] = (1200, 900),
    target_radius_norm: float = 0.075,
    max_continuous_rmse_norm: float = 0.070,
    max_continuous_ang_deg: float = 4.0,
    min_selection_success_rate: float = 0.75,
    screen_dist_cm: float = 55.0,
    screen_width_cm: float = 34.0,
    screen_height_cm: float = 25.5,
) -> CursorEvaluationMetrics:
    """Evaluate screen RMSE, angular proxy error, static fixation jitter, and hit/false rates."""
    preds = calibrator.predict(val_yaw_pitch)
    gt = np.asarray(val_screen_xy, dtype=np.float32)
    diffs = preds - gt
    euclid = np.linalg.norm(diffs, axis=1)
    rmse_norm = float(np.sqrt(np.mean(euclid ** 2))) if len(euclid) else 0.0
    rmse_x = float(np.sqrt(np.mean(diffs[:, 0] ** 2))) if len(diffs) else 0.0
    rmse_y = float(np.sqrt(np.mean(diffs[:, 1] ** 2))) if len(diffs) else 0.0
    w, h = display_size
    px_diffs = diffs * np.array([float(w), float(h)], dtype=np.float32)
    rmse_px = float(np.sqrt(np.mean(np.sum(px_diffs ** 2, axis=1)))) if len(px_diffs) else 0.0

    per_region = compute_per_region_error(preds, gt)

    # Approximate angular error on display plane given viewing distance
    dx_cm = diffs[:, 0] * screen_width_cm
    dy_cm = diffs[:, 1] * screen_height_cm
    ang_deg = np.degrees(np.arctan2(np.hypot(dx_cm, dy_cm), screen_dist_cm))
    mean_ang = float(np.mean(ang_deg)) if len(ang_deg) else 0.0

    # Static fixation jitter within consecutive same-target samples
    jitter_steps = []
    for i in range(1, len(preds)):
        if float(np.linalg.norm(gt[i] - gt[i - 1])) < 1e-4:
            jitter_steps.append(float(np.linalg.norm(preds[i] - preds[i - 1])))
    jitter_norm = float(np.sqrt(np.mean(np.square(jitter_steps)))) if jitter_steps else 0.0
    jitter_px = jitter_norm * float(math.hypot(w, h) / math.sqrt(2.0))

    hits = euclid <= target_radius_norm
    selection_success = float(np.mean(hits)) if len(hits) else 0.0
    accidental_rate = float(np.mean(~hits)) if len(hits) else 0.0

    use_fallback = (
        (rmse_norm > max_continuous_rmse_norm)
        or (mean_ang > max_continuous_ang_deg)
        or (selection_success < min_selection_success_rate)
    )
    mode = "LARGE_TARGET_FALLBACK" if use_fallback else "CONTINUOUS_CURSOR"
    fail_reasons: List[str] = []
    if rmse_norm > max_continuous_rmse_norm:
        fail_reasons.append(f"combined_rmse({rmse_norm:.4f}>{max_continuous_rmse_norm:.3f})")
    if rmse_y > max_continuous_rmse_norm:
        fail_reasons.append(f"vertical_rmse({rmse_y:.4f}>{max_continuous_rmse_norm:.3f})")
    if rmse_x > max_continuous_rmse_norm:
        fail_reasons.append(f"horizontal_rmse({rmse_x:.4f}>{max_continuous_rmse_norm:.3f})")
    if mean_ang > max_continuous_ang_deg:
        fail_reasons.append(f"ang_err({mean_ang:.2f}d>{max_continuous_ang_deg:.1f}d)")
    if selection_success < min_selection_success_rate:
        fail_reasons.append(f"hit_rate({selection_success:.0%}<{min_selection_success_rate:.0%})")
    cal_conf = max(0.0, min(1.0, (1.0 - rmse_norm / 0.25) * 0.6 + selection_success * 0.4))

    return CursorEvaluationMetrics(
        calibrator_name=calibrator_name,
        screen_rmse_norm=round(rmse_norm, 4),
        screen_rmse_px=round(rmse_px, 1),
        estimated_angular_error_deg=round(mean_ang, 3),
        cursor_jitter_norm=round(jitter_norm, 4),
        cursor_jitter_px=round(jitter_px, 1),
        selection_success_rate=round(selection_success, 4),
        accidental_selection_rate=round(accidental_rate, 4),
        tracking_loss_safe_rate=1.0,
        use_large_target_fallback=use_fallback,
        recommended_mode=mode,
        horizontal_rmse_norm=round(rmse_x, 4),
        vertical_rmse_norm=round(rmse_y, 4),
        per_region_error=per_region,
        calibration_confidence=round(cal_conf, 3),
        failure_reasons=tuple(fail_reasons),
    )


def aggregate_calibration_samples(
    yaw_pitch: Sequence[Tuple[float, float]] | np.ndarray,
    screen_xy: Sequence[Tuple[float, float]] | np.ndarray,
    *,
    mad_z: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Filter per-target blinks/saccade outliers using median + MAD deviation."""
    yp = np.asarray(yaw_pitch, dtype=np.float64)
    xy = np.asarray(screen_xy, dtype=np.float64)
    if len(yp) == 0 or len(yp) != len(xy):
        return yp.astype(np.float32), xy.astype(np.float32), 0

    groups: Dict[Tuple[float, float], List[int]] = {}
    for idx, (tx, ty) in enumerate(xy):
        key = (round(float(tx), 4), round(float(ty), 4))
        groups.setdefault(key, []).append(idx)

    kept_yp: List[np.ndarray] = []
    kept_xy: List[np.ndarray] = []
    rejected = 0
    for key, idxs in groups.items():
        pts = yp[idxs]
        if len(pts) < 3:
            kept_yp.append(pts)
            kept_xy.append(xy[idxs])
            continue
        med = np.median(pts, axis=0)
        abs_dev = np.abs(pts - med)
        mad = 1.4826 * np.median(abs_dev, axis=0)
        scale = np.maximum(mad, 1e-4)
        z = abs_dev / scale
        inliers = np.all(z <= mad_z, axis=1)
        if not np.any(inliers):
            # Fall back to robust per-target median sample if all deviate strongly
            kept_yp.append(med[None, :])
            kept_xy.append(np.array([[key[0], key[1]]], dtype=np.float64))
            rejected += len(idxs) - 1
        else:
            kept_yp.append(pts[inliers])
            kept_xy.append(xy[idxs][inliers])
            rejected += int(len(idxs) - int(np.sum(inliers)))

    return np.vstack(kept_yp).astype(np.float32), np.vstack(kept_xy).astype(np.float32), rejected


def snap_to_four_quadrant_tile(xy: Tuple[float, float]) -> Tuple[str, Tuple[float, float]]:
    """Map normalized gaze (x, y) into the 4-target discrete fallback quadrant tile."""
    gx, gy = float(xy[0]), float(xy[1])
    if gx < 0.5 and gy < 0.5:
        label = "Water"
    elif gx >= 0.5 and gy < 0.5:
        label = "Meal"
    elif gx < 0.5 and gy >= 0.5:
        label = "Washroom"
    else:
        label = "Help"
    return label, FOUR_QUADRANT_CENTERS[label]


def evaluate_four_quadrant_reliability(
    calibrator: Any,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    min_quadrant_acc: float = MIN_RELIABLE_FOUR_QUADRANT_ACC,
) -> Tuple[str, bool, float]:
    """Require >=90% independent quadrant accuracy; <90% is diagnostic only."""
    preds = calibrator.predict(np.asarray(val_features, dtype=np.float32))
    gt = np.asarray(val_xy, dtype=np.float32)
    if len(preds) == 0:
        return "DIAGNOSTIC_ONLY", False, 0.0
    hits = [
        snap_to_four_quadrant_tile((float(p[0]), float(p[1])))[0]
        == snap_to_four_quadrant_tile((float(g[0]), float(g[1])))[0]
        for p, g in zip(preds, gt)
    ]
    acc = float(np.mean(hits))
    if acc >= float(min_quadrant_acc):
        return "DISCRETE_4_QUADRANT", True, round(acc, 4)
    return "DIAGNOSTIC_ONLY", False, round(acc, 4)


HORIZONTAL_FIT_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("HL", 0.15, 0.50),
    ("HC", 0.50, 0.50),
    ("HR", 0.85, 0.50),
)
HORIZONTAL_VAL_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("HVL", 0.25, 0.50),
    ("HVR", 0.75, 0.50),
)


def evaluate_horizontal_only_reliability(
    calibrator: Any,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    min_acc: float = 0.90,
    max_h_rmse: float = 0.12,
) -> Tuple[float, float, bool]:
    """Validate independent horizontal-only LEFT/RIGHT accuracy regardless of vertical error."""
    feats = np.asarray(val_features, dtype=np.float32)
    gt = np.asarray(val_xy, dtype=np.float32)
    if len(feats) == 0 or len(gt) == 0:
        return 0.0, 1.0, False
    preds = calibrator.predict(feats)
    # Exclude exact center x=0.50 from binary left/right accuracy check
    non_center = np.abs(gt[:, 0] - 0.50) >= 0.08
    if not np.any(non_center):
        return 0.0, 1.0, False
    p_lr = preds[non_center, 0] >= 0.50
    g_lr = gt[non_center, 0] >= 0.50
    acc = float(np.mean(p_lr == g_lr))
    h_rmse = float(np.sqrt(np.mean((preds[:, 0] - gt[:, 0]) ** 2)))
    approved = bool(acc >= float(min_acc) and h_rmse <= float(max_h_rmse))
    return round(acc, 4), round(h_rmse, 5), approved


# Layout-specific independent validation targets for paginated9 (3-column x 2-row + nav zones)
PAGINATED9_VALIDATION_TARGETS: Tuple[Tuple[str, float, float], ...] = (
    ("P9VAL_TOP_L", 0.18, 0.40),
    ("P9VAL_TOP_C", 0.50, 0.40),
    ("P9VAL_TOP_R", 0.82, 0.40),
    ("P9VAL_NAV_L", 0.26, 0.81),
    ("P9VAL_NAV_R", 0.74, 0.81),
)


def _classify_paginated9_zone(x: float, y: float) -> str:
    row = "TOP" if float(y) < 0.68 else "NAV"
    if row == "NAV":
        col = "L" if float(x) < 0.50 else "R"
        return f"NAV_{col}"
    if float(x) < 0.35:
        col = "L"
    elif float(x) <= 0.65:
        col = "C"
    else:
        col = "R"
    return f"TOP_{col}"


def evaluate_paginated9_reliability(
    calibrator: Any,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    is_four_quadrant_snap: bool = False,
    min_acc: float = 0.85,
    max_rmse: float = 0.11,
) -> Tuple[float, float, bool]:
    """Validate 3-column + bottom-nav paginated9 layout independently; 4-quadrant never unlocks it."""
    if is_four_quadrant_snap:
        return 0.0, 1.0, False
    feats = np.asarray(val_features, dtype=np.float32)
    gt = np.asarray(val_xy, dtype=np.float32)
    if len(feats) == 0 or len(gt) == 0:
        return 0.0, 1.0, False
    # Require validation targets that actually test center column OR nav row separation
    has_center_or_multi = any(0.36 <= float(gx) <= 0.64 for gx in gt[:, 0])
    if not has_center_or_multi:
        return 0.0, float(np.sqrt(np.mean(np.sum((calibrator.predict(feats) - gt) ** 2, axis=1)))), False
    preds = calibrator.predict(feats)
    hits = [
        _classify_paginated9_zone(float(p[0]), float(p[1])) == _classify_paginated9_zone(float(g[0]), float(g[1]))
        for p, g in zip(preds, gt)
    ]
    acc = float(np.mean(hits)) if hits else 0.0
    rmse = float(np.sqrt(np.mean(np.sum((preds - gt) ** 2, axis=1)))) if len(preds) else 1.0
    approved = bool(acc >= float(min_acc) and rmse <= float(max_rmse))
    return round(acc, 4), round(rmse, 4), approved


def evaluate_calibration_layout_matrix(
    comp_result: Dict[str, Any],
    calibrator: Any,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    fit_points_count: int = 9,
) -> Dict[str, Any]:
    """Compute strict per-layout approvals, weak regions, and safest accessible recommendation."""
    best_m: CursorEvaluationMetrics = comp_result["best_metrics"]
    continuous_ok = (comp_result.get("recommended_mode") == "CONTINUOUS_CURSOR")
    _, q_ok, quad_acc = evaluate_four_quadrant_reliability(calibrator, val_features, val_xy)
    h_acc, h_rmse, h_ok = evaluate_horizontal_only_reliability(calibrator, val_features, val_xy)
    p9_acc, p9_rmse, p9_ok = evaluate_paginated9_reliability(
        calibrator,
        val_features,
        val_xy,
        is_four_quadrant_snap=(not continuous_ok and q_ok),
    )

    per_region = dict(best_m.per_region_error or {})
    weak_regions = sorted(
        [reg for reg, err in per_region.items() if float(err) > 0.085],
        key=lambda r: -float(per_region[r]),
    )

    paginated9_approved = bool(continuous_ok or p9_ok)
    focus4_approved = bool(continuous_ok or q_ok)
    horizontal2_approved = bool(continuous_ok or h_ok)
    grid9_approved = bool(continuous_ok and int(fit_points_count) >= 9)

    if paginated9_approved:
        rec_layout = "paginated9"
    elif focus4_approved:
        rec_layout = "focus4"
    elif horizontal2_approved:
        rec_layout = "horizontal2"
    else:
        rec_layout = "none"

    return {
        "continuous_2d_approved": continuous_ok,
        "paginated9_approved": paginated9_approved,
        "focus4_approved": focus4_approved,
        "horizontal2_approved": horizontal2_approved,
        "grid9_approved": grid9_approved,
        "discrete_quadrant_fallback": bool((not continuous_ok) and q_ok),
        "quadrant_accuracy": float(quad_acc),
        "horizontal_accuracy": float(h_acc),
        "horizontal_rmse_norm": float(h_rmse),
        "paginated9_accuracy": float(p9_acc),
        "paginated9_rmse_norm": float(p9_rmse),
        "weak_regions": weak_regions,
        "per_region_error": per_region,
        "recommended_layout": rec_layout,
    }


def select_weak_region_recalibration_targets(
    weak_regions: Sequence[str],
) -> Tuple[Tuple[str, float, float], ...]:
    """Build targeted recalibration targets for weak quadrants plus center anchor."""
    region_pts: Dict[str, Tuple[Tuple[str, float, float], ...]] = {
        "TOP_LEFT": (("TR_TL1", 0.14, 0.14), ("TR_TL2", 0.30, 0.28)),
        "TOP_RIGHT": (("TR_TR1", 0.86, 0.14), ("TR_TR2", 0.70, 0.28)),
        "BOTTOM_LEFT": (("TR_BL1", 0.14, 0.86), ("TR_BL2", 0.30, 0.72)),
        "BOTTOM_RIGHT": (("TR_BR1", 0.86, 0.86), ("TR_BR2", 0.70, 0.72)),
    }
    chosen: List[Tuple[str, float, float]] = [("TR_ANCHOR_C", 0.50, 0.50)]
    regs = list(weak_regions) if weak_regions else ["TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"]
    for reg in regs:
        chosen.extend(region_pts.get(str(reg), ()))
    return tuple(chosen)


def save_screen_calibration(
    path: Path,
    calibrator: Any,
    *,
    recommended_mode: str,
    validation_rmse_norm: float,
    validation_ang_deg: float,
    discrete_fallback_enabled: bool = False,
    gaze_backend: Optional[str] = None,
    quadrant_accuracy: Optional[float] = None,
    horizontal_only_approved: bool = False,
    horizontal_accuracy: Optional[float] = None,
    display_size: Tuple[int, int] = (1200, 900),
    checkpoint_sha256: Optional[str] = None,
    preprocessing_version: Optional[str] = None,
    calibration_v4_metrics: Optional[Dict[str, Any]] = None,
    layout_approvals: Optional[Dict[str, Any]] = None,
    discrete_four_target: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist fitted screen calibrator + backend, checkpoint hash & window geometry metadata."""
    out = Path(path)
    backup_calibration_file(out)
    payload = calibrator.to_dict()
    if gaze_backend is not None:
        payload["gaze_backend"] = str(gaze_backend)
    if checkpoint_sha256 is not None:
        payload["checkpoint_sha256"] = str(checkpoint_sha256)
    if preprocessing_version is not None:
        payload["preprocessing_version"] = str(preprocessing_version)
    if calibration_v4_metrics is not None:
        payload["calibration_v4_metrics"] = dict(calibration_v4_metrics)
    w, h = max(1, int(display_size[0])), max(1, int(display_size[1]))
    payload["window_width"] = w
    payload["window_height"] = h
    payload["aspect_ratio"] = round(w / float(h), 4)
    payload["recommended_mode"] = str(recommended_mode)
    payload["validation_rmse_norm"] = float(validation_rmse_norm)
    payload["validation_ang_deg"] = float(validation_ang_deg)
    payload["discrete_fallback_enabled"] = bool(discrete_fallback_enabled)
    payload["horizontal_only_approved"] = bool(horizontal_only_approved)
    if horizontal_accuracy is not None:
        payload["horizontal_accuracy"] = float(horizontal_accuracy)
    if quadrant_accuracy is not None:
        payload["quadrant_accuracy"] = float(quadrant_accuracy)
    if layout_approvals is not None:
        payload["layout_approvals"] = dict(layout_approvals)
    if discrete_four_target is not None:
        payload["discrete_four_target"] = dict(discrete_four_target)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def is_calibration_compatible_with_window(
    cal_meta: Optional[Dict[str, Any]],
    width: int,
    height: int,
    *,
    max_aspect_diff: float = 0.35,
) -> Tuple[bool, str]:
    """Verify current display/window aspect ratio matches saved screen calibration geometry."""
    if cal_meta is None:
        return False, "no_calibration_loaded"
    saved_ar = cal_meta.get("aspect_ratio")
    if saved_ar is None or width <= 0 or height <= 0:
        return True, "window_geometry_unspecified"
    cur_ar = float(width) / float(height)
    diff = abs(cur_ar - float(saved_ar))
    if diff > float(max_aspect_diff):
        return False, f"aspect_mismatch(saved={float(saved_ar):.2f},current={cur_ar:.2f})"
    return True, "ok"


def load_screen_calibration(
    path: Path = DEFAULT_SCREEN_CALIBRATION_PATH,
    *,
    require_current_schema: bool = True,
    expected_backend: Optional[str] = None,
    expected_input_dim: Optional[int] = None,
    expected_checkpoint_sha256: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load persisted screen calibrator JSON cleanly; reject stale schemas, mismatched backends or checkpoint hashes."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        schema = str(payload.get("schema_version", "unknown"))
        if require_current_schema and schema != CURRENT_GAZE_CALIBRATION_SCHEMA:
            return None
        cal_backend = str(payload.get("gaze_backend", "geometric"))
        if expected_backend is not None and cal_backend != str(expected_backend):
            return None
        cal_ckpt = payload.get("checkpoint_sha256")
        if expected_checkpoint_sha256 is not None:
            exp_s = str(expected_checkpoint_sha256).strip()
            # For neural/named checkpoints, reject profiles missing a checkpoint hash OR bearing a different hash
            if exp_s not in ("", "geometric", "none"):
                if cal_ckpt is None or str(cal_ckpt) != exp_s:
                    return None
            elif cal_ckpt is not None and str(cal_ckpt) != exp_s:
                return None
        cal_in_dim = int(payload.get("input_dim", 2))
        if expected_input_dim is not None and cal_in_dim != int(expected_input_dim):
            return None
        ctype = str(payload.get("calibrator_type", ""))
        if ctype == "linear_ridge":
            cal: Any = LinearRidgeScreenCalibrator.from_dict(payload)
        elif ctype == "ridge_regression":
            cal = RidgeScreenCalibrator.from_dict(payload)
        elif ctype == "robust_regression":
            cal = RobustHuberScreenCalibrator.from_dict(payload)
        elif ctype == "residual_personalization":
            cal = ResidualPersonalizedCalibrator.from_dict(payload)
        elif ctype == "independent_xy_ridge":
            cal = IndependentXYRidgeCalibrator.from_dict(payload)
        elif ctype == "learned_calibration_layer":
            cal = LearnedScreenCalibrator.from_dict(payload)
        elif ctype == "quick_offset_recalibrator":
            from src.gaze.calibration_v5 import QuickOffsetRecalibrator

            cal = QuickOffsetRecalibrator.from_dict(payload)
        else:
            return None
        return {
            "calibrator": cal,
            "gaze_backend": cal_backend,
            "checkpoint_sha256": cal_ckpt,
            "input_dim": cal_in_dim,
            "window_width": int(payload.get("window_width", 1200)),
            "window_height": int(payload.get("window_height", 900)),
            "aspect_ratio": payload.get("aspect_ratio"),
            "recommended_mode": str(payload.get("recommended_mode", "LARGE_TARGET_FALLBACK")),
            "validation_rmse_norm": float(payload.get("validation_rmse_norm", 1.0)),
            "validation_ang_deg": float(payload.get("validation_ang_deg", 99.0)),
            "quadrant_accuracy": float(payload.get("quadrant_accuracy", 0.0)),
            "discrete_fallback_enabled": bool(payload.get("discrete_fallback_enabled", False)),
            "horizontal_only_approved": bool(payload.get("horizontal_only_approved", False)),
            "horizontal_accuracy": float(payload.get("horizontal_accuracy", 0.0)),
            "discrete_four_target": payload.get("discrete_four_target"),
            "layout_approvals": payload.get("layout_approvals"),
            "calibration_v4_metrics": payload.get("calibration_v4_metrics"),
            "schema_version": schema,
        }
    except Exception:
        return None


def compare_screen_calibrators(
    fit_yaw_pitch: np.ndarray,
    fit_screen_xy: np.ndarray,
    val_yaw_pitch: np.ndarray,
    val_screen_xy: np.ndarray,
    *,
    display_size: Tuple[int, int] = (1200, 900),
    filter_outliers: bool = True,
    gaze_backend: str = "geometric",
    min_mlp_samples: int = MIN_MLP_CALIBRATION_SAMPLES,
) -> Dict[str, Any]:
    """Compare standardized Linear/Poly/Huber/Residual Ridge vs guarded PyTorch MLP on independent targets."""
    if filter_outliers:
        fit_yp_clean, fit_xy_clean, fit_rej = aggregate_calibration_samples(fit_yaw_pitch, fit_screen_xy)
        val_yp_clean, val_xy_clean, val_rej = aggregate_calibration_samples(val_yaw_pitch, val_screen_xy)
    else:
        fit_yp_clean = np.asarray(fit_yaw_pitch, dtype=np.float32)
        fit_xy_clean = np.asarray(fit_screen_xy, dtype=np.float32)
        val_yp_clean = np.asarray(val_yaw_pitch, dtype=np.float32)
        val_xy_clean = np.asarray(val_screen_xy, dtype=np.float32)
        fit_rej, val_rej = 0, 0

    distinct_clusters = len({(round(float(x), 3), round(float(y), 3)) for x, y in fit_xy_clean})
    alpha_lin = 0.25 if distinct_clusters < 12 else 0.05
    alpha_poly = 0.50 if distinct_clusters < 12 else 0.05
    lin = LinearRidgeScreenCalibrator(alpha=alpha_lin).fit(fit_yp_clean, fit_xy_clean)
    ridge = RidgeScreenCalibrator(alpha=alpha_poly).fit(fit_yp_clean, fit_xy_clean)
    robust = RobustHuberScreenCalibrator(alpha=alpha_poly).fit(fit_yp_clean, fit_xy_clean)
    residual = ResidualPersonalizedCalibrator(base_alpha=alpha_lin, residual_alpha=max(0.25, alpha_poly)).fit(fit_yp_clean, fit_xy_clean)
    ind_xy = IndependentXYRidgeCalibrator().fit(fit_yp_clean, fit_xy_clean)
    for obj in (lin, ridge, robust, residual, ind_xy):
        obj.gaze_backend = str(gaze_backend)

    m_lin = evaluate_screen_calibrator("linear_ridge", lin, val_yp_clean, val_xy_clean, display_size=display_size)
    m_ridge = evaluate_screen_calibrator("ridge_regression", ridge, val_yp_clean, val_xy_clean, display_size=display_size)
    m_robust = evaluate_screen_calibrator("robust_regression", robust, val_yp_clean, val_xy_clean, display_size=display_size)
    m_residual = evaluate_screen_calibrator("residual_personalization", residual, val_yp_clean, val_xy_clean, display_size=display_size)
    m_ind_xy = evaluate_screen_calibrator("independent_xy_ridge", ind_xy, val_yp_clean, val_xy_clean, display_size=display_size)

    candidates: List[Tuple[str, Any, CursorEvaluationMetrics]] = [
        ("ridge_regression", ridge, m_ridge),
        ("linear_ridge", lin, m_lin),
        ("robust_regression", robust, m_robust),
        ("residual_personalization", residual, m_residual),
        ("independent_xy_ridge", ind_xy, m_ind_xy),
    ]
    mlp_skipped = len(fit_yp_clean) < int(min_mlp_samples)
    if not mlp_skipped:
        learned = LearnedScreenCalibrator().fit(fit_yp_clean, fit_xy_clean)
        learned.gaze_backend = str(gaze_backend)
        m_learned = evaluate_screen_calibrator("learned_calibration_layer", learned, val_yp_clean, val_xy_clean, display_size=display_size)
        candidates.append(("learned_calibration_layer", learned, m_learned))
    else:
        m_learned = CursorEvaluationMetrics(
            calibrator_name="learned_calibration_layer",
            screen_rmse_norm=9.999,
            screen_rmse_px=9999.0,
            estimated_angular_error_deg=90.0,
            cursor_jitter_norm=0.0,
            cursor_jitter_px=0.0,
            selection_success_rate=0.0,
            accidental_selection_rate=1.0,
            tracking_loss_safe_rate=1.0,
            use_large_target_fallback=True,
            recommended_mode=f"INSUFFICIENT_DATA_SKIPPED(<{int(min_mlp_samples)})",
        )

    # Simplicity rank (0=simplest linear/ind_xy -> 5=learned MLP) prevents complex layers from winning ties/overfitting
    _complexity_rank = {
        "linear_ridge": 0,
        "independent_xy_ridge": 1,
        "robust_regression": 2,
        "ridge_regression": 3,
        "residual_personalization": 4,
        "learned_calibration_layer": 5,
    }
    # Require complex learned MLP to clearly outperform simpler Ridge regressors on out-of-grid validation
    simpler_best_rmse = min(m.screen_rmse_norm for _, _, m in candidates)
    eligible = [
        item
        for item in candidates
        if item[0] != "learned_calibration_layer" or (item[2].screen_rmse_norm + 0.015 < simpler_best_rmse)
    ]
    ranked = sorted(
        eligible,
        key=lambda item: (
            round(item[2].screen_rmse_norm, 2),
            _complexity_rank.get(item[0], 9),
            round(item[2].vertical_rmse_norm, 3),
        ),
    )
    winner, best_cal, best_metrics = ranked[0]
    total_attempted = max(1, len(fit_yaw_pitch) + len(val_yaw_pitch))
    valid_ratio = round((len(fit_yp_clean) + len(val_yp_clean)) / float(total_attempted), 4)
    _, rx, ry, cov, _ = validate_calibration_diversity(fit_yp_clean, fit_xy_clean)
    best_metrics = CursorEvaluationMetrics(
        calibrator_name=best_metrics.calibrator_name,
        screen_rmse_norm=best_metrics.screen_rmse_norm,
        screen_rmse_px=best_metrics.screen_rmse_px,
        estimated_angular_error_deg=best_metrics.estimated_angular_error_deg,
        cursor_jitter_norm=best_metrics.cursor_jitter_norm,
        cursor_jitter_px=best_metrics.cursor_jitter_px,
        selection_success_rate=best_metrics.selection_success_rate,
        accidental_selection_rate=best_metrics.accidental_selection_rate,
        tracking_loss_safe_rate=best_metrics.tracking_loss_safe_rate,
        use_large_target_fallback=best_metrics.use_large_target_fallback,
        recommended_mode=best_metrics.recommended_mode,
        horizontal_rmse_norm=best_metrics.horizontal_rmse_norm,
        vertical_rmse_norm=best_metrics.vertical_rmse_norm,
        per_region_error=best_metrics.per_region_error,
        valid_sample_ratio=valid_ratio,
        calibration_coverage=cov,
        axis_dynamic_range=(round(rx, 4), round(ry, 4)),
        calibration_confidence=best_metrics.calibration_confidence,
        failure_reasons=best_metrics.failure_reasons,
    )
    return {
        "selected_calibrator": winner,
        "recommended_mode": best_metrics.recommended_mode,
        "calibrator_object": best_cal,
        "best_metrics": best_metrics,
        "linear_ridge_metrics": m_lin,
        "ridge_metrics": m_ridge,
        "robust_metrics": m_robust,
        "residual_metrics": m_residual,
        "independent_xy_metrics": m_ind_xy,
        "learned_metrics": m_learned,
        "learned_mlp_skipped": mlp_skipped,
        "fit_samples_used": int(len(fit_yp_clean)),
        "outliers_rejected_fit": fit_rej,
        "outliers_rejected_val": val_rej,
        "calibration_v4_summary": {
            "horizontal_rmse_norm": best_metrics.horizontal_rmse_norm,
            "vertical_rmse_norm": best_metrics.vertical_rmse_norm,
            "combined_rmse_norm": best_metrics.screen_rmse_norm,
            "pixel_error": best_metrics.screen_rmse_px,
            "per_region_error": best_metrics.per_region_error,
            "valid_sample_ratio": valid_ratio,
            "calibration_coverage": cov,
            "axis_dynamic_range": [round(rx, 4), round(ry, 4)],
            "calibration_confidence": best_metrics.calibration_confidence,
            "failure_reasons": list(best_metrics.failure_reasons),
        },
    }


class FixationDetector:
    """Spatial-dispersion fixation tracker measuring real continuous fixation duration (seconds)."""

    def __init__(self, *, max_dispersion_norm: float = 0.040) -> None:
        self.max_dispersion_norm = float(max_dispersion_norm)
        self._anchor_xy: Optional[Tuple[float, float]] = None
        self._start_s: Optional[float] = None
        self._duration_s: float = 0.0

    @property
    def fixation_duration_s(self) -> float:
        return self._duration_s

    def reset(self) -> None:
        self._anchor_xy = None
        self._start_s = None
        self._duration_s = 0.0

    def update(self, cursor_xy: Optional[Tuple[float, float]], *, tracking_state: str, now_s: float) -> float:
        if tracking_state == "BLINK_HOLD":
            return self._duration_s
        if tracking_state == "TRACKING_LOST" or cursor_xy is None:
            self.reset()
            return 0.0
        if self._anchor_xy is None or self._start_s is None:
            self._anchor_xy = cursor_xy
            self._start_s = float(now_s)
            self._duration_s = 0.0
            return 0.0
        dist = math.hypot(cursor_xy[0] - self._anchor_xy[0], cursor_xy[1] - self._anchor_xy[1])
        if dist <= self.max_dispersion_norm:
            self._duration_s = max(0.0, float(now_s) - self._start_s)
        else:
            self._anchor_xy = cursor_xy
            self._start_s = float(now_s)
            self._duration_s = 0.0
        return self._duration_s


def rolling_cursor_jitter_px(
    cursor_history: Sequence[Tuple[float, float]],
    display_size: Tuple[int, int] = (1200, 800),
) -> float:
    """Compute RMS spatial jitter in pixels over a recent cursor window."""
    if len(cursor_history) < 2:
        return 0.0
    arr = np.asarray(cursor_history, dtype=np.float64)
    j_norm = float(np.sqrt(np.mean(np.sum((arr - np.mean(arr, axis=0)) ** 2, axis=1))))
    return round(j_norm * math.hypot(display_size[0], display_size[1]) / math.sqrt(2.0), 2)


@dataclass(frozen=True)
class CommunicationTile:
    """Large-target screen communication button (never triggers wheelchair motion)."""

    request_type: str
    x1_norm: float
    y1_norm: float
    x2_norm: float
    y2_norm: float

    def contains(self, x_norm: float, y_norm: float) -> bool:
        return self.x1_norm <= x_norm <= self.x2_norm and self.y1_norm <= y_norm <= self.y2_norm


def build_large_communication_tiles() -> Tuple[CommunicationTile, ...]:
    """Build large high-tolerance communication tiles for fallback cursor control."""
    tiles: List[CommunicationTile] = []
    cols, rows = 3, 2
    margin_x, margin_y = 0.06, 0.18
    usable_w = 1.0 - 2 * margin_x
    usable_h = 0.68
    gap = 0.03
    tile_w = (usable_w - (cols - 1) * gap) / cols
    tile_h = (usable_h - (rows - 1) * gap) / rows
    for idx, req_name in enumerate(SUPPORTED_CAREGIVER_REQUESTS[:6]):
        r = idx // cols
        c = idx % cols
        x1 = margin_x + c * (tile_w + gap)
        y1 = margin_y + r * (tile_h + gap)
        tiles.append(CommunicationTile(req_name, x1, y1, x1 + tile_w, y1 + tile_h))
    return tuple(tiles)


class GazeCursorSmoother:
    """Velocity-adaptive 1-Euro + confidence-gated cursor smoother with blink/tracking-loss safety."""

    def __init__(
        self,
        *,
        alpha_slow: float = 0.28,
        alpha_fast: float = 0.65,
        deadzone_norm: float = 0.005,
        fast_delta_norm: float = 0.08,
        blink_hold_max_s: float = 0.45,
        min_cutoff: float = 1.1,
        beta: float = 4.0,
    ) -> None:
        from src.gaze.temporal import OneEuroConfidenceGazeFilter

        self.alpha_slow = float(alpha_slow)
        self.alpha_fast = float(alpha_fast)
        self.deadzone_norm = float(deadzone_norm)
        self.fast_delta_norm = float(fast_delta_norm)
        self.blink_hold_max_s = float(blink_hold_max_s)
        self._filter = OneEuroConfidenceGazeFilter(
            min_cutoff=min_cutoff,
            beta=beta,
            deadzone_norm=self.deadzone_norm,
            blink_hold_max_s=self.blink_hold_max_s,
        )
        self._pos: Optional[Tuple[float, float]] = None

    @property
    def current_position(self) -> Optional[Tuple[float, float]]:
        return self._pos

    def reset(self) -> None:
        self._pos = None
        self._filter.reset()

    def update(
        self,
        raw_xy: Optional[Tuple[float, float]],
        *,
        face_detected: bool,
        eyes_open: bool,
        now_s: float,
        confidence: float = 1.0,
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        """Update cursor safely.

        Returns `(cursor_xy_or_None, tracking_state)` where `tracking_state` is one of:
        - `"ACTIVE"`: live open-eye cursor updated.
        - `"BLINK_HOLD"`: brief natural blink (< blink_hold_max_s); freezes position & pauses dwell.
        - `"TRACKING_LOST"`: face lost or prolonged closure; hides cursor & cancels dwell.
        """
        pos, state = self._filter.update(
            raw_xy,
            face_detected=face_detected,
            eyes_open=eyes_open,
            now_s=now_s,
            confidence=confidence,
        )
        self._pos = pos
        return pos, state

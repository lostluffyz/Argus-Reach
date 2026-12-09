"""Independent target validation for the Reach patient layout."""

from typing import Any

import numpy as np

from src.gaze.screen_calibration import HORIZONTAL_VAL_TARGETS, INDEPENDENT_VALIDATION_TARGETS
from src.iot.patient_ui import (
    REACH_2D_BOUNDS, REACH_HORIZONTAL_BOUNDS, REACH_PANEL_ENTRY_BOUNDS, REACH_RESUME_BOUNDS,
)

_CONTROLS = ("Controls", .82, .157)
_RESUME = ("Resume", .34, .44)
_HELP = ("Help shortcut", .36, .80)
_HORIZONTAL_RESUME = ("Resume left", .34, .50)
REACH_VALIDATION_TARGETS = (*INDEPENDENT_VALIDATION_TARGETS, _CONTROLS, _RESUME, _HELP)
REACH_HORIZONTAL_VALIDATION_TARGETS = (*HORIZONTAL_VAL_TARGETS, _HORIZONTAL_RESUME)


def reach_layout_approvals(
    calibrator: Any, features: np.ndarray, expected: np.ndarray, *,
    horizontal: bool, continuous: bool, horizontal_wizard: bool,
    focus4: Any = None,
) -> dict[str, bool]:
    """Require each retained validation target to hit the actual interactive rectangle."""
    predicted = np.asarray(calibrator.predict(features))

    def hits(target, bounds, *, x_only: bool = False) -> bool:
        mask = np.isclose(expected, target[1:]).all(axis=1)
        if mask.sum() < 6:
            return False
        x, y = predicted[mask].T
        x1, y1, x2, y2 = bounds
        accepted = (x >= x1) & (x <= x2)
        if not x_only:
            accepted &= (y >= y1) & (y <= y2)
        return bool(accepted.mean() >= .90)

    quad_gate = continuous if focus4 is None else bool(focus4)
    reach_2d = quad_gate and all(hits(t, bounds) for t, bounds in zip(
        INDEPENDENT_VALIDATION_TARGETS, REACH_2D_BOUNDS,
    ))
    targets = HORIZONTAL_VAL_TARGETS if horizontal_wizard else INDEPENDENT_VALIDATION_TARGETS
    reach_h = horizontal and all(hits(
        target, REACH_HORIZONTAL_BOUNDS[int(target[1] >= .50)], x_only=True,
    ) for target in targets)
    return {
        "reach_focus4_approved": reach_2d,
        "reach_horizontal_approved": reach_h,
        "reach_controls_approved": reach_2d and hits(_CONTROLS, REACH_PANEL_ENTRY_BOUNDS),
        "reach_resume_approved": reach_2d and hits(_RESUME, REACH_RESUME_BOUNDS),
        "reach_resume_horizontal_approved": reach_h and hits(
            _HORIZONTAL_RESUME if horizontal_wizard else _RESUME, REACH_HORIZONTAL_BOUNDS[0], x_only=True,
        ),
        "reach_help_approved": reach_2d and hits(_HELP, REACH_2D_BOUNDS[2]),
    }

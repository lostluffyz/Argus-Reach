"""ARGUS colour tokens and cached artwork for native and browser interfaces."""

from functools import lru_cache

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

BRAND_DIR = Path(__file__).resolve().parents[2] / "assets" / "brand"
LOCKUP = BRAND_DIR / "argus-lockup.jpg"
WORDMARK = BRAND_DIR / "argus-wordmark.jpg"

BLACK = "#050505"
GRAPHITE = "#121216"
SURFACE = "#1C1C23"
ELEVATED = "#25252E"
LINE = "#383840"
CONTROL_LINE = "#767684"
TEXT = "#F5F5F7"
MUTED = "#B4B4C0"
PURPLE = "#7129F9"
PURPLE_LIGHT = "#C6A7FF"
SELECTED = "#382557"
LIME = "#C7FA39"
SUCCESS = "#86E2BB"
WARNING = "#FFD28A"
DANGER = "#FFADB4"
SUCCESS_SURFACE = "#18362D"
WARNING_SURFACE = "#382B1A"
DANGER_SURFACE = "#42232C"


@lru_cache(maxsize=64)
def bgr(color: str) -> tuple[int, int, int]:
    """Convert a CSS hex colour to an OpenCV pixel."""
    return (int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16))


def css_color_tokens() -> str:
    """Expose the same colour values to browser stylesheets."""
    colors = {
        "black": BLACK, "bg": GRAPHITE, "surface": SURFACE,
        "elevated": ELEVATED, "line": LINE, "control-line": CONTROL_LINE,
        "text": TEXT, "muted": MUTED, "purple": PURPLE,
        "purple-light": PURPLE_LIGHT, "selected": SELECTED, "lime": LIME,
        "success": SUCCESS, "warning": WARNING, "danger": DANGER,
        "success-surface": SUCCESS_SURFACE, "warning-surface": WARNING_SURFACE,
        "danger-surface": DANGER_SURFACE,
    }
    return ":root {" + "".join(f"--{name}:{value};" for name, value in colors.items()) + "}\n"


@lru_cache(maxsize=3)
def native_lockup(width: int) -> "np.ndarray | None":
    """Load and resize the original logo once for each native header size."""
    import cv2

    if not LOCKUP.is_file():
        return None
    source = cv2.imread(str(LOCKUP))
    if source is None:
        return None
    height = round(source.shape[0] * width / source.shape[1])
    return cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)

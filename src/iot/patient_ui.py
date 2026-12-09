"""Patient fullscreen/resizable gaze & mouse communication controller and UI renderer."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from src.camera.display import DisplayViewportTransform, fit_canvas_text as _fit_text_to_width
from src.ui import brand
from src.ui.brand import bgr
from src.iot.protocol import PATIENT_COMMUNICATION_OPTIONS, LocalIoTStateStore
from src.iot.ui_assets import (
    composite_bgra,
    load_cached_pictogram_bgra,
    render_cached_hindi_strip,
    resolve_asset_key,
)
from src.reach.speech import SpeechQueueService

logger = logging.getLogger(__name__)

SUPPORTED_UI_LAYOUTS: Tuple[str, ...] = ("focus4", "horizontal2", "diagnostic", "legacy")
REACH_LAYOUTS = ("reach3", "reach_horizontal")
EXPERIMENTAL_UI_LAYOUTS: Tuple[str, ...] = ("paginated9", "grid9", *REACH_LAYOUTS)
CONFIRMATION_LAYOUTS = ("focus4", "horizontal2", "paginated9", "grid9", *REACH_LAYOUTS)
REACH_PAGES = (
    (("Food", "Food"), ("Water", "Water"), ("Washroom", "Toilet"), ("Next", "__REACH_NEXT__")),
    (("Medicine", "Medicine"), ("Pain", "Pain"), ("Help", "Help"), ("Next", "__REACH_NEXT__")),
    (("Yes", "Yes"), ("No", "No"), ("Family", "Family"), ("Home", "__REACH_HOME__")),
)
REACH_PAGE_TITLES = ("Essential Needs", "Health and Assistance", "Communication")
REACH_HORIZONTAL_ITEMS = (
    *REACH_PAGES[0][:3], *REACH_PAGES[1][:3], *REACH_PAGES[2][:2],
    ("Controls", "__REACH_CONTROLS__"), REACH_PAGES[2][2],
)
REACH_CONTROLS = (
    ("Reset Eyes", "__REACH_RESET__"), ("Pause Selection", "__REACH_PAUSE__"),
    ("Help", "Help"), ("Back", "__REACH_BACK__"),
)
REACH_2D_BOUNDS = ((.02, .24, .49, .58), (.51, .24, .98, .58),
                   (.02, .61, .49, .95), (.51, .61, .98, .95))
REACH_HORIZONTAL_BOUNDS = ((.02, .24, .47, .94), (.53, .24, .98, .94))
REACH_PANEL_ENTRY_BOUNDS = (.72, .095, .98, .205)
REACH_RESUME_BOUNDS = REACH_2D_BOUNDS[0]
REACH_RESUME_H_BOUNDS = REACH_HORIZONTAL_BOUNDS[0]
SUPPORTED_UI_THEMES: Tuple[str, ...] = ("dark", "light", "high_contrast")
DWELL_PRESETS_S: Tuple[float, ...] = (1.0, 1.5, 2.5)

ASSIST_V3_REQUESTS: Tuple[str, ...] = (
    "Help",
    "Pain",
    "Water",
    "Food",
    "Toilet",
    "Medicine",
    "Yes",
    "No",
    "Family",
)

PAGINATED9_PAGES: Tuple[Tuple[Tuple[str, str], ...], ...] = (
    (("Help", "Help"), ("Pain", "Pain"), ("Water", "Water")),
    (("Food", "Food"), ("Toilet", "Toilet"), ("Medicine", "Medicine")),
    (("Yes", "Yes"), ("No", "No"), ("Family", "Family")),
)

SIMPLE_PATIENT_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Water", "Water"),
    ("Meal", "Meal"),
    ("Washroom", "Washroom"),
    ("Help", "Assistance"),
)

FOCUS4_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Water", "Water"),
    ("Food", "Meal"),
    ("Washroom", "Washroom"),
    ("Help", "Assistance"),
)

HORIZONTAL_PAGES: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...] = (
    (("Water", "Water"), ("Food", "Meal")),
    (("Washroom", "Washroom"), ("Help", "Assistance")),
    (("Medicine request", "Medicine request"), ("Pain", "Pain")),
    (("Repositioning", "Repositioning"), ("Emergency help", "Emergency help")),
    (("Yes", "Yes"), ("No", "No")),
    (("Family", "Family"), ("Rest Eyes", "__REST_EYES__")),
)

EXTENDED_PATIENT_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Water", "Water"),
    ("Meal", "Meal"),
    ("Washroom", "Washroom"),
    ("Medicine request", "Medicine request"),
    ("Assistance", "Assistance"),
    ("Repositioning", "Repositioning"),
    ("Pain", "Pain"),
    ("Emergency help", "Emergency help"),
    ("Keyboard", "__PAGE_KEYBOARD__"),
    ("Quick Grid", "__PAGE_QUICK__"),
    ("Cancel", "Cancel"),
)

# Bilingual labels: ASCII-safe for OpenCV Hershey fonts + Devanagari metadata for TTS/Web UI
PATIENT_LABEL_I18N: Dict[str, Dict[str, str]] = {
    "en": {
        "Water": "Water",
        "Food": "Food",
        "Meal": "Meal",
        "Toilet": "Toilet",
        "Washroom": "Washroom",
        "Help": "Help",
        "Medicine": "Medicine",
        "Medicine request": "Medicine request",
        "Assistance": "Assistance",
        "Repositioning": "Repositioning",
        "Emergency help": "Emergency help",
        "Pain": "Pain",
        "Yes": "Yes",
        "No": "No",
        "Family": "Family",
        "Cancel": "Cancel",
        "Keyboard": "Keyboard",
        "Quick Grid": "Quick Grid",
    },
    "hi": {
        "Water": "Pani / Water",
        "Food": "Bhojan / Food",
        "Meal": "Bhojan / Meal",
        "Toilet": "Shauchalay / Toilet",
        "Washroom": "Shauchalay",
        "Help": "Madad / Help",
        "Medicine": "Dava / Medicine",
        "Medicine request": "Dava / Medicine",
        "Assistance": "Sahayata / Assist",
        "Repositioning": "Karwat / Reposition",
        "Emergency help": "Aapat / Emergency",
        "Pain": "Dard / Pain",
        "Yes": "Haan / Yes",
        "No": "Nahi / No",
        "Family": "Parivar / Family",
        "Cancel": "Radd / Cancel",
        "Keyboard": "Keyboard (HI/EN)",
        "Quick Grid": "Mukhya Grid",
    },
}

PATIENT_LABEL_DEVANAGARI: Dict[str, str] = {
    "Water": "पानी",
    "Food": "भोजन",
    "Meal": "भोजन",
    "Toilet": "शौचालय",
    "Washroom": "शौचालय",
    "Help": "मदद",
    "Medicine": "दवा",
    "Medicine request": "दवा",
    "Assistance": "सहायता",
    "Repositioning": "करवट",
    "Emergency help": "आपात मदद",
    "Pain": "दर्द",
    "Yes": "हाँ",
    "No": "नहीं",
    "Family": "परिवार",
    "Cancel": "रद्द करें",
    "Next": "आगे", "Home": "पहला पृष्ठ", "Controls": "विकल्प",
    "Reset Eyes": "नज़र रीसेट", "Pause Selection": "चयन रोकें",
    "Resume Selection": "चयन शुरू करें", "Back": "वापस",
}

FOCUS4_BILINGUAL_SUB: Dict[str, str] = {
    "Water": "Pani (EN/HI)",
    "Food": "Bhojan (EN/HI)",
    "Meal": "Bhojan (EN/HI)",
    "Toilet": "Shauchalay (EN/HI)",
    "Washroom": "Shauchalay (EN/HI)",
    "Help": "Madad (EN/HI)",
    "Medicine": "Dava / Meds",
    "Medicine request": "Dava / Meds",
    "Pain": "Dard / Pain",
    "Repositioning": "Karwat / Shift",
    "Emergency help": "Aapat / Urgent",
    "Yes": "Haan / Yes",
    "No": "Nahi / No",
    "Family": "Parivar / Family",
    "Cancel": "Radd Karein",
}

ASSISTIVE_VOCABULARY: Tuple[str, ...] = (
    "WATER",
    "PLEASE",
    "PAIN",
    "MEDICINE",
    "DOCTOR",
    "NURSE",
    "HUNGRY",
    "THIRSTY",
    "WASHROOM",
    "COLD",
    "HOT",
    "LIGHTS",
    "CALL",
    "FAMILY",
    "THANK YOU",
    "REPOSITION",
    "BREATHING",
    "HELP",
)

KEYBOARD_ROWS: Tuple[Tuple[str, ...], ...] = (
    ("A", "B", "C", "D", "E", "F", "G", "H", "I"),
    ("J", "K", "L", "M", "N", "O", "P", "Q", "R"),
    ("S", "T", "U", "V", "W", "X", "Y", "Z", "SPACE"),
    ("BACK", "CLEAR", "SPEAK", "SEND", "GRID"),
)


@dataclass(frozen=True)
class PatientButton:
    """High-contrast grid button in normalized [0, 1] screen coordinates."""

    label: str
    index: int
    x1: float
    y1: float
    x2: float
    y2: float
    is_cancel: bool = False
    is_emergency: bool = False
    request_type: Optional[str] = None

    def contains(self, x_norm: float, y_norm: float, *, margin: float = 0.0) -> bool:
        m = max(0.0, float(margin))
        return (self.x1 - m) <= x_norm <= (self.x2 + m) and (self.y1 - m) <= y_norm <= (self.y2 + m)


def build_focus4_buttons(
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.045,
    bottom_margin: float = 0.955,
) -> Tuple[PatientButton, ...]:
    """Build 4 high-contrast equal-size tiles covering >95% of usable focus area."""
    mx = 0.012
    usable_w = 1.0 - 2.0 * mx
    usable_h = max(0.3, float(bottom_margin) - float(top_margin))
    gap_x = 0.012
    gap_y = 0.014
    if pending_confirmation is not None:
        bw = (usable_w - gap_x) * 0.5
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=top_margin + usable_h,
                is_cancel=False,
                is_emergency=(pending_confirmation in ("Help", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=top_margin + usable_h,
                is_cancel=True,
                is_emergency=False,
                request_type="__CANCEL_PENDING__",
            ),
        )
    bw = (usable_w - gap_x) * 0.5
    bh = (usable_h - gap_y) * 0.5
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(FOCUS4_OPTIONS):
        r, c = idx // 2, idx % 2
        x1 = mx + c * (bw + gap_x)
        y1 = top_margin + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_cancel=False,
                is_emergency=(label == "Help"),
                request_type=req_type,
            )
        )
    return tuple(buttons)


def build_horizontal2_buttons(
    page_index: int = 0,
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.145,
    bottom_margin: float = 0.885,
) -> Tuple[PatientButton, ...]:
    """Build 2 side-by-side full-height targets with center resting gap requiring zero vertical eye sweep."""
    mx = 0.02
    gap_x = 0.06
    bw = (1.0 - 2.0 * mx - gap_x) * 0.5
    if pending_confirmation is not None:
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=bottom_margin,
                is_cancel=False,
                is_emergency=(pending_confirmation in ("Help", "Pain", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=bottom_margin,
                is_cancel=True,
                is_emergency=False,
                request_type="__CANCEL_PENDING__",
            ),
        )
    pair = HORIZONTAL_PAGES[int(page_index) % len(HORIZONTAL_PAGES)]
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(pair):
        x1 = mx + idx * (bw + gap_x)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=top_margin,
                x2=x1 + bw,
                y2=bottom_margin,
                is_cancel=(req_type == "__REST_EYES__"),
                is_emergency=(label in ("Help", "Pain", "Emergency help")),
                request_type=req_type,
            )
        )
    return tuple(buttons)


def build_paginated9_buttons(
    page_index: int = 0,
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.145,
    bottom_margin: float = 0.885,
) -> Tuple[PatientButton, ...]:
    """Build accessible paginated 9-request layout: 3 large request tiles per page + Next Page tile."""
    mx = 0.02
    usable_w = 1.0 - 2.0 * mx
    usable_h = max(0.35, float(bottom_margin) - float(top_margin))
    gap_x = 0.018
    if pending_confirmation is not None:
        bw = (usable_w - gap_x) * 0.5
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=bottom_margin,
                is_emergency=(pending_confirmation in ("Help", "Pain", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=bottom_margin,
                is_cancel=True,
                request_type="__CANCEL_PENDING__",
            ),
        )

    page = PAGINATED9_PAGES[int(page_index) % len(PAGINATED9_PAGES)]
    top_h = usable_h * 0.74
    nav_h = usable_h * 0.21
    gap_y = usable_h * 0.05
    bw = (usable_w - 2.0 * gap_x) / 3.0
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(page):
        x1 = mx + idx * (bw + gap_x)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=top_margin,
                x2=x1 + bw,
                y2=top_margin + top_h,
                is_emergency=(label in ("Help", "Pain", "Emergency help")),
                request_type=req_type,
            )
        )
    nav_y1 = top_margin + top_h + gap_y
    half_w = (usable_w - gap_x) * 0.5
    buttons.append(
        PatientButton(
            label="Next Page",
            index=3,
            x1=mx,
            y1=nav_y1,
            x2=mx + half_w,
            y2=nav_y1 + nav_h,
            request_type="__NEXT_PAGE__",
        )
    )
    buttons.append(
        PatientButton(
            label="Rest Eyes",
            index=4,
            x1=mx + half_w + gap_x,
            y1=nav_y1,
            x2=mx + 2 * half_w + gap_x,
            y2=nav_y1 + nav_h,
            is_cancel=True,
            request_type="__REST_EYES__",
        )
    )
    return tuple(buttons)


def build_experimental_grid9_buttons(
    *,
    pending_confirmation: Optional[str] = None,
    top_margin: float = 0.145,
    bottom_margin: float = 0.885,
) -> Tuple[PatientButton, ...]:
    """Build guarded 3x3 experimental 9-tile grid (disabled for gaze unless multi-point calibrated)."""
    mx = 0.03
    usable_w = 1.0 - 2.0 * mx
    usable_h = max(0.35, float(bottom_margin) - float(top_margin))
    gap_x = 0.02
    gap_y = 0.022
    if pending_confirmation is not None:
        bw = (usable_w - gap_x) * 0.5
        return (
            PatientButton(
                label=f"CONFIRM: {pending_confirmation}",
                index=0,
                x1=mx,
                y1=top_margin,
                x2=mx + bw,
                y2=bottom_margin,
                is_emergency=(pending_confirmation in ("Help", "Pain", "Emergency help")),
                request_type="__CONFIRM_PENDING__",
            ),
            PatientButton(
                label="Cancel",
                index=1,
                x1=mx + bw + gap_x,
                y1=top_margin,
                x2=mx + 2 * bw + gap_x,
                y2=bottom_margin,
                is_cancel=True,
                request_type="__CANCEL_PENDING__",
            ),
        )
    bw = (usable_w - 2.0 * gap_x) / 3.0
    bh = (usable_h - 2.0 * gap_y) / 3.0
    buttons: List[PatientButton] = []
    for idx, label in enumerate(ASSIST_V3_REQUESTS):
        r, c = idx // 3, idx % 3
        x1 = mx + c * (bw + gap_x)
        y1 = top_margin + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_emergency=(label in ("Help", "Pain", "Emergency help")),
                request_type=label,
            )
        )
    return tuple(buttons)


def build_patient_grid_buttons(*, simple_mode: bool = False) -> Tuple[PatientButton, ...]:
    """Build large high-contrast buttons (4 extra-large 2x2 or 8 full 4x2)."""
    buttons: List[PatientButton] = []
    if simple_mode:
        cols, rows = 2, 2
        mx, my = 0.05, 0.19
        usable_w = 1.0 - 2 * mx
        usable_h = 0.65
        gap_x, gap_y = 0.04, 0.045
        bw = (usable_w - (cols - 1) * gap_x) / cols
        bh = (usable_h - (rows - 1) * gap_y) / rows
        for idx, (label, req_type) in enumerate(SIMPLE_PATIENT_OPTIONS):
            r = idx // cols
            c = idx % cols
            x1 = mx + c * (bw + gap_x)
            y1 = my + r * (bh + gap_y)
            buttons.append(
                PatientButton(
                    label=label,
                    index=idx,
                    x1=x1,
                    y1=y1,
                    x2=x1 + bw,
                    y2=y1 + bh,
                    is_cancel=False,
                    is_emergency=(label == "Help"),
                    request_type=req_type,
                )
            )
        return tuple(buttons)

    cols, rows = 4, 2
    mx, my = 0.035, 0.165
    usable_w = 1.0 - 2 * mx
    usable_h = 0.67
    gap_x, gap_y = 0.022, 0.035
    bw = (usable_w - (cols - 1) * gap_x) / cols
    bh = (usable_h - (rows - 1) * gap_y) / rows
    for idx, label in enumerate(PATIENT_COMMUNICATION_OPTIONS):
        r = idx // cols
        c = idx % cols
        x1 = mx + c * (bw + gap_x)
        y1 = my + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_cancel=(label == "Cancel"),
                is_emergency=(label == "Emergency help"),
                request_type=None if label == "Cancel" else label,
            )
        )
    return tuple(buttons)


def build_extended_grid_buttons(
    custom_phrases: Tuple[str, ...] = (),
) -> Tuple[PatientButton, ...]:
    """Build 4x3+ extended assistive grid including Pain and custom quick phrases."""
    entries: List[Tuple[str, str]] = list(EXTENDED_PATIENT_OPTIONS)
    # Insert up to 1-5 custom phrases before Navigation/Cancel buttons
    nav_tail = entries[-3:]
    head = entries[:-3]
    for phrase in custom_phrases[:4]:
        clean = " ".join(str(phrase).split())[:36]
        if clean and all(existing[0] != clean for existing in head):
            head.append((clean, f"Custom: {clean}"))
    combined = head + nav_tail
    cols = 4
    rows = max(3, int(math.ceil(len(combined) / cols)))
    mx, my = 0.035, 0.16
    usable_w = 1.0 - 2 * mx
    usable_h = 0.69
    gap_x, gap_y = 0.02, 0.025
    bw = (usable_w - (cols - 1) * gap_x) / cols
    bh = (usable_h - (rows - 1) * gap_y) / rows
    buttons: List[PatientButton] = []
    for idx, (label, req_type) in enumerate(combined):
        r = idx // cols
        c = idx % cols
        x1 = mx + c * (bw + gap_x)
        y1 = my + r * (bh + gap_y)
        buttons.append(
            PatientButton(
                label=label,
                index=idx,
                x1=x1,
                y1=y1,
                x2=x1 + bw,
                y2=y1 + bh,
                is_cancel=(label == "Cancel"),
                is_emergency=(label in ("Emergency help", "Pain")),
                request_type=None if label == "Cancel" else req_type,
            )
        )
    return tuple(buttons)


def build_keyboard_buttons(suggestions: Tuple[str, ...] = ()) -> Tuple[PatientButton, ...]:
    """Build gaze-accessible virtual keyboard tiles plus top word suggestions."""
    buttons: List[PatientButton] = []
    idx = 0
    # Top suggestion bar (up to 3 tiles)
    sug_list = list(suggestions[:3])
    while len(sug_list) < 3:
        sug_list.append("")
    mx, gap_x = 0.035, 0.015
    usable_w = 1.0 - 2 * mx
    sw = (usable_w - 2 * gap_x) / 3.0
    for s_i, sug in enumerate(sug_list):
        if not sug:
            continue
        x1 = mx + s_i * (sw + gap_x)
        buttons.append(
            PatientButton(
                label=f"SUG:{sug}",
                index=idx,
                x1=x1,
                y1=0.225,
                x2=x1 + sw,
                y2=0.305,
                request_type=f"__KB_SUG__:{sug}",
            )
        )
        idx += 1

    start_y = 0.325
    row_h = 0.112
    gap_y = 0.014
    for r_idx, row in enumerate(KEYBOARD_ROWS):
        cols = len(row)
        bw = (usable_w - (cols - 1) * gap_x) / cols
        y1 = start_y + r_idx * (row_h + gap_y)
        for c_idx, key_lbl in enumerate(row):
            x1 = mx + c_idx * (bw + gap_x)
            buttons.append(
                PatientButton(
                    label=key_lbl,
                    index=idx,
                    x1=x1,
                    y1=y1,
                    x2=x1 + bw,
                    y2=y1 + row_h,
                    is_cancel=(key_lbl == "CLEAR"),
                    is_emergency=(key_lbl == "SEND"),
                    request_type=f"__KB_KEY__:{key_lbl}",
                )
            )
            idx += 1
    return tuple(buttons)


def speak_local_tts(text: str) -> bool:
    """Best-effort non-blocking local Linux TTS (espeak-ng / spd-say); returns False if absent."""
    cleaned = " ".join(str(text).split())[:120]
    if not cleaned:
        return False
    for binary in ("spd-say", "espeak-ng", "espeak"):
        if shutil.which(binary):
            try:
                subprocess.Popen(
                    [binary, cleaned],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            except Exception:
                return False
    return False


class PatientCommunicationController:
    """Manages dwell selection, confirmation, duplicate guard, IoT delivery, and caregiver feedback."""

    def __init__(
        self,
        *,
        dwell_seconds: float = 1.5,
        iot_store: Optional[LocalIoTStateStore] = None,
        dashboard_url: Optional[str] = None,
        enable_tts: bool = False,
        tts_fn: Optional[Callable[[str], bool]] = None,
        speech_service: Optional[SpeechQueueService] = None,
        simple_mode: bool = False,
        language: str = "en",
        theme: str = "dark",
        font_scale: float = 1.0,
        ui_page: str = "quick_grid",
        layout_mode: str = "legacy",
        auto_scan_pages: Optional[bool] = None,
        horizontal_scan_interval_s: float = 4.5,
        show_pip: bool = False,
        custom_phrases: Optional[List[str]] = None,
        favorites: Optional[List[str]] = None,
        auth_token: Optional[str] = None,
        page_cooldown_s: float = 0.35,
        reduced_motion: bool = False,
    ) -> None:
        self.simple_mode: bool = bool(simple_mode)
        self.language: str = language if language in PATIENT_LABEL_I18N else "en"
        t_clean = str(theme).strip().lower()
        self.theme: str = t_clean if t_clean in SUPPORTED_UI_THEMES else "dark"
        self.font_scale: float = max(0.75, min(float(font_scale), 1.5))
        self.ui_page: str = ui_page if ui_page in ("quick_grid", "extended_grid", "keyboard") else "quick_grid"
        lmode = str(layout_mode).strip().lower()
        self.layout_mode: str = lmode if lmode in SUPPORTED_UI_LAYOUTS + EXPERIMENTAL_UI_LAYOUTS else "legacy"
        self.horizontal_page_index: int = 0
        self.reach_page = 0
        self.reach_item = 0
        self.reach_controls_open = False
        self.reach_control_item = 0
        self.selection_paused = False
        self.reach_controls_approved = False
        self.reach_resume_approved = False
        self.reach_help_approved = False
        self.reach_page_cooldown_s = min(2.0, max(0.15, float(page_cooldown_s)))
        self.reduced_motion = reduced_motion
        self.tracking_reset_seq = 0
        self._reach_release_target: Optional[PatientButton] = None
        self._reach_departure_s = 0.0
        self._reach_fixation_xy: Optional[Tuple[float, float]] = None
        self.auto_scan_pages = (self.layout_mode not in REACH_LAYOUTS if auto_scan_pages is None else auto_scan_pages)
        self.horizontal_scan_interval_s: float = max(1.5, float(horizontal_scan_interval_s))
        self.show_pip: bool = bool(show_pip)
        self._scan_elapsed_s: float = 0.0
        self.hysteresis_margin_norm: float = 0.025
        self.min_gaze_confidence: float = 0.45
        self._rearm_cooldown_remaining_s: float = 0.0
        self.custom_phrases: List[str] = [str(p) for p in (custom_phrases or [])]
        self.favorites: List[str] = [str(f) for f in (favorites or [])]
        self.usage_counts: Dict[str, int] = {}
        self.composed_sentence: str = ""
        self.communication_history: List[Dict[str, Any]] = []
        self.dwell_seconds = max(0.5, min(float(dwell_seconds), 4.0))
        self.iot_store = iot_store
        self.dashboard_url = dashboard_url.rstrip("/") if dashboard_url else None
        self.auth_token: Optional[str] = str(auth_token) if auth_token else None
        self.enable_tts = bool(enable_tts)
        self._has_custom_tts_fn = tts_fn is not None
        self._tts_fn = tts_fn or speak_local_tts
        self.speech_service: Optional[SpeechQueueService] = speech_service
        if self.speech_service is None and self.enable_tts and not self._has_custom_tts_fn:
            self.speech_service = SpeechQueueService(enabled=True, language=self.language)

        self.rest_eyes_mode: bool = False
        self.rest_eyes_reason: Optional[str] = None
        self.experimental_grid9_calibrated: bool = False
        self.calibration_quality: str = "UNKNOWN"
        self.tracking_available: bool = True
        self.gaze_confidence: float = 1.0
        self.active_nav_section: str = "Ask"
        self.latest_reply_message: Optional[str] = None
        self._last_reply_id: Optional[str] = None
        self._care_session_id = iot_store.session_id if iot_store is not None else None

        self.hovered_label: Optional[str] = None
        self.candidate_label: Optional[str] = None
        self.dwell_elapsed_s: float = 0.0
        self.pending_confirmation: Optional[str] = None
        self.buttons = self._rebuild_buttons()
        self.active_request_id: Optional[str] = None
        self.active_request_type: Optional[str] = None
        self.active_request_status: str = "NONE"
        self.active_request_timestamp: str = ""
        self.caregiver_feedback: str = "Ready. Dwell on an option for 1.5s, then confirm."
        self.connection_status: str = "LOCAL_ONLY" if iot_store is None and dashboard_url is None else "DISCONNECTED"
        self.allow_gaze_selection: bool = self.layout_mode not in REACH_LAYOUTS
        self.gaze_blocked_reason: Optional[str] = None if self.allow_gaze_selection else "Calibrate gaze [C]"
        self._offline_request_queue: List[Dict[str, str]] = []
        self._last_ack_announced_id: Optional[str] = None
        self._last_rest_resume_seq: int = 0
        self._remote_safety_locked: bool = False
        self._last_poll_s: float = 0.0

    @property
    def selection_state(self) -> str:
        """Deterministic eye-selection state: IDLE -> FOCUSED -> DWELLING -> CONFIRMING -> SENDING -> SENT (or PAUSED)."""
        if self.selection_paused or self.rest_eyes_mode:
            return "PAUSED"
        if self.pending_confirmation is not None:
            return "CONFIRMING"
        if self.hovered_label is not None and self.dwell_elapsed_s > 0.0:
            return "DWELLING"
        if self.hovered_label is not None or self.candidate_label is not None:
            return "FOCUSED"
        if self._offline_request_queue:
            return "SENDING"
        if self.active_request_status in ("PENDING", "ACKNOWLEDGED", "RESOLVED"):
            return "SENT"
        return "IDLE"

    def _reach_buttons(self) -> Tuple[PatientButton, ...]:
        horizontal = self.layout_mode == "reach_horizontal"
        bounds = REACH_HORIZONTAL_BOUNDS if horizontal else REACH_2D_BOUNDS
        if self.selection_paused:
            options = (("Resume Selection", "__REACH_RESUME__"),)
        elif self.pending_confirmation:
            options = ((f"CONFIRM: {self.pending_confirmation}", "__CONFIRM_PENDING__"),
                       ("Cancel", "__CANCEL_PENDING__"))
            if not horizontal:
                bounds = ((.02, .24, .49, .95), (.51, .24, .98, .95))
        elif self.reach_controls_open:
            if horizontal:
                controls = (REACH_CONTROLS[0], REACH_CONTROLS[1], REACH_CONTROLS[3])
                action = controls[self.reach_control_item]
                options = (action, ("Next", "__REACH_CONTROL_NEXT__")) if action[0] != "Back" else (action,)
            else:
                options = (*REACH_CONTROLS[:2],
                           REACH_CONTROLS[2] if self.reach_help_approved else ("", ""),
                           REACH_CONTROLS[3])
        elif horizontal:
            action = REACH_HORIZONTAL_ITEMS[self.reach_item]
            nav = ("Home", "__REACH_HOME__") if self.reach_item == len(REACH_HORIZONTAL_ITEMS) - 1 else ("Next", "__REACH_NEXT__")
            options = (action, nav)
        else:
            options = REACH_PAGES[self.reach_page]
        buttons = [
            PatientButton(label=label, index=i, x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                          request_type=action, is_emergency=label in ("Help", "Pain"),
                          is_cancel=action == "__CANCEL_PENDING__")
            for i, ((label, action), box) in enumerate(zip(options, bounds)) if label
        ]
        if not horizontal and self.reach_page == 2 and not (self.selection_paused or self.reach_controls_open or self.pending_confirmation):
            x1, y1, x2, y2 = REACH_PANEL_ENTRY_BOUNDS
            buttons.append(PatientButton(label="Controls", index=4, x1=x1, y1=y1, x2=x2, y2=y2,
                                         request_type="__REACH_CONTROLS__"))
        return tuple(buttons)

    def _reach_transition(self, previous: Optional[PatientButton] = None) -> None:
        self.pending_confirmation = None
        self.hovered_label = self.candidate_label = None
        self.dwell_elapsed_s = self._scan_elapsed_s = 0.0
        self._reach_fixation_xy = None
        self._reach_release_target = previous
        self._reach_departure_s = 0.0
        self._rearm_cooldown_remaining_s = self.reach_page_cooldown_s
        self.buttons = self._rebuild_buttons()

    def open_reach_controls(self, previous: Optional[PatientButton] = None) -> None:
        if self.layout_mode in REACH_LAYOUTS and not self.selection_paused:
            self.reach_controls_open = True
            self.reach_control_item = 0
            self._reach_transition(previous)

    def reset_eyes(self, previous: Optional[PatientButton] = None) -> None:
        """Reset temporary input state while keeping the active calibration."""
        self.tracking_reset_seq += 1
        previous = previous or next((b for b in self.buttons if b.label == self.hovered_label), None)
        self._reach_transition(previous)
        self.caregiver_feedback = "Eyes reset. Look away, then refocus."

    def set_selection_paused(self, paused: bool, previous: Optional[PatientButton] = None) -> None:
        """Pause all ordinary input or resume via the dedicated action."""
        self.selection_paused = paused
        self.reach_controls_open = False
        self.reset_eyes(previous)
        self.caregiver_feedback = "Selection paused." if paused else "Selection resumed."

    def _reach_navigate(self, action: str, previous: Optional[PatientButton] = None) -> None:
        if action == "__REACH_HOME__":
            self.reach_item = self.reach_page = 0
        elif action == "__REACH_CONTROL_NEXT__":
            self.reach_control_item = (self.reach_control_item + 1) % 3
        elif self.layout_mode == "reach_horizontal":
            self.reach_item = (self.reach_item + 1) % len(REACH_HORIZONTAL_ITEMS)
            self.reach_page = min(2, self.reach_item // 3)
        else:
            self.reach_page = min(2, self.reach_page + 1)
        self._reach_transition(previous)

    def _reach_request_type(self, label: str) -> Optional[str]:
        return next((action for page in REACH_PAGES for name, action in page
                     if name == label and not action.startswith("__")), None)

    def _rebuild_buttons(self) -> Tuple[PatientButton, ...]:
        if self.layout_mode in REACH_LAYOUTS:
            return self._reach_buttons()
        if getattr(self, "layout_mode", "legacy") == "focus4":
            return build_focus4_buttons(pending_confirmation=getattr(self, "pending_confirmation", None))
        if getattr(self, "layout_mode", "legacy") == "horizontal2":
            return build_horizontal2_buttons(
                getattr(self, "horizontal_page_index", 0),
                pending_confirmation=getattr(self, "pending_confirmation", None),
            )
        if getattr(self, "layout_mode", "legacy") == "paginated9":
            return build_paginated9_buttons(
                getattr(self, "horizontal_page_index", 0),
                pending_confirmation=getattr(self, "pending_confirmation", None),
            )
        if getattr(self, "layout_mode", "legacy") == "grid9":
            return build_experimental_grid9_buttons(
                pending_confirmation=getattr(self, "pending_confirmation", None),
            )
        if self.ui_page == "extended_grid":
            return build_extended_grid_buttons(tuple(self.custom_phrases))
        if self.ui_page == "keyboard":
            return build_keyboard_buttons(self.predict_next_words())
        return build_patient_grid_buttons(simple_mode=self.simple_mode)

    def set_layout_mode(self, mode: str) -> str:
        """Explicitly switch between focus4, horizontal2, diagnostic, and legacy layouts."""
        m = str(mode).strip().lower()
        previous = self.layout_mode
        self.layout_mode = m if m in SUPPORTED_UI_LAYOUTS + EXPERIMENTAL_UI_LAYOUTS else "legacy"
        if previous in REACH_LAYOUTS or self.layout_mode in REACH_LAYOUTS:
            self.set_selection_paused(False)
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None
        self._scan_elapsed_s = 0.0
        self.buttons = self._rebuild_buttons()
        return self.layout_mode

    def cycle_layout_mode(self, *, include_experimental: bool = False) -> str:
        """Cycle accessible layouts cleanly (optionally including paginated9 for full 9 requests)."""
        order: Tuple[str, ...] = (
            ("reach3", "reach_horizontal", "focus4", "horizontal2", "paginated9", "diagnostic", "legacy")
            if include_experimental
            else SUPPORTED_UI_LAYOUTS
        )
        idx = order.index(self.layout_mode) if self.layout_mode in order else -1
        return self.set_layout_mode(order[(idx + 1) % len(order)])

    def next_horizontal_page(self) -> int:
        """Advance to the next communication page (horizontal2 or paginated9)."""
        if self.layout_mode in REACH_LAYOUTS:
            if not self.selection_paused:
                action = "__REACH_CONTROL_NEXT__" if self.reach_controls_open else (
                    "__REACH_HOME__" if self.reach_page == 2 and (
                        self.layout_mode == "reach3" or self.reach_item == len(REACH_HORIZONTAL_ITEMS) - 1
                    ) else "__REACH_NEXT__"
                )
                self._reach_navigate(action)
            return self.reach_page
        page_count = len(PAGINATED9_PAGES) if self.layout_mode == "paginated9" else len(HORIZONTAL_PAGES)
        self.horizontal_page_index = (self.horizontal_page_index + 1) % page_count
        self._scan_elapsed_s = 0.0
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        if self.layout_mode in ("horizontal2", "paginated9"):
            self.buttons = self._rebuild_buttons()
        return self.horizontal_page_index

    def set_experimental_grid9_calibrated(
        self,
        ok: bool,
        *,
        calibration_point_count: int = 0,
        source: str = "unknown",
    ) -> bool:
        """Unlock experimental 3x3 gaze only with >= 9 calibrated targets; 4-quadrant never unlocks it."""
        src = str(source).strip().lower()
        is_4quad = ("4quad" in src) or ("quadrant" in src) or (int(calibration_point_count) <= 4)
        if ok and (not is_4quad) and int(calibration_point_count) >= 9:
            self.experimental_grid9_calibrated = True
        else:
            self.experimental_grid9_calibrated = False
        return self.experimental_grid9_calibrated

    def is_grid9_gaze_ready(self) -> bool:
        """Return whether experimental 9-tile gaze selection is safe to enable."""
        return bool(self.experimental_grid9_calibrated)

    def enter_rest_eyes(self, reason: str = "patient_rest") -> bool:
        """Disable gaze selection calmly until explicit non-gaze resume."""
        self.rest_eyes_mode = True
        self.rest_eyes_reason = str(reason)
        self.hovered_label = None
        self.candidate_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None
        if self.layout_mode in CONFIRMATION_LAYOUTS:
            self.buttons = self._rebuild_buttons()
        self.caregiver_feedback = "REST EYES MODE ACTIVE — Gaze paused. Press [Z], Space, or Caregiver Resume."
        return True

    def exit_rest_eyes(self, *, trigger: str = "non_gaze_user", source: str = "keyboard") -> bool:
        """Resume from Rest Eyes; strictly ignores gaze triggers."""
        if str(trigger).strip().lower() == "gaze":
            return False
        if self.selection_paused:
            self.set_selection_paused(False)
        self.rest_eyes_mode = False
        self.rest_eyes_reason = None
        self.hovered_label = None
        self.candidate_label = None
        self.dwell_elapsed_s = 0.0
        self._rearm_cooldown_remaining_s = 0.50
        self.caregiver_feedback = f"Resumed from Rest Eyes ({source}). Ready."
        return True

    def toggle_rest_eyes(self, *, source: str = "keyboard") -> bool:
        if self.rest_eyes_mode:
            self.exit_rest_eyes(trigger="non_gaze_user", source=source)
        else:
            self.enter_rest_eyes(reason=f"{source}_toggle")
        return self.rest_eyes_mode

    def set_dwell_preset(self, preset_s: float) -> float:
        """Snap dwell timer to nearest supported preset (1.0s, 1.5s, 2.5s)."""
        val = float(preset_s)
        best = min(DWELL_PRESETS_S, key=lambda p: abs(p - val))
        self.dwell_seconds = best
        return self.dwell_seconds

    def cycle_dwell_preset(self) -> float:
        """Cycle through standard dwell presets (1.0s -> 1.5s -> 2.5s)."""
        cur = min(DWELL_PRESETS_S, key=lambda p: abs(p - self.dwell_seconds))
        nxt = DWELL_PRESETS_S[(DWELL_PRESETS_S.index(cur) + 1) % len(DWELL_PRESETS_S)]
        self.dwell_seconds = nxt
        return self.dwell_seconds

    def set_tts_muted(self, muted: bool) -> bool:
        if self.speech_service is not None:
            return self.speech_service.set_muted(muted)
        return bool(muted)

    def set_tts_volume(self, volume: float) -> float:
        if self.speech_service is not None:
            return self.speech_service.set_volume(volume)
        return max(0.0, min(1.0, float(volume)))

    def shutdown(self) -> None:
        if self.speech_service is not None:
            self.speech_service.stop()

    def toggle_auto_scan(self) -> bool:
        """Toggle automatic page scanning in HORIZONTAL_2 mode."""
        self.auto_scan_pages = not self.auto_scan_pages
        self._scan_elapsed_s = 0.0
        return self.auto_scan_pages

    def display_label(self, label: str) -> str:
        """Translate known grid labels to active UI language while preserving custom strings."""
        if label.startswith("SUG:"):
            return label[4:]
        return PATIENT_LABEL_I18N.get(self.language, {}).get(label, label)

    def set_language(self, language: str) -> str:
        self.language = "hi" if str(language).lower().startswith("hi") else "en"
        return self.language

    def set_theme(self, theme: str) -> str:
        t_clean = str(theme).strip().lower()
        self.theme = t_clean if t_clean in SUPPORTED_UI_THEMES else "dark"
        return self.theme

    def toggle_theme(self) -> str:
        idx = SUPPORTED_UI_THEMES.index(self.theme) if self.theme in SUPPORTED_UI_THEMES else 0
        return self.set_theme(SUPPORTED_UI_THEMES[(idx + 1) % len(SUPPORTED_UI_THEMES)])

    def toggle_pip(self) -> bool:
        """Toggle small webcam picture-in-picture overlay visibility (off by default)."""
        self.show_pip = not bool(self.show_pip)
        return self.show_pip

    def set_font_scale(self, scale: float) -> float:
        self.font_scale = round(max(0.75, min(float(scale), 1.5)), 2)
        return self.font_scale

    def set_ui_page(self, ui_page: str) -> str:
        self.ui_page = ui_page if ui_page in ("quick_grid", "extended_grid", "keyboard") else "quick_grid"
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None
        self.buttons = self._rebuild_buttons()
        return self.ui_page

    def add_custom_phrase(self, phrase: str) -> bool:
        clean = " ".join(str(phrase).split())[:48]
        if not clean:
            return False
        if clean not in self.custom_phrases:
            self.custom_phrases.append(clean)
            if self.ui_page == "extended_grid":
                self.buttons = self._rebuild_buttons()
        return True

    def toggle_favorite(self, label: str) -> bool:
        if label in self.favorites:
            self.favorites.remove(label)
            return False
        self.favorites.append(label)
        return True

    def record_usage(self, item: str) -> int:
        key = str(item).strip()
        if not key:
            return 0
        self.usage_counts[key] = int(self.usage_counts.get(key, 0)) + 1
        return self.usage_counts[key]

    def predict_next_words(self, prefix: Optional[str] = None, *, limit: int = 3) -> Tuple[str, ...]:
        """Local deterministic word/phrase predictor ranked by user frequency + lexicon."""
        src_text = self.composed_sentence if prefix is None else str(prefix)
        tokens = src_text.rstrip().split(" ") if src_text and not src_text.endswith(" ") else []
        frag = tokens[-1].upper() if tokens else ""
        candidates = list(
            dict.fromkeys(
                [p.upper() for p in self.favorites]
                + [p.upper() for p in self.custom_phrases]
                + list(ASSISTIVE_VOCABULARY)
            )
        )
        if frag:
            matched = [w for w in candidates if w.startswith(frag) and w != frag]
        else:
            matched = list(candidates)
        matched.sort(key=lambda w: (-int(self.usage_counts.get(w, 0)), candidates.index(w)))
        return tuple(matched[: max(1, int(limit))])

    def set_simple_mode(self, enabled: bool) -> None:
        self.simple_mode = bool(enabled)
        self.buttons = self._rebuild_buttons()
        self.hovered_label = None
        self.dwell_elapsed_s = 0.0
        self.pending_confirmation = None

    def set_gaze_selection_allowed(self, allowed: bool, reason: Optional[str] = None) -> None:
        self.allow_gaze_selection = bool(allowed)
        self.gaze_blocked_reason = None if allowed else (reason or "Gaze calibration invalid")
        if not allowed:
            self.hovered_label = None
            self.dwell_elapsed_s = 0.0

    def adjust_dwell(self, delta_s: float) -> float:
        self.dwell_seconds = round(max(0.5, min(self.dwell_seconds + float(delta_s), 4.0)), 2)
        return self.dwell_seconds

    def cancel_pending(self) -> None:
        was_pending = self.pending_confirmation is not None
        self.pending_confirmation = None
        self.dwell_elapsed_s = 0.0
        self.hovered_label = None
        self._scan_elapsed_s = 0.0
        self._rearm_cooldown_remaining_s = 0.60 if was_pending else 0.0
        if self.layout_mode in CONFIRMATION_LAYOUTS:
            self.buttons = self._rebuild_buttons()
        self.caregiver_feedback = "Selection cancelled."

    def _speak(self, text: str) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.enqueue(text, language=self.language)
        else:
            self._tts_fn(text)

    def _speak_request(self, label: str, *, event_id: Optional[str] = None) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.speak_request(label, event_id=event_id, language=self.language)
        else:
            self._tts_fn(f"{label} request sent")

    def _speak_caregiver_ack(self, request_type: Optional[str], *, event_id: Optional[str] = None) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.speak_caregiver_ack(request_type, event_id=event_id, language=self.language)
        else:
            self._tts_fn(
                f"Caregiver acknowledged {request_type}. Someone is coming."
                if request_type
                else "Caregiver acknowledged. Someone is coming."
            )

    def _speak_caregiver_reply(self, reply_text: str, *, event_id: Optional[str] = None) -> None:
        if not self.enable_tts:
            return
        if self.speech_service is not None and not self._has_custom_tts_fn:
            self.speech_service.speak_caregiver_reply(reply_text, event_id=event_id, language=self.language)
        else:
            self._tts_fn(str(reply_text))

    def _submit_to_iot(self, request_type: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        if self.iot_store is not None:
            accepted, reason, rec = self.iot_store.submit_request(
                request_type, source="patient_communication_ui"
            )
            return accepted, reason, rec.to_dict() if rec else None

        if self.dashboard_url:
            import uuid

            outgoing = {"request_type": request_type, "source": "patient_communication_ui",
                        "request_id": f"req_{uuid.uuid4().hex}"}
            if self._care_session_id:
                outgoing["session_id"] = self._care_session_id
            payload = json.dumps(outgoing).encode("utf-8")
            hdrs = {"Content-Type": "application/json"}
            if self.auth_token:
                hdrs["Authorization"] = f"Bearer {self.auth_token}"
            req = Request(
                f"{self.dashboard_url}/api/requests",
                data=payload,
                headers=hdrs,
                method="POST",
            )
            try:
                with urlopen(req, timeout=1.5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.connection_status = "CONNECTED"
                    return bool(body.get("accepted")), str(body.get("reason", "ok")), body.get("request")
            except HTTPError as err:
                with err:
                    body = json.loads(err.read().decode("utf-8"))
                    self.connection_status = "CONNECTED"
                    return False, str(body.get("reason", f"http_{err.code}")), body.get("request")
            except (URLError, TimeoutError, OSError):
                self.connection_status = "DISCONNECTED"
                if not any(q.get("request_type") == request_type for q in self._offline_request_queue):
                    self._offline_request_queue.append(outgoing)
                self.caregiver_feedback = (
                    f"OFFLINE QUEUED ({len(self._offline_request_queue)}): '{request_type}' will send on reconnect."
                )
                return False, "dashboard_disconnected", None

        return False, "no_iot_backend_configured", None

    def _record_history(self, text: str, *, kind: str, status: str) -> None:
        self.communication_history.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "text": str(text),
                "kind": kind,
                "status": status,
            }
        )
        if len(self.communication_history) > 100:
            self.communication_history = self.communication_history[-100:]

    def _handle_keyboard_trigger(self, btn_obj: Optional[PatientButton], label: str) -> None:
        self.dwell_elapsed_s = 0.0
        req_type = btn_obj.request_type if btn_obj is not None else f"__KB_KEY__:{label}"
        if req_type and req_type.startswith("__KB_SUG__:"):
            word = req_type.split(":", 1)[1]
            tokens = self.composed_sentence.rstrip().split(" ") if self.composed_sentence.strip() else []
            if tokens and not self.composed_sentence.endswith(" "):
                tokens[-1] = word
            else:
                tokens.append(word)
            self.composed_sentence = " ".join(tokens) + " "
            self.record_usage(word)
            self.buttons = self._rebuild_buttons()
            self.caregiver_feedback = f"Inserted '{word}' -> '{self.composed_sentence.strip()}'"
            return

        key_name = req_type.split(":", 1)[1] if (req_type and ":" in req_type) else label
        if key_name == "GRID":
            self.set_ui_page("quick_grid")
            return
        if key_name == "SPACE":
            if self.composed_sentence and not self.composed_sentence.endswith(" "):
                last_word = self.composed_sentence.strip().split(" ")[-1].upper()
                if last_word:
                    self.record_usage(last_word)
                self.composed_sentence += " "
        elif key_name == "BACK":
            self.composed_sentence = self.composed_sentence[:-1]
        elif key_name == "CLEAR":
            self.composed_sentence = ""
            self.caregiver_feedback = "Keyboard buffer cleared."
        elif key_name == "SPEAK":
            spoken = self.composed_sentence.strip()
            if spoken:
                self._speak(spoken)
                self._record_history(spoken, kind="tts", status="SPOKEN")
                self.caregiver_feedback = f"Spoken: '{spoken}'"
        elif key_name == "SEND":
            msg = self.composed_sentence.strip()
            if msg:
                accepted, reason, req_obj = self._submit_to_iot(f"Custom: {msg}")
                status_txt = str(req_obj["status"]) if (accepted and req_obj) else reason.upper()
                self._record_history(msg, kind="keyboard_send", status=status_txt)
                if accepted and req_obj is not None:
                    self.active_request_id = str(req_obj["request_id"])
                    self.active_request_type = str(req_obj["request_type"])
                    self.active_request_status = str(req_obj["status"])
                    self.active_request_timestamp = str(req_obj["timestamp_utc"])
                    self.caregiver_feedback = f"SENT '{msg}' ({self.active_request_id})"
                    self._speak(msg)
                    self.composed_sentence = ""
                else:
                    self.caregiver_feedback = f"Keyboard send status ({reason}): '{msg}'"
        else:
            self.composed_sentence += key_name
        self.buttons = self._rebuild_buttons()

    def trigger_button(self, label: str) -> None:
        """Handle a completed dwell or explicit keyboard/click trigger on a tile."""
        btn_obj = next((b for b in self.buttons if b.label == label), None)
        reach = self.layout_mode in REACH_LAYOUTS
        previous = btn_obj
        action = btn_obj.request_type if btn_obj is not None else None
        if reach:
            if self.selection_paused:
                if action == "__REACH_RESUME__":
                    self.set_selection_paused(False, previous)
                return
            if action in ("__REACH_NEXT__", "__REACH_HOME__", "__REACH_CONTROL_NEXT__"):
                self._reach_navigate(action, previous)
                return
            if action == "__REACH_CONTROLS__":
                self.open_reach_controls(previous)
                return
            if action == "__REACH_BACK__":
                self.reach_controls_open = False
                self._reach_transition(previous)
                return
            if action == "__REACH_RESET__":
                self.reset_eyes(previous)
                return
            if action == "__REACH_PAUSE__":
                self.set_selection_paused(True, previous)
                return
            if btn_obj is None and label != self.pending_confirmation:
                return
        if btn_obj is not None and btn_obj.request_type == "__NEXT_PAGE__":
            pg = self.next_horizontal_page()
            self.caregiver_feedback = f"Page -> {pg + 1}"
            return
        if btn_obj is not None and btn_obj.request_type == "__REST_EYES__":
            self.enter_rest_eyes(reason="patient_tile")
            return
        if btn_obj is not None and btn_obj.request_type == "__CANCEL_PENDING__":
            self.cancel_pending()
            self._speak("Cancelled")
            return
        if btn_obj is not None and btn_obj.request_type == "__CONFIRM_PENDING__" and self.pending_confirmation is not None:
            label = self.pending_confirmation
            btn_obj = None
        if btn_obj is not None and btn_obj.request_type in ("__PAGE_KEYBOARD__", "__PAGE_QUICK__"):
            self.set_ui_page("keyboard" if btn_obj.request_type == "__PAGE_KEYBOARD__" else "quick_grid")
            return
        if self.ui_page == "keyboard" or (
            btn_obj is not None and btn_obj.request_type and btn_obj.request_type.startswith(("__KB_KEY__:", "__KB_SUG__:"))
        ):
            self._handle_keyboard_trigger(btn_obj, label)
            return

        if label == "Cancel":
            self.cancel_pending()
            self._speak("Cancelled")
            return

        if self.pending_confirmation != label:
            self.pending_confirmation = label
            self.dwell_elapsed_s = 0.0
            self.hovered_label = None
            if self.layout_mode in CONFIRMATION_LAYOUTS:
                self.buttons = self._rebuild_buttons()
            if reach:
                self.candidate_label = None
                self._reach_release_target = previous
                self._reach_departure_s = 0.0
                self._rearm_cooldown_remaining_s = self.reach_page_cooldown_s
            self.caregiver_feedback = f"Confirm '{label}'? Look away briefly, then dwell Left to CONFIRM or Right to Cancel."
            self._speak(f"Confirm {self.display_label(label)}?")
            return

        # Confirmed second step -> map display label (e.g. 'Help'/'Food' -> 'Assistance'/'Meal') and transmit
        req_payload_type = (btn_obj.request_type if btn_obj and btn_obj.request_type else label)
        if reach:
            req_payload_type = self._reach_request_type(label) or req_payload_type
        elif self.layout_mode == "focus4":
            req_payload_type = dict(FOCUS4_OPTIONS).get(label, req_payload_type)
        elif self.layout_mode == "horizontal2":
            req_payload_type = dict(option for page in HORIZONTAL_PAGES for option in page).get(label, req_payload_type)
        self.record_usage(label)
        accepted, reason, req_obj = self._submit_to_iot(req_payload_type)
        self.pending_confirmation = None
        self.dwell_elapsed_s = 0.0
        self.hovered_label = None
        self._scan_elapsed_s = 0.0
        self._rearm_cooldown_remaining_s = 0.60
        if reach:
            self.candidate_label = None
            self._reach_release_target = previous
            self._reach_departure_s = 0.0
        if self.layout_mode in CONFIRMATION_LAYOUTS:
            self.buttons = self._rebuild_buttons()
        if accepted and req_obj is not None:
            self.active_request_id = str(req_obj["request_id"])
            self.active_request_type = str(req_obj["request_type"])
            self.active_request_status = str(req_obj["status"])
            self.active_request_timestamp = str(req_obj["timestamp_utc"])
            self.caregiver_feedback = (
                f"SENT {self.active_request_type} ({self.active_request_id} @ {self.active_request_timestamp}) — awaiting caregiver."
            )
            self._record_history(self.active_request_type, kind="quick_tile", status=self.active_request_status)
            self._speak_request(label, event_id=self.active_request_id)
        elif reason in ("duplicate_active_request", "duplicate_request_id"):
            self.caregiver_feedback = f"Duplicate prevented: '{label}' is already pending."
        elif reason == "dashboard_disconnected":
            if self._offline_request_queue:
                self.caregiver_feedback = (
                    f"DISCONNECTED — OFFLINE QUEUED ({len(self._offline_request_queue)}): '{label}' will sync on reconnect."
                )
            else:
                self.caregiver_feedback = f"DISCONNECTED: Unable to send '{label}' to caregiver dashboard."
        else:
            self.caregiver_feedback = f"Request notice ({reason}) for '{label}'."

    def step_cursor(
        self,
        cursor_xy: Optional[Tuple[float, float]],
        *,
        tracking_state: str,
        dt_s: float,
        is_diagnostic_mouse: bool = False,
        confidence: float = 1.0,
    ) -> None:
        """Advance dwell state safely with Rest Eyes pause, experimental grid9 guard, hysteresis & tracking-loss reset."""
        if (not is_diagnostic_mouse) and self.rest_eyes_mode:
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return
        if (not is_diagnostic_mouse) and self.layout_mode == "grid9" and (not self.experimental_grid9_calibrated):
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return
        if (not is_diagnostic_mouse) and (not self.allow_gaze_selection):
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            return
        if tracking_state == "BLINK_HOLD":
            # Natural blink pauses dwell progression without triggering or wiping progress.
            return
        if tracking_state == "TRACKING_LOST" or cursor_xy is None:
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            self.gaze_confidence = 0.0
            self.tracking_available = False
            if self._reach_release_target is not None:
                self._reach_departure_s += min(max(0.0, float(dt_s)), 0.1)
                if self._reach_departure_s >= 0.12:
                    self._reach_release_target = None
            return
        self.tracking_available = True
        self.gaze_confidence = max(0.0, min(1.0, float(confidence)))
        if cursor_xy[0] < 0.0 or cursor_xy[0] > 1.0 or cursor_xy[1] < 0.0 or cursor_xy[1] > 1.0:
            # Looking off-screen immediately cancels active dwell accumulation
            self.hovered_label = None
            self.candidate_label = None
            self.dwell_elapsed_s = 0.0
            if self._reach_release_target is not None:
                self._reach_departure_s += min(max(0.0, float(dt_s)), 0.1)
                if self._reach_departure_s >= 0.12:
                    self._reach_release_target = None
            return

        if (not is_diagnostic_mouse) and float(confidence) < self.min_gaze_confidence:
            self.candidate_label = None
            if self.layout_mode in REACH_LAYOUTS:
                self.hovered_label = None
                self.dwell_elapsed_s = 0.0
                self._reach_departure_s = 0.0
            return

        step_dt = max(0.0, float(dt_s))
        reach = self.layout_mode in REACH_LAYOUTS
        if reach and self._reach_release_target is not None:
            if self._reach_release_target.contains(*cursor_xy, margin=self.hysteresis_margin_norm):
                self._reach_departure_s = 0.0
                return
            self._reach_departure_s += min(step_dt, 0.1)
            if self._reach_departure_s < 0.12:
                return
            self._reach_release_target = None
            return
        if reach:
            step_dt = min(step_dt, 0.25)
        if self._rearm_cooldown_remaining_s > 0.0:
            self._rearm_cooldown_remaining_s = max(0.0, self._rearm_cooldown_remaining_s - step_dt)
            if self._rearm_cooldown_remaining_s > 0.0:
                return

        hit = next((b.label for b in self.buttons if b.contains(cursor_xy[0], cursor_xy[1])), None)
        if hit is None and self.hovered_label is not None:
            # Boundary hysteresis: retain current hover if cursor drifted within hysteresis_margin_norm.
            hovered_btn = next((b for b in self.buttons if b.label == self.hovered_label), None)
            if hovered_btn is not None and hovered_btn.contains(
                cursor_xy[0], cursor_xy[1], margin=self.hysteresis_margin_norm
            ):
                hit = self.hovered_label

        # Assisted candidate highlight: nearest tile within extended proximity margin (never forces dwell)
        if reach and not is_diagnostic_mouse:
            if (self.selection_paused and not self.reach_resume_approved) or (
                hit == "Controls" and self.layout_mode == "reach3" and not self.reach_controls_approved
            ):
                self.hovered_label = self.candidate_label = None
                self.dwell_elapsed_s = 0.0
                return
        self.candidate_label = hit
        if self.candidate_label is None and self.buttons:
            best_d = 1e9
            best_lbl: Optional[str] = None
            for b in self.buttons:
                if b.contains(cursor_xy[0], cursor_xy[1], margin=0.06):
                    cx_b = 0.5 * (b.x1 + b.x2)
                    cy_b = 0.5 * (b.y1 + b.y2)
                    dist = (cursor_xy[0] - cx_b) ** 2 + (cursor_xy[1] - cy_b) ** 2
                    if dist < best_d:
                        best_d = dist
                        best_lbl = b.label
            self.candidate_label = best_lbl

        if hit is None:
            self.hovered_label = None
            self.dwell_elapsed_s = 0.0
            if (
                self.layout_mode in ("horizontal2", "paginated9", "reach_horizontal")
                and self.auto_scan_pages
                and not self.selection_paused and not self.reach_controls_open
                and self.pending_confirmation is None
            ):
                self._scan_elapsed_s += step_dt
                if self._scan_elapsed_s >= self.horizontal_scan_interval_s:
                    self.next_horizontal_page()
            return

        self._scan_elapsed_s = 0.0
        if hit != self.hovered_label:
            self.hovered_label = hit
            self._reach_fixation_xy = cursor_xy
            self.dwell_elapsed_s = 0.0
            return
        if reach and not is_diagnostic_mouse and self._reach_fixation_xy is not None and (
            math.dist(cursor_xy, self._reach_fixation_xy) > 0.12
        ):
            self._reach_fixation_xy = cursor_xy
            self.dwell_elapsed_s = 0.0
            return

        self.dwell_elapsed_s += step_dt
        if self.dwell_elapsed_s >= self.dwell_seconds:
            self.trigger_button(hit)

    def poll_caregiver_feedback(self, now_s: float, *, min_interval_s: float = 0.4) -> None:
        """Poll local store or HTTP dashboard for connection status and caregiver acknowledgements."""
        if (now_s - self._last_poll_s) < min_interval_s:
            return
        self._last_poll_s = now_s

        snap: Optional[Dict[str, Any]] = None
        if self.iot_store is not None:
            pre_snap = self.iot_store.snapshot(now_s=now_s)
            pre_seq = int(pre_snap.get("communication_mode", {}).get("rest_eyes_resume_seq", 0))
            if pre_seq > self._last_rest_resume_seq:
                self._last_rest_resume_seq = pre_seq
                if self.rest_eyes_mode or self.selection_paused:
                    self.exit_rest_eyes(trigger="non_gaze_caregiver", source="caregiver_dashboard")
            self.iot_store.update_communication_state(
                layout_mode=self.layout_mode,
                rest_eyes_mode=self.rest_eyes_mode or self.selection_paused,
                language=self.language,
                dwell_seconds=self.dwell_seconds,
            )
            snap = self.iot_store.snapshot(now_s=now_s)
        elif self.dashboard_url:
            try:
                hdrs = {"Authorization": f"Bearer {self.auth_token}"} if self.auth_token else {}
                req = Request(f"{self.dashboard_url}/api/state", headers=hdrs, method="GET")
                with urlopen(req, timeout=1.0) as resp:
                    snap = json.loads(resp.read().decode("utf-8"))
            except Exception:
                self.connection_status = "DISCONNECTED"
                return

        if snap is None:
            return

        comm_snap = snap.get("communication_mode", {})
        if isinstance(comm_snap, dict):
            r_seq = int(comm_snap.get("rest_eyes_resume_seq", 0))
            if r_seq > self._last_rest_resume_seq:
                self._last_rest_resume_seq = r_seq
                if self.rest_eyes_mode or self.selection_paused:
                    self.exit_rest_eyes(trigger="non_gaze_caregiver", source="caregiver_dashboard")

        sup_snap = snap.get("safety_supervisor", {})
        if isinstance(sup_snap, dict):
            self._remote_safety_locked = bool(sup_snap.get("mobility_locked", False))

        self.connection_status = str(snap["connection"]["status"])
        observed_session = snap.get("session", {}).get("id")
        if self._care_session_id and observed_session and observed_session != self._care_session_id:
            self._offline_request_queue.clear()
            self.latest_reply_message = None
            self._last_reply_id = (snap.get("latest_caregiver_reply") or {}).get("reply_id")
            self._last_rest_resume_seq = 0
            self.active_request_id = self.active_request_type = None
            self.active_request_status = "NONE"
        if observed_session:
            self._care_session_id = observed_session
        if (self.dashboard_url and self._offline_request_queue
                and not (self.selection_paused or self.rest_eyes_mode)):
            flushed: List[Dict[str, str]] = []
            hdrs = {"Content-Type": "application/json"}
            if self.auth_token:
                hdrs["Authorization"] = f"Bearer {self.auth_token}"
            for queued in self._offline_request_queue:
                q_req = Request(
                    f"{self.dashboard_url}/api/requests",
                    data=json.dumps(queued).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                try:
                    with urlopen(q_req, timeout=1.5) as q_resp:
                        q_body = json.loads(q_resp.read().decode("utf-8"))
                        req_d = q_body.get("request")
                        if req_d is not None:
                            self.active_request_id = str(req_d["request_id"])
                            self.active_request_type = str(req_d["request_type"])
                            self.active_request_status = str(req_d["status"])
                            self.caregiver_feedback = (
                                f"SYNCED OFFLINE '{self.active_request_type}' ({self.active_request_id})."
                            )
                        flushed.append(queued)
                except HTTPError as err:
                    with err:
                        if err.code in (400, 409):
                            flushed.append(queued)
                            continue
                    break
                except Exception:
                    break
            if flushed:
                self._offline_request_queue = [q for q in self._offline_request_queue if q not in flushed]

        latest_rep = snap.get("latest_caregiver_reply")
        spoke_reply_for_active = False
        if isinstance(latest_rep, dict) and latest_rep.get("reply_id"):
            rep_id = str(latest_rep["reply_id"])
            if rep_id != self._last_reply_id:
                self._last_reply_id = rep_id
                rep_msg = str(latest_rep.get("message", "")).strip()
                if rep_msg:
                    self.latest_reply_message = rep_msg
                    self.caregiver_feedback = f"CAREGIVER REPLY: {rep_msg}"
                    self._speak_caregiver_reply(rep_msg, event_id=rep_id)
                    if latest_rep.get("request_id") == self.active_request_id:
                        spoke_reply_for_active = True

        if self.active_request_id is not None:
            for req in snap.get("requests", []):
                if req.get("request_id") == self.active_request_id:
                    self.active_request_status = str(req.get("status", "PENDING"))
                    if self.active_request_status in ("ACKNOWLEDGED", "RESOLVED"):
                        ack_by = req.get("acknowledged_by") or "caregiver"
                        ack_ts = req.get("acknowledged_utc") or ""
                        if not self.latest_reply_message:
                            self.caregiver_feedback = (
                                f"{self.active_request_status}: {self.active_request_type} by {ack_by} @ {ack_ts}"
                            )
                        if self._last_ack_announced_id != self.active_request_id:
                            self._last_ack_announced_id = self.active_request_id
                            if not spoke_reply_for_active:
                                self._speak_caregiver_ack(
                                    self.active_request_type,
                                    event_id=f"ack_{self.active_request_id}",
                                )
                    break


def overlay_pip_preview(
    canvas: np.ndarray,
    camera_preview: Optional[np.ndarray],
    *,
    corner: str = "bottom_right",
    pip_width: int = 220,
    pip_height: int = 165,
) -> None:
    """Overlay optional small webcam PiP onto an existing UI canvas without allocating outside bounds."""
    if camera_preview is None or camera_preview.size == 0:
        return
    h, w = canvas.shape[:2]
    pw = min(max(120, int(pip_width)), max(120, w // 4))
    ph = min(max(90, int(pip_height)), max(90, h // 4))
    px = (w - pw - 16) if "right" in corner else 16
    py = (h - ph - 48) if "bottom" in corner else 48
    if px <= 16 or py <= 16 or px + pw >= w or py + ph >= h:
        return
    pv = cv2.resize(camera_preview, (pw, ph), interpolation=cv2.INTER_LINEAR)
    canvas[py : py + ph, px : px + pw] = pv
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (0, 225, 255), 2)
    cv2.putText(canvas, "PiP [I]", (px + 8, py + ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 240, 255), 1, cv2.LINE_AA)


def _theme_palette(theme: str) -> Dict[str, Tuple[int, int, int]]:
    t = str(theme).strip().lower()
    if t == "light":
        return {
            "bg": (240, 244, 248),
            "card": (255, 255, 255),
            "card_hover": (212, 236, 255),
            "card_cand": (235, 246, 255),
            "emerg": (215, 224, 252),
            "emerg_hover": (175, 194, 252),
            "cancel": (222, 226, 232),
            "cancel_hover": (198, 204, 214),
            "pending": (185, 242, 205),
            "border": (55, 85, 125),
            "border_hover": (0, 125, 215),
            "border_cand": (195, 130, 0),
            "border_emerg": (25, 35, 195),
            "border_pending": (20, 145, 60),
            "fg": (18, 24, 34),
            "sub_fg": (35, 68, 115),
            "hud_bg": (225, 232, 240),
            "hud_fg": (20, 28, 38),
            "ack_fg": (18, 125, 50),
            "pending_fg": (125, 80, 0),
        }
    if t == "high_contrast":
        return {
            "bg": (0, 0, 0),
            "card": (10, 14, 20),
            "card_hover": (0, 105, 175),
            "card_cand": (18, 36, 58),
            "emerg": (10, 16, 145),
            "emerg_hover": (20, 32, 205),
            "cancel": (38, 38, 44),
            "cancel_hover": (85, 85, 98),
            "pending": (15, 120, 52),
            "border": (255, 255, 0),
            "border_hover": (0, 255, 255),
            "border_cand": (0, 195, 255),
            "border_emerg": (255, 255, 255),
            "border_pending": (110, 255, 165),
            "fg": (255, 255, 255),
            "sub_fg": (225, 245, 180),
            "hud_bg": (0, 0, 0),
            "hud_fg": (245, 245, 245),
            "ack_fg": (115, 255, 155),
            "pending_fg": (255, 245, 130),
        }
    return {
        "bg": bgr(brand.GRAPHITE),
        "card": bgr(brand.SURFACE),
        "card_hover": bgr(brand.SELECTED),
        "card_cand": bgr(brand.ELEVATED),
        "emerg": bgr(brand.DANGER_SURFACE),
        "emerg_hover": bgr("#602D3B"),
        "cancel": bgr(brand.ELEVATED),
        "cancel_hover": bgr(brand.SELECTED),
        "pending": bgr(brand.SUCCESS_SURFACE),
        "border": bgr(brand.CONTROL_LINE),
        "border_hover": bgr(brand.LIME),
        "border_cand": bgr(brand.PURPLE_LIGHT),
        "border_emerg": bgr(brand.DANGER),
        "border_pending": bgr(brand.LIME),
        "fg": bgr(brand.TEXT),
        "sub_fg": bgr(brand.MUTED),
        "hud_bg": bgr(brand.BLACK),
        "hud_fg": bgr(brand.TEXT),
        "ack_fg": bgr(brand.SUCCESS),
        "pending_fg": bgr(brand.WARNING),
    }


_STATIC_UI_CACHE: Dict[Tuple[Any, ...], np.ndarray] = {}
_STATIC_UI_CACHE_MAX = 6


def _rounded_panel(
    canvas: np.ndarray,
    bounds: Tuple[int, int, int, int],
    fill: Tuple[int, int, int],
    *,
    border: Optional[Tuple[int, int, int]] = None,
    radius: int = 16,
    thickness: int = 1,
) -> None:
    """Draw a smooth, clipped rounded panel using OpenCV primitives."""
    x1, y1, x2, y2 = bounds
    h, w = canvas.shape[:2]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if r < 2:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1, cv2.LINE_AA)
        if border is not None:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border, thickness, cv2.LINE_AA)
        return
    points = []
    for cx, cy, start in ((x2 - r, y1 + r, -90), (x2 - r, y2 - r, 0),
                          (x1 + r, y2 - r, 90), (x1 + r, y1 + r, 180)):
        for step in range(7):
            angle = math.radians(start + step * 15)
            points.append((round(cx + r * math.cos(angle)), round(cy + r * math.sin(angle))))
    polygon = np.asarray(points, dtype=np.int32)
    cv2.fillPoly(canvas, [polygon], fill, lineType=cv2.LINE_AA)
    if border is not None:
        cv2.polylines(canvas, [polygon], True, border, max(1, thickness), cv2.LINE_AA)


def _draw_patient_button(
    canvas: np.ndarray,
    btn: PatientButton,
    ctrl: PatientCommunicationController,
    xform: DisplayViewportTransform,
    pal: Dict[str, Tuple[int, int, int]],
    *,
    width: int,
    is_focus: bool,
    is_hover: bool,
    is_cand: bool,
    is_pending: bool,
    dwell_frac: float,
) -> None:
    x1, y1, x2, y2 = xform.norm_rect_to_canvas_px(btn.x1, btn.y1, btn.x2, btn.y2)
    bw_px = max(20, x2 - x1)
    bh_px = max(20, y2 - y1)

    if is_pending:
        bg, border = pal["pending"], pal["border_pending"]
    elif btn.is_emergency:
        bg = pal["emerg_hover"] if is_hover else pal["emerg"]
        border = pal["border_hover"] if is_hover else (pal["border_cand"] if is_cand else pal["border_emerg"])
    elif btn.is_cancel:
        bg = pal["cancel_hover"] if is_hover else pal["cancel"]
        border = pal["border_hover"] if is_hover else (pal["border_cand"] if is_cand else pal["border"])
    else:
        bg = pal["card_hover"] if is_hover else (pal["card_cand"] if is_cand else pal["card"])
        border = pal["border_hover"] if is_hover else (pal["border_cand"] if is_cand else pal["border"])

    reach_card = ctrl.layout_mode in REACH_LAYOUTS
    if reach_card:
        radius = min(22, bw_px // 10, bh_px // 8)
        shadow = bgr("#09090D")
        _rounded_panel(canvas, (x1 + 2, y1 + 4, x2 + 2, y2 + 4), shadow, radius=radius)
        _rounded_panel(
            canvas, (x1, y1, x2, y2), bg, border=border,
            radius=radius, thickness=4 if (is_hover or is_pending) else (3 if is_cand else 2),
        )
        accent = (
            bgr(brand.LIME) if is_hover or is_pending else
            bgr(brand.PURPLE_LIGHT) if is_cand else
            bgr("#F1B84B") if btn.label in ("Food", "Medicine") else
            bgr("#55C8F2") if btn.label == "Water" else
            bgr("#77A9FF") if btn.label in ("Washroom", "Toilet") else
            bgr("#BA91FF") if btn.label in ("Next", "Next Page", "Home") else
            bgr("#79D9B0") if btn.label in ("Yes", "Family") else
            border
        )
        if accent is not None:
            bar_x = x1 + max(7, radius // 2)
            cv2.line(canvas, (bar_x, y1 + radius), (bar_x, y2 - radius), accent, 5, cv2.LINE_AA)
            cv2.circle(canvas, (bar_x, y1 + radius), 2, accent, -1, cv2.LINE_AA)
            cv2.circle(canvas, (bar_x, y2 - radius), 2, accent, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bg, -1)
        cv2.rectangle(
            canvas, (x1, y1), (x2, y2), border,
            4 if (is_hover or is_pending) else (3 if is_cand else 2),
        )

    asset_key = resolve_asset_key(btn.label, request_type=btn.request_type) if ctrl.ui_page != "keyboard" else None
    icon_drawn = False
    if asset_key is not None and bh_px >= 90 and bw_px >= 100:
        if reach_card and bh_px < 130:
            icon_sz = max(34, min(int(bw_px * 0.20), int(bh_px * 0.42), 56))
        else:
            icon_sz = max(40, min(int(bw_px * 0.28), int(bh_px * (0.42 if is_focus else 0.38)), 176))
        icon_bgra = load_cached_pictogram_bgra(asset_key, icon_sz)
        if icon_bgra is not None:
            if reach_card and bh_px < 130:
                ix = x1 + 18
                iy = y1 + (bh_px - icon_sz) // 2
            else:
                ix = x1 + (bw_px - icon_sz) // 2
                iy = y1 + max(16, int(bh_px * (0.11 if is_focus else 0.10)))
            composite_bgra(canvas, icon_bgra, (ix, iy))
            icon_drawn = True

    shown_text = ctrl.display_label(btn.label)
    disp_label = f"CONFIRM: {shown_text}" if (ctrl.pending_confirmation == btn.label) else shown_text
    compact_reach_card = reach_card and bh_px < 130
    if compact_reach_card:
        base_scale = max(0.38, min(0.56, width / 1600.0))
    elif is_focus:
        base_scale = max(0.85, min(1.85, (width / 820.0) * (0.95 if ctrl.layout_mode == "horizontal2" else 0.88)))
    else:
        base_scale = max(0.58, min(1.02, width / 1350.0)) * (0.85 if ctrl.ui_page == "keyboard" else 1.0)
    font_scale = max(0.55, min(2.0, base_scale * ctrl.font_scale))
    compact = bh_px < (130 if reach_card else 90)
    if compact:
        font_scale = min(font_scale, .7)
    text_weight = 3 if is_focus and not compact else 2
    disp_label = _fit_text_to_width(disp_label, bw_px - 20, font_scale=font_scale, thickness=text_weight)
    (tw, th), _ = cv2.getTextSize(disp_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_weight)
    if compact_reach_card and icon_drawn:
        text_left = x1 + 18 + icon_sz + 18
        text_width = max(20, x2 - text_left - 10)
        tx = text_left + max(4, (text_width - tw) // 2)
        ty = y1 + int(bh_px * 0.52) + th // 2
    else:
        tx = x1 + max(8, (bw_px - tw) // 2)
        ty = (
            y1 + int(bh_px * (0.69 if is_focus else 0.67)) + th // 2
            if icon_drawn
            else y1 + (bh_px + th) // 2 - (16 if is_focus and not compact else 0)
        )
    cv2.putText(canvas, disp_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, pal["fg"], text_weight, cv2.LINE_AA)

    dev_key = ctrl.pending_confirmation if (btn.request_type == "__CONFIRM_PENDING__" and ctrl.pending_confirmation) else btn.label
    dev_txt = PATIENT_LABEL_DEVANAGARI.get(dev_key, "")
    sub_lbl = FOCUS4_BILINGUAL_SUB.get(btn.label, "")
    if not sub_lbl and btn.request_type == "__CONFIRM_PENDING__" and ctrl.pending_confirmation:
        sub_lbl = f"Send {ctrl.pending_confirmation} / Bhejein"
    if (is_focus or icon_drawn) and (not compact or reach_card):
        dev_strip = render_cached_hindi_strip(dev_txt, max(20, int(round(28 * font_scale))), pal["sub_fg"]) if dev_txt else None
        if dev_strip is not None:
            if compact_reach_card and icon_drawn:
                sx = text_left + max(4, (text_width - dev_strip.shape[1]) // 2)
                sy = min(y2 - dev_strip.shape[0] - 8, ty + 5)
            else:
                sx = x1 + max(8, (bw_px - dev_strip.shape[1]) // 2)
                sy = min(y2 - dev_strip.shape[0] - 24, ty + 10)
            composite_bgra(canvas, dev_strip, (sx, sy))
        elif sub_lbl:
            sub_scale = max(0.30, font_scale * 0.60) if compact_reach_card else max(0.52, font_scale * 0.48)
            (sw, sh), _ = cv2.getTextSize(sub_lbl, cv2.FONT_HERSHEY_SIMPLEX, sub_scale, 1)
            if compact_reach_card and icon_drawn:
                sub_x = text_left + max(4, (text_width - sw) // 2)
                sub_y = min(y2 - 8, ty + sh + 9)
            else:
                sub_x = x1 + max(8, (bw_px - sw) // 2)
                sub_y = min(y2 - 26, ty + sh + 18)
            cv2.putText(canvas, sub_lbl, (sub_x, sub_y), cv2.FONT_HERSHEY_SIMPLEX, sub_scale, pal["sub_fg"], 1 if compact_reach_card else 2, cv2.LINE_AA)

    if btn.index < 9 and ctrl.ui_page != "keyboard" and not compact:
        if reach_card:
            badge = (x1 + 16, y1 + 13, x1 + 56, y1 + 43)
            _rounded_panel(canvas, badge, bgr("#292632"), radius=12)
            cv2.putText(canvas, f"[{btn.index + 1}]", (x1 + 22, y1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.43, pal["sub_fg"], 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, f"[{btn.index + 1}]", (x1 + 14, y1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58 if is_focus else 0.52, pal["sub_fg"], 1, cv2.LINE_AA)

    if is_cand:
        if reach_card:
            tag = "READY"
            tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]
            bx = x2 - tw - 34
            _rounded_panel(canvas, (bx, y1 + 14, x2 - 14, y1 + 40), bgr("#30263D"), radius=10)
            cv2.circle(canvas, (bx + 11, y1 + 27), 3, pal["border_cand"], -1, cv2.LINE_AA)
            cv2.putText(canvas, tag, (bx + 20, y1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, pal["border_cand"], 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "CANDIDATE", (max(x1 + 10, x2 - 110), y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, pal["border_cand"], 1, cv2.LINE_AA)
    if is_hover and dwell_frac > 0.0:
        bar_w = int(round((bw_px - (24 if reach_card else 16)) * dwell_frac))
        if reach_card:
            _rounded_panel(canvas, (x1 + 12, y2 - 14, x2 - 12, y2 - 7), bgr("#34343D"), radius=4)
            _rounded_panel(canvas, (x1 + 12, y2 - 14, x1 + 12 + max(5, bar_w), y2 - 7), pal["border_hover"], radius=4)
        else:
            cv2.rectangle(canvas, (x1 + 8, y2 - 11), (x2 - 8, y2 - 5), pal["hud_bg"], -1)
            cv2.rectangle(canvas, (x1 + 8, y2 - 11), (x1 + 8 + max(4, bar_w), y2 - 5), pal["border_hover"], -1)
        pct_s = f"HOLD {int(round(dwell_frac * 100.0))}%"
        pct_scale = 0.39 if reach_card else 0.49
        pct_y = y2 - 20 if reach_card else y2 - 17
        cv2.putText(canvas, pct_s, (x2 - 98, pct_y), cv2.FONT_HERSHEY_SIMPLEX,
                    pct_scale, pal["fg"], 1 if reach_card else 2, cv2.LINE_AA)


def render_patient_communication_screen(
    ctrl: PatientCommunicationController,
    *,
    width: int = 1200,
    height: int = 900,
    cursor_xy: Optional[Tuple[float, float]] = None,
    raw_cursor_xy: Optional[Tuple[float, float]] = None,
    tracking_state: str = "ACTIVE",
    input_mode: str = "GAZE",
    eye_state_txt: str = "OPEN",
    viewport_transform: Optional[DisplayViewportTransform] = None,
    camera_preview: Optional[np.ndarray] = None,
    show_pip: Optional[bool] = None,
    top_inset_px: int = 0,
    warning_banner_text: Optional[str] = None,
    camera_active: bool = False,
) -> np.ndarray:
    """Render ARGUS Assist UI V2 communication screen with cached pictograms, themes, raw/assisted cursor, and PiP."""
    xform = viewport_transform or DisplayViewportTransform(width, height, width, height)
    is_reach = ctrl.layout_mode in REACH_LAYOUTS
    is_focus = ctrl.layout_mode in ("focus4", "horizontal2", *REACH_LAYOUTS)
    pal = _theme_palette(ctrl.theme)
    dwell_frac = (
        min(1.0, ctrl.dwell_elapsed_s / ctrl.dwell_seconds)
        if ctrl.hovered_label is not None and ctrl.dwell_seconds > 0
        else 0.0
    )
    cand_lbl = getattr(ctrl, "candidate_label", None)

    cache_key = (
        int(width),
        int(height),
        ctrl.theme,
        ctrl.layout_mode,
        ctrl.ui_page,
        ctrl.reach_page if is_reach else -1,
        ctrl.reach_item if is_reach else -1,
        bool(ctrl.reach_controls_open),
        ctrl.reach_control_item if is_reach else -1,
        bool(ctrl.selection_paused),
        ctrl.pending_confirmation,
        round(float(ctrl.font_scale), 2),
        bool(ctrl.simple_mode),
        bool(ctrl.reach_help_approved),
        int(top_inset_px),
        ctrl.composed_sentence if ctrl.ui_page == "keyboard" else "",
        tuple((b.label, b.request_type, round(b.x1, 3), round(b.y1, 3)) for b in ctrl.buttons),
        tuple(xform.norm_rect_to_canvas_px(0.0, 0.0, 1.0, 1.0)),
    )
    base_canvas = _STATIC_UI_CACHE.get(cache_key)
    if base_canvas is None:
        base_canvas = np.full((height, width, 3), pal["bg"], dtype=np.uint8)
        if ctrl.ui_page == "keyboard" and not is_focus:
            bx1, by1, bx2, by2 = xform.norm_rect_to_canvas_px(0.035, 0.145, 0.965, 0.212)
            cv2.rectangle(base_canvas, (bx1, by1), (bx2, by2), pal["card"], -1)
            cv2.rectangle(base_canvas, (bx1, by1), (bx2, by2), pal["border_hover"], 2)
            buf_txt = ctrl.composed_sentence if ctrl.composed_sentence else "<Dwell keys to compose sentence>"
            cv2.putText(base_canvas, f"Message: {buf_txt}_"[:72], (bx1 + 14, by1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72 * ctrl.font_scale, pal["fg"], 2, cv2.LINE_AA)
        for btn in ctrl.buttons:
            if (ctrl.pending_confirmation == btn.label) or (btn.request_type == "__CONFIRM_PENDING__"):
                continue
            _draw_patient_button(
                base_canvas, btn, ctrl, xform, pal,
                width=width, is_focus=is_focus, is_hover=False, is_cand=False, is_pending=False, dwell_frac=0.0,
            )
        if len(_STATIC_UI_CACHE) >= _STATIC_UI_CACHE_MAX:
            _STATIC_UI_CACHE.pop(next(iter(_STATIC_UI_CACHE)))
        _STATIC_UI_CACHE[cache_key] = base_canvas

    canvas = base_canvas.copy()

    if is_reach:
        logo = brand.native_lockup(min(168, width // 5))
        if logo is not None:
            lh, lw = logo.shape[:2]
            canvas[8:8 + lh, 12:12 + lw] = logo
        if ctrl.selection_paused:
            title = "Selection paused  |  Space to resume"
        elif ctrl.reach_controls_open:
            title = "Selection controls"
        elif ctrl.layout_mode == "reach_horizontal":
            title = f"Communication  /  {ctrl.reach_item + 1} of {len(REACH_HORIZONTAL_ITEMS)}"
        else:
            title = f"{REACH_PAGE_TITLES[ctrl.reach_page]}  /  {ctrl.reach_page + 1} of 3"
        title_x = max(12, int(width * .23))
        ts = max(.42, min(.76, width / 1320))
        compact_header = height < 400
        title_y = max(42, int(height * (.13 if compact_header else .073)))
        cv2.putText(canvas, "ARGUS ASSIST  /  EYE CONTROL", (title_x, max(18, int(height * .032))),
                    cv2.FONT_HERSHEY_SIMPLEX, max(.34, ts * .48), pal["border_cand"], 1, cv2.LINE_AA)
        cv2.putText(canvas, _fit_text_to_width(title, int(width * .49), font_scale=ts),
                    (title_x, title_y), cv2.FONT_HERSHEY_SIMPLEX,
                    ts, pal["fg"], 2, cv2.LINE_AA)
        if not compact_header:
            progress_x = title_x
            progress_y = max(58, int(height * .095))
            progress_gap = max(5, int(width * .007))
            progress_w = max(20, int(width * .085))
            for page_index in range(3):
                segment_color = pal["border_hover"] if page_index == ctrl.reach_page else bgr("#44434D")
                _rounded_panel(
                    canvas,
                    (progress_x + page_index * (progress_w + progress_gap), progress_y,
                     progress_x + page_index * (progress_w + progress_gap) + progress_w, progress_y + 5),
                    segment_color, radius=3,
                )
        if not ctrl.reduced_motion and ctrl._rearm_cooldown_remaining_s > 0.0:
            usable = int(width * .14)
            progress = 1.0 - min(1.0, ctrl._rearm_cooldown_remaining_s / ctrl.reach_page_cooldown_s)
            if progress > 0:
                _rounded_panel(canvas, (12, int(height * .207), 12 + int(usable * progress), int(height * .207) + 5),
                               pal["border_hover"], radius=3)
        camera_text = "CAMERA ACTIVE" if camera_active else "CAMERA OFFLINE"
        camera_w = min(210, max(124, int(width * .205)))
        camera_x = max(title_x + int(width * .51), width - camera_w - 18)
        camera_y = max(12 if compact_header else 22, int(height * .035))
        camera_h = 28 if compact_header else 34
        camera_color = bgr("#18362D") if camera_active else bgr("#302B21")
        camera_accent = bgr(brand.SUCCESS) if camera_active else bgr(brand.WARNING)
        _rounded_panel(canvas, (camera_x, camera_y, min(width - 12, camera_x + camera_w), camera_y + camera_h),
                       camera_color, radius=16)
        cv2.circle(canvas, (camera_x + 15, camera_y + camera_h // 2), 4, camera_accent, -1, cv2.LINE_AA)
        cv2.putText(canvas, camera_text, (camera_x + 27, camera_y + camera_h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, max(.32, min(.43, width / 2800)), camera_accent, 1, cv2.LINE_AA)
        status_text = warning_banner_text or ctrl.latest_reply_message or (
            "Eye tracking unavailable" if tracking_state == "TRACKING_LOST" and input_mode != "MOUSE"
            else "Look away, then refocus" if ctrl._reach_release_target else ctrl.caregiver_feedback
        )
        notice_y = int(height * (.175 if compact_header else .145))
        notice_h = max(16 if compact_header else 26, int(height * .048))
        is_notice = bool(warning_banner_text) or tracking_state == "TRACKING_LOST"
        notice_fill = bgr("#382B1A") if is_notice else bgr("#202027")
        notice_accent = pal["pending_fg"] if is_notice else pal["border_cand"]
        _rounded_panel(canvas, (14, notice_y, width - 14, notice_y + notice_h), notice_fill,
                       border=bgr("#4B4140") if is_notice else bgr("#34343C"), radius=12)
        cv2.circle(canvas, (30, notice_y + notice_h // 2), 4, notice_accent, -1, cv2.LINE_AA)
        notice_scale = max(.36, min(.52, width / 2100))
        cv2.putText(canvas, _fit_text_to_width(status_text, width - 58, font_scale=notice_scale),
                    (44, notice_y + (notice_h + int(notice_scale * 28)) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, notice_scale, pal["fg"], 1, cv2.LINE_AA)

    for btn in ctrl.buttons:
        is_hover = ctrl.hovered_label == btn.label
        is_cand = (not is_hover) and (cand_lbl == btn.label)
        is_pending = (ctrl.pending_confirmation == btn.label) or (btn.request_type == "__CONFIRM_PENDING__")
        if not (is_hover or is_cand or is_pending):
            continue
        _draw_patient_button(
            canvas, btn, ctrl, xform, pal,
            width=width, is_focus=is_focus, is_hover=is_hover, is_cand=is_cand, is_pending=is_pending, dwell_frac=dwell_frac,
        )

    # Raw gaze diamond indicator (visually distinct from smoothed cursor)
    if raw_cursor_xy is not None and not is_reach:
        rx, ry = xform.norm_to_canvas_px(raw_cursor_xy[0], raw_cursor_xy[1])
        cv2.drawMarker(canvas, (rx, ry), (0, 155, 255), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)

    if cursor_xy is not None:
        cx, cy = xform.norm_to_canvas_px(cursor_xy[0], cursor_xy[1])
        c_col = pal["border_hover"] if tracking_state == "ACTIVE" else bgr(brand.WARNING)
        cv2.circle(canvas, (cx, cy), 19, c_col, 3, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 5, pal["fg"], -1, cv2.LINE_AA)
        if dwell_frac > 0.0:
            cv2.ellipse(canvas, (cx, cy), (28, 28), -90, 0, int(round(360 * dwell_frac)), pal["border_hover"], 5, cv2.LINE_AA)

    pip_enabled = bool(ctrl.show_pip) if show_pip is None else bool(show_pip)
    if pip_enabled and camera_preview is not None:
        overlay_pip_preview(canvas, camera_preview, corner="bottom_right")

    if ctrl.rest_eyes_mode:
        canvas[:] = pal["hud_bg"]
        for message, offset, scale, color in (
            ("Rest Eyes", -12, 1.05, pal["fg"]),
            ("Gaze paused. Press [Z], Space, or Caregiver Resume.", 28, 0.57, pal["hud_fg"]),
        ):
            tw = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            cv2.putText(canvas, message, ((width - tw) // 2, height // 2 + offset),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        return canvas

    if is_reach:
        footer = "[4] 4-Target Cal   [C] 16-pt Cal   [H] Horizontal   [O] Controls   [X] Reset   [Z] Pause   [D] Dwell"
        last_target_y = max((xform.norm_to_canvas_px(b.x2, b.y2)[1] for b in ctrl.buttons), default=height)
        footer_y = max(last_target_y + 2, height - max(42, int(height * .045)))
        footer_scale = max(.32, min(.44, width / 2720))
        if height - footer_y >= 32:
            _rounded_panel(canvas, (12, footer_y, width - 12, height - 8), bgr("#1B1B21"),
                           border=bgr("#34343C"), radius=12)
            footer_text_x, footer_baseline = 24, height - 19
            footer_width = width - 42
        else:
            footer_text_x, footer_baseline = 12, height - 5
            footer_width = width - 24
        cv2.putText(canvas, _fit_text_to_width(footer, footer_width, font_scale=footer_scale),
                    (footer_text_x, footer_baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    footer_scale, pal["hud_fg"], 1, cv2.LINE_AA)
        return canvas

    page = ""
    if ctrl.layout_mode in ("horizontal2", "paginated9"):
        pages = HORIZONTAL_PAGES if ctrl.layout_mode == "horizontal2" else PAGINATED9_PAGES
        page = f" | Page {ctrl.horizontal_page_index % len(pages) + 1}/{len(pages)}"
    scan = ""
    if ctrl.layout_mode == "horizontal2":
        remaining = max(0.0, ctrl.horizontal_scan_interval_s - ctrl._scan_elapsed_s)
        scan = f" | Auto-scan {remaining:.1f}s" if ctrl.auto_scan_pages else " | Scan paused"
    status = f"Assist / {ctrl.layout_mode.upper()}{page} | {input_mode} | {tracking_state} | Dwell {ctrl.dwell_seconds:.1f}s{scan}"

    warning = warning_banner_text
    if not warning and input_mode != "MOUSE" and tracking_state == "TRACKING_LOST":
        warning = "Eye tracking lost. Dwell paused. [M] Mouse"
    if not warning and ctrl.layout_mode == "grid9" and not ctrl.experimental_grid9_calibrated:
        warning = "Grid9 gaze locked. Complete 9-point calibration [C]"

    # Chrome uses the free space around calibrated targets. It never resizes their hit areas.
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.39, min(0.55, width / 1780.0))
    first_y = min((xform.norm_to_canvas_px(b.x1, b.y1)[1] for b in ctrl.buttons), default=height)
    header_end = min(first_y - 2, top_inset_px + 40)
    if header_end - top_inset_px >= 14:
        cv2.rectangle(canvas, (0, top_inset_px), (width, header_end), pal["hud_bg"], -1)
        message = warning or (status + f" | {ctrl.active_request_type or 'No request'}: {ctrl.active_request_status}" if ctrl.layout_mode == "focus4" else status)
        cv2.putText(canvas, _fit_text_to_width(message, width - 24, font_scale=scale),
                    (12, header_end - 5), font, scale,
                    pal["pending_fg"] if warning else pal["hud_fg"], 1, cv2.LINE_AA)

    shortcuts = "[L] Layout  [C] Calibrate  [M] Input  [D] Dwell  [Z] Rest Eyes  [Q] Exit"
    if page:
        shortcuts = "[N] Next  " + ("[P] Scan  " if ctrl.layout_mode == "horizontal2" else "") + shortcuts
    if ctrl.ui_page == "keyboard" or ctrl.layout_mode not in ("focus4", "horizontal2", "paginated9"):
        shortcuts = "[1-9] Select  [Enter] Confirm  [Esc] Cancel  [T] Theme  " + shortcuts
    feedback = (
        f"Care reply: {ctrl.latest_reply_message}" if ctrl.latest_reply_message
        else f"{ctrl.active_request_type or 'No request'} | {ctrl.active_request_status} | Care {ctrl.connection_status}"
    )
    foot_y = max((xform.norm_to_canvas_px(b.x2, b.y2)[1] for b in ctrl.buttons), default=height) + 2
    room = height - foot_y
    if room >= 16:
        cv2.rectangle(canvas, (0, foot_y), (width, height), pal["hud_bg"], -1)
        if room >= 37:
            cv2.putText(canvas, _fit_text_to_width(feedback, width - 24, font_scale=scale),
                        (12, foot_y + 15), font, scale, pal["ack_fg"], 1, cv2.LINE_AA)
        elif ctrl.latest_reply_message:
            shortcuts = feedback + " | " + shortcuts
        cv2.putText(canvas, _fit_text_to_width(shortcuts, width - 24, font_scale=scale),
                    (12, height - 5), font, scale, pal["hud_fg"], 1, cv2.LINE_AA)
    return canvas


def render_calibration_target_overlay(
    canvas: np.ndarray,
    *,
    label: str,
    target_xy: Tuple[float, float],
    status_msg: str,
    xform: Optional[DisplayViewportTransform] = None,
    progress_frac: Optional[float] = None,
    settling: bool = False,
    samples_collected: int = 0,
    samples_required: int = 8,
    lighting_txt: str = "OK",
    tracking_quality_txt: str = "READY",
    head_pose_txt: str = "CENTERED",
    phase_s: float = 0.0,
) -> None:
    """Fullscreen calibration wizard overlay with animated bullseye, lighting/head guidance & capture arc."""
    h, w = canvas.shape[:2]
    vp = xform or DisplayViewportTransform(w, h, w, h)
    ov = canvas.copy()
    cv2.rectangle(ov, (0, 0), (w, h), (8, 12, 18), -1)
    cv2.addWeighted(ov, 0.90, canvas, 0.10, 0.0, canvas)

    # Top guidance HUD bar
    cv2.rectangle(canvas, (0, 0), (w, 56), bgr(brand.SURFACE), -1)
    cv2.line(canvas, (0, 56), (w, 56), bgr(brand.PURPLE_LIGHT), 2)
    hud_top = _fit_text_to_width(
        f"FULLSCREEN CALIBRATION WIZARD | {label} | Face/Eye: {tracking_quality_txt} | Light: {lighting_txt} | Head: {head_pose_txt}",
        w - 32,
        font_scale=0.52,
    )
    cv2.putText(canvas, hud_top, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 245, 255), 1, cv2.LINE_AA)

    px_t, py_t = vp.norm_to_canvas_px(target_xy[0], target_xy[1])
    ring_col = bgr(brand.WARNING if settling else brand.LIME)
    pulse_r = 42
    cv2.line(canvas, (px_t - 54, py_t), (px_t + 54, py_t), (75, 95, 115), 1, cv2.LINE_AA)
    cv2.line(canvas, (px_t, py_t - 54), (px_t, py_t + 54), (75, 95, 115), 1, cv2.LINE_AA)
    cv2.circle(canvas, (px_t, py_t), pulse_r, ring_col, 2, cv2.LINE_AA)
    cv2.circle(canvas, (px_t, py_t), 34, ring_col, 3, cv2.LINE_AA)
    frac = progress_frac if progress_frac is not None else (samples_collected / float(max(1, samples_required)))
    if frac > 0.0:
        cv2.ellipse(
            canvas,
            (px_t, py_t),
            (40, 40),
            -90,
            0,
            int(round(360.0 * max(0.0, min(1.0, frac)))),
            (80, 255, 150),
            6,
            cv2.LINE_AA,
        )
    cv2.circle(canvas, (px_t, py_t), 12, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px_t, py_t), 4, (255, 255, 255), -1, cv2.LINE_AA)

    phase_tag = "SETTLE EYES..." if settling else f"CAPTURING ({samples_collected}/{samples_required})"
    cv2.putText(canvas, phase_tag, (max(16, min(w - 240, px_t - 78)), max(86, py_t - 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ring_col, 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, h - 54), (w, h), bgr(brand.SURFACE), -1)
    bot_msg = _fit_text_to_width(f"{status_msg} | [Esc] Cancel Wizard", w - 32, font_scale=0.54)
    cv2.putText(canvas, bot_msg, (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 245, 255), 1, cv2.LINE_AA)


def render_calibration_summary_overlay(
    canvas: np.ndarray,
    summary: Dict[str, Any],
) -> None:
    """Render post-calibration review panel with region errors, layout approvals & targeted recalibration actions."""
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, h), bgr(brand.GRAPHITE), -1)
    pad_x = max(24, int(w * 0.05))
    cv2.putText(canvas, "ARGUS EYE CALIBRATION SUMMARY", (pad_x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, bgr(brand.PURPLE_LIGHT), 2, cv2.LINE_AA)
    verdict = str(summary.get("verdict_title", "Calibration Reviewed"))
    verdict_col = tuple(summary.get("verdict_color", (110, 245, 155)))
    cv2.putText(canvas, _fit_text_to_width(verdict, w - 2 * pad_x, font_scale=0.68, thickness=2), (pad_x, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.68, verdict_col, 2, cv2.LINE_AA)

    lines = [
        f"RMSE (Combined / Horiz / Vert): {summary.get('rmse_norm', 0.0):.3f} / {summary.get('h_rmse', 0.0):.3f} / {summary.get('v_rmse', 0.0):.3f} (target <= 0.070)",
        f"Accuracy -> 4-Quadrant: {summary.get('quad_acc', 0.0):.0%} | Horizontal-Only: {summary.get('horiz_acc', 0.0):.0%} | Paginated-9: {summary.get('paginated9_acc', 0.0):.0%}",
        f"Approved Layouts -> PAGINATED_9: {summary.get('paginated9_ok')} | FOCUS_4: {summary.get('focus4_ok')} | HORIZONTAL_2: {summary.get('horizontal2_ok')}",
        f"Recommended Layout: {str(summary.get('recommended_layout', 'horizontal2')).upper()} | Weak Regions: {', '.join(summary.get('weak_regions', [])) or 'None'}",
        f"Reason: {summary.get('explanation', '')}",
    ]
    y = 132
    for ln in lines:
        cv2.putText(canvas, _fit_text_to_width(ln, w - 2 * pad_x, font_scale=0.52), (pad_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (225, 235, 245), 1, cv2.LINE_AA)
        y += 34

    # Draw 2x2 Quadrant Heatmap Cards
    per_reg = dict(summary.get("per_region_error") or {})
    weak_set = set(summary.get("weak_regions") or [])
    gx0, gy0 = pad_x, y + 10
    qw, qh = max(140, (w - 2 * pad_x - 24) // 2), max(72, int(h * 0.14))
    quad_layout = [("TOP_LEFT", 0, 0), ("TOP_RIGHT", 1, 0), ("BOTTOM_LEFT", 0, 1), ("BOTTOM_RIGHT", 1, 1)]
    for reg, c, r in quad_layout:
        err = float(per_reg.get(reg, 0.0))
        is_w = reg in weak_set
        bg = (25, 40, 130) if is_w else ((20, 88, 95) if err > 0.070 else (22, 95, 52))
        x1 = gx0 + c * (qw + 24)
        y1 = gy0 + r * (qh + 14)
        cv2.rectangle(canvas, (x1, y1), (x1 + qw, y1 + qh), bg, -1)
        cv2.rectangle(canvas, (x1, y1), (x1 + qw, y1 + qh), (210, 230, 245), 2)
        tag = f"{reg}: RMSE={err:.3f} {'(WEAK)' if is_w else '(OK)'}"
        cv2.putText(canvas, tag, (x1 + 14, y1 + qh // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, h - 64), (w, h), (18, 28, 44), -1)
    actions = "[Enter / Space] Apply Recommended | [T] Targeted Weak-Region Recalib | [H] Horiz-Only 3-Pt | [C] Full Recalib | [M] Mouse"
    cv2.putText(canvas, _fit_text_to_width(actions, w - 32, font_scale=0.50), (16, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 245, 195), 2, cv2.LINE_AA)

"""Lightweight, privacy-preserving patient profile management (no facial recognition)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from src.runtime.paths import resolve_project_path

DEFAULT_PATIENT_PROFILES_PATH = Path("configs/patient_profiles.json")
_SAFE_ID_RE = re.compile(r"[^a-z0-9_-]+")


@dataclass(frozen=True)
class PatientProfileSpec:
    profile_id: str
    display_name: str
    is_guest: bool = False
    dwell_seconds: float = 1.5


BUILTIN_PROFILES: Tuple[PatientProfileSpec, ...] = (
    PatientProfileSpec("p001", "Patient 1", is_guest=False, dwell_seconds=1.5),
    PatientProfileSpec("p002", "Patient 2", is_guest=False, dwell_seconds=1.5),
    PatientProfileSpec("guest", "Guest (Temporary)", is_guest=True, dwell_seconds=1.5),
)


def sanitize_profile_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(raw).strip().lower()).strip("_")
    return cleaned or "p001"


def load_patient_profiles(path: Path = DEFAULT_PATIENT_PROFILES_PATH) -> List[PatientProfileSpec]:
    resolved = resolve_project_path(path)
    profiles: Dict[str, PatientProfileSpec] = {p.profile_id: p for p in BUILTIN_PROFILES}
    if resolved.is_file():
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
            for item in data.get("profiles", []):
                pid = sanitize_profile_id(item.get("profile_id", ""))
                if not pid or pid == "guest":
                    continue
                profiles[pid] = PatientProfileSpec(
                    profile_id=pid,
                    display_name=str(item.get("display_name") or pid).strip(),
                    is_guest=False,
                    dwell_seconds=max(0.5, min(4.0, float(item.get("dwell_seconds", 1.5)))),
                )
        except Exception:
            pass
    ordered = [p for p in profiles.values() if not p.is_guest]
    ordered.sort(key=lambda p: p.profile_id)
    ordered.append(profiles["guest"])
    return ordered


def save_patient_profile(
    profile: PatientProfileSpec,
    path: Path = DEFAULT_PATIENT_PROFILES_PATH,
) -> PatientProfileSpec:
    if profile.is_guest or profile.profile_id == "guest":
        return PatientProfileSpec("guest", "Guest (Temporary)", is_guest=True, dwell_seconds=profile.dwell_seconds)
    resolved = resolve_project_path(path)
    existing = {p.profile_id: p for p in load_patient_profiles(resolved) if not p.is_guest}
    pid = sanitize_profile_id(profile.profile_id)
    saved = PatientProfileSpec(
        profile_id=pid,
        display_name=profile.display_name.strip() or pid,
        is_guest=False,
        dwell_seconds=max(0.5, min(4.0, float(profile.dwell_seconds))),
    )
    existing[pid] = saved
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {"profiles": [asdict(p) for p in sorted(existing.values(), key=lambda x: x.profile_id)]}
    resolved.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return saved


def get_patient_profile(
    profile_id: str,
    path: Path = DEFAULT_PATIENT_PROFILES_PATH,
) -> PatientProfileSpec:
    pid = sanitize_profile_id(profile_id)
    for prof in load_patient_profiles(path):
        if prof.profile_id == pid:
            return prof
    return PatientProfileSpec(pid, pid.upper(), is_guest=(pid == "guest"), dwell_seconds=1.5)

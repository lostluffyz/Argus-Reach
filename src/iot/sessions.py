"""Demo session storage, independent of the persistent care database."""

from datetime import datetime, timezone
from pathlib import Path
import re
from uuid import uuid4

_DEMO_ID = re.compile(r"demo-[a-f0-9]{32}")


def prepare_session(db_path: Path | None, mode: str) -> tuple[Path | None, str]:
    """Create a unique demo database path without touching existing care records."""
    if mode not in ("demo", "persistent"):
        raise ValueError("Unknown care session mode")
    if mode == "persistent":
        return db_path, "care-" + uuid4().hex
    session_id = "demo-" + uuid4().hex
    if db_path is None:
        return None, session_id
    folder = db_path.parent / "demo_sessions" / session_id
    folder.mkdir(parents=True, exist_ok=False)
    return folder / "care.db", session_id


def demo_archives(db_path: Path | None, active_id: str) -> list[dict[str, str]]:
    """Return completed demo metadata without opening archived patient data."""
    if db_path is None:
        return []
    root = db_path.parent.parent
    archives = []
    for item in sorted(root.glob("demo-*")):
        if item.is_symlink() or item.name == active_id or not _DEMO_ID.fullmatch(item.name):
            continue
        closed = item / "closed"
        if closed.is_file() and not closed.is_symlink() and (item / "care.db").is_file():
            ended = datetime.fromtimestamp(closed.stat().st_mtime, timezone.utc)
            archives.append({"session_id": item.name, "ended_utc": ended.isoformat()})
    return sorted(archives, key=lambda item: item["ended_utc"], reverse=True)


def clear_demo_archives(db_path: Path | None, active_id: str) -> int:
    """Move completed demo databases out of visible history, preserving their data."""
    archives = demo_archives(db_path, active_id)
    if db_path is None or not archives:
        return 0
    root = db_path.parent.parent
    cleared = root / "cleared"
    cleared.mkdir(exist_ok=True)
    if cleared.is_symlink():
        raise ValueError("Invalid archive directory")
    moved = 0
    for item in archives:
        session_id = item["session_id"]
        try:
            (root / session_id).rename(cleared / session_id)
        except FileNotFoundError:
            continue
        moved += 1
    return moved

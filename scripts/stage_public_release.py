"""Stage an explicit allowlist public GitHub release directory outside the workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PUBLIC_ROOT_FILES: tuple[str, ...] = (
    ".env.example",
    ".gitattributes",
    ".gitignore",
    "AGENTS.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "PROJECT_PROGRESS.md",
    "README.md",
    "SECURITY.md",
    "SESSION_CHECKPOINT.md",
    "THIRD_PARTY_NOTICES.md",
    "main.py",
    "requirements.txt",
    "requirements_colab.txt",
    "requirements_pi.txt",
)

PUBLIC_EXPLICIT_FILES: tuple[str, ...] = (
    ".github/workflows/ci.yml",
    "models/MODEL_MANIFEST.json",
    "exports/ARGUS_GazeNet_V4_Colab.zip",
    "models/gaze_net/v1_deployment_reports/deployment_metadata.json",
    "models/gaze_net/v1_deployment_reports/manifest_sha256.json",
)

PUBLIC_ALLOWED_TREES: tuple[str, ...] = (
    "src",
    "scripts",
    "tests",
    "configs",
    "assets/pictograms",
    "assets/brand",
    "docs",
    "notebooks",
)

# Public reports exclude binary runtime DBs and MPIIFaceGaze sample crop PNGs
PUBLIC_REPORT_SUFFIXES: tuple[str, ...] = (".md", ".json")

SKIP_FILE_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".log",
    ".tmp",
    ".pt",
    ".pth",
    ".onnx",
    ".safetensors",
    ".zip",
    ".tgz",
    ".tar",
    ".7z",
    ".rar",
    ".task",
    ".npz",
    ".pem",
    ".key",
)


def _is_clean_tree_file(p: Path) -> bool:
    parts = set(p.parts)
    if "__pycache__" in parts or ".pytest_cache" in parts or ".git" in parts:
        return False
    if p.suffix.lower() in SKIP_FILE_SUFFIXES:
        return False
    if p.name.lower().endswith((".onnx.data", ".onnx_data", ".tar.gz")):
        return False
    if p.name in (".env", "dependency-report.json") or "imports" in parts:
        return False
    return True


def collect_public_release_files(repo_root: Path = PROJECT_ROOT) -> List[Path]:
    root = Path(repo_root)
    rel_files: List[Path] = []

    for rel in PUBLIC_ROOT_FILES + PUBLIC_EXPLICIT_FILES:
        if (root / rel).is_file():
            rel_files.append(Path(rel))

    for tree_rel in PUBLIC_ALLOWED_TREES:
        tree_dir = root / tree_rel
        if tree_dir.is_dir():
            for p in sorted(tree_dir.rglob("*")):
                if p.is_file() and _is_clean_tree_file(p):
                    rel_files.append(p.relative_to(root))

    rep_dir = root / "reports"
    if rep_dir.is_dir():
        for p in sorted(rep_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in PUBLIC_REPORT_SUFFIXES:
                rel_files.append(p.relative_to(root))

    v1_rep = root / "models/gaze_net/v1_deployment_reports/reports"
    if v1_rep.is_dir():
        for p in sorted(v1_rep.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".json", ".csv"):
                rel_files.append(p.relative_to(root))

    return sorted(set(rel_files))


def compute_release_metrics(files: List[Path], repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    root = Path(repo_root)
    by_category: Dict[str, int] = {}
    file_entries: List[Dict[str, Any]] = []
    total_bytes = 0

    for rel in files:
        fp = root / rel
        sz = fp.stat().st_size
        total_bytes += sz
        top = rel.parts[0] if len(rel.parts) > 1 else "root_files"
        by_category[top] = by_category.get(top, 0) + sz
        file_entries.append(
            {
                "path": rel.as_posix(),
                "size_bytes": sz,
                "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
            }
        )

    return {
        "release_version": "v0.1.0-alpha",
        "file_count": len(file_entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "category_bytes": dict(sorted(by_category.items())),
        "category_mb": {k: round(v / (1024.0 * 1024.0), 3) for k, v in sorted(by_category.items())},
        "files": file_entries,
    }


def stage_public_release(
    out_dir: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_out: Path | None = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Staging destination exists: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    root = Path(repo_root)
    files = collect_public_release_files(root)
    for rel in files:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)

    metrics = compute_release_metrics(files, root)
    if manifest_out is not None:
        mp = Path(manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage clean public GitHub release directory from allowlist")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, default=Path("reports/P22_RELEASE_MANIFEST.json"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    rep = stage_public_release(args.out_dir, manifest_out=args.manifest_out, overwrite=bool(args.overwrite))
    print(
        json.dumps(
            {
                "staged_dir": str(args.out_dir),
                "manifest_out": str(args.manifest_out),
                "file_count": rep["file_count"],
                "total_mb": rep["total_mb"],
                "category_mb": rep["category_mb"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

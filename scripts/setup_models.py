"""Reproducible, SHA-256 verified model provisioning CLI for NRL_ARGUS.

Supports:
  - --check: Verify presence, byte size, and SHA-256 of every model in models/MODEL_MANIFEST.json.
  - --download: Download ONLY authorized open-source assets (Apache-2.0 MediaPipe .task models).
  - --export-bundle <path.tar.gz|.zip>: Package private/locally-verified runtime models cleanly for Pi transfer.
  - --from-archive <path.tar.gz|.zip> / --from-dir <dir>: Safely verify & install local model bundles.

Never downloads restricted datasets (e.g. MPIIFaceGaze) or bypasses SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Optional
import urllib.request
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MANIFEST_PATH = Path("models/MODEL_MANIFEST.json")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model_manifest(manifest_path: Optional[Path] = None, *, repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    p = Path(manifest_path) if manifest_path is not None else (repo_root / DEFAULT_MANIFEST_PATH)
    if not p.is_absolute():
        p = repo_root / p
    return json.loads(p.read_text(encoding="utf-8"))


def verify_models(
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
    include_optional: bool = True,
) -> Dict[str, Any]:
    """Verify every model defined in MODEL_MANIFEST.json against disk size & SHA-256."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    results: List[Dict[str, Any]] = []
    missing_required: List[str] = []
    invalid_hashes: List[str] = []

    for spec in manifest.get("models", []):
        is_req = bool(spec.get("required", False))
        if not include_optional and not is_req:
            continue
        rel = str(spec["relative_path"])
        target = repo_root / rel
        expected_hash = str(spec.get("sha256", "")).lower()
        expected_size = int(spec.get("size_bytes", 0))
        entry_res: Dict[str, Any] = {
            "model_id": spec["model_id"],
            "relative_path": rel,
            "required": is_req,
            "provisioning_method": spec.get("provisioning_method"),
            "license": spec.get("license"),
            "exists": target.is_file(),
            "size_ok": False,
            "hash_ok": False,
            "status": "MISSING",
        }
        if target.is_file():
            sz = target.stat().st_size
            actual_hash = compute_sha256(target)
            entry_res["actual_size_bytes"] = sz
            entry_res["actual_sha256"] = actual_hash
            entry_res["size_ok"] = (expected_size <= 0) or (sz == expected_size)
            entry_res["hash_ok"] = (not expected_hash) or (actual_hash == expected_hash)
            if entry_res["hash_ok"] and entry_res["size_ok"]:
                entry_res["status"] = "VERIFIED"
            else:
                entry_res["status"] = "HASH_MISMATCH"
                invalid_hashes.append(spec["model_id"])
        else:
            if is_req:
                missing_required.append(spec["model_id"])
            else:
                entry_res["status"] = "OPTIONAL_ABSENT"
        results.append(entry_res)

    return {
        "repo_root": str(repo_root),
        "all_required_verified": (not missing_required) and (not invalid_hashes),
        "missing_required": missing_required,
        "invalid_hashes": invalid_hashes,
        "models": results,
    }


def _safe_extract_member(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or name.startswith("~"):
        raise ValueError(f"Unsafe archive member path rejected: {name!r}")
    return p


def download_authorized_models(
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Download only officially authorized open-source assets (MediaPipe .task)."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    actions: List[Dict[str, Any]] = []
    for spec in manifest.get("models", []):
        if spec.get("provisioning_method") != "authorized_url":
            continue
        url = spec.get("download_url")
        if not url:
            continue
        rel = str(spec["relative_path"])
        dest = repo_root / rel
        expected_hash = str(spec["sha256"]).lower()
        if dest.is_file() and compute_sha256(dest) == expected_hash:
            actions.append({"model_id": spec["model_id"], "status": "ALREADY_VERIFIED", "path": rel})
            continue
        if dry_run:
            actions.append({"model_id": spec["model_id"], "status": "WOULD_DOWNLOAD", "url": url, "path": rel})
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(dest.parent), delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
        try:
            urllib.request.urlretrieve(url, tmp_path)
            got_hash = compute_sha256(tmp_path)
            if got_hash != expected_hash:
                raise ValueError(
                    f"Downloaded SHA-256 mismatch for {spec['model_id']}: expected {expected_hash}, got {got_hash}"
                )
            os.replace(tmp_path, dest)
            actions.append({"model_id": spec["model_id"], "status": "DOWNLOADED_AND_VERIFIED", "path": rel})
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return {"actions": actions}


def verify_v4_release(source: Path) -> Dict[str, Path]:
    """Verify all listed V4 files before installing any trained artifact."""
    root = Path(source).resolve()
    contents = json.loads((root / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    expected = {
        "models/argus_gazenet_v4_best.pt", "models/argus_gazenet_v4_best.onnx",
        "models/argus_gazenet_v4_best.onnx.data", "models/manifest_sha256.json",
        "source/argus_gazenet_v4.py", "source/train_colab_v4.py",
        "reports/v4_independent_test.json", "reports/v4_cpu_benchmark.json",
        "reports/preprocessing_stats.json",
    }
    if set(contents) != expected:
        raise ValueError("The V4 release manifest does not list exactly the expected release files")
    files = {}
    for relative in sorted(expected):
        candidate = root / relative
        spec = contents[relative]
        if not candidate.resolve().is_relative_to(root) or not candidate.is_file():
            raise ValueError(f"Missing or invalid V4 release path: {relative}")
        if candidate.stat().st_size != spec["size_bytes"] or compute_sha256(candidate) != spec["sha256"]:
            raise ValueError(f"V4 release integrity mismatch: {relative}")
        files[relative] = candidate
    inner = json.loads(files["models/manifest_sha256.json"].read_text(encoding="utf-8"))
    for name, digest in inner.items():
        if contents.get("models/" + name, {}).get("sha256") != digest:
            raise ValueError(f"Inconsistent V4 model manifest digest: {name}")
    return files


def install_v4_release(source: Path, *, repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Install the original verified weights only, without copying source or reports."""
    files = verify_v4_release(source)
    with tempfile.TemporaryDirectory(prefix="argus-v4-models-") as directory:
        isolated = Path(directory)
        for relative, original in files.items():
            if relative.endswith((".pt", ".onnx", ".onnx.data")):
                shutil.copyfile(original, isolated / original.name)
        return import_models_from_source(isolated, repo_root=repo_root)


def export_model_bundle(
    output_archive: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
    include_optional: bool = False,
    include_v4: bool = False,
) -> Dict[str, Any]:
    """Package locally verified models into a portable archive (.tar.gz or .zip) for private Pi transfer."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    out = Path(output_archive)
    out.parent.mkdir(parents=True, exist_ok=True)
    included: List[str] = []

    files_to_pack: List[Path] = []
    for spec in manifest.get("models", []):
        is_v4 = spec["model_id"].startswith("gazenet_v4_")
        if is_v4 and not include_v4:
            continue
        if not is_v4 and not include_optional and not bool(spec.get("required", False)):
            continue
        p = repo_root / str(spec["relative_path"])
        if is_v4 and not p.is_file():
            raise FileNotFoundError(f"V4 bundle requires the complete release: {p}")
        if p.is_file():
            if compute_sha256(p) != str(spec["sha256"]).lower():
                raise ValueError(f"Refusing to pack corrupt/mismatched model: {spec['relative_path']}")
            files_to_pack.append(Path(str(spec["relative_path"])))

    if not files_to_pack:
        raise FileNotFoundError("No verified models found locally to package.")

    manifest_rel = DEFAULT_MANIFEST_PATH
    if out.suffix == ".zip":
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if (repo_root / manifest_rel).is_file():
                zf.write(repo_root / manifest_rel, arcname=str(manifest_rel))
            for rel_p in files_to_pack:
                zf.write(repo_root / rel_p, arcname=str(rel_p))
                included.append(str(rel_p))
    else:
        with tarfile.open(out, "w:gz") as tf:
            if (repo_root / manifest_rel).is_file():
                tf.add(repo_root / manifest_rel, arcname=str(manifest_rel))
            for rel_p in files_to_pack:
                tf.add(repo_root / rel_p, arcname=str(rel_p))
                included.append(str(rel_p))

    return {
        "archive": str(out),
        "archive_size_bytes": out.stat().st_size,
        "archive_sha256": compute_sha256(out),
        "included_models": included,
    }


def import_models_from_source(
    source_path: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Import and SHA-256 verify models from a local directory or archive (.zip / .tar.gz)."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    spec_by_rel = {str(m["relative_path"]): m for m in manifest.get("models", [])}
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Model source not found: {src}")

    payloads: Dict[str, bytes] = {}

    def collect(name: str, data: bytes) -> None:
        spec = spec_by_rel[name]
        if name in payloads:
            raise ValueError(f"Duplicate model member: {name}")
        if hashlib.sha256(data).hexdigest() != str(spec["sha256"]).lower():
            raise ValueError(f"SHA-256 mismatch importing {name}")
        if spec.get("size_bytes") and len(data) != int(spec["size_bytes"]):
            raise ValueError(f"Size mismatch importing {name}")
        payloads[name] = data

    if src.is_dir():
        for name in spec_by_rel:
            candidate = src / name
            if not candidate.is_file():
                candidate = src / Path(name).name
            if candidate.is_file():
                collect(name, candidate.read_bytes())
    elif zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                name = _safe_extract_member(member.filename).as_posix()
                if name in spec_by_rel:
                    collect(name, archive.read(member))
    else:
        try:
            with tarfile.open(src, "r:*") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    name = _safe_extract_member(member.name).as_posix()
                    if name in spec_by_rel:
                        with archive.extractfile(member) as stream:
                            collect(name, stream.read())
        except tarfile.TarError as exc:
            raise ValueError(f"Unsupported or malformed archive {src}: {exc}") from exc

    for spec in spec_by_rel.values():
        group = spec.get("bundle_group")
        if group:
            members = {name for name, member in spec_by_rel.items() if member.get("bundle_group") == group}
            if members & payloads.keys() and not members <= payloads.keys():
                raise ValueError(f"Incomplete model bundle group: {group}")

    for name in payloads:
        dest = repo_root / name
        if spec_by_rel[name]["model_id"].startswith("gazenet_v4_") and dest.exists():
            if compute_sha256(dest) != spec_by_rel[name]["sha256"]:
                raise FileExistsError(f"Refusing to overwrite a different V4 artifact: {dest}")

    # Commit external weights first. An interrupted transfer cannot activate a partial ONNX model.
    for name in sorted(payloads, key=lambda member: not member.endswith(".onnx.data")):
        dest = repo_root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            stream.write(payloads[name])
        staged = Path(stream.name)
        try:
            if spec_by_rel[name]["model_id"].startswith("gazenet_v4_"):
                try:
                    os.link(staged, dest)
                except FileExistsError:
                    if compute_sha256(dest) != spec_by_rel[name]["sha256"]:
                        raise
            else:
                os.replace(staged, dest)
        finally:
            staged.unlink(missing_ok=True)
    return {"source": str(src), "imported": list(payloads)}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NRL_ARGUS SHA-256 model provisioning & verification tool")
    parser.add_argument("--check", action="store_true", help="Check installed models against MODEL_MANIFEST.json")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any required model is missing or corrupt")
    parser.add_argument("--download", action="store_true", help="Download authorized Apache-2.0 MediaPipe .task models")
    parser.add_argument("--export-bundle", type=Path, default=None, help="Create portable model transfer bundle (.tar.gz or .zip)")
    parser.add_argument("--from-archive", type=Path, default=None, help="Install & verify models from a .tar.gz/.zip archive")
    parser.add_argument("--from-v4-release", type=Path, help="Verify and install the private extracted V4 release")
    parser.add_argument("--verify-v4-release", type=Path, help="Verify the extracted V4 release without installing it")
    parser.add_argument("--include-v4", action="store_true", help="Add the complete V4 model set to a private export")
    parser.add_argument("--require-v4", action="store_true", help="Fail if any installed V4 artifact is unverified")
    parser.add_argument("--from-dir", type=Path, default=None, help="Install & verify models from a local directory")
    parser.add_argument("--include-optional", action="store_true", help="Include optional models when exporting")
    parser.add_argument("--dry-run", action="store_true", help="Preview downloads without writing files")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    out_payload: Dict[str, Any] = {}
    if args.verify_v4_release is not None:
        checked = verify_v4_release(args.verify_v4_release)
        out_payload["verified_v4_release_files"] = sorted(checked)
        if not args.json:
            print(f"Verified V4 release: {len(checked)} files")
    if args.from_v4_release is not None:
        out_payload["import_v4_release"] = install_v4_release(args.from_v4_release)
    if args.from_archive is not None:
        out_payload["import_archive"] = import_models_from_source(args.from_archive)
    if args.from_dir is not None:
        out_payload["import_dir"] = import_models_from_source(args.from_dir)
    if args.download:
        out_payload["download"] = download_authorized_models(dry_run=bool(args.dry_run))
    if args.export_bundle is not None:
        out_payload["export"] = export_model_bundle(args.export_bundle, include_optional=bool(args.include_optional), include_v4=args.include_v4)

    report = verify_models()
    out_payload["verification"] = report

    if args.json:
        print(json.dumps(out_payload, indent=2))
    else:
        print("NRL_ARGUS Model Provisioning Status:")
        for m in report["models"]:
            req_tag = "REQ" if m["required"] else "OPT"
            print(f"  [{m['status']:15s}] ({req_tag}) {m['model_id']:24s} -> {m['relative_path']}")
        if report["missing_required"]:
            print("\nNext step for missing models:")
            print("  - Open-source Apache-2.0 MediaPipe tasks: python scripts/setup_models.py --download")
            print("  - Non-commercial/private weights (argus_gazenet_best.onnx, hand_mlp_v2_selected.pt):")
            print("      On laptop: python scripts/setup_models.py --export-bundle argus_private_models.tar.gz")
            print("      On Pi/clone: python scripts/setup_models.py --from-archive argus_private_models.tar.gz")

    if args.require_v4 and any(
        m["status"] != "VERIFIED" for m in report["models"] if m["model_id"].startswith("gazenet_v4_")
    ):
        return 1
    if args.strict and not report["all_required_verified"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

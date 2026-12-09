"""Identity and tensor contract for the opt-in private GazeNet V4 release."""

from hashlib import sha256
from pathlib import Path

import numpy as np

V4_ONNX = "gazenet_v4_onnx"
V4_PYTORCH = "gazenet_v4_pytorch"
V4_BACKENDS = (V4_ONNX, V4_PYTORCH)
V4_DIR = Path("models/gaze_net/v4")
V4_STEM = "argus_gazenet_v4_best"
V4_PREPROCESSING = "argus_eye_64x96_rgb_unit_v4"
V4_FILES = {
    f"{V4_STEM}.pt": (861015, "ce882543aa2658126c1b237ed0bdfb1bad30e053b187754bca2bb8ffa3a19535"),
    f"{V4_STEM}.onnx": (285000, "073708f67a79d1e84fbd02438cf3b701c4cdf519e83d6305a120788f271abfe4"),
    f"{V4_STEM}.onnx.data": (824736, "f0404f6407a9b32f643824b4046926e3caa1a11082d0950921b886f9b66a62fc"),
}
V4_INPUTS = {"left_eye": [1, 3, 64, 96], "right_eye": [1, 3, 64, 96], "geometry": [1, 8]}


def v4_default_path(backend: str) -> Path:
    """Return the installed private checkpoint path for a V4 backend."""
    return V4_DIR / (V4_STEM + (".onnx" if backend == V4_ONNX else ".pt"))


def verify_v4_artifact(path: Path, backend: str) -> str:
    """Verify the pinned files and include external weights in ONNX calibration identity."""
    expected_name = v4_default_path(backend).name
    if path.name != expected_name:
        raise ValueError(f"V4 expects the verified release filename {expected_name}")
    names = (expected_name, expected_name + ".data") if backend == V4_ONNX else (expected_name,)
    digests = []
    for name in names:
        candidate = path.with_name(name)
        size, expected = V4_FILES[name]
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing V4 artifact {candidate}; run scripts/setup_models.py --from-v4-release")
        if candidate.stat().st_size != size:
            raise ValueError(f"V4 artifact size mismatch: {candidate}")
        with candidate.open("rb") as stream:
            from hashlib import file_digest

            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"V4 artifact SHA-256 mismatch: {candidate}")
        digests.append(digest)
    return sha256(bytes.fromhex("".join(digests))).hexdigest() if len(digests) == 2 else digests[0]


def prepare_v4_eye(rgb: np.ndarray) -> np.ndarray:
    """Cast the existing 64×96 RGB crop exactly as the V4 NPZ trainer does."""
    if rgb.shape != (64, 96, 3) or rgb.dtype != np.uint8:
        raise ValueError("V4 expects a 64×96 RGB uint8 eye crop")
    return np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])


def validate_v4_onnx_session(session) -> None:
    """Check named tensors, CPU-compatible float32 shapes and finite output."""
    inputs = {item.name: (item.shape, item.type) for item in session.get_inputs()}
    outputs = [(item.name, item.shape, item.type) for item in session.get_outputs()]
    if inputs != {name: (shape, "tensor(float)") for name, shape in V4_INPUTS.items()}:
        raise ValueError(f"Unexpected V4 ONNX input contract: {inputs}")
    if outputs != [("gaze", [1, 2], "tensor(float)")]:
        raise ValueError(f"Unexpected V4 ONNX output contract: {outputs}")
    gaze, = session.run(["gaze"], {name: np.zeros(shape, dtype=np.float32) for name, shape in V4_INPUTS.items()})
    if gaze.shape != (1, 2) or not np.isfinite(gaze).all():
        raise ValueError("V4 ONNX smoke returned an invalid gaze")

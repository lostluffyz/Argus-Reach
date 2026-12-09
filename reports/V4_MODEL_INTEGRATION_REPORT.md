# ARGUS GazeNet V4 integration

Both V4 backends are available as opt-in gaze communication experiments. V1 DS-CNN ONNX remains the default neural model in the normal launcher and production Reach profiles. Inference never supplies mobility commands. Hand V2 and the original DS-CNN files were preserved.

## Verified release and installed files

Verified **9/9** manifest entries by SHA-256 and byte count. These were the PyTorch checkpoint, ONNX graph, ONNX external data, nested model manifest, architecture source, trainer source, independent result report, CPU benchmark report and preprocessing statistics. The outer release manifest is the inventory and has no self-digest. The nested model manifest agrees with the two hashes it lists. The runtime independently pins the three executable model files against the project’s trusted digests.

| Model artifact under `models/gaze_net/v4/` | Bytes | SHA-256 |
| --- | ---: | --- |
| `argus_gazenet_v4_best.pt` | 861,015 | `ce882543aa2658126c1b237ed0bdfb1bad30e053b187754bca2bb8ffa3a19535` |
| `argus_gazenet_v4_best.onnx` | 285,000 | `073708f67a79d1e84fbd02438cf3b701c4cdf519e83d6305a120788f271abfe4` |
| `argus_gazenet_v4_best.onnx.data` | 824,736 | `f0404f6407a9b32f643824b4046926e3caa1a11082d0950921b886f9b66a62fc` |

Only those three files were installed from the private release. The original import remains unchanged. The ONNX sidecar is kept beside the unmodified graph. Both weights and source-bundle copies are excluded from staging. Code implementing the inference architecture is present in `src/gaze/gaze_net_v4.py`. It loads the verified PyTorch state dictionary with `weights_only=True`, strict parameter matching and CPU evaluation. ONNX Runtime uses the CPU provider with bounded intra-op threads and one inter-op thread.

## Preprocessing and coordinate contract

The actual training loop casts stored RGB uint8 eye crops to float32, divides by 255 and changes HWC to CHW. Applying V1’s ImageNet mean/std to V4 would change the inputs. V4 therefore uses its own scaling function after the existing, shared eye-crop extractor. Left and right are the subject’s eyes in the unmirrored image. MPIIFaceGaze eye ordering and the live MediaPipe corner mapping both put the subject’s left eye on the image-right side. Existing crop code uses the centered pair of eye corners, a width of 1.8 times corner span and a 96×64 output. The V4 network flips its right-eye tensor internally.

The eight geometry fields are head yaw, pitch and roll in radians, normalized eye-corner centroid X and Y, interocular distance normalized by image width, and normalized left and right eye widths. Runtime retains the existing MediaPipe-to-training pose conversion `(-yaw, pitch, -roll)`. The outputs are `[yaw, pitch]` in radians. The trainer’s direction vector is `[-cos(pitch) sin(yaw), -sin(pitch), -cos(pitch) cos(yaw)]`. Runtime passes the outputs through without sign swaps and uses the per-camera fitted screen calibration to map them to screen coordinates.

Actual ONNX metadata verified float32 inputs `left_eye` and `right_eye` of shape `[1, 3, 64, 96]`, `geometry` of shape `[1, 8]`, and float32 output `gaze` of shape `[1, 2]`. The PyTorch and ONNX outputs were finite and matched within approximately `2.91e-7 rad` on the shared crop fixtures. The original prepared training NPZ is outside this task, so the distributions and training run were not independently reproduced.

## Platform and calibration

- The engine, backend registry, CLI arguments, launcher, Eye Lab, integrated Assist, Care telemetry and Pi lightweight runtime recognize `gazenet_v4_onnx` and `gazenet_v4_pytorch`. Direct selection and separate hashes prevent borrowing a V1 or a different backend’s calibration.
- Live calibration keys include camera identity, negotiated resolution/format, screen geometry, backend and model digest. For V4 ONNX the model identity covers the graph **and** external tensors. Old geometry-only files are preserved. Live scoped entry points require a fresh profile when an old file lacks the camera identity.
- Existing 5-, 9-, 16- and 25-point fit grids, independent validation, horizontal-only fitting, adaptive smoothing and weak-region recalibration remain in use. Changed camera or display geometry disables selection and clears transient cursor/dwell state. Capture loss clears smoothing and blink state before recovery. No acceptance criteria were lowered.
- Focus4 and Horizontal2 consume their existing approvals. Paginated9 requires the saved layout approval. Eye Lab now also offers Paginated9. The lightweight Pi path only activates V4 dwell with a matching, independently approved **continuous Focus4** profile. Use the full Assist Pi profile for calibration and other layouts.
- Eye Lab diagnostics expose model/camera, raw angles, projected coordinates, smoothed cursor, tracking and blink state, inference latency, FPS, matching-profile RMSE and recorded X/Y validation errors when available, dwell and blocked selection. Care receives the model and operational status through the existing telemetry, without streaming raw frames or calibration records.

## Privacy and readiness

The public source tree supports provisioning without bundling private weights. The optional V4 private Pi package explicitly includes the ONNX file and sidecar. The installer’s existing Python import-version print and diagnostics’ simulator readiness call were corrected. The earlier Python 3.12 missing-`Any` annotation was fixed. Physical Raspberry Pi OS install, USB hotplug under an operator, gaze accuracy and fresh per-operator calibration remain bench work.

[Complete testing guide](../docs/V4_COMPLETE_TESTING_GUIDE.md) · [Model comparison](V4_MODEL_COMPARISON_REPORT.md) · [Regression results](V4_REGRESSION_TEST_REPORT.md)

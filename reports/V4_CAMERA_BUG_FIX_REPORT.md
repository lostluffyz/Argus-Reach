# ARGUS camera detection and recovery

## Observed failures and causes

| Failure | Evidence and correction |
| --- | --- |
| `invalid choice: 'gazenet_v4_onnx'` | The shared supported-backend tuple did not list V4. Both V4 names now share the engine and appear in Eye Lab, Assist and Pi help. |
| `VIDEOIO(V4L2:/dev/video2): can't open camera by index` | Initial physical enumeration showed only the HP camera at video0 and its metadata interface at video1. Later enumeration showed the Logitech connected and providing capture at video2. Numeric indices can change. The exact logged failure’s socket/driver state could not be reconstructed. The application now resolves locally available capture capabilities and reports missing, metadata, permission and busy states with recovery guidance. |
| `Live camera or face tracker unavailable` | Eye Lab used one message for both initialization stages. The startup result now distinguishes capture selection/open errors from a Face Landmarker task-file initialization error. Explicit failure stops the camera-dependent entry point. An unrequested camera in desktop Assist can fall back to labelled mouse input. |

## Device observations

| Node during two-camera test | Role | Observed capture |
| --- | --- | --- |
| `/dev/video0`, HP TrueVision HD | Video capture | 24/24 frames, 640×480 MJPG. The driver reported 30 FPS and the sample measured about 10 FPS under the tested conditions. |
| `/dev/video1`, HP TrueVision HD | Metadata only | Rejected before creating a stream, exit 1. |
| `/dev/video2`, Logitech C930e | Video capture | 24/24 frames by stable by-id alias, 640×480 MJPG at about 30 FPS. |
| `/dev/video3`, Logitech C930e | Metadata only | Enumerated as metadata via per-node `VIDIOC_QUERYCAP`. |
| `/dev/video63` | Absent test selection | Reported MISSING, exit 1. No alternative capture was opened. |

The launcher offers detected capture devices and an explicit Refresh button. Assist, Eye Lab, Drive, the generic simulator, multimodal diagnostics and both Pi diagnostics/runtime commands accept camera selection. Real streams use their stable by-id path when available and by-path as a secondary identity source. Terminal startup output describes the camera, path, negotiated resolution and stream state. The camera diagnostic reports both driver and measured FPS. Main and Eye Lab also show camera status in the local diagnostic workspace.

OpenCV retries a previously opened capture after consecutive read failures and a bounded delay, using the pinned device identity only. It never redirects an explicitly failing request to another webcam. A camera/format or screen change invalidates gaze selection until a matching profile or new calibration is available. Existing Drive safety interlocks remain responsible for local reset and arming. Access-denied and busy classifications use actual V4L2 error information when available. An OpenCV format/contention failure can remain ambiguous and reports both possibilities rather than claiming an exact errno.

Bounded live tests passed with the Logitech stable path in V4 ONNX Eye Lab, V4 PyTorch Eye Lab, V1 ONNX Eye Lab and V4 Assist. No images were saved. Physical disconnect/replug, intentional contention, ALSA/audio effects and Pi camera throughput still require an operator bench check.

[Complete testing guide](../docs/V4_COMPLETE_TESTING_GUIDE.md)

"""Live hand gesture recognition preview (DRY-RUN, enforced STOP)."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Any, Deque, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.devices import add_camera_arguments
from src.camera import (
    OpenCVCamera,
    CameraSource,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
    resize_preserving_aspect,
)
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hand import (
    DEFAULT_HAND_MODEL_PATH,
    HAND_CONNECTIONS,
    HandLandmarkerConfig,
    MediaPipeHandLandmarker,
)
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_SELECTED_CHECKPOINT_PATH, DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - P2.5/P2.6 Hand Recognition (DRY-RUN STOP)"


def run_recognition_preview(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    landmarker: Optional[Any] = None,
) -> int:
    import cv2

    if camera is None:
        camera = OpenCVCamera(
            camera_index=getattr(args, "camera_index", None),
            camera_device=getattr(args, "camera_device", None),
            width=args.width,
            height=args.height,
            target_fps=args.fps,
        )
    if landmarker is None:
        landmarker = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=args.landmarker_model, num_hands=1)
        )
    classifier = HandGestureClassifier(
        HandClassifierConfig(checkpoint_path=args.checkpoint)
    )
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()
    fps_window: Deque[float] = deque(maxlen=30)

    try:
        driver.send_command(controller.last_packet)
        lm_ok = landmarker.is_initialized if hasattr(landmarker, "is_initialized") and landmarker.is_initialized else landmarker.initialize()
        if not lm_ok or not camera.open():
            controller.evaluate(None, camera_ok=False, now_s=time.monotonic())
            driver.send_command(controller.last_packet)
            print("[ERROR] Camera or HandLandmarker failed to initialize.", file=sys.stderr)
            return 1

        if not classifier.initialize():
            print(
                f"[WARN] Classifier disabled safely ({classifier.last_error}); "
                "continuing in landmark + STOP-only mode."
            )

        disp_size = (args.width, args.height)
        if not getattr(args, "headless", False):
            disp_size = create_resizable_window(WINDOW_TITLE, args.width, args.height)
        disp_w, disp_h = disp_size

        frame_idx = 0
        max_frames = getattr(args, "max_frames", None)
        while max_frames is None or frame_idx < max_frames:
            frame_idx += 1
            frame = camera.read()
            now_s = time.monotonic()
            if not frame.is_valid:
                controller.evaluate(None, camera_ok=False, now_s=now_s)
                driver.send_command(controller.last_packet)
                break

            hand_res = landmarker.process_frame(frame)
            cls_out = classifier.classify(
                hand_res,
                image_width=frame.width,
                image_height=frame.height,
                now_s=now_s,
            )
            proposed = fusion.fuse(
                MultimodalInput(frame=frame, hand=cls_out.prediction, timestamp_s=now_s),
                now_s=now_s,
            )
            enforced = controller.evaluate(
                controller.last_packet if proposed.emergency_stop else None,
                camera_ok=frame.is_valid,
                now_s=now_s,
            )
            if proposed.emergency_stop:
                enforced = controller.trigger_emergency_stop(proposed.reason, now_s=now_s)
            elif enforced.command != WheelchairCommand.STOP:
                enforced = controller.trigger_emergency_stop("p2_5_preview_stop_guard", now_s=now_s)
            driver.send_command(enforced)

            fps_window.append(time.monotonic())
            overall_fps = (
                (len(fps_window) - 1) / (fps_window[-1] - fps_window[0])
                if len(fps_window) >= 2 and fps_window[-1] > fps_window[0]
                else 0.0
            )

            canvas = resize_preserving_aspect(frame.data, disp_size)
            if hand_res.valid and hand_res.hand_detected and hand_res.landmarks is not None:
                pts = [
                    (
                        max(0, min(disp_w - 1, int(round(float(x) * disp_w)))),
                        max(0, min(disp_h - 1, int(round(float(y) * disp_h)))),
                    )
                    for x, y, _ in hand_res.landmarks
                ]
                for s_idx, e_idx in HAND_CONNECTIONS:
                    cv2.line(canvas, pts[s_idx], pts[e_idx], (0, 220, 120), 3, cv2.LINE_AA)
                for px, py in pts:
                    cv2.circle(canvas, (px, py), 5, (255, 220, 0), -1, cv2.LINE_AA)

            total_infer = hand_res.inference_latency_ms + cls_out.inference_latency_ms
            top3_txt = (
                " | ".join(f"{name}:{prob:.2f}" for name, prob in cls_out.top3_probabilities)
                if cls_out.top3_probabilities
                else "N/A"
            )
            rej_txt = f" | Gate: {cls_out.rejected_reason}" if cls_out.rejected_reason else ""
            header = [
                (f"Gesture: {cls_out.stable_label.value} (raw={cls_out.raw_label.value}, margin={cls_out.top_margin:.2f}{rej_txt})", (235, 235, 235)),
                (f"Raw Top-3: {top3_txt}", (200, 235, 255)),
                (f"Handedness: {hand_res.handedness or 'N/A'} | Classifier: {'READY' if classifier.is_ready else 'DISABLED (NO CHECKPOINT)'}", (215, 235, 215)),
                (f"FPS: {overall_fps:.1f} | Total Infer: {total_infer:.2f} ms | Proposed Intent: {proposed.command.value}", (235, 235, 235)),
                (f"Actual Motor Command: {enforced.command.value} (DRY-RUN)", (0, 255, 255)),
            ]
            footer = [
                (f"Checkpoint: {args.checkpoint} | [Q / ESC] Safe Exit", (215, 215, 215)),
            ]
            draw_hud_panels(
                canvas,
                header_lines=header,
                footer_lines=footer,
                badge_text="READY" if classifier.is_ready else "NO MODEL",
                badge_color=(35, 145, 70) if classifier.is_ready else (40, 110, 180),
            )

            if not getattr(args, "headless", False):
                cv2.imshow(WINDOW_TITLE, canvas)
                if is_exit_key(cv2.waitKey(1) & 0xFF):
                    break
        return 0
    finally:
        driver.close()
        landmarker.close()
        camera.release()
        if not getattr(args, "headless", False):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    default_ckpt = (
        DEFAULT_V2_SELECTED_CHECKPOINT_PATH
        if DEFAULT_V2_SELECTED_CHECKPOINT_PATH.is_file()
        else DEFAULT_SELECTED_CHECKPOINT_PATH
    )
    parser = argparse.ArgumentParser(description="NRL_ARGUS P2.5/P2.6 live hand recognition")
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--landmarker-model", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    add_camera_arguments(parser)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_recognition_preview(parse_args()))

"""P21 live validation, integration audit, recorded Watch eval, GUI launcher, and endurance tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from scripts.run_argus import parse_args as run_argus_parse_args, run_argus
from scripts.run_argus_launcher import (
    LAUNCHER_CARDS,
    LauncherProcessManager,
    probe_launcher_readiness,
    resolve_card_argv,
)
from scripts.run_companion import parse_args as run_companion_parse_args
from scripts.run_realtime_endurance_test import run_realtime_endurance
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import (
    ASSIST_V3_REQUESTS,
    PAGINATED9_PAGES,
    PatientCommunicationController,
    SUPPORTED_UI_LAYOUTS,
)
from src.iot.protocol import LocalIoTStateStore
from src.reach.watch import WatchCueLabel, evaluate_recorded_video_watch
from src.runtime.app_state import AppMode, CentralApplicationController, StartupHealthReport
from src.runtime.pi_runtime import list_reach_profiles, load_reach_profile
from src.runtime.unified_ui import hit_test_nav_tab, render_unified_argus_frame


class P21IntegrationAndReadinessTests(unittest.TestCase):
    def test_all_nine_reach_profiles_load_and_preserve_safety_invariants(self) -> None:
        profiles = list_reach_profiles()
        self.assertGreaterEqual(len(profiles), 9)
        expected_p21 = {
            "desktop_integrated_webcam",
            "pi4_single_device",
            "pi4_distributed_chair",
            "pi4_distributed_room_watch",
            "desktop_communication_only",
            "desktop_mobility_sim",
            "desktop_watch_replay",
            "pi4_mobility_sim",
            "companion_only",
        }
        self.assertTrue(expected_p21.issubset(profiles.keys()))
        for name, prof in profiles.items():
            loaded = load_reach_profile(name)
            self.assertEqual(loaded.name, name)
            self.assertFalse(loaded.physical_motors_enabled)
        self.assertFalse(profiles["pi4_distributed_room_watch"].can_arm_mobility)
        self.assertTrue(profiles["desktop_communication_only"].communication_only_default)

    def test_paginated9_reachable_via_cycle_layout_mode_and_contains_all_9_requests(self) -> None:
        ctrl = PatientCommunicationController(layout_mode="focus4")
        # Default cycle keeps P13 4-layout behavior
        seen_default = {ctrl.cycle_layout_mode() for _ in range(4)}
        self.assertEqual(seen_default, set(SUPPORTED_UI_LAYOUTS))

        # Extended live cycle reaches paginated9 cleanly
        ctrl.set_layout_mode("focus4")
        seen_live = {ctrl.cycle_layout_mode(include_experimental=True) for _ in range(5)}
        self.assertIn("paginated9", seen_live)

        ctrl.set_layout_mode("paginated9")
        seen_reqs = set()
        for _ in range(len(PAGINATED9_PAGES)):
            labels = [b.label for b in ctrl.buttons]
            self.assertIn("Next Page", labels)
            self.assertIn("Rest Eyes", labels)
            # Nav tab band (y <= 0.07) must not overlap paginated9 tiles
            for b in ctrl.buttons:
                self.assertGreater(b.y1, 0.08)
                self.assertIsNone(hit_test_nav_tab(0.5 * (b.x1 + b.x2), b.y1))
            for lbl, req in PAGINATED9_PAGES[ctrl.horizontal_page_index]:
                self.assertIn(lbl, labels)
                seen_reqs.add(req)
            ctrl.next_horizontal_page()
        self.assertEqual(seen_reqs, set(ASSIST_V3_REQUESTS))

    def test_rest_eyes_resume_via_caregiver_http_and_local_store(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
        ui_local = PatientCommunicationController(layout_mode="paginated9", iot_store=store)
        ui_local.enter_rest_eyes(reason="patient_tile")
        self.assertTrue(ui_local.rest_eyes_mode)
        self.assertFalse(ui_local.exit_rest_eyes(trigger="gaze"))
        self.assertTrue(ui_local.rest_eyes_mode)
        store.trigger_rest_eyes_resume(source="caregiver_dashboard")
        ui_local.poll_caregiver_feedback(now_s=10.0, min_interval_s=0.0)
        self.assertFalse(ui_local.rest_eyes_mode)

        # Remote HTTP Care resume sync path
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store, enable_experimental_controls=True)
        srv.start(background=True)
        try:
            ui_http = PatientCommunicationController(layout_mode="paginated9", dashboard_url=srv.url)
            ui_http.enter_rest_eyes(reason="keyboard")
            self.assertTrue(ui_http.rest_eyes_mode)
            req = Request(
                f"{srv.url}/api/patient/resume_rest",
                data=json.dumps({"source": "caregiver_phone"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
            ui_http.poll_caregiver_feedback(now_s=20.0, min_interval_s=0.0)
            self.assertFalse(ui_http.rest_eyes_mode)
        finally:
            srv.stop()

    def test_recorded_motion_watch_backend_and_video_evaluation_pipeline(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                vid = Path(td) / "recorded_fall_clip.avi"
                ann = Path(td) / "annotations.json"
                w, h = 160, 120
                writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
                for _ in range(10):
                    fr = np.full((h, w, 3), 40, dtype=np.uint8)
                    cv2.rectangle(fr, (68, 25), (92, 70), (220, 220, 220), -1)
                    writer.write(fr)
                for i in range(8):
                    fr = np.full((h, w, 3), 40, dtype=np.uint8)
                    if i < 2:
                        cv2.rectangle(fr, (60, 50 + i * 15), (105, 85 + i * 15), (220, 220, 220), -1)
                    else:
                        cv2.rectangle(fr, (35, 84), (125, 112), (220, 220, 220), -1)
                    writer.write(fr)
                writer.release()

                ann.write_text(
                    json.dumps({"segments": [{"label": WatchCueLabel.POSSIBLE_FALL.value, "start_s": 1.0, "end_s": 1.8}]}),
                    encoding="utf-8",
                )
                res_gt = evaluate_recorded_video_watch(vid, annotations_path=ann, dashboard_url=srv.url)
                self.assertEqual(res_gt["frames_processed"], 18)
                self.assertGreaterEqual(res_gt["detected_event_count"], 1)
                self.assertEqual(res_gt["true_positives"], 1)
                self.assertEqual(res_gt["precision"], 1.0)
                self.assertEqual(res_gt["recall"], 1.0)
                self.assertTrue(res_gt["mobility_locked"])
                self.assertGreaterEqual(res_gt["care_posts_sent"], 1)

                # Care server must now reflect RECORDED origin & locked supervisor
                snap = store.snapshot()
                self.assertEqual(snap["watch_status"]["origin"], "RECORDED")
                self.assertTrue(snap["safety_supervisor"]["mobility_locked"])

                # Unannotated video must NOT fabricate precision/recall
                res_no_gt = evaluate_recorded_video_watch(vid, annotations_path=None)
                self.assertFalse(res_no_gt["ground_truth_provided"])
                self.assertIsNone(res_no_gt["precision"])
                self.assertIsNone(res_no_gt["recall"])
        finally:
            srv.stop()

    def test_ui_usability_nav_bar_tracking_loss_reply_and_rest_eyes(self) -> None:
        ui = PatientCommunicationController(layout_mode="paginated9")
        ui.latest_reply_message = "Someone is coming right now"
        ctrl = CentralApplicationController(patient_ui=ui)
        health = StartupHealthReport(
            camera_available=True,
            hand_model_available=True,
            gaze_model_available=True,
            gaze_backend="gazenet_ds_cnn_onnx",
            gaze_fallback_active=False,
            calibration_quality="FRESH_CONTINUOUS",
            calibration_advice="OK",
            dashboard_status="ACTIVE",
            safety_state="DISARMED",
            app_mode=AppMode.COMMUNICATION.value,
            communication_only=False,
            physical_motor_command="STOP",
        )
        for w, h in ((1200, 900), (800, 480)):
            img_tl = render_unified_argus_frame(ctrl, health, width=w, height=h, tracking_state="TRACKING_LOST", input_mode="GAZE")
            self.assertEqual(img_tl.shape, (h, w, 3))
            ui.enter_rest_eyes(reason="test")
            img_rest = render_unified_argus_frame(ctrl, health, width=w, height=h, tracking_state="ACTIVE", input_mode="GAZE")
            self.assertEqual(img_rest.shape, (h, w, 3))
            ui.exit_rest_eyes(trigger="non_gaze_user", source="test")

    def test_graphical_launcher_readiness_and_webcam_conflict_guard(self) -> None:
        readiness = probe_launcher_readiness()
        self.assertEqual(readiness["physical_motor_invariant"], "STOP")
        self.assertFalse(readiness["auto_arm_mobility"])
        self.assertTrue(readiness["hand_v2_ready"])
        self.assertTrue(readiness["dscnn_onnx_ready"])
        self.assertTrue({"patient", "eye_lab", "eye_lab_v4"} <= {card.card_id for card in LAUNCHER_CARDS})
        self.assertTrue(all(readiness["card_scripts_ok"].values()))
        self.assertIn("scripts/run_argus.py", " ".join(resolve_card_argv("assist")))

        class _FakeProc:
            def poll(self):
                return None

        mgr = LauncherProcessManager()
        mgr._processes["assist"] = _FakeProc()  # type: ignore[assignment]
        ok_drive, reason_drive = mgr.check_launch_allowed("drive")
        self.assertFalse(ok_drive)
        self.assertIn("Webcam in use", reason_drive)
        ok_care, reason_care = mgr.check_launch_allowed("care")
        self.assertFalse(ok_care)
        self.assertIn("Care already runs", reason_care)

    def test_realtime_endurance_bounded_smoke_and_watch_security(self) -> None:
        res = run_realtime_endurance(duration_s=4.5, sample_interval_s=2.0, tick_hz=20.0)
        self.assertEqual(res["status"], "PASSED")
        self.assertEqual(res["clock_source"], "time.monotonic()")
        self.assertGreaterEqual(res["actual_elapsed_s"], 3.9)
        self.assertEqual(res["error_count"], 0)
        self.assertEqual(res["unexpected_movement_count"], 0)
        self.assertEqual(res["physical_motor_output"], "STOP")
        self.assertGreaterEqual(res["sqlite_recovery_checks"], 1)

        # LAN auth & nested forbidden payload rejection on /api/watch
        store = LocalIoTStateStore()
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store, enable_lan=True, auth_token="super_secret_token_12345")
        srv.start(background=True)
        try:
            unauth_req = Request(
                f"{srv.url}/api/watch",
                data=json.dumps({"cue": "NONE", "confidence": 0.0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx1:
                urlopen(unauth_req, timeout=2.0)
            self.assertEqual(ctx1.exception.code, 401)
            ctx1.exception.close()

            bad_req = Request(
                f"{srv.url}/api/watch",
                data=json.dumps({"cue": "NONE", "meta": {"bgr_frame": "forbidden"}}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer super_secret_token_12345"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx2:
                urlopen(bad_req, timeout=2.0)
            self.assertEqual(ctx2.exception.code, 400)
            ctx2.exception.close()
        finally:
            srv.stop()

    def test_run_argus_reach_profile_mqtt_companion_and_cli_parsing(self) -> None:
        with patch("sys.argv", ["run_argus.py", "--reach-profile", "pi4_single_device", "--mqtt", "--companion"]):
            cli_argus = run_argus_parse_args()
        self.assertEqual(cli_argus.reach_profile, "pi4_single_device")
        self.assertTrue(cli_argus.mqtt)
        self.assertTrue(cli_argus.companion)
        with patch("sys.argv", ["run_companion.py", "--auth-token", "tok123"]):
            cli_comp = run_companion_parse_args()
        self.assertEqual(cli_comp.auth_token, "tok123")
        with tempfile.TemporaryDirectory() as td:
            ns = SimpleNamespace(
                profile="desktop",
                reach_profile="desktop_integrated_webcam",
                mode="communication",
                config=Path("configs/pi4_deployment.json"),
                communication_only=False,
                layout=None,
                theme="dark",
                pip=False,
                scan_seconds=4.5,
                no_auto_scan=False,
                full_ui=False,
                no_camera=True,
                fullscreen=False,
                window_width=1200,
                window_height=900,
                dashboard=True,
                no_dashboard=False,
                dashboard_port=0,
                lan=False,
                auth_token=None,
                prompt_auth_token=False,
                intel_demo=False,
                tls_cert=None,
                tls_key=None,
                db_path=Path(td) / "argus_p21.db",
                gaze_backend=None,
                gazenet_checkpoint=None,
                allow_geometric_fallback=False,
                threads=None,
                hand_model=Path("models/hand_v2/hand_mlp_v2_selected.pt"),
                dwell_seconds=1.5,
                calib_points=9,
                horizontal_calib=False,
                tts=False,
                companion=True,
                mqtt=True,
                mqtt_broker=None,
                mqtt_port=1883,
                mqtt_patient_id="p1",
                demo=False,
                guided_hand=False,
                headless=True,
                max_frames=3,
            )
            rc = run_argus(ns)
            self.assertEqual(rc, 0)
            self.assertEqual(ns.layout, "reach3")
            self.assertEqual(ns.gaze_backend, "gazenet_v4_onnx")
            self.assertTrue(ns.db_path.is_file())


if __name__ == "__main__":
    unittest.main()

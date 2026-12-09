"""Session, patient navigation and independent access regression coverage."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen
from src.iot.protocol import LocalIoTStateStore
from src.iot.reach_calibration import REACH_VALIDATION_TARGETS, reach_layout_approvals
from src.reach.companion import VirtualCompanionController


class ReachPatientTests(unittest.TestCase):
    @staticmethod
    def hold(ui, label, ticks=24):
        button = next(b for b in ui.buttons if b.label == label)
        xy = ((button.x1 + button.x2) / 2, (button.y1 + button.y2) / 2)
        for _ in range(ticks):
            ui.step_cursor(xy, tracking_state="ACTIVE", dt_s=.1)
        return xy

    @staticmethod
    def release(ui):
        for _ in range(8):
            ui.step_cursor((.50, .19), tracking_state="ACTIVE", dt_s=.1)

    def test_navigation_from_page_one_and_same_position_rearm(self):
        store = LocalIoTStateStore()
        ui = PatientCommunicationController(layout_mode="reach3", iot_store=store)
        self.assertEqual([b.label for b in ui.buttons], ["Food", "Water", "Washroom", "Next"])
        self.assertFalse(ui.auto_scan_pages)
        self.hold(ui, "Next")
        self.assertEqual(ui.reach_page, 0)
        ui.set_gaze_selection_allowed(True)
        xy = self.hold(ui, "Next", ticks=16)
        self.assertEqual(ui.reach_page, 1)
        for _ in range(50):
            ui.step_cursor(xy, tracking_state="ACTIVE", dt_s=.1)
        self.assertEqual(ui.reach_page, 1)
        self.release(ui)
        self.hold(ui, "Next")
        self.assertEqual(ui.reach_page, 2)
        self.release(ui)
        self.hold(ui, "Home")
        self.assertEqual(ui.reach_page, 0)
        self.assertEqual(store.snapshot()["requests"], [])

    def test_all_requests_confirmation_pause_reset_and_horizontal(self):
        for layout in ("reach3", "reach_horizontal"):
            with self.subTest(layout=layout):
                store = LocalIoTStateStore()
                ui = PatientCommunicationController(layout_mode=layout, iot_store=store)
                got = set()
                while True:
                    for button in tuple(ui.buttons):
                        if button.request_type.startswith("__"):
                            continue
                        ui.trigger_button(button.label)
                        ui.trigger_button("Cancel")
                        self.assertIsNone(ui.pending_confirmation)
                        ui.trigger_button(button.label)
                        self.assertEqual(ui.pending_confirmation, button.label)
                        ui.trigger_button(button.label)
                        got.add(button.request_type)
                    if any(b.label == "Home" for b in ui.buttons):
                        break
                    ui.trigger_button("Next")
                self.assertEqual(len(got), 9)
                self.assertEqual({r["canonical_type"] for r in store.snapshot()["requests"]}, got)
                ui.trigger_button("Family")
                seq = ui.tracking_reset_seq
                ui.reset_eyes()
                self.assertEqual(ui.tracking_reset_seq, seq + 1)
                self.assertIsNone(ui.pending_confirmation)
                ui.set_selection_paused(True)
                ui.set_gaze_selection_allowed(True)
                self.hold(ui, "Resume Selection")
                self.assertTrue(ui.selection_paused)
                ui.trigger_button("Family")
                self.assertEqual(len(store.snapshot()["requests"]), 9)
                ui.reach_resume_approved = True
                self.release(ui)
                self.hold(ui, "Resume Selection")
                self.assertFalse(ui.selection_paused)

    def test_extra_targets_cannot_override_validation_and_render(self):
        class Exact:
            def predict(self, features):
                return features

        coords = np.repeat(np.array([t[1:] for t in REACH_VALIDATION_TARGETS]), 6, axis=0)
        args = dict(horizontal=True, horizontal_wizard=False)
        self.assertFalse(reach_layout_approvals(Exact(), coords, coords, continuous=False, **args)["reach_focus4_approved"])
        approved = reach_layout_approvals(Exact(), coords, coords, continuous=True, **args)
        self.assertTrue(all(approved.values()))
        failed = coords.copy()
        failed[24:30] = (.55, .55)
        result = reach_layout_approvals(Exact(), failed, coords, continuous=True, **args)
        self.assertFalse(result["reach_controls_approved"])
        self.assertTrue(result["reach_focus4_approved"])
        for theme in ("dark", "light", "high_contrast"):
            ui = PatientCommunicationController(layout_mode="reach3", theme=theme, reduced_motion=True)
            for width, height in ((480, 320), (800, 480), (1200, 900)):
                frame = render_patient_communication_screen(ui, width=width, height=height)
                self.assertEqual(frame.shape, (height, width, 3))


class ReachSessionTests(unittest.TestCase):
    def test_clean_demo_archive_and_persistent_urgent(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "original.db"
            persistent = LocalIoTStateStore(db_path=path, max_requests=2)
            persistent.submit_request("Pain", now_s=10)
            for i, label in enumerate(("Food", "Water", "Yes", "Family")):
                persistent.submit_request(label, now_s=20 + i)
            assert persistent.snapshot()["urgent_requests"][0]["canonical_type"] == "Pain"
            first = LocalIoTStateStore(db_path=path, session_mode="demo")
            second = LocalIoTStateStore(db_path=path, session_mode="demo")
            self.assertNotEqual(first.session_id, second.session_id)
            self.assertFalse(second.snapshot()["requests"])
            first.seed_demo_requests()
            self.assertEqual(len(first.snapshot()["requests"]), 3)
            self.assertTrue(all(r["source"].startswith("SIMULATED") for r in first.snapshot()["requests"]))
            first.close_demo_session()
            self.assertEqual(second.demo_archive_history()[0]["session_id"], first.session_id)
            self.assertEqual(second.clear_demo_history(), 1)
            self.assertTrue((first.db_path.parent.parent / "cleared" / first.session_id / "care.db").is_file())
            reopened = LocalIoTStateStore(db_path=path, max_requests=2)
            self.assertEqual(reopened.session_id, persistent.session_id)
            self.assertEqual(reopened.snapshot()["urgent_requests"][0]["canonical_type"], "Pain")

    def test_http_refresh_reply_companion_resume_and_simulated_escalation(self):
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(layout_mode="reach3", iot_store=store)
        companion = VirtualCompanionController()
        server = CaregiverDashboardServer(port=0, store=store)
        server.start(background=True)
        self.addCleanup(server.stop)

        def api(path, data=None):
            req = Request(server.url + path, data=json.dumps(data).encode() if data is not None else None,
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=3) as response:
                return json.load(response)

        empty = api("/api/state")
        self.assertEqual(empty["counts"]["pending"], 0)
        self.assertEqual(empty["session"]["id"], api("/api/state")["session"]["id"])
        companion.sync_from_store_snapshot(empty, now_s=100)
        ui.trigger_button("Food")
        ui.trigger_button("Food")
        rid = ui.active_request_id
        for label in ("Water", "Help", "Yes", "No", "Pain"):
            store.submit_request(label, now_s=100)
        state = api("/api/state")
        self.assertEqual(len(state["recent_requests"]), 4)
        self.assertEqual({r["canonical_type"] for r in state["urgent_requests"]}, {"Help", "Pain"})
        self.assertEqual(len(store.snapshot(now_s=131)["simulated_escalation_request_ids"]), 5)
        with self.assertRaises(HTTPError) as error:
            api("/api/patient/reply", {"message": "Please wait", "session_id": "old"})
        self.assertEqual(error.exception.code, 409)
        api(f"/api/requests/{rid}/ack", {"acknowledged_by": "care"})
        api("/api/patient/reply", {"message": "Please wait", "request_id": rid, "session_id": store.session_id})
        companion.sync_from_store_snapshot(api("/api/state"), now_s=132)
        self.assertEqual(companion.current_message, "Please wait")
        ui.poll_caregiver_feedback(132)
        self.assertEqual(ui.latest_reply_message, "Please wait")
        ui.set_selection_paused(True)
        api("/api/patient/resume_rest", {"session_id": store.session_id})
        ui.poll_caregiver_feedback(133)
        self.assertFalse(ui.selection_paused)
        self.assertEqual(api("/api/state")["telemetry"]["actual_motor_command"], "STOP")

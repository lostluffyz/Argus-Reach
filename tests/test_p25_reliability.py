"""Targeted P25 regression tests for eye selection, stabilizer, launcher isolation and safety STOP."""

from pathlib import Path
import unittest

from src.gaze.discrete_four_target import DiscreteFourTargetPrediction, DiscreteTargetStabilizer, REACH3_TILE_CENTERS
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore
from src.sim.simulator import DifferentialDriveSimulator, SimulatorConfig, WheelchairCommand


class TestP25Reliability(unittest.TestCase):
    def test_blink_hold_with_none_cursor_preserves_dwell(self) -> None:
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(layout_mode="reach3", iot_store=store)
        ui.set_gaze_selection_allowed(True)
        self.assertEqual(ui.selection_state, "IDLE")

        for _ in range(6):
            ui.step_cursor(REACH3_TILE_CENTERS[0], tracking_state="ACTIVE", dt_s=0.1)
        self.assertEqual(ui.hovered_label, "Food")
        self.assertGreater(ui.dwell_elapsed_s, 0.4)
        self.assertEqual(ui.selection_state, "DWELLING")
        pre_dwell = ui.dwell_elapsed_s

        # Natural blink with cursor_xy=None must pause dwell rather than wipe it
        ui.step_cursor(None, tracking_state="BLINK_HOLD", dt_s=0.1)
        self.assertEqual(ui.hovered_label, "Food")
        self.assertAlmostEqual(ui.dwell_elapsed_s, pre_dwell, places=6)

        # Genuine tracking loss must clear dwell
        ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.1)
        self.assertIsNone(ui.hovered_label)
        self.assertEqual(ui.dwell_elapsed_s, 0.0)
        self.assertEqual(ui.selection_state, "IDLE")

    def test_discrete_stabilizer_tolerates_single_dip_and_cancels_on_sustained_ambiguity(self) -> None:
        stab = DiscreteTargetStabilizer()
        good = DiscreteFourTargetPrediction(
            target_idx=1,
            label="TOP_RIGHT",
            confidence=0.88,
            margin=0.40,
            accepted=True,
            center_xy=REACH3_TILE_CENTERS[1],
            reason="ok",
        )
        amb = DiscreteFourTargetPrediction(
            target_idx=None,
            label="NONE",
            confidence=0.35,
            margin=0.02,
            accepted=False,
            center_xy=None,
            reason="low_confidence",
        )
        self.assertIsNone(stab.update(good))
        self.assertEqual(stab.update(good), REACH3_TILE_CENTERS[1])
        # Single ambiguous frame must not drop active target
        self.assertEqual(stab.update(amb), REACH3_TILE_CENTERS[1])
        # Sustained ambiguous frames must cancel focus
        for _ in range(3):
            res = stab.update(amb)
        self.assertIsNone(res)

    def test_navigation_generates_no_notifications_and_state_machine_transitions(self) -> None:
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(layout_mode="reach3", iot_store=store)
        ui.set_gaze_selection_allowed(True)

        ui.trigger_button("Next")
        self.assertEqual(ui.reach_page, 1)
        self.assertEqual(store.snapshot()["requests"], [])

        ui.trigger_button("Medicine")
        self.assertEqual(ui.pending_confirmation, "Medicine")
        self.assertEqual(ui.selection_state, "CONFIRMING")

        ui.trigger_button("Medicine")
        self.assertIsNone(ui.pending_confirmation)
        self.assertEqual(ui.selection_state, "SENT")
        self.assertEqual(len(store.snapshot()["requests"]), 1)

        ui.set_selection_paused(True)
        self.assertEqual(ui.selection_state, "PAUSED")

    def test_launch_argus_assist_excludes_watch_and_companion_by_default(self) -> None:
        text = Path("scripts/launch_argus.sh").read_text(encoding="utf-8")
        assist_lines = [ln for ln in text.splitlines() if "scripts/run_argus.py" in ln and "reach3" in ln]
        self.assertTrue(assist_lines)
        self.assertIn("--communication-only", assist_lines[0])
        self.assertNotIn("--watch", assist_lines[0])
        self.assertNotIn("--companion", assist_lines[0])

    def test_simulator_immediate_stop_and_estop(self) -> None:
        sim = DifferentialDriveSimulator(SimulatorConfig())
        for _ in range(10):
            s = sim.step(WheelchairCommand.FORWARD, 0.05, simulated_armed=True, emergency_stop=False)
        self.assertGreater(s.linear_speed_mps, 0.0)
        s_stop = sim.step(WheelchairCommand.STOP, 0.05, simulated_armed=True, emergency_stop=False)
        self.assertEqual(s_stop.linear_speed_mps, 0.0)
        self.assertEqual(s_stop.active_command, WheelchairCommand.STOP)

    def test_reach3_look_away_releases_confirmation_overlap_and_dispatches_once(self) -> None:
        store = LocalIoTStateStore(session_mode="demo")
        ui = PatientCommunicationController(iot_store=store, layout_mode="reach3", dwell_seconds=1.0)
        ui.set_gaze_selection_allowed(True)

        # Dwell on Food (TOP_LEFT: (0.255, 0.41))
        for _ in range(12):
            ui.step_cursor((0.255, 0.41), tracking_state="ACTIVE", dt_s=0.10, confidence=0.95)
        self.assertEqual(ui.pending_confirmation, "Food")

        # Keep staring at Food -> overlap lock must block accidental auto-confirm
        for _ in range(15):
            ui.step_cursor((0.255, 0.41), tracking_state="ACTIVE", dt_s=0.10, confidence=0.95)
        self.assertEqual(ui.pending_confirmation, "Food")
        self.assertEqual(len(store.snapshot()["requests"]), 0)

        # Look away briefly (cursor_xy=None for 0.15s) -> releases overlap lock
        for _ in range(2):
            ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.08, confidence=0.0)

        # Look back at CONFIRM: Food ((0.255, 0.41)) -> dwell completes -> exactly 1 IoT request
        for _ in range(18):
            ui.step_cursor((0.255, 0.41), tracking_state="ACTIVE", dt_s=0.10, confidence=0.95)
        self.assertIsNone(ui.pending_confirmation)
        reqs = store.snapshot()["requests"]
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["request_type"], "Food")


if __name__ == "__main__":
    unittest.main()

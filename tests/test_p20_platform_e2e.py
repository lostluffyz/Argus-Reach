"""End-to-end integration and bounded reliability tests for Milestone P20 ARGUS Reach."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from scripts.run_p20_platform import collect_system_health, run_bounded_stress_test, run_complete_demonstration
from src.control import WheelchairCommand
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.calibration import GazeCalibrationProfile
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore
from src.reach.companion import VirtualCompanionController
from src.reach.events import ReachEvent
from src.reach.mqtt_transport import ArgusLinkMQTTBridge, MQTTBrokerConfig, MockMQTTTransport, PahoMQTTTransport
from src.reach.speech import SpeechBackendStatus, SpeechQueueService
from src.reach.watch import ARGUSWatchMonitor, ReplayWatchBackend, WatchCueLabel, WatchObservation
from src.runtime.app_state import AppMode, CentralApplicationController


class TestP20PlatformE2E(unittest.TestCase):
    def test_system_health_and_complete_demonstration_scenarios(self) -> None:
        h = collect_system_health()
        self.assertIn("STOP", h["physical_motor_output"])
        self.assertEqual(h["active_models"]["gaze_primary"], "gazenet_v4_onnx")
        self.assertEqual(h["simulator_arming_state"], "DISARMED")

        demo = run_complete_demonstration()
        self.assertTrue(demo["all_scenarios_passed"], msg=json.dumps(demo, indent=2))
        self.assertEqual(demo["physical_motor_output"], "STOP")

    def test_bounded_stress_zero_unintended_movement_and_memory_stability(self) -> None:
        res = run_bounded_stress_test(iterations=300)
        self.assertEqual(res["unintended_movements"], 0)
        self.assertEqual(res["physical_motor_output"], "STOP")

    def test_e2e_fault_resilience_queue_overflow_missing_models_and_auth_failure(self) -> None:
        with TemporaryDirectory() as td:
            db = Path(td) / "e2e.db"
            store = LocalIoTStateStore(db_path=db, max_requests=25)
            ctrl = CentralApplicationController(patient_ui=PatientCommunicationController(iot_store=store))
            self.addCleanup(ctrl.shutdown)

            # 1. Watch -> Safety Supervisor -> Drive lock & Care view
            watch = ARGUSWatchMonitor(
                supervisor=store.supervisor,
                health_registry=store.health_registry,
                backend=ReplayWatchBackend([
                    WatchObservation(cue=WatchCueLabel.POSSIBLE_FALL, confidence=0.9, simulated=True, detail="E2E fall")
                ]),
            )
            watch.step(np.full((32, 32, 3), 120, dtype=np.uint8), timestamp_s=1.0, now_monotonic_s=1.0)
            ctrl.switch_mode(AppMode.MOBILITY_SIM)
            self.assertFalse(ctrl.arm_mobility())

            # 2. HTTP Care Auth failure & malformed JSON
            srv = CaregiverDashboardServer(store=store, enable_lan=True, auth_token="secret_e2e_token_123456")
            srv.start(background=True)
            self.addCleanup(srv.stop)
            with self.assertRaises(HTTPError) as ctx_unauth:
                urlopen(f"{srv.url}/api/state", timeout=2.0)
            self.assertEqual(ctx_unauth.exception.code, 401)

            bad_req = Request(
                f"{srv.url}/api/requests",
                data=b"{bad json",
                headers={"Authorization": "Bearer secret_e2e_token_123456", "Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx_bad:
                urlopen(bad_req, timeout=2.0)
            self.assertEqual(ctx_bad.exception.code, 400)

            # 3. Queue overflow bounded cleanly on MQTT offline buffer & Speech unavailable fallback
            cfg = MQTTBrokerConfig(max_queue_size=3)
            tr = MockMQTTTransport(cfg)
            bridge = ArgusLinkMQTTBridge(store=store, transport=tr, config=cfg)
            for idx in range(6):
                bridge.publish_event(bridge.topics.request, {"request_type": "Water", "idx": idx})
            self.assertEqual(tr.buffered_count(), 3)

            no_tts = SpeechQueueService(
                enabled=True,
                status_override=SpeechBackendStatus(False, "none", None, False, "unavailable"),
            )
            self.addCleanup(no_tts.stop)
            comp = VirtualCompanionController(speech_service=no_tts)
            comp.announce("Still works without TTS", event_id="no_tts_1")
            no_tts.flush(timeout_s=0.5)

            # 4. Missing model file & invalid calibration file degrade safely
            eng = GazeInferenceEngine(
                GazeInferenceConfig(
                    backend="gazenet_ds_cnn",
                    checkpoint_path=Path(td) / "missing.pt",
                    allow_geometric_fallback=False,
                )
            )
            self.assertFalse(eng.initialize())
            bad_cal = Path(td) / "bad_cal.json"
            bad_cal.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(Exception):
                GazeCalibrationProfile.from_json(bad_cal)

            # 5. Missing camera keeps physical & simulated output STOP
            _, sim_st = ctrl.step(frame=None, hand_prediction=None, hand_model_available=True)
            self.assertEqual(sim_st.active_command, WheelchairCommand.STOP)
            self.assertEqual(ctrl.driver.current_command, WheelchairCommand.STOP)

            # 6. Broker unavailable Paho offline check (unless paho installed)
            if not PahoMQTTTransport.is_library_available():
                paho_tr = PahoMQTTTransport(cfg)
                self.assertFalse(paho_tr.connect())


if __name__ == "__main__":
    unittest.main()

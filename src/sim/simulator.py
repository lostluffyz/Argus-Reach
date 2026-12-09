"""2D differential-drive virtual wheelchair simulator with collision prevention."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, List, Optional, Tuple

from src.control.commands import WheelchairCommand


@dataclass(frozen=True)
class ObstacleRect:
    """Axis-aligned virtual obstacle in arena meter coordinates."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str = "obstacle"


@dataclass(frozen=True)
class SimulatorConfig:
    """Kinematic, arena, ramp, and safety parameters for the 2D virtual wheelchair."""

    arena_width_m: float = 10.0
    arena_height_m: float = 7.5
    wheelchair_radius_m: float = 0.36
    wheel_track_m: float = 0.56
    wheel_radius_m: float = 0.16
    forward_speed_mps: float = 0.75
    reverse_speed_mps: float = 0.45
    turn_rate_rps: float = 1.25
    safety_clearance_m: float = 0.05
    max_trajectory_points: int = 600
    max_accel_mps2: float = 2.0
    max_brake_mps2: float = 3.0
    angular_accel_rps2: float = 5.0
    obstacle_preset: str = "room"


@dataclass(frozen=True)
class SimulatorState:
    """Immutable snapshot of current differential-drive pose, wheels, faults, and safety flags."""

    x_m: float
    y_m: float
    theta_rad: float
    linear_speed_mps: float
    angular_speed_rps: float
    left_wheel_speed_mps: float
    right_wheel_speed_mps: float
    left_wheel_angle_rad: float
    right_wheel_angle_rad: float
    active_command: WheelchairCommand
    collision_prevented: bool
    collision_reason: Optional[str]
    emergency_stop: bool
    simulated_armed: bool
    mode: str
    trajectory: Tuple[Tuple[float, float], ...]
    simulated_only: bool = True
    obstacle_preset: str = "room"
    sensor_failure: bool = False
    comms_loss: bool = False
    camera_loss: bool = False
    battery_pct: float = 98.0
    command_latency_ms: float = 0.0
    safety_event_count: int = 0
    last_safety_event: Optional[str] = None
    distance_traveled_m: float = 0.0


def default_arena_obstacles() -> Tuple[ObstacleRect, ...]:
    """Provide a realistic indoor room layout with furniture/wall obstacles."""
    return (
        ObstacleRect(2.2, 1.5, 3.3, 2.7, "table"),
        ObstacleRect(6.3, 1.3, 7.8, 2.2, "sofa"),
        ObstacleRect(4.5, 4.7, 5.7, 6.1, "pillar"),
        ObstacleRect(7.4, 4.9, 8.8, 6.3, "desk"),
    )


def obstacles_for_preset(preset: str) -> Tuple[ObstacleRect, ...]:
    """Return predefined obstacle courses ('room', 'corridor', or 'slalom')."""
    key = str(preset).strip().lower()
    if key == "corridor":
        return (
            ObstacleRect(1.0, 2.3, 4.6, 2.8, "north_wall_a"),
            ObstacleRect(5.9, 2.3, 9.0, 2.8, "north_wall_b"),
            ObstacleRect(1.0, 4.7, 4.6, 5.2, "south_wall_a"),
            ObstacleRect(5.9, 4.7, 9.0, 5.2, "south_wall_b"),
            ObstacleRect(8.4, 2.8, 9.0, 4.7, "end_stop"),
        )
    if key == "slalom":
        return (
            ObstacleRect(2.6, 1.2, 3.3, 3.8, "gate_1"),
            ObstacleRect(4.5, 3.7, 5.2, 6.4, "gate_2"),
            ObstacleRect(6.4, 1.2, 7.1, 3.8, "gate_3"),
            ObstacleRect(8.0, 3.7, 8.7, 6.4, "gate_4"),
        )
    return default_arena_obstacles()


class DifferentialDriveSimulator:
    """2D differential-drive wheelchair kinematics and predictive collision guard."""

    def __init__(
        self,
        config: Optional[SimulatorConfig] = None,
        *,
        obstacles: Optional[Tuple[ObstacleRect, ...]] = None,
        start_x_m: float = 1.4,
        start_y_m: float = 5.6,
        start_theta_rad: float = 0.0,
    ) -> None:
        self.config = config or SimulatorConfig()
        self.obstacle_preset = self.config.obstacle_preset
        self.obstacles: Tuple[ObstacleRect, ...] = (
            obstacles if obstacles is not None else obstacles_for_preset(self.obstacle_preset)
        )
        self._start = (float(start_x_m), float(start_y_m), float(start_theta_rad))
        self.x_m = float(start_x_m)
        self.y_m = float(start_y_m)
        self.theta_rad = float(start_theta_rad)
        self.linear_speed_mps = 0.0
        self.angular_speed_rps = 0.0
        self.left_wheel_speed_mps = 0.0
        self.right_wheel_speed_mps = 0.0
        self.left_wheel_angle_rad = 0.0
        self.right_wheel_angle_rad = 0.0
        self.active_command = WheelchairCommand.STOP
        self.collision_prevented = False
        self.collision_reason: Optional[str] = None
        self.emergency_stop = False
        self.simulated_armed = False
        self.mode = "KEYBOARD"
        self.simulated_only: bool = True
        self.sensor_failure: bool = False
        self.comms_loss: bool = False
        self.camera_loss: bool = False
        self.battery_pct: float = 98.0
        self.command_latency_ms: float = 0.0
        self.distance_traveled_m: float = 0.0
        self.safety_event_history: List[str] = []
        self._trajectory: Deque[Tuple[float, float]] = deque(
            [(self.x_m, self.y_m)], maxlen=self.config.max_trajectory_points
        )

    def _log_safety_event(self, event: str) -> None:
        if not self.safety_event_history or self.safety_event_history[-1] != event:
            self.safety_event_history.append(event)
            if len(self.safety_event_history) > 100:
                self.safety_event_history = self.safety_event_history[-100:]

    def set_obstacle_preset(self, preset: str) -> str:
        """Switch arena obstacles and reset pose cleanly."""
        self.obstacle_preset = str(preset).strip().lower()
        self.obstacles = obstacles_for_preset(self.obstacle_preset)
        self.reset_pose()
        self._log_safety_event(f"preset_switched:{self.obstacle_preset}")
        return self.obstacle_preset

    def inject_fault(
        self,
        *,
        sensor_failure: Optional[bool] = None,
        comms_loss: Optional[bool] = None,
        camera_loss: Optional[bool] = None,
        latency_ms: Optional[float] = None,
        battery_pct: Optional[float] = None,
    ) -> None:
        """Inject or clear simulated fault states for safe failure verification."""
        if sensor_failure is not None:
            self.sensor_failure = bool(sensor_failure)
            if self.sensor_failure:
                self._log_safety_event("fault:sensor_failure")
        if comms_loss is not None:
            self.comms_loss = bool(comms_loss)
            if self.comms_loss:
                self._log_safety_event("fault:comms_loss")
        if camera_loss is not None:
            self.camera_loss = bool(camera_loss)
            if self.camera_loss:
                self._log_safety_event("fault:camera_loss")
        if latency_ms is not None:
            self.command_latency_ms = max(0.0, float(latency_ms))
        if battery_pct is not None:
            self.battery_pct = max(0.0, min(100.0, float(battery_pct)))

    def clear_faults(self) -> None:
        self.sensor_failure = False
        self.comms_loss = False
        self.camera_loss = False
        self.command_latency_ms = 0.0
        self._log_safety_event("faults_cleared")

    @staticmethod
    def _ramp_value(current: float, target: float, accel: float, brake: float, dt: float) -> float:
        delta = target - current
        if abs(delta) <= 1e-6:
            return target
        # Same sign & increasing magnitude -> accel; otherwise brake
        accelerating = (current * target >= 0.0) and (abs(target) > abs(current))
        rate = accel if accelerating else brake
        max_step = max(0.0, rate * dt)
        if abs(delta) <= max_step:
            return target
        return current + math.copysign(max_step, delta)

    def reset_pose(self) -> None:
        """Reset wheelchair to starting pose and clear collision/E-STOP flags."""
        self.x_m, self.y_m, self.theta_rad = self._start
        self.linear_speed_mps = 0.0
        self.angular_speed_rps = 0.0
        self.left_wheel_speed_mps = 0.0
        self.right_wheel_speed_mps = 0.0
        self.left_wheel_angle_rad = 0.0
        self.right_wheel_angle_rad = 0.0
        self.distance_traveled_m = 0.0
        self.active_command = WheelchairCommand.STOP
        self.collision_prevented = False
        self.collision_reason = None
        self.emergency_stop = False
        self.simulated_armed = False
        self._trajectory.clear()
        self._trajectory.append((self.x_m, self.y_m))

    def _command_velocities(self, cmd: WheelchairCommand) -> Tuple[float, float]:
        if cmd == WheelchairCommand.FORWARD:
            return self.config.forward_speed_mps, 0.0
        if cmd == WheelchairCommand.BACKWARD:
            return -self.config.reverse_speed_mps, 0.0
        if cmd == WheelchairCommand.LEFT:
            # Screen-friendly counterclockwise turn in standard 2D coordinates (y down -> -turn)
            return 0.0, -self.config.turn_rate_rps
        if cmd == WheelchairCommand.RIGHT:
            return 0.0, self.config.turn_rate_rps
        return 0.0, 0.0

    def check_collision(self, x_m: float, y_m: float) -> Optional[str]:
        """Return obstacle/wall label if wheelchair circle + clearance intersects anything."""
        margin = self.config.wheelchair_radius_m + self.config.safety_clearance_m
        if x_m < margin or x_m > (self.config.arena_width_m - margin):
            return "arena_wall_x"
        if y_m < margin or y_m > (self.config.arena_height_m - margin):
            return "arena_wall_y"
        for obs in self.obstacles:
            closest_x = max(obs.x_min, min(x_m, obs.x_max))
            closest_y = max(obs.y_min, min(y_m, obs.y_max))
            dx = x_m - closest_x
            dy = y_m - closest_y
            if (dx * dx + dy * dy) < (margin * margin):
                return f"obstacle:{obs.label}"
        return None

    def step(
        self,
        command: WheelchairCommand,
        dt_s: float,
        *,
        simulated_armed: bool,
        emergency_stop: bool,
        mode: str = "KEYBOARD",
    ) -> SimulatorState:
        """Advance differential-drive kinematics safely with predictive collision prevention."""
        dt = max(0.0, min(float(dt_s), 0.25))
        self.mode = mode
        self.simulated_armed = bool(simulated_armed)
        self.emergency_stop = bool(emergency_stop)

        fault_active = self.sensor_failure or self.comms_loss or self.camera_loss or self.battery_pct <= 2.0
        if self.emergency_stop or not self.simulated_armed or fault_active or command == WheelchairCommand.STOP:
            if self.emergency_stop:
                self._log_safety_event("estop_engaged")
            elif fault_active:
                self._log_safety_event("fault_safe_stop")
            self.linear_speed_mps = 0.0
            self.angular_speed_rps = 0.0
            self.left_wheel_speed_mps = 0.0
            self.right_wheel_speed_mps = 0.0
            self.active_command = WheelchairCommand.STOP
            if command == WheelchairCommand.STOP or self.emergency_stop or not self.simulated_armed or fault_active:
                self.collision_prevented = False
                self.collision_reason = None
            return self.snapshot()

        target_v, target_omega = self._command_velocities(command)
        v = self._ramp_value(
            self.linear_speed_mps, target_v, self.config.max_accel_mps2, self.config.max_brake_mps2, dt
        )
        omega = self._ramp_value(
            self.angular_speed_rps, target_omega, self.config.angular_accel_rps2, self.config.angular_accel_rps2 * 1.5, dt
        )
        new_theta = (self.theta_rad + omega * dt) % (2.0 * math.pi)
        new_x = self.x_m + v * math.cos(self.theta_rad) * dt
        new_y = self.y_m + v * math.sin(self.theta_rad) * dt

        collision = self.check_collision(new_x, new_y) if abs(v) > 1e-6 else None
        if collision is not None:
            self.collision_prevented = True
            self.collision_reason = collision
            self._log_safety_event(f"collision_prevented:{collision}")
            self.linear_speed_mps = 0.0
            self.angular_speed_rps = 0.0
            self.left_wheel_speed_mps = 0.0
            self.right_wheel_speed_mps = 0.0
            self.active_command = WheelchairCommand.STOP
            return self.snapshot()

        self.battery_pct = max(0.0, self.battery_pct - 0.01 * dt * (abs(v) + 0.3 * abs(omega)))
        self.collision_prevented = False
        self.collision_reason = None
        step_dist = math.hypot(new_x - self.x_m, new_y - self.y_m)
        self.distance_traveled_m += step_dist
        self.x_m = new_x
        self.y_m = new_y
        self.theta_rad = new_theta
        self.linear_speed_mps = v
        self.angular_speed_rps = omega
        self.active_command = command

        half_track = 0.5 * self.config.wheel_track_m
        self.left_wheel_speed_mps = v - omega * half_track
        self.right_wheel_speed_mps = v + omega * half_track
        self.left_wheel_angle_rad = (
            self.left_wheel_angle_rad + (self.left_wheel_speed_mps / self.config.wheel_radius_m) * dt
        ) % (2.0 * math.pi)
        self.right_wheel_angle_rad = (
            self.right_wheel_angle_rad + (self.right_wheel_speed_mps / self.config.wheel_radius_m) * dt
        ) % (2.0 * math.pi)

        last_x, last_y = self._trajectory[-1]
        if math.hypot(self.x_m - last_x, self.y_m - last_y) >= 0.03:
            self._trajectory.append((self.x_m, self.y_m))

        return self.snapshot()

    def snapshot(self) -> SimulatorState:
        return SimulatorState(
            x_m=round(self.x_m, 3),
            y_m=round(self.y_m, 3),
            theta_rad=round(self.theta_rad, 4),
            linear_speed_mps=round(self.linear_speed_mps, 3),
            angular_speed_rps=round(self.angular_speed_rps, 3),
            left_wheel_speed_mps=round(self.left_wheel_speed_mps, 3),
            right_wheel_speed_mps=round(self.right_wheel_speed_mps, 3),
            left_wheel_angle_rad=round(self.left_wheel_angle_rad, 4),
            right_wheel_angle_rad=round(self.right_wheel_angle_rad, 4),
            active_command=self.active_command,
            collision_prevented=self.collision_prevented,
            collision_reason=self.collision_reason,
            emergency_stop=self.emergency_stop,
            simulated_armed=self.simulated_armed,
            mode=self.mode,
            trajectory=tuple(self._trajectory),
            simulated_only=self.simulated_only,
            obstacle_preset=self.obstacle_preset,
            sensor_failure=self.sensor_failure,
            comms_loss=self.comms_loss,
            camera_loss=self.camera_loss,
            battery_pct=round(self.battery_pct, 2),
            command_latency_ms=round(self.command_latency_ms, 2),
            safety_event_count=len(self.safety_event_history),
            last_safety_event=self.safety_event_history[-1] if self.safety_event_history else None,
            distance_traveled_m=round(self.distance_traveled_m, 3),
        )


def step_hand_only_simulator(
    state_machine: Any,
    simulator: DifferentialDriveSimulator,
    *,
    frame: Any,
    hand_prediction: Any,
    hand_model_available: bool,
    dt_s: float,
    now_s: float,
) -> Tuple[Any, SimulatorState]:
    """Advance AI simulator using ONLY hand gestures (gaze/blink/comm strictly excluded)."""
    from src.fusion import MultimodalInput, SystemState

    decision = state_machine.step(
        MultimodalInput(
            frame=frame,
            hand=hand_prediction,
            eye=None,
            gaze=None,
            timestamp_s=now_s,
        ),
        hand_model_available=hand_model_available,
        eye_available=False,
        gaze_calibrated=False,
        now_s=now_s,
    )
    sim_state = simulator.step(
        decision.enforced_packet.command,
        dt_s,
        simulated_armed=(decision.state == SystemState.ARMED),
        emergency_stop=(decision.state == SystemState.EMERGENCY_STOP),
        mode="AI_HAND_ONLY",
    )
    return decision, sim_state

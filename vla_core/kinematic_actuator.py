import math
import time
from pathlib import Path
from typing import Dict, List
import pybullet as p
import pybullet_data
import zmq

from vla_core.action_protocol import BodyCommand, LightCommand, PORT_BODY_CMD

# (soft_lower, soft_upper, max_velocity, max_effort) from dummy_lamp_5dof.urdf
JOINT_SPECS: Dict[str, tuple[float, float, float, float]] = {
    "base_yaw_joint":       (-2.45, 2.45, 1.50,  6.0),
    "shoulder_pitch_joint": (-0.65, 0.95, 0.95, 12.0),
    "elbow_pitch_joint":    (-1.70, 0.30, 1.15,  9.0),
    "neck_yaw_joint":       (-1.25, 1.25, 1.60,  3.5),
    "head_pitch_joint":     (-0.80, 0.60, 1.45,  3.2),
}

PRESET_POSES: Dict[str, List[float]] = {
    "idle_pose":      [0.00, -0.20, -0.70,  0.00, -0.20],
    "engage_pose":    [0.00,  0.15, -0.45,  0.00,  0.10],
    "listen_pose":    [0.00,  0.25, -0.50,  0.15,  0.15],
    "think_pose":     [0.15,  0.05, -0.60, -0.25,  0.25],
    "spotlight_pose": [0.00,  0.40, -0.75,  0.00, -0.45],
}


class KinematicActuator:
    def __init__(self, urdf_path: str, zmq_port: int = PORT_BODY_CMD):
        self.client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / 50.0)
        p.loadURDF("plane.urdf")
        p.resetDebugVisualizerCamera(
            cameraDistance=1.05,
            cameraYaw=-75,
            cameraPitch=-20,
            cameraTargetPosition=[0, 0, 0.3],
        )

        self.robot_id = p.loadURDF(urdf_path, [0, 0, 0], useFixedBase=True)
        self.joint_indices: Dict[str, int] = {}
        self.light_link_idx = -1

        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            jname = info[1].decode("utf-8")
            lname = info[12].decode("utf-8")
            if jname in JOINT_SPECS:
                self.joint_indices[jname] = i
            if lname == "light_emitter_link":
                self.light_link_idx = i

        self.joint_names = list(JOINT_SPECS.keys())
        self.base_targets = list(PRESET_POSES["idle_pose"])
        self.gesture_type = None
        self.gesture_start = 0.0
        self.gesture_duration = 0.9

        # Start upright in idle_pose so it doesn't slump on frame 1
        for name, pos in zip(self.joint_names, self.base_targets):
            p.resetJointState(self.robot_id, self.joint_indices[name], pos)

        self._apply_light(LightCommand(intensity=0.25))

        self.ctx = zmq.Context()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.bind(f"tcp://127.0.0.1:{zmq_port}")
        self.sub.setsockopt_string(zmq.SUBSCRIBE, "")

    @staticmethod
    def _clamp(name: str, val: float) -> float:
        lo, hi, _, _ = JOINT_SPECS[name]
        return max(lo, min(hi, val))

    def _apply_light(self, light: LightCommand) -> None:
        if self.light_link_idx >= 0:
            rgba = [
                light.r * light.intensity,
                light.g * light.intensity,
                light.b * light.intensity,
                0.95,
            ]
            p.changeVisualShape(self.robot_id, self.light_link_idx, rgbaColor=rgba)

    def handle_command(self, cmd: BodyCommand) -> None:
        if cmd.action in PRESET_POSES:
            pose = list(PRESET_POSES[cmd.action])
            if cmd.target_yaw is not None:
                pose[0] = cmd.target_yaw
            if cmd.target_pitch is not None:
                pose[4] = cmd.target_pitch
            self.base_targets = [
                self._clamp(name, val) for name, val in zip(self.joint_names, pose)
            ]
            self.gesture_type = None
        elif cmd.action == "look_at":
            if cmd.target_yaw is not None:
                self.base_targets[0] = self._clamp("base_yaw_joint", cmd.target_yaw)
            if cmd.target_pitch is not None:
                self.base_targets[4] = self._clamp("head_pitch_joint", cmd.target_pitch)
        elif cmd.action in ("nod", "shake"):
            self.gesture_type = cmd.action
            self.gesture_start = time.time()

        if cmd.light is not None:
            self._apply_light(cmd.light)

    def _compute_targets(self) -> List[float]:
        targets = list(self.base_targets)
        if self.gesture_type is not None:
            elapsed = time.time() - self.gesture_start
            if elapsed < self.gesture_duration:
                wave_val = math.sin(2 * math.pi * 2.0 * elapsed)
                if self.gesture_type == "nod":
                    targets[4] = self._clamp("head_pitch_joint", targets[4] + 0.25 * wave_val)
                elif self.gesture_type == "shake":
                    targets[3] = self._clamp("neck_yaw_joint", targets[3] + 0.30 * wave_val)
            else:
                self.gesture_type = None
        return targets

    def run(self) -> None:
        dt = 1.0 / 50.0
        print(f"[KinematicActuator] 50 Hz loop active on tcp://127.0.0.1:{PORT_BODY_CMD}")
        while p.isConnected():
            try:
                raw = self.sub.recv_string(flags=zmq.NOBLOCK)
                cmd = BodyCommand.model_validate_json(raw)
                self.handle_command(cmd)
            except zmq.Again:
                pass
            except Exception as exc:
                print(f"[KinematicActuator] Command error: {exc}")

            targets = self._compute_targets()
            for name, target in zip(self.joint_names, targets):
                idx = self.joint_indices[name]
                _, _, max_vel, max_effort = JOINT_SPECS[name]
                p.setJointMotorControl2(
                    self.robot_id,
                    idx,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=target,
                    maxVelocity=max_vel * 0.8,
                    force=max_effort * 2.0,
                    positionGain=0.4,
                    velocityGain=1.0,
                )

            p.stepSimulation()
            time.sleep(dt)


if __name__ == "__main__":
    urdf = str(Path(__file__).resolve().parent.parent / "robot" / "dummy_lamp_5dof.urdf")
    KinematicActuator(urdf).run()
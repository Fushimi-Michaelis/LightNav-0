"""Reproducible camera mounting perturbations (NumPy + stdlib; Python 3.9 compatible).

Habitat coordinates: +X right, +Y up, forward -Z. Intrinsic rotations are
yaw (+Y), pitch (+X), roll (+Z), in that order. Positive yaw looks left,
positive pitch looks up, positive roll rotates the scene clockwise in the image.
Quaternion coefficients are always [x, y, z, w]. Camera centres do not orbit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

AXES = ("height_offset_m", "yaw_deg", "roll_deg", "pitch_deg")
CONDITIONS = ("baseline", "height_only", "yaw_only", "roll_only", "pitch_only", "joint")
DEFAULT_RANGES = {
    "height_offset_m": [-0.30, 0.30],
    "yaw_deg": [-30.0, 30.0],
    "roll_deg": [-30.0, 30.0],
    "pitch_deg": [-20.0, 20.0],
}


def scene_key(scene: str) -> str:
    """Normalize R2R scene paths independently of machine-specific dataset roots."""
    path = str(scene).replace("\\", "/")
    if "/mp3d/" in path:
        return "mp3d/" + path.split("/mp3d/", 1)[1]
    if path.startswith("mp3d/"):
        return path
    raise ValueError("Expected a Matterport3D scene path: " + path)


def stable_seed(*parts: Any) -> int:
    payload = json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3])
    return np.r_[v, a[3] * b[3] - np.dot(a[:3], b[:3])]


def rotation_xyzw(yaw_deg: float, pitch_deg: float, roll_deg: float) -> List[float]:
    """q = q_yaw * q_pitch * q_roll, with right-handed local axes."""
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_deg, roll_deg]) / 2.0
    qy = np.array([0, np.sin(yaw), 0, np.cos(yaw)])
    qx = np.array([np.sin(pitch), 0, 0, np.cos(pitch)])
    qz = np.array([0, 0, np.sin(roll), np.cos(roll)])
    q = _multiply(_multiply(qy, qx), qz)
    return (q / np.linalg.norm(q)).tolist()


def validate_ranges(ranges: Dict[str, Any], base_height: float) -> None:
    if set(ranges) != set(AXES):
        raise ValueError("ranges must contain exactly " + str(AXES))
    if not np.isfinite(base_height) or base_height <= 0:
        raise ValueError("base_height_m must be finite and positive")
    for axis, bounds in ranges.items():
        if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[0] > bounds[1]:
            raise ValueError("Invalid uniform bounds for " + axis)
    if base_height + ranges["height_offset_m"][0] <= 0:
        raise ValueError("Camera height must remain positive over the entire range")


def sample_camera(
    split: str, scene: str, trajectory_id: str, sample_id: int, master_seed: int,
    ranges: Dict[str, Any], base_height: float = 0.88,
) -> Dict[str, Any]:
    validate_ranges(ranges, base_height)
    if sample_id < 0 or master_seed < 0:
        raise ValueError("Seeds and sample IDs must be nonnegative")
    key = [split, scene_key(scene), str(trajectory_id), int(sample_id)]
    values = {}
    seeds = {}
    for axis in AXES:
        seed = stable_seed("camera-v1", master_seed, *key, axis)
        seeds[axis] = seed
        rng = np.random.Generator(np.random.PCG64(seed))
        lo, hi = ranges[axis]
        values[axis] = float(lo + (hi - lo) * rng.random())
    return {
        "schema_version": 1, "split": split, "scene_id": key[1],
        "trajectory_id": key[2], "sample_id": sample_id, "master_seed": master_seed,
        "axis_seeds": seeds, "base_height_m": base_height, **values,
        "height_m": base_height + values["height_offset_m"],
        "rotation_xyzw": rotation_xyzw(values["yaw_deg"], values["pitch_deg"], values["roll_deg"]),
    }


def for_condition(record: Dict[str, Any], condition: str) -> Dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError("Unknown camera condition: " + condition)
    result = dict(record)
    active = {"height_only": "height_offset_m", "yaw_only": "yaw_deg",
              "roll_only": "roll_deg", "pitch_only": "pitch_deg"}.get(condition)
    for axis in AXES:
        if condition != "joint" and axis != active:
            result[axis] = 0.0
    result["condition"] = condition
    result["height_m"] = result["base_height_m"] + result["height_offset_m"]
    result["rotation_xyzw"] = rotation_xyzw(
        result["yaw_deg"], result["pitch_deg"], result["roll_deg"]
    )
    return result


class CameraManifest:
    """Strict lookup; missing/duplicate samples fail rather than silently resampling."""

    def __init__(self, path: str, condition: str, sample_id: int, split: str):
        if condition not in CONDITIONS or sample_id < 0:
            raise ValueError("Invalid condition/sample_id")
        self.path = str(Path(path).resolve())
        self.condition = condition
        self.sample_id = sample_id
        self.split = split
        self.records = {}
        payload = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        for line in payload.decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["schema_version"] != 1 or r["split"] != split:
                raise ValueError("Manifest schema/split mismatch")
            if r["sample_id"] != sample_id:
                continue
            values = [r[axis] for axis in AXES] + [r["base_height_m"], r["height_m"]]
            if not np.all(np.isfinite(values)) or r["height_m"] <= 0:
                raise ValueError("Invalid manifest camera parameters")
            expected = rotation_xyzw(r["yaw_deg"], r["pitch_deg"], r["roll_deg"])
            if not np.allclose(r["rotation_xyzw"], expected, atol=1e-10):
                raise ValueError("Manifest quaternion disagrees with angles")
            if not np.isclose(r["height_m"], r["base_height_m"] + r["height_offset_m"]):
                raise ValueError("Manifest height disagrees with offset")
            key = (scene_key(r["scene_id"]), str(r["trajectory_id"]))
            if key in self.records:
                raise ValueError("Duplicate camera manifest key: " + str(key))
            self.records[key] = for_condition(r, condition)
        if not self.records:
            raise ValueError("No camera samples for the requested sample_id")

    def lookup(self, scene: str, trajectory_id: str) -> Dict[str, Any]:
        key = (scene_key(scene), str(trajectory_id))
        if key not in self.records:
            raise KeyError("Missing camera sample: " + str(key))
        return {**self.records[key], "manifest_sha256": self.sha256}


class CameraRig:
    """Set sensor-local transforms only, then re-render without stepping the task.

    Each call uses absolute mounting parameters, never incremental rotations.
    Sensor references are reacquired after scene changes. RGB and depth stay aligned.
    """

    SENSOR_NAMES = ("rgb", "depth", "head_rgb", "head_depth")

    def apply_and_render(self, sim: Any, record: Dict[str, Any], obs: Dict) -> Dict:
        import magnum as mn

        agent = sim.get_agent(0)
        body_before = np.array(agent.scene_node.transformation)
        q = record["rotation_xyzw"]
        sensors = agent._sensors
        changed = []
        for name in self.SENSOR_NAMES:
            if name not in sensors:
                continue
            sensor = sensors[name]
            spec = sensor.specification()
            if not np.allclose(spec.position, [0, record["base_height_m"], 0], atol=1e-5):
                raise ValueError("Camera experiment requires nominal position [0, base_height_m, 0]")
            if not np.allclose(spec.orientation, [0, 0, 0], atol=1e-5):
                raise ValueError("Camera experiment requires zero nominal sensor orientation")
            sensor.node.translation = mn.Vector3(0, record["height_m"], 0)
            sensor.node.rotation = mn.Quaternion(mn.Vector3(*q[:3]), q[3])
            if not np.allclose(sensor.node.translation, [0, record["height_m"], 0], atol=1e-5):
                raise RuntimeError("Failed to set camera translation")
            actual_q = list(sensor.node.rotation.vector) + [sensor.node.rotation.scalar]
            if not np.allclose(actual_q, q, atol=1e-6):
                raise RuntimeError("Failed to set camera rotation")
            changed.append(name)
        if not any(name in changed for name in ("rgb", "head_rgb")):
            raise RuntimeError("No RGB sensor found for camera perturbation")
        if not np.array_equal(body_before, np.array(agent.scene_node.transformation)):
            raise RuntimeError("Camera perturbation changed the agent body")
        # Direct sensor rendering avoids even a redundant body set_state round-trip.
        rendered = sim.sensor_suite.get_observations(sim.get_sensor_observations())
        if rendered is None:
            raise RuntimeError("Camera rendering failed")
        if not np.array_equal(body_before, np.array(agent.scene_node.transformation)):
            raise RuntimeError("Rendering changed the agent body")
        result = dict(obs)
        for name in changed:
            result[name] = rendered[name]
        return result


def mount_calibration(record, image_size, hfov):
    """Intrinsic and fixed OpenCV-to-body transform for a rendered camera record."""
    h, w = image_size
    f = w / (2 * np.tan(np.deg2rad(hfov) / 2))
    x, y, z, q = record['rotation_xyzw']
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*q), 2*(x*z+y*q)],
                         [2*(x*y+z*q), 1-2*(x*x+z*z), 2*(y*z-x*q)],
                         [2*(x*z-y*q), 2*(y*z+x*q), 1-2*(x*x+y*y)]])
    body_from_habitat = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    gl_from_optical = np.diag([1,-1,-1])
    t = np.eye(4)
    t[:3,:3] = body_from_habitat @ rotation @ gl_from_optical
    t[:3,3] = (0,0,record['height_m'])
    return {'convention':'opencv_camera_to_flu_body_metres_integer_pixel_centres',
            'image_size':[h,w], 'K':[[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1]],
            'T_body_from_cam':t.tolist()}

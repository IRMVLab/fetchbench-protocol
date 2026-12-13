#!/usr/bin/env python3
"""Python 3.8-compatible isolated Official FetchBench Isaac Gym worker.

Design principles (FetchBench++ v2.0):
  1. Directly imports UNMODIFIED official FetchBench `FetchBase`, `FetchPointCloudBase`,
     and `FetchSolutionBase` (@ commit 2ed02606) without instantiating heavy cuRobo v0.6
     `MotionGen` / `IKSolver`.
  2. Verifies SHA-256 checksums of imported upstream files and asserts every live
     `LOCKED_SIM_INVARIANTS` parameter on the instantiated simulator.
  3. Calls our compiled C++ `libfetchbench_core.so` via ctypes for bit-identical FK,
     limits, goal matching, official per-joint retiming (+10 hold steps), and SHA-256.
  4. Fixes the Work 2 / Work 6 `finger_goal_obj_contact()` dict-truthiness bug by
     explicitly checking `bool(c["left"][0]) and bool(c["right"][0])`.
  5. Communicates with the planner server strictly over the whitelisted v2.0 wire
     protocol (ZERO GT leakage in Partial-PC; real triangle meshes delivered in Mesh mode).
  6. Exits via `os._exit(0)` per scene to avoid Isaac Gym PhysX teardown heap corruption.
"""
from __future__ import print_function

import argparse
import base64
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import sys
import tempfile
import time
import types
import uuid

import numpy as np

BINARY_MAGIC = b"FBV2"


# ---------------------------------------------------------------------------
# C-ABI bridge to libfetchbench_core.so (Python 3.8 compatible, zero pybind11)
# ---------------------------------------------------------------------------

class CoreCBridge(object):
    def __init__(self, so_path):
        lib = ctypes.CDLL(str(so_path))
        self.lib = lib

        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_flt_p = ctypes.POINTER(ctypes.c_float)

        lib.fb_get_fr3_limits.argtypes = [c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p]
        lib.fb_hand_pose.argtypes = [c_dbl_p, c_dbl_p]
        lib.fb_check_limits_f64.argtypes = [c_dbl_p, ctypes.c_size_t, ctypes.c_double]
        lib.fb_check_limits_f64.restype = ctypes.c_int
        lib.fb_match_pose_goal.argtypes = [c_dbl_p, c_dbl_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        lib.fb_match_pose_goal.restype = ctypes.c_int64
        lib.fb_match_joint_goal.argtypes = [c_dbl_p, c_dbl_p, ctypes.c_size_t, ctypes.c_double]
        lib.fb_match_joint_goal.restype = ctypes.c_int64
        lib.fb_retime_official.argtypes = [
            c_dbl_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(c_flt_p),
        ]
        lib.fb_retime_official.restype = ctypes.c_int64
        lib.fb_retime_cosine_legacy.argtypes = [
            c_dbl_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(c_flt_p),
        ]
        lib.fb_retime_cosine_legacy.restype = ctypes.c_int64
        lib.fb_free_buffer.argtypes = [ctypes.c_void_p]
        lib.fb_sha256_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        lib.fb_sha256_bytes.restype = ctypes.c_int
        lib.fb_sha256_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.fb_sha256_file.restype = ctypes.c_int

        self.q_min = np.zeros(7, dtype=np.float64)
        self.q_max = np.zeros(7, dtype=np.float64)
        self.v_max = np.zeros(7, dtype=np.float64)
        self.a_max = np.zeros(7, dtype=np.float64)
        lib.fb_get_fr3_limits(
            self.q_min.ctypes.data_as(c_dbl_p),
            self.q_max.ctypes.data_as(c_dbl_p),
            self.v_max.ctypes.data_as(c_dbl_p),
            self.a_max.ctypes.data_as(c_dbl_p),
        )

    def hand_pose(self, q7):
        q = np.ascontiguousarray(q7, dtype=np.float64).reshape(7)
        out = np.empty((4, 4), dtype=np.float64)
        self.lib.fb_hand_pose(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    def check_limits(self, q_tx7, tol=1e-4):
        arr = np.ascontiguousarray(q_tx7, dtype=np.float64).reshape(-1, 7)
        return bool(self.lib.fb_check_limits_f64(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(arr), float(tol)))

    def match_pose_goal(self, q7, targets_pq7, pre_offset_m, pos_tol_m=0.005, rot_tol_rad=0.05):
        t = np.ascontiguousarray(targets_pq7, dtype=np.float64).reshape(-1, 7)
        if len(t) == 0:
            return None
        q = np.ascontiguousarray(q7, dtype=np.float64).reshape(7)
        idx = int(self.lib.fb_match_pose_goal(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(t), float(pre_offset_m), float(pos_tol_m), float(rot_tol_rad),
        ))
        return idx if idx >= 0 else None

    def match_joint_goal(self, q7, targets_q7, joint_tol_rad=0.001):
        t = np.ascontiguousarray(targets_q7, dtype=np.float64).reshape(-1, 7)
        if len(t) == 0:
            return None
        q = np.ascontiguousarray(q7, dtype=np.float64).reshape(7)
        idx = int(self.lib.fb_match_joint_goal(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(t), float(joint_tol_rad),
        ))
        return idx if idx >= 0 else None

    def retime(self, path_mx7, profile="official", velocity_scale=0.1, acceleration_scale=0.1,
               dt=0.01, hold_steps=10, num_step_repeat=2, max_frames=20000):
        arr = np.ascontiguousarray(path_mx7, dtype=np.float64).reshape(-1, 7)
        out_ptr = ctypes.POINTER(ctypes.c_float)()
        if profile == "cosine_legacy":
            max_step = float(np.min(self.v_max)) * float(velocity_scale) * float(dt)
            n = int(self.lib.fb_retime_cosine_legacy(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(arr), max_step, int(num_step_repeat), int(max_frames), ctypes.byref(out_ptr),
            ))
        else:
            n = int(self.lib.fb_retime_official(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(arr), float(velocity_scale), float(acceleration_scale), float(dt),
                int(hold_steps), int(num_step_repeat), int(max_frames), ctypes.byref(out_ptr),
            ))
        if n <= 0 or not out_ptr:
            raise ValueError("C++ trajectory retiming failed or exceeded max_frames")
        try:
            buf = np.ctypeslib.as_array(out_ptr, shape=(n, 7)).copy()
        finally:
            self.lib.fb_free_buffer(out_ptr)
        return np.ascontiguousarray(buf, dtype="<f4")

    def sha256_bytes(self, data):
        out = ctypes.create_string_buffer(65)
        rc = self.lib.fb_sha256_bytes(ctypes.c_char_p(data), len(data), out)
        if rc != 0:
            raise RuntimeError("fb_sha256_bytes failed")
        return out.value.decode("ascii")

    def sha256_file(self, path):
        out = ctypes.create_string_buffer(65)
        rc = self.lib.fb_sha256_file(str(path).encode("utf-8"), out)
        if rc != 0:
            raise RuntimeError("fb_sha256_file failed for %s" % path)
        return out.value.decode("ascii")


# ---------------------------------------------------------------------------
# Minimal py3.8 FBV2 / JSON-RPC client helpers
# ---------------------------------------------------------------------------

def _encode_pts_b64(pts):
    arr = np.ascontiguousarray(pts, dtype="<f4").reshape(-1, 3)
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("non-finite XYZ points")
    return {"count": int(len(arr)), "f32le": base64.b64encode(arr.tobytes()).decode("ascii")}


def _encode_mesh_dict(name, vertices, faces, world_from_mesh):
    v = np.ascontiguousarray(vertices, dtype="<f4").reshape(-1, 3)
    f = np.ascontiguousarray(faces, dtype="<i4").reshape(-1, 3)
    return {
        "name": str(name),
        "v_count": int(len(v)),
        "v_f32le": base64.b64encode(v.tobytes()).decode("ascii"),
        "f_count": int(len(f)),
        "f_i32le": base64.b64encode(f.tobytes()).decode("ascii"),
        "world_from_mesh": np.asarray(world_from_mesh, dtype=np.float64).reshape(4, 4).tolist(),
    }


def _rpc_call(endpoint, method, params, timeout_s, use_binary=True):
    req_id = uuid.uuid4().hex
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
    body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")

    if endpoint["type"] == "unix":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(min(15.0, max(2.0, timeout_s)))
        sock.connect(endpoint["path"])
    else:
        sock = socket.create_connection((endpoint["host"], int(endpoint["port"])), timeout=min(15.0, max(2.0, timeout_s)))

    try:
        sock.settimeout(max(2.0, timeout_s + 30.0))
        with sock.makefile("rwb") as stream:
            if use_binary:
                stream.write(BINARY_MAGIC + struct.pack("<I", len(body)) + body)
            else:
                stream.write(body + b"\n")
            stream.flush()

            prefix = stream.read(4)
            if not prefix:
                raise EOFError("planner closed connection")
            if prefix == BINARY_MAGIC:
                hdr = stream.read(4)
                (length,) = struct.unpack("<I", hdr)
                chunks, rem = [], length
                while rem > 0:
                    c = stream.read(rem)
                    if not c:
                        raise EOFError("truncated binary RPC reply")
                    chunks.append(c)
                    rem -= len(c)
                reply = json.loads(b"".join(chunks).decode("utf-8"))
            else:
                line = prefix + stream.readline()
                reply = json.loads(line.decode("utf-8"))
    finally:
        sock.close()

    if reply.get("jsonrpc") != "2.0" or reply.get("id") != req_id:
        raise ValueError("invalid RPC reply envelope")
    if "error" in reply:
        raise RuntimeError("planner RPC error: %s" % reply["error"])
    return reply["result"]


def _quat_xyzw_to_tf(pos, quat_xyzw):
    x, y, z, w = [float(v) for v in quat_xyzw]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    T[:3, 3] = [float(pos[0]), float(pos[1]), float(pos[2])]
    return T


def _verify_upstream_files(fetchbench_root, lock_data, core):
    expected = lock_data["upstream_file_sha256"]
    actual = {}
    mismatches = []
    for rel, sha in expected.items():
        fp = Path(fetchbench_root) / rel
        if not fp.is_file():
            mismatches.append((rel, "missing"))
            continue
        got = core.sha256_file(fp)
        actual[rel] = got
        if got != sha:
            mismatches.append((rel, "%s != %s" % (got, sha)))
    return {
        "upstream_commit_expected": lock_data["upstream_commit"],
        "upstream_verified": len(mismatches) == 0,
        "mismatches": mismatches,
        "file_sha256": actual,
    }


def _parse_finger_contact(contact_dict):
    """FIX for P0-1 bug: official finger_goal_obj_contact() returns {'left': arr, 'right': arr}."""
    left = bool(np.asarray(contact_dict["left"]).reshape(-1)[0])
    right = bool(np.asarray(contact_dict["right"]).reshape(-1)[0])
    return left, right


@contextmanager
def _planner_file_lock(lock_path):
    """Cross-process exclusive lock so multi-worker physics never contends during planner timing."""
    if not lock_path:
        yield
        return
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(str(lp), "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _install_curobo_pose_shim_if_needed(torch_mod):
    """Allow importing official FetchSolutionBase even if heavy cuRobo is NOT installed in ig_py38."""
    if importlib.util.find_spec("curobo") is not None:
        return

    def _qmul_wxyz(q1, q2):
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
        return torch_mod.stack([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ], dim=-1)

    def _qrot_wxyz(q, v):
        w = q[..., :1]
        u = q[..., 1:4]
        t = 2.0 * torch_mod.cross(u, v, dim=-1)
        return v + w * t + torch_mod.cross(u, t, dim=-1)

    class _MinimalPose(object):
        def __init__(self, position, quaternion):
            self.position = position
            self.quaternion = quaternion

        def multiply(self, other):
            pos = self.position + _qrot_wxyz(self.quaternion, other.position)
            quat = _qmul_wxyz(self.quaternion, other.quaternion)
            return _MinimalPose(pos, quat)

    curobo_mod = types.ModuleType("curobo")
    types_mod = types.ModuleType("curobo.types")
    math_mod = types.ModuleType("curobo.types.math")
    math_mod.Pose = _MinimalPose
    curobo_mod.types = types_mod
    types_mod.math = math_mod
    sys.modules["curobo"] = curobo_mod
    sys.modules["curobo.types"] = types_mod
    sys.modules["curobo.types.math"] = math_mod


def _validate_partial_egress_py38(phase, params, core):
    """Python 3.8 mirror of strict Partial-PC zero-leakage egress gate."""
    req_by_phase = {
        "propose_grasps": {"query_id", "track", "observation", "q_start", "deadline_ms", "candidate_limit"},
        "approach": {"query_id", "track", "observation", "q_start", "permitted_goals", "deadline_ms"},
        "retrieval": {"query_id", "track", "observation", "q_start", "goal_poses_pq7", "grasp_context", "deadline_ms"},
    }
    opt_by_phase = {
        "propose_grasps": set(),
        "approach": {"permitted_goal_scores"},
        "retrieval": {"permitted_joint_goals"},
    }
    extra = set(params) - req_by_phase[phase] - opt_by_phase[phase]
    missing = req_by_phase[phase] - set(params)
    if extra or missing:
        raise ValueError("Partial-PC %s allowlist violation: extra=%s missing=%s" % (phase, sorted(extra), sorted(missing)))
    if not isinstance(params["query_id"], str) or not re.match(r"^[a-f0-9]{32}$", params["query_id"]):
        raise ValueError("invalid query_id")
    obs = params["observation"]
    obs_req = {"kind", "scene", "goal", "finger_m", "pre_offset_m"}
    obs_opt = {"camera_extrinsics"}
    if set(obs) - obs_req - obs_opt or obs_req - set(obs) or obs["kind"] != "partial_pc":
        raise ValueError("Partial-PC observation contains unapproved keys")
    if phase == "approach" and params["track"] == "joint_grasp_motion" and len(params["permitted_goals"]) != 0:
        raise ValueError("Track C approach leaked permitted_goals")
    if phase == "retrieval":
        gc = params["grasp_context"]
        if set(gc) != {"finger_m", "hand_pose_4x4", "attach_z_offset_m", "observed_goal_in_hand"}:
            raise ValueError("Partial-PC grasp_context contains unapproved keys")
    canon = json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "policy": "partial-camera-fk-v2",
        "scene_points": int(obs["scene"]["count"]),
        "target_points": int(obs["goal"]["count"]),
        "sha256": core.sha256_bytes(canon),
    }


def _rot_to_pq7(translation_m, rotation_3x3):
    R = np.asarray(rotation_3x3, dtype=np.float64).reshape(3, 3)
    t = np.asarray(translation_m, dtype=np.float64).reshape(3)
    if not (np.isfinite(R).all() and np.isfinite(t).all()):
        return None
    if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-3 or abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
        return None
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        from scipy.spatial.transform import Rotation
        xyzw = Rotation.from_matrix(R).as_quat()
        qw, qx, qy, qz = xyzw[3], xyzw[0], xyzw[1], xyzw[2]
    return [t[0], t[1], t[2], qw, qx, qy, qz]


def _measured_parts(elapsed_ms, prep_ms, build_ms, ik_ms, remaining_ms):
    wall = min(max(0.0, float(elapsed_ms)), max(0.0, float(remaining_ms)))
    b_tot = min(max(0.0, float(prep_ms) + max(0.0, float(build_ms))), wall)
    ik_tot = min(max(0.0, float(ik_ms)), max(0.0, wall - b_tot))
    plan_tot = max(0.0, wall - b_tot - ik_tot)
    return np.array([b_tot, ik_tot, plan_tot, wall], dtype=np.float64)


def run_scene(cfg_path):
    job = json.loads(Path(cfg_path).read_text())
    core = CoreCBridge(job["core_so_path"])
    lock_data = job["upstream_lock"]
    inv = lock_data["locked_sim_invariants"]

    eval_root = Path(job["evaluator_root"]).resolve()
    fetchbench_root = eval_root / "FetchBench"
    infinigym = fetchbench_root / "InfiniGym"

    provenance = _verify_upstream_files(fetchbench_root, lock_data, core)
    if job.get("strict_upstream_hash", False) and not provenance["upstream_verified"]:
        raise RuntimeError("Upstream FetchBench file checksum mismatch: %s" % (provenance["mismatches"],))

    sys.path.insert(0, str(infinigym))
    os.chdir(str(infinigym))
    os.environ["ASSET_PATH"] = str(eval_root / "assets")
    os.environ["PYOPENGL_PLATFORM"] = "egl"

    # Import unmodified official FetchBench base classes (ZERO cuRobo MotionGen instantiation!)
    import isaacgym  # noqa: F401
    import torch
    _install_curobo_pose_shim_if_needed(torch)
    from hydra import compose, initialize_config_dir
    from isaacgymenvs.utils.utils import set_np_formatting, set_seed
    from isaacgymenvs.utils.torch_jit_utils import tf_combine, tf_inverse
    from isaacgymenvs.utils.reformat import omegaconf_to_dict
    from isaacgymenvs.tasks.fetch.fetch_solution_base import FetchSolutionBase
    import trimesh

    obs_kind = job["observation_kind"]  # "mesh" | "full_pc" | "partial_pc"
    if obs_kind == "partial_pc":
        from isaacgymenvs.tasks.fetch.fetch_ptd import FetchPointCloudBase
        _base_classes = (FetchPointCloudBase, FetchSolutionBase)
    else:
        # FIX P0: FetchMeshCurobo.yaml has no cam.depth_min/depth_max; avoid FetchPointCloudBase!
        _base_classes = (FetchSolutionBase,)

    class FetchProtocolEnv(*_base_classes):
        """Thin wrapper over UNMODIFIED official FetchSolutionBase (+ FetchPointCloudBase in partial_pc).

        Reuses 100% official physics, asset loader, camera point clouds, OSC insertion,
        velocity-mode gripper, 600-step repeat(), and eval() without initializing cuRobo v0.6.
        """

        def _get_pose_in_robot_frame(self):
            self._refresh()
            rq, rt = tf_inverse(self._robot_base_state[..., 3:7].clone(), self._robot_base_state[..., :3].clone())
            sq, st = tf_combine(rq, rt, self._scene_base_state[..., 3:7].clone(), self._scene_base_state[..., :3].clone())
            dq, dt = tf_combine(rq, rt, self._table_base_state[..., 3:7].clone(), self._table_base_state[..., :3].clone())
            oq, ot = tf_combine(
                rq.unsqueeze(1).repeat(1, self.num_objs, 1),
                rt.unsqueeze(1).repeat(1, self.num_objs, 1),
                self.states["obj_quat"].clone(),
                self.states["obj_pos"].clone(),
            )
            eq, et = tf_combine(rq, rt, self.states["eef_quat"].clone(), self.states["eef_pos"].clone())
            return {
                "scene": {"quat": sq, "pos": st},
                "table": {"quat": dq, "pos": dt},
                "object": {"quat": oq, "pos": ot},
                "eef": {"quat": eq, "pos": et},
            }

        def get_camera_extrinsics_in_robot_frame(self, cam_data):
            """Return calibrated (C, 4, 4) robot_base_from_cam transforms (legal sensor calibration)."""
            rq, rt = tf_inverse(self._robot_base_state[0, 3:7].clone(), self._robot_base_state[0, :3].clone())
            T_rb_w = _quat_xyzw_to_tf(rt.cpu().numpy(), rq.cpu().numpy())
            raw_poses = cam_data["camera_pointcloud_raw"][0]["cam_poses"]
            return [(T_rb_w @ p.detach().cpu().numpy().astype(np.float64)).tolist() for p in raw_poses]

        def get_live_ga_grasps_pq7(self, max_grasps=200):
            pose = self._get_pose_in_robot_frame()
            oq, ot = pose["object"]["quat"], pose["object"]["pos"]
            g_idx = int(self.task_obj_index[0][self.get_task_idx()].item())
            gp = self.obj_grasp_poses[0][g_idx].to(self.device)
            n = min(int(gp.shape[0]), int(max_grasps))
            if n == 0:
                return np.zeros((0, 7), dtype=np.float64)
            # Deterministic evenly-strided selection across all valid GA grasps (avoids random replacement jitter)
            idx = torch.linspace(0, gp.shape[0] - 1, steps=n, device=self.device).long()
            sq, sp = gp[idx][..., 3:7], gp[idx][..., :3]
            oq_i = oq[0:1, g_idx].repeat(n, 1)
            ot_i = ot[0:1, g_idx].repeat(n, 1)
            gq, gt = tf_combine(oq_i, ot_i, sq, sp)
            gq_wxyz = torch.cat([gq[..., -1:], gq[..., :-1]], dim=-1)
            return torch.cat([gt, gq_wxyz], dim=-1).detach().cpu().numpy().astype(np.float64)

    scene_name = job["scene_name"]
    n_tasks = int(job["num_tasks"])
    task_indices = [int(i) for i in job["task_indices"]]
    track = job["track"]
    budget_ms = float(job["budget_s"]) * 1000.0
    retime_profile = job.get("retime_profile", "official")
    use_binary = bool(job.get("use_binary", True))
    planner_lock_path = job.get("planner_lock_path")
    record_replay = bool(job.get("record_replay", False))
    permitted_joint_goals = (
        np.asarray(job["permitted_joint_goals"], dtype=np.float64).reshape(-1, 7)
        if job.get("permitted_joint_goals") is not None
        else None
    )

    base_task_cfg = "FetchPtdCurobo" if obs_kind == "partial_pc" else "FetchMeshCurobo"
    with initialize_config_dir(version_base="1.1", config_dir=str(infinigym / "isaacgymenvs" / "config")):
        cfg = compose(
            config_name="config",
            overrides=[
                "task=%s" % base_task_cfg,
                "scene=benchmark_eval/%s" % scene_name,
                "scene.num_tasks=%d" % n_tasks,
                "headless=True",
                "force_render=False",
            ],
        )
    # Harmonize upstream Mesh/Ptd asymmetry identically across all modes
    cfg.task.solution.cuRobo.attach_object_z_offset = float(inv["attach_object_z_offset"])
    cfg.task.solution.cuRobo.velocity_scale = float(inv["velocity_scale"])
    cfg.task.solution.cuRobo.acceleration_scale = float(inv["acceleration_scale"])

    set_np_formatting()
    cfg.seed = set_seed(cfg.seed, torch_deterministic=cfg.torch_deterministic, rank=0)
    cfg.task.task.scene_config_path = cfg.scene.scene_list
    cfg.task.experiment_name = "fb_v2_%s_%s_%s" % (track, obs_kind, scene_name)

    cfg_dict = omegaconf_to_dict(cfg.task)
    vec_env = FetchProtocolEnv(
        cfg=cfg_dict,
        rl_device=cfg.rl_device,
        sim_device=cfg.sim_device,
        graphics_device_id=cfg.graphics_device_id,
        headless=True,
        virtual_screen_capture=False,
        force_render=False,
    )
    vec_env.get_camera_image = lambda rgb=False, seg=False: ([], [])
    vec_env.log_video = lambda rgb: None

    # Verify locked live simulator invariants off the instantiated simulator
    sim_cfg = vec_env.cfg["solution"]
    c_cfg = sim_cfg["cuRobo"]
    th_cfg = vec_env.cfg["eval"]
    live_invariants = {
        "backend": "official_isaacgym_2ed02606",
        "provenance": provenance,
        "robot_type": vec_env.cfg["env"]["robot"]["type"],
        "init_steps": int(vec_env._init_steps),
        "eval_steps": int(vec_env._eval_steps),
        "arm_control_type": vec_env.arm_control_type,
        "gripper_control_type": vec_env.gripper_control_type,
        "gripper_steps": int(sim_cfg["gripper_steps"]),
        "finger_effort_limits": [float(x) for x in vec_env.robot_effort_limits[-2:].tolist()],
        "pre_grasp_offset": float(sim_cfg["pre_grasp_offset"]),
        "grasp_overshoot_ratio": float(sim_cfg["grasp_overshoot_ratio"]),
        "retract_offset": float(sim_cfg["retract_offset"]),
        "motion_interpolation_dt": float(c_cfg["motion_interpolation_dt"]),
        "num_step_repeat_per_plan_dt": int(sim_cfg["num_step_repeat_per_plan_dt"]),
        "stabilize_hold_steps": int(inv["stabilize_hold_steps"]),
        "velocity_scale": float(c_cfg["velocity_scale"]),
        "acceleration_scale": float(c_cfg["acceleration_scale"]),
        "attach_object_z_offset": float(c_cfg["attach_object_z_offset"]),
        "thresholds": {k: float(th_cfg[k]) for k in ("z_threshold", "x_threshold", "e_threshold")},
        "retime_profile": retime_profile,
    }
    for check_k in ("gripper_control_type", "gripper_steps", "finger_effort_limits", "thresholds",
                    "velocity_scale", "attach_object_z_offset", "motion_interpolation_dt",
                    "num_step_repeat_per_plan_dt"):
        if live_invariants[check_k] != inv[check_k]:
            raise ValueError("Live simulator invariant mismatch on %s: %r != %r" % (check_k, live_invariants[check_k], inv[check_k]))

    # Mesh cache for live Mesh/Full-PC observation assembly (NEVER used in partial_pc!)
    loaded_meshes = {}

    def _load_trimesh(fp):
        if fp not in loaded_meshes:
            sc = trimesh.load_scene(fp, process=False, skip_materials=True)
            for g in sc.geometry.values():
                g.visual = None
            loaded_meshes[fp] = sc.to_mesh()
        return loaded_meshes[fp]

    def _build_live_gt_static(pose, g_idx, include_goal):
        st_tf = _quat_xyzw_to_tf(pose["scene"]["pos"][0].cpu().numpy(), pose["scene"]["quat"][0].cpu().numpy())
        tb_tf = _quat_xyzw_to_tf(pose["table"]["pos"][0].cpu().numpy(), pose["table"]["quat"][0].cpu().numpy())
        objs_pos = pose["object"]["pos"][0].cpu().numpy()
        objs_quat = pose["object"]["quat"][0].cpu().numpy()

        entries = [{"name": "table", "box_extents": [float(v) for v in vec_env.table_asset[0]["dim"]], "world_from_mesh": tb_tf.tolist()}]
        for j, sf in enumerate(vec_env.scene_asset[0]["files"]):
            entries.append({"name": "scene_%d" % j, "mesh_path": str(sf), "world_from_mesh": st_tf.tolist()})
        for oi, obj_asset in enumerate(vec_env.object_asset[0]):
            if oi == g_idx and not include_goal:
                continue
            otf = _quat_xyzw_to_tf(objs_pos[oi], objs_quat[oi])
            entries.append({
                "name": "target" if oi == g_idx else ("object_%d" % oi),
                "mesh_path": str(obj_asset["file"]),
                "world_from_mesh": otf.tolist(),
            })
        return entries

    def _build_mesh_or_fullpc_obs(pose, g_idx, phase, finger_m, T_hand_obj_shifted=None):
        st_tf = _quat_xyzw_to_tf(pose["scene"]["pos"][0].cpu().numpy(), pose["scene"]["quat"][0].cpu().numpy())
        tb_tf = _quat_xyzw_to_tf(pose["table"]["pos"][0].cpu().numpy(), pose["table"]["quat"][0].cpu().numpy())
        objs_pos = pose["object"]["pos"][0].cpu().numpy()
        objs_quat = pose["object"]["quat"][0].cpu().numpy()

        scene_mesh_objs = []
        scene_mesh_dicts = []
        for j, sf in enumerate(vec_env.scene_asset[0]["files"]):
            m = _load_trimesh(sf)
            mw = m.copy(); mw.apply_transform(st_tf)
            scene_mesh_objs.append(mw)
            if obs_kind == "mesh":
                scene_mesh_dicts.append(_encode_mesh_dict("scene_%d" % j, m.vertices, m.faces, st_tf))
        tb_dim = [float(v) for v in vec_env.table_asset[0]["dim"]]
        tb_m = trimesh.creation.box(extents=tb_dim); tb_m.apply_transform(tb_tf)
        scene_mesh_objs.append(tb_m)

        goal_local = _load_trimesh(vec_env.object_asset[0][g_idx]["file"])
        goal_tf = _quat_xyzw_to_tf(objs_pos[g_idx], objs_quat[g_idx])
        for oi, oa in enumerate(vec_env.object_asset[0]):
            if oi == g_idx:
                continue
            om = _load_trimesh(oa["file"])
            otf = _quat_xyzw_to_tf(objs_pos[oi], objs_quat[oi])
            omw = om.copy(); omw.apply_transform(otf)
            scene_mesh_objs.append(omw)
            if obs_kind == "mesh":
                scene_mesh_dicts.append(_encode_mesh_dict("object_%d" % oi, om.vertices, om.faces, otf))

        # Area-proportional uniform surface sampling for scene & target (deterministic per task/phase)
        areas = np.array([max(float(m.area), 1e-6) for m in scene_mesh_objs], dtype=np.float64)
        counts = np.maximum(64, np.round(80000.0 * areas / areas.sum()).astype(int))
        rng_state = np.random.get_state()
        np.random.seed(20261213 + (1000 if phase == "retrieval" else 0))
        sc_parts = [np.asarray(trimesh.sample.sample_surface(m, int(c))[0], dtype=np.float32) for m, c in zip(scene_mesh_objs, counts)]
        g_pts_loc = np.asarray(trimesh.sample.sample_surface(goal_local, 4096)[0], dtype=np.float32)
        np.random.set_state(rng_state)

        scene_pts = np.concatenate(sc_parts, axis=0)
        d_base = np.linalg.norm(scene_pts - np.array([[0.0, 0.0, 0.333]], dtype=np.float32), axis=1)
        scene_pts = np.ascontiguousarray(scene_pts[d_base <= 1.45], dtype=np.float32)

        if phase == "approach":
            goal_pts = (g_pts_loc @ goal_tf[:3, :3].T + goal_tf[:3, 3]).astype(np.float32)
            goal_mesh_dict = _encode_mesh_dict("target", goal_local.vertices, goal_local.faces, goal_tf) if obs_kind == "mesh" else None
        else:
            goal_pts = (g_pts_loc @ T_hand_obj_shifted[:3, :3].T + T_hand_obj_shifted[:3, 3]).astype(np.float32)
            goal_mesh_dict = _encode_mesh_dict("carried_object", goal_local.vertices, goal_local.faces, T_hand_obj_shifted) if obs_kind == "mesh" else None

        obs_d = {
            "kind": obs_kind,
            "scene": _encode_pts_b64(scene_pts),
            "goal": _encode_pts_b64(goal_pts),
            "finger_m": float(finger_m),
            "pre_offset_m": float(inv["pre_grasp_offset"]),
        }
        if obs_kind == "mesh":
            obs_d["scene_meshes"] = scene_mesh_dicts
            obs_d["goal_mesh"] = goal_mesh_dict
            obs_d["cuboids"] = [{"name": "table", "extents": tb_dim, "world_from_cuboid": tb_tf.tolist()}]
        return obs_d, goal_pts, goal_mesh_dict

    def _capture_replay_frame(replay_q, replay_obj, replay_phase, phase_id):
        if not record_replay:
            return
        replay_q.append(vec_env.states["q"][0].detach().cpu().numpy().astype("<f4"))
        p = vec_env._get_pose_in_robot_frame()["object"]
        op = p["pos"][0].detach().cpu().numpy().astype("<f4")
        oq = p["quat"][0].detach().cpu().numpy().astype("<f4")
        # Convert xyzw -> wxyz for engine-agnostic replay format
        oq_wxyz = np.concatenate([oq[:, 3:4], oq[:, 0:3]], axis=-1)
        replay_obj.append(np.concatenate([op, oq_wxyz], axis=-1))
        replay_phase.append(int(phase_id))

    def _execute_commands(commands_f32, gripper_state, replay_q, replay_obj, replay_phase, phase_id):
        q_t = torch.tensor(commands_f32, dtype=torch.float32, device=vec_env.device)
        fingers = []
        for step in range(int(q_t.shape[0])):
            cmd = {"joint_state": q_t[step : step + 1].clone()}
            cmd["gripper_state"] = None if gripper_state == 0 else (gripper_state * torch.ones((vec_env.num_envs,), device=vec_env.device))
            fingers.append(vec_env.states["q"][0, 7:9].detach().clone())
            vec_env.pre_phy_step(cmd)
            vec_env.env_physics_step()
            vec_env.post_phy_step()
            if record_replay and (step % 4 == 0 or step == int(q_t.shape[0]) - 1):
                _capture_replay_frame(replay_q, replay_obj, replay_phase, phase_id)
        return torch.stack(fingers).cpu().numpy().astype("<f4")

    run_dir = Path(job["run_dir"]).resolve()
    (run_dir / "sim_invariants.json").write_text(json.dumps(live_invariants, indent=2) + "\n")

    free_space_pq7 = np.asarray(inv["free_space_goal_poses_pq7"], dtype=np.float64)
    planner_ep = job["planner_endpoint"]
    grasp_ep = job.get("grasp_endpoint")
    pre_off = float(inv["pre_grasp_offset"])
    z_lift = float(inv["attach_object_z_offset"])

    for ti in task_indices:
        vec_env.reset_task(ti)
        vec_env.set_target_color()
        for _ in range(vec_env._init_steps):
            vec_env.env_physics_step()
            vec_env.post_phy_step()

        q_init = vec_env.states["q"][0, :7].detach().cpu().numpy().astype(np.float64)
        ev_init = vec_env.eval()
        label = str(ev_init["label"][0])
        init_e_ok = bool(np.asarray(ev_init["e_threshold"]).reshape(-1)[0])
        pose_init = vec_env._get_pose_in_robot_frame()
        g_idx = int(vec_env.task_obj_index[0][vec_env.get_task_idx()].item())
        gt_static_app = _build_live_gt_static(pose_init, g_idx, include_goal=True)

        query_id = uuid.uuid4().hex
        parts_acc = np.zeros(4, dtype=np.float64)
        rpc_clocks = {}
        partial_rpc = {}
        commands_map = {}
        fingers_map = {}
        phases_ev = {}
        grasp_candidates_out = None
        grasp_diag = None
        permitted_goal_scores = None
        track_c_grasp_out = None
        replay_q, replay_obj, replay_phase = [], [], []
        _capture_replay_frame(replay_q, replay_obj, replay_phase, 0)

        # --- Phase 0 (Track B only): propose_grasps ---
        began_app = time.perf_counter()
        if obs_kind == "partial_pc":
            cam = vec_env.get_camera_data(tensor_ptd=True, ptd_in_robot_base=True, segmented_ptd=True)
            seg = cam["camera_pointcloud_seg"][0]
            sc_app = seg["scene"].detach().cpu().numpy().astype(np.float32)
            ob_app = seg["goal"].detach().cpu().numpy().astype(np.float32)
            obs_app = {
                "kind": "partial_pc",
                "scene": _encode_pts_b64(sc_app),
                "goal": _encode_pts_b64(ob_app),
                "finger_m": 0.04,
                "pre_offset_m": pre_off,
                "camera_extrinsics": vec_env.get_camera_extrinsics_in_robot_frame(cam),
            }
        else:
            obs_app, _, _ = _build_mesh_or_fullpc_obs(pose_init, g_idx, "approach", 0.04)

        if track == "motion_planning":
            permitted_goals = vec_env.get_live_ga_grasps_pq7(max_grasps=200)
        elif track == "grasp_planning":
            rem0 = max(0.0, budget_ms - parts_acc[3])
            prep0 = (time.perf_counter() - began_app) * 1000.0
            prop_params = {
                "query_id": query_id, "track": "grasp_planning", "observation": obs_app,
                "q_start": q_init.tolist(), "deadline_ms": max(0.0, rem0 - prep0),
                "candidate_limit": int(job.get("candidate_limit", 200)),
            }
            if obs_kind == "partial_pc":
                partial_rpc["propose_grasps"] = _validate_partial_egress_py38("propose_grasps", prop_params, core)
            with _planner_file_lock(planner_lock_path):
                t_call0 = time.perf_counter()
                prop_res = _rpc_call(grasp_ep or planner_ep, "propose_grasps", prop_params, max(0.1, (rem0 - prep0) / 1000.0), use_binary)
                call0_ms = (time.perf_counter() - t_call0) * 1000.0
            cands = prop_res.get("candidates", [])[: int(job.get("candidate_limit", 200))]
            raw_scores = prop_res.get("scores")
            grasp_candidates_out = cands
            pq_list, sc_list = [], []
            for ci, c in enumerate(cands):
                pq = _rot_to_pq7(c["translation_m"], c["rotation"])
                if pq is not None:
                    pq_list.append(pq)
                    if raw_scores is not None and ci < len(raw_scores):
                        sc_list.append(float(raw_scores[ci]))
            grasp_diag = {"n_proposed": int(len(cands)), "n_so3_valid": int(len(pq_list))}
            permitted_goals = np.asarray(pq_list, dtype=np.float64).reshape(-1, 7) if pq_list else np.zeros((0, 7), dtype=np.float64)
            if len(sc_list) == len(pq_list) and len(sc_list) > 0:
                permitted_goal_scores = sc_list
            el0 = prep0 + call0_ms
            t0_parts = _measured_parts(el0, prep0, float(prop_res.get("build_ms", 0.0)), 0.0, rem0)
            parts_acc += t0_parts
            began_app = time.perf_counter()
        else:
            permitted_goals = np.zeros((0, 7), dtype=np.float64)

        # --- Phase 1: Approach ---
        start_valid = bool(core.check_limits(q_init, tol=1e-4))
        if track == "motion_planning" and len(permitted_goals) == 0:
            start_valid = False
        rem_app = max(0.0, budget_ms - parts_acc[3])
        prep_app = (time.perf_counter() - began_app) * 1000.0
        observable_app = (obs_kind != "partial_pc") or (obs_app["scene"]["count"] > 0)

        app_resp = {"found": False, "path": None, "reason": "start_invalid" if not start_valid else "timeout", "build_ms": 0.0, "ik_ms": 0.0}
        el_app = prep_app
        if obs_kind == "partial_pc":
            partial_rpc["approach"] = None
        if start_valid and observable_app and prep_app < rem_app:
            if track == "grasp_planning" and len(permitted_goals) == 0:
                app_resp = {"found": False, "path": None, "reason": "no_valid_grasps", "build_ms": 0.0, "ik_ms": 0.0}
            else:
                app_params = {
                    "query_id": query_id, "track": track, "observation": obs_app,
                    "q_start": q_init.tolist(),
                    "permitted_goals": permitted_goals.tolist() if len(permitted_goals) else [],
                    "deadline_ms": float(rem_app - prep_app),
                }
                if permitted_goal_scores is not None:
                    app_params["permitted_goal_scores"] = permitted_goal_scores
                if obs_kind == "partial_pc":
                    partial_rpc["approach"] = _validate_partial_egress_py38("approach", app_params, core)
                with _planner_file_lock(planner_lock_path):
                    t_call_a = time.perf_counter()
                    app_resp = _rpc_call(planner_ep, "plan_approach", app_params, (rem_app - prep_app) / 1000.0, use_binary)
                    el_app = prep_app + (time.perf_counter() - t_call_a) * 1000.0

        t_app = _measured_parts(el_app, prep_app, float(app_resp.get("build_ms", 0.0)), float(app_resp.get("ik_ms", 0.0)), rem_app)
        rpc_clocks["approach"] = {"elapsed_ms": el_app, "budget_charged_ms": float(t_app[3]), "deadline_overrun_ms": max(0.0, el_app - rem_app)}
        parts_acc += t_app
        if el_app > rem_app:
            app_resp = {"found": False, "path": None, "reason": "timeout"}

        app_found = False
        app_reason = str(app_resp.get("reason", ""))
        if bool(app_resp.get("found", False)) and app_resp.get("path") is not None:
            path_a = np.asarray(app_resp["path"], dtype=np.float64).reshape(-1, 7)
            if len(path_a) >= 2 and core.check_limits(path_a, tol=1e-4) and np.allclose(path_a[0], q_init, atol=1e-3, rtol=0):
                goal_ok = True
                if track in ("motion_planning", "grasp_planning"):
                    idx = app_resp.get("candidate_index")
                    goal_ok = (type(idx) is int and 0 <= idx < len(permitted_goals) and
                               core.match_pose_goal(path_a[-1], permitted_goals[idx : idx + 1], pre_off) == 0)
                elif track == "joint_grasp_motion" and app_resp.get("grasp") is not None:
                    g_d = app_resp["grasp"]
                    pq_c = _rot_to_pq7(g_d["translation_m"], g_d["rotation"])
                    goal_ok = (pq_c is not None and
                               core.match_pose_goal(path_a[-1], np.asarray([pq_c], dtype=np.float64), pre_off) == 0)
                    if goal_ok:
                        track_c_grasp_out = g_d
                if goal_ok:
                    cmds_a = core.retime(
                        path_a, profile=retime_profile,
                        velocity_scale=float(inv["velocity_scale"]),
                        acceleration_scale=float(inv["acceleration_scale"]),
                        dt=float(inv["motion_interpolation_dt"]),
                        hold_steps=int(inv["stabilize_hold_steps"]),
                        num_step_repeat=int(inv["num_step_repeat_per_plan_dt"]),
                    )
                    commands_map["approach"] = cmds_a
                    phases_ev["approach"] = {
                        "q_start": q_init.tolist(),
                        "q_goal": cmds_a[-1].astype(float).tolist(),
                        "command_sha256": core.sha256_bytes(cmds_a.tobytes()),
                    }
                    app_found = True

        # --- Execute Approach + Grasp + Retract + Retrieval ---
        app_e_ok = True
        grasp_left = grasp_right = retract_left = retract_right = False
        ret_found = False
        ret_reason = "not_reached"
        gt_static_ret = []
        hand_from_obj_true = None
        carried_mesh_path = str(vec_env.object_asset[0][g_idx]["file"])

        if not app_found:
            ev_fin = vec_env.eval()
        else:
            fingers_map["approach"] = _execute_commands(commands_map["approach"], 0, replay_q, replay_obj, replay_phase, 1)
            ev_mid = vec_env.eval()
            app_e_ok = bool(np.asarray(ev_mid["e_threshold"]).reshape(-1)[0])

            # Official FetchBench insertion -> close gripper -> world-Z retract
            offset_grasp = np.array([0.0, 0.0, pre_off * float(inv["grasp_overshoot_ratio"])])
            vec_env.follow_cartesian_linear_motion(offset_grasp, gripper_state=0)
            _capture_replay_frame(replay_q, replay_obj, replay_phase, 2)
            vec_env.close_gripper()
            _capture_replay_frame(replay_q, replay_obj, replay_phase, 3)
            grasp_left, grasp_right = _parse_finger_contact(vec_env.finger_goal_obj_contact())

            if float(inv["retract_offset"]) > 0.0:
                vec_env.follow_cartesian_linear_motion(np.array([0.0, 0.0, float(inv["retract_offset"])]), gripper_state=-1, eef_frame=False)
                _capture_replay_frame(replay_q, replay_obj, replay_phase, 4)
                retract_left, retract_right = _parse_finger_contact(vec_env.finger_goal_obj_contact())
            else:
                retract_left, retract_right = grasp_left, grasp_right

            pose_post = vec_env._get_pose_in_robot_frame()
            gt_static_ret = _build_live_gt_static(pose_post, g_idx, include_goal=False)
            ee_q, ee_t = pose_post["eef"]["quat"][0:1].clone(), pose_post["eef"]["pos"][0:1].clone()
            ob_q, ob_t = pose_post["object"]["quat"][0:1, g_idx].clone(), pose_post["object"]["pos"][0:1, g_idx].clone()
            inv_eq, inv_et = tf_inverse(ee_q, ee_t)
            rel_q, rel_t = tf_combine(inv_eq, inv_et, ob_q, ob_t)
            hand_from_obj_true = _quat_xyzw_to_tf(rel_t[0].cpu().numpy(), rel_q[0].cpu().numpy())

            ob_t_plan = ob_t.clone(); ob_t_plan[:, 2] += z_lift
            rel_qp, rel_tp = tf_combine(inv_eq, inv_et, ob_q, ob_t_plan)
            T_hand_obj_plan = _quat_xyzw_to_tf(rel_tp[0].cpu().numpy(), rel_qp[0].cpu().numpy())

            q_full = vec_env.states["q"][0].detach().cpu().numpy().astype(np.float64)
            q_post = q_full[:7]
            q_finger_m = float(np.clip(np.mean(q_full[7:9]), 0.0, 0.04))
            T_hand_fk = core.hand_pose(q_post)

            # --- Phase 2: Retrieval (Zero-Leakage + Official 2 SE(3) Free-Space Poses!) ---
            began_ret = time.perf_counter()
            if obs_kind == "partial_pc":
                cam_r = vec_env.get_camera_data(tensor_ptd=True, ptd_in_robot_base=True, segmented_ptd=True)
                seg_r = cam_r["camera_pointcloud_seg"][0]
                sc_ret = seg_r["scene"].detach().cpu().numpy().astype(np.float32)
                tgt_live = seg_r["goal"].detach().cpu().numpy().astype(np.float64)
                goal_in_hand = ((tgt_live + np.array([[0.0, 0.0, z_lift]]) - T_hand_fk[:3, 3]) @ T_hand_fk[:3, :3]).astype(np.float32)
                obs_ret = {
                    "kind": "partial_pc",
                    "scene": _encode_pts_b64(sc_ret),
                    "goal": _encode_pts_b64(goal_in_hand),
                    "finger_m": q_finger_m,
                    "pre_offset_m": pre_off,
                    "camera_extrinsics": vec_env.get_camera_extrinsics_in_robot_frame(cam_r),
                }
                gctx_ret = {
                    "finger_m": q_finger_m,
                    "hand_pose_4x4": T_hand_fk.tolist(),
                    "attach_z_offset_m": z_lift,
                    "observed_goal_in_hand": _encode_pts_b64(goal_in_hand),
                }
            else:
                obs_ret, goal_in_hand, gmesh_dict = _build_mesh_or_fullpc_obs(pose_post, g_idx, "retrieval", q_finger_m, T_hand_obj_plan)
                gctx_ret = {
                    "finger_m": q_finger_m,
                    "hand_pose_4x4": T_hand_fk.tolist(),
                    "attach_z_offset_m": z_lift,
                    "observed_goal_in_hand": _encode_pts_b64(goal_in_hand),
                }
                if obs_kind == "mesh" and gmesh_dict is not None:
                    gctx_ret["goal_mesh_in_hand"] = gmesh_dict

            rem_ret = max(0.0, budget_ms - parts_acc[3])
            prep_ret = (time.perf_counter() - began_ret) * 1000.0
            ret_valid_start = bool(core.check_limits(q_post, tol=1e-4))
            observable_ret = (obs_kind != "partial_pc") or (obs_ret["scene"]["count"] > 0 and obs_ret["goal"]["count"] >= 4)
            ret_resp = {"found": False, "path": None, "reason": "unobservable_attachment" if not observable_ret else "timeout", "build_ms": 0.0, "ik_ms": 0.0}
            el_ret = prep_ret
            if obs_kind == "partial_pc":
                partial_rpc["retrieval"] = None

            if ret_valid_start and observable_ret and prep_ret < rem_ret:
                ret_params = {
                    "query_id": query_id, "track": track, "observation": obs_ret,
                    "q_start": q_post.tolist(),
                    "goal_poses_pq7": free_space_pq7.tolist(),
                    "grasp_context": gctx_ret,
                    "deadline_ms": float(rem_ret - prep_ret),
                }
                if permitted_joint_goals is not None:
                    ret_params["permitted_joint_goals"] = permitted_joint_goals.tolist()
                if obs_kind == "partial_pc":
                    partial_rpc["retrieval"] = _validate_partial_egress_py38("retrieval", ret_params, core)
                with _planner_file_lock(planner_lock_path):
                    t_call_r = time.perf_counter()
                    ret_resp = _rpc_call(planner_ep, "plan_retrieval", ret_params, (rem_ret - prep_ret) / 1000.0, use_binary)
                    el_ret = prep_ret + (time.perf_counter() - t_call_r) * 1000.0

            t_ret = _measured_parts(el_ret, prep_ret, float(ret_resp.get("build_ms", 0.0)), float(ret_resp.get("ik_ms", 0.0)), rem_ret)
            rpc_clocks["retrieval"] = {"elapsed_ms": el_ret, "budget_charged_ms": float(t_ret[3]), "deadline_overrun_ms": max(0.0, el_ret - rem_ret)}
            parts_acc += t_ret
            if el_ret > rem_ret:
                ret_resp = {"found": False, "path": None, "reason": "timeout"}

            ret_reason = str(ret_resp.get("reason", ""))
            if bool(ret_resp.get("found", False)) and ret_resp.get("path") is not None:
                path_r = np.asarray(ret_resp["path"], dtype=np.float64).reshape(-1, 7)
                pose_ok = core.match_pose_goal(path_r[-1], free_space_pq7, 0.0) is not None
                joint_ok = (permitted_joint_goals is not None and
                            core.match_joint_goal(path_r[-1], permitted_joint_goals) is not None)
                if len(path_r) >= 2 and core.check_limits(path_r, tol=1e-4) and np.allclose(path_r[0], q_post, atol=1e-3, rtol=0) and (pose_ok or joint_ok):
                    cmds_r = core.retime(
                        path_r, profile=retime_profile,
                        velocity_scale=float(inv["velocity_scale"]),
                        acceleration_scale=float(inv["acceleration_scale"]),
                        dt=float(inv["motion_interpolation_dt"]),
                        hold_steps=int(inv["stabilize_hold_steps"]),
                        num_step_repeat=int(inv["num_step_repeat_per_plan_dt"]),
                    )
                    commands_map["retrieval"] = cmds_r
                    phases_ev["retrieval"] = {
                        "q_start": q_post.tolist(),
                        "q_goal": cmds_r[-1].astype(float).tolist(),
                        "command_sha256": core.sha256_bytes(cmds_r.tobytes()),
                    }
                    ret_found = True
                    fingers_map["retrieval"] = _execute_commands(commands_map["retrieval"], -1, replay_q, replay_obj, replay_phase, 5)
                    vec_env.repeat()
                    _capture_replay_frame(replay_q, replay_obj, replay_phase, 6)
            ev_fin = vec_env.eval()

        # Atomic per-task capture write for offline C++ exact-mesh audit in parent py3.10+ orchestrator
        tdir = run_dir / "captures" / scene_name / ("t%d" % ti)
        tdir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tdir.parent)) as tmp:
            stg = Path(tmp) / "t"
            stg.mkdir()
            np.savez_compressed(stg / "commands.npz", **commands_map)
            np.savez_compressed(stg / "gripper.npz", **fingers_map)
            if record_replay and replay_q:
                np.savez_compressed(
                    stg / "rollout.npz",
                    q_actual=np.asarray(replay_q, dtype="<f4"),
                    obj_poses=np.asarray(replay_obj, dtype="<f4"),
                    phase_id=np.asarray(replay_phase, dtype=np.int32),
                )
            rec = {
                "scene_name": scene_name,
                "task_id": ti,
                "category": label.replace("rigid_obj_", ""),
                "evaluator_start_valid": bool(start_valid),
                "init_e_threshold": bool(init_e_ok),
                "eval_flags": {
                    "z": bool(np.asarray(ev_fin["z_threshold"]).reshape(-1)[0]),
                    "x": bool(np.asarray(ev_fin["x_threshold"]).reshape(-1)[0]),
                    "e": bool(np.asarray(ev_fin["e_threshold"]).reshape(-1)[0]),
                    "approach_e": bool(app_e_ok),
                },
                "grasp_contact_left": bool(grasp_left),
                "grasp_contact_right": bool(grasp_right),
                "retract_contact_left": bool(retract_left),
                "retract_contact_right": bool(retract_right),
                "pure_approach_ok": bool(app_found),
                "pure_retrieval_ok": bool(ret_found),
                "approach_reason": app_reason,
                "retrieval_reason": ret_reason,
                "timing_ms": parts_acc.tolist(),
                "rpc_clocks": rpc_clocks,
                "phases": phases_ev,
                "gt_static_approach": gt_static_app,
                "gt_static_retrieval": gt_static_ret,
                "carried_mesh_path": carried_mesh_path,
                "hand_from_object_true": hand_from_obj_true.tolist() if hand_from_obj_true is not None else None,
            }
            if obs_kind == "partial_pc":
                rec["partial_rpc"] = partial_rpc
            if grasp_candidates_out is not None:
                rec["grasp_candidates"] = grasp_candidates_out
            if grasp_diag is not None:
                rec["grasp_diag"] = grasp_diag
            if track_c_grasp_out is not None:
                rec["track_c_grasp"] = track_c_grasp_out
            (stg / "record.json").write_text(json.dumps(rec, allow_nan=False, indent=2) + "\n")
            if tdir.exists():
                import shutil
                shutil.rmtree(str(tdir))
            stg.rename(tdir)

    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run_scene(ap.parse_args().config)

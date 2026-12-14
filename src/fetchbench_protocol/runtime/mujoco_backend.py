"""Production MuJoCo 3.x physics backend (`MuJoCoSimBackend`) for FetchBench++ v2.0.

Features:
  - Exact FetchBench FR3 kinematic chain (matches C++ `_core.hand_pose` to <1e-6 m).
  - Official control cadence: `dt=1/60`, `substeps=6`, `init_steps=20`, `eval_steps=600`,
    `+42mm` Cartesian insertion, `90`-step velocity/force-limited (`35 N` steady-state clamp, aligned to FetchBench `700*0.05`) gripper close,
    `+20mm` world-Z retract, and true left & right finger-to-target contact force (`>1.0 N`).
  - Real headless EGL depth + segmentation rendering (`MUJOCO_GL=egl`) for Partial-PC clouds
    and calibrated `camera_extrinsics`.
  - Compact 30 Hz physical rollout state capture (`record_replay=True`) for offline MP4/GIF
    export and interactive `mujoco.viewer` replay, plus optional `render_mode="live"`.
  - Supports both real FetchBench asset roots and built-in multi-category parametric scenes
    with fault-injection hooks for `fb.calibrate_backend(MuJoCoSimBackend)`.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Optional
import xml.sax.saxutils as sax

import numpy as np

from fetchbench_protocol.audit import resolve_robot_collision_meshes
from fetchbench_protocol.constants import (
    FR3_LINK_OBJ_FILES,
    FR3_Q_MAX,
    FR3_Q_MIN,
    LOCKED_SIM_INVARIANTS,
    PUBLIC_TASKS,
    _core,
)
from fetchbench_protocol.runtime.assets import FetchBenchAssetLoader, MountedTaskSpec
from fetchbench_protocol.runtime.backend import (
    DryRunSimBackend,
    EvalFlags,
    GraspOutcome,
    SimBackend,
    TaskInitState,
    _box_mesh_arrays,
    _sample_box_points,
)
from fetchbench_protocol.types import (
    CuboidAsset,
    GraspContext,
    GraspPose,
    MeshAsset,
    Observation,
    ObservationKind,
)


def _import_mujoco():
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    try:
        import mujoco
        return mujoco
    except ImportError as exc:
        raise ImportError(
            "MuJoCoSimBackend requires the `mujoco` package (`pip install mujoco>=3.0`)."
        ) from exc


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    g = GraspPose(translation_m=np.zeros(3), rotation=R)
    return g.to_pq7_wxyz()[3:7]


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    pq = np.concatenate([np.zeros(3), np.asarray(q, dtype=np.float64).reshape(4)])
    return GraspPose.from_pq7_wxyz(pq).rotation


def _solve_dls_ik_step(target_T: np.ndarray, q_seed: np.ndarray, max_iters: int = 35) -> np.ndarray:
    """Fast local DLS IK using C++ `_core.hand_pose` for Cartesian linear insertion/retract."""
    q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), FR3_Q_MIN + 1e-3, FR3_Q_MAX - 1e-3)
    t_des = target_T[:3, 3]
    R_des = target_T[:3, :3]
    eps = 1e-5
    lam = 0.05
    for _ in range(max_iters):
        T = np.asarray(_core.hand_pose(q), dtype=np.float64)
        e_pos = t_des - T[:3, 3]
        R_err = R_des @ T[:3, :3].T
        tr = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
        ang = math.acos(tr)
        if ang < 1e-7:
            e_rot = np.zeros(3, dtype=np.float64)
        else:
            axis = np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ]) / (2.0 * math.sin(ang))
            e_rot = ang * axis
        if float(np.linalg.norm(e_pos)) < 3e-4 and ang < 3e-3:
            break
        err = np.concatenate([e_pos, e_rot])
        J = np.zeros((6, 7), dtype=np.float64)
        for j in range(7):
            qp = q.copy()
            qp[j] += eps
            Tp = np.asarray(_core.hand_pose(qp), dtype=np.float64)
            J[:3, j] = (Tp[:3, 3] - T[:3, 3]) / eps
            dR = Tp[:3, :3] @ T[:3, :3].T
            J[3:, j] = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / eps
        dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), err)
        nrm = float(np.linalg.norm(dq))
        if nrm > 0.25:
            dq *= 0.25 / nrm
        q = np.clip(q + dq, FR3_Q_MIN + 1e-3, FR3_Q_MAX - 1e-3)
    return q


def _merge_obj_groups_for_mujoco(obj_path: Path) -> Path:
    """Merge multi-`o` OBJ groups (e.g. FR3 `finger_4part.obj`, `link5.obj`) into one OBJ group.

    MuJoCo's native OBJ loader silently stops after the first `o ` group, dropping 3 of 4 finger
    parts in `finger_4part.obj` (82/306 faces) and part 2 of `link5.obj` (4530/6352 faces).
    Stripping `o ` / `g ` headers into a cached copy preserves 100% of vertices and faces
    without altering the SHA-256-verified original file.
    """
    raw = obj_path.read_text(encoding="utf-8", errors="ignore")
    n_groups = sum(1 for ln in raw.splitlines() if ln.startswith(("o ", "g ")))
    if n_groups <= 1:
        return obj_path
    digest = hashlib.sha256(str(obj_path.resolve()).encode("utf-8") + raw.encode("utf-8")).hexdigest()[:14]
    cache_dir = Path(tempfile.gettempdir()) / "fb_mj_vis_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{obj_path.stem}_{digest}.obj"
    if not out.is_file():
        merged = "\n".join(ln for ln in raw.splitlines() if not ln.startswith(("o ", "g "))) + "\n"
        out.write_text(merged, encoding="utf-8")
    return out


def _lookat_to_xyaxes(eye: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Convert (eye, target) world look-at into MuJoCo camera `xyaxes` (+X right, +Y up, looking -Z)."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    n_f = float(np.linalg.norm(fwd))
    fwd = fwd / max(n_f, 1e-9)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_ref))) > 0.98:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    return (float(right[0]), float(right[1]), float(right[2]), float(up[0]), float(up[1]), float(up[2]))


def build_fr3_scene_mjcf(
    *,
    table_extents: tuple[float, float, float],
    table_pos: tuple[float, float, float],
    table_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    target_extents: tuple[float, float, float] = (0.044, 0.044, 0.072),
    target_pos: tuple[float, float, float] = (0.48, 0.0, 0.30),
    target_friction: float = 1.4,
    target_mass: float = 0.14,
    static_boxes: Optional[list[dict[str, Any]]] = None,
    distractor_boxes: Optional[list[dict[str, Any]]] = None,
    mounted_task: Optional[MountedTaskSpec] = None,
    robot_mesh_paths: Optional[dict[str, str]] = None,
    camera_width: int = 320,
    camera_height: int = 240,
) -> str:
    """Generate a self-contained MJCF XML for the exact FetchBench FR3 + workspace scene."""
    s2 = math.sqrt(0.5)
    c8 = math.cos(-math.pi / 8.0)
    s8 = math.sin(-math.pi / 8.0)

    # Optional real FR3 collision_cvx OBJ visual meshes (for realistic replay/MP4 video!)
    assets_lines = [
        '<texture type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.82 0.85 0.90" width="256" height="256"/>',
        '<texture name="grid_tex" type="2d" builtin="checker" rgb1="0.90 0.91 0.93" rgb2="0.84 0.86 0.89" width="256" height="256"/>',
        '<material name="mat_floor" texture="grid_tex" texrepeat="8 8" reflectance="0.05"/>',
        '<material name="mat_robot" rgba="0.92 0.93 0.95 1.0" specular="0.3" shininess="0.3"/>',
        '<material name="mat_dark" rgba="0.22 0.24 0.28 1.0" specular="0.2"/>',
        '<material name="mat_table" rgba="0.72 0.65 0.56 1.0" specular="0.1"/>',
        '<material name="mat_obstacle" rgba="0.45 0.50 0.58 1.0" specular="0.15"/>',
        '<material name="mat_target" rgba="0.88 0.25 0.20 1.0" specular="0.25"/>',
        '<material name="mat_distractor" rgba="0.24 0.56 0.78 1.0" specular="0.2"/>',
    ]
    use_meshes = robot_mesh_paths is not None and all(Path(p).is_file() for p in robot_mesh_paths.values())
    if use_meshes:
        seen = set()
        for link, p in robot_mesh_paths.items():
            mname = f"m_{link}"
            if mname not in seen:
                vis_p = _merge_obj_groups_for_mujoco(Path(p).resolve())
                assets_lines.append(f'<mesh name="{mname}" file="{sax.escape(str(vis_p))}"/>')
                seen.add(mname)

    def _link_vis(link: str, fallback_geom: str, mat: str = "mat_robot", extra: str = "") -> str:
        if use_meshes:
            return f'<geom name="vis_{link}" type="mesh" mesh="m_{link}" material="{mat}" contype="0" conaffinity="0" group="1" {extra}/>'
        return fallback_geom

    # Static scene geoms (table + mounted OBJ parts OR parametric boxes)
    tq = table_quat_wxyz
    static_xml = [
        f'<geom name="table" type="box" pos="{table_pos[0]:.5f} {table_pos[1]:.5f} {table_pos[2]:.5f}" '
        f'quat="{tq[0]:.8f} {tq[1]:.8f} {tq[2]:.8f} {tq[3]:.8f}" '
        f'size="{0.5*table_extents[0]:.5f} {0.5*table_extents[1]:.5f} {0.5*table_extents[2]:.5f}" '
        f'material="mat_table" friction="0.8 0.01 0.005" contype="1" conaffinity="3"/>'
    ]

    dyn_xml: list[str] = []
    cam_left_xml = '<camera name="cam_left" pos="0.95 0.55 0.78" xyaxes="-0.55 0.835 0.0 -0.45 -0.296 0.842" fovy="55"/>'
    cam_right_xml = '<camera name="cam_right" pos="0.95 -0.55 0.78" xyaxes="0.55 0.835 0.0 -0.45 0.296 0.842" fovy="55"/>'

    if mounted_task is not None:
        # Register exact scene part visuals (group 1) + pre-decomposed official convex colliders (group 3)
        for sp_i, sp in enumerate(mounted_task.scene_parts):
            p = sp.world_from_part[:3, 3]
            q = _mat_to_quat_wxyz(sp.world_from_part[:3, :3])
            vis_p = _merge_obj_groups_for_mujoco(sp.mesh_path.resolve())
            vmname = f"m_sc_vis_{sp_i}"
            assets_lines.append(f'<mesh name="{vmname}" file="{sax.escape(str(vis_p))}"/>')
            static_xml.append(
                f'<geom name="sc_vis_{sp_i}" type="mesh" mesh="{vmname}" '
                f'pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" quat="{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}" '
                f'material="mat_obstacle" contype="0" conaffinity="0" group="1"/>'
            )
            for c_i, cp in enumerate(sp.collision_part_paths):
                mname = f"m_sc_{sp_i}_{c_i}"
                assets_lines.append(f'<mesh name="{mname}" file="{sax.escape(str(cp.resolve()))}"/>')
                static_xml.append(
                    f'<geom name="sc_{sp_i}_{c_i}" type="mesh" mesh="{mname}" '
                    f'pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" quat="{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}" '
                    f'rgba="0 0 0 0" friction="0.6 0.01 0.005" contype="1" conaffinity="3" group="3"/>'
                )

        # Register dynamic objects (target + distractors): exact visual mesh (group 1) + URDF convex colliders (group 3)
        dist_k = 0
        for oi, obj in enumerate(mounted_task.objects):
            is_tgt = (oi == mounted_task.goal_obj_index)
            vis_op = _merge_obj_groups_for_mujoco(obj.mesh_path.resolve())
            vmname = f"m_obj_vis_{oi}"
            assets_lines.append(f'<mesh name="{vmname}" file="{sax.escape(str(vis_op))}"/>')
            p = obj.world_from_obj[:3, 3]
            q = _mat_to_quat_wxyz(obj.world_from_obj[:3, :3])
            bname = "target_obj" if is_tgt else f"distractor_{dist_k}"
            gname = "target_geom" if is_tgt else f"distractor_{dist_k}_geom"
            jname = "target_free" if is_tgt else f"distractor_{dist_k}_free"
            mat = "mat_target" if is_tgt else "mat_distractor"
            fric = target_friction if is_tgt else max(0.8, obj.friction)
            if not is_tgt:
                dist_k += 1
            col_paths = obj.collision_part_paths if obj.collision_part_paths else [obj.mesh_path]
            col_geoms_xml = []
            for ci, cp in enumerate(col_paths):
                cmname = f"m_obj_col_{oi}_{ci}"
                assets_lines.append(f'<mesh name="{cmname}" file="{sax.escape(str(cp.resolve()))}"/>')
                col_geoms_xml.append(
                    f'  <geom name="{gname}_col_{ci}" type="mesh" mesh="{cmname}" density="{max(obj.density, 10.0):.2f}" '
                    f'        rgba="0 0 0 0" condim="4" friction="{fric:.3f} 0.02 0.005" '
                    f'        solref="0.002 1.0" solimp="0.99 0.999 0.0005" contype="2" conaffinity="3" group="3"/>'
                )
            dyn_xml.append(
                f'<body name="{bname}" pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" '
                f'      quat="{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}">'
                f'  <freejoint name="{jname}"/>'
                f'  <geom name="{gname}" type="mesh" mesh="{vmname}" material="{mat}" mass="0" '
                f'        contype="0" conaffinity="0" group="1"/>'
                + "".join(col_geoms_xml)
                + f'</body>'
            )

        if len(mounted_task.camera_lookats) >= 2:
            e0, t0 = mounted_task.camera_lookats[0]
            a0 = _lookat_to_xyaxes(e0, t0)
            cam_left_xml = (
                f'<camera name="cam_left" pos="{e0[0]:.5f} {e0[1]:.5f} {e0[2]:.5f}" '
                f'xyaxes="{a0[0]:.6f} {a0[1]:.6f} {a0[2]:.6f} {a0[3]:.6f} {a0[4]:.6f} {a0[5]:.6f}" fovy="55"/>'
            )
            e1, t1 = mounted_task.camera_lookats[1]
            a1 = _lookat_to_xyaxes(e1, t1)
            cam_right_xml = (
                f'<camera name="cam_right" pos="{e1[0]:.5f} {e1[1]:.5f} {e1[2]:.5f}" '
                f'xyaxes="{a1[0]:.6f} {a1[1]:.6f} {a1[2]:.6f} {a1[3]:.6f} {a1[4]:.6f} {a1[5]:.6f}" fovy="55"/>'
            )
    else:
        for sb in (static_boxes or []):
            ext = sb["extents"]
            pos = sb["pos"]
            nm = sax.escape(str(sb["name"]))
            static_xml.append(
                f'<geom name="{nm}" type="box" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
                f'size="{0.5*ext[0]:.5f} {0.5*ext[1]:.5f} {0.5*ext[2]:.5f}" '
                f'material="mat_obstacle" friction="0.6 0.01 0.005" contype="1" conaffinity="3"/>'
            )

        tx, ty, tz = target_pos
        thx, thy, thz = 0.5 * target_extents[0], 0.5 * target_extents[1], 0.5 * target_extents[2]
        dyn_xml = [
            f'<body name="target_obj" pos="{tx:.5f} {ty:.5f} {tz:.5f}">'
            f'  <freejoint name="target_free"/>'
            f'  <inertial pos="0 0 0" mass="{target_mass:.4f}" diaginertia="0.0002 0.0002 0.0002"/>'
            f'  <geom name="target_geom" type="box" size="{thx:.5f} {thy:.5f} {thz:.5f}" '
            f'        material="mat_target" condim="4" friction="{target_friction:.3f} 0.02 0.005" '
            f'        solref="0.002 1.0" solimp="0.99 0.999 0.0005" contype="2" conaffinity="3"/>'
            f'</body>'
        ]
        for idx, db in enumerate(distractor_boxes or []):
            dx, dy, dz = db["pos"]
            de = db["extents"]
            dyn_xml.append(
                f'<body name="distractor_{idx}" pos="{dx:.5f} {dy:.5f} {dz:.5f}">'
                f'  <freejoint name="distractor_{idx}_free"/>'
                f'  <inertial pos="0 0 0" mass="0.18" diaginertia="0.0003 0.0003 0.0003"/>'
                f'  <geom name="distractor_{idx}_geom" type="box" size="{0.5*de[0]:.5f} {0.5*de[1]:.5f} {0.5*de[2]:.5f}" '
                f'        material="mat_distractor" condim="4" friction="0.9 0.01 0.005" contype="2" conaffinity="3"/>'
                f'</body>'
            )

    # Front three-quarter isometric view (from robot side -X looking straight into open front of shelves/cabinets/drawers!)
    iso_eye = np.array([-0.78, -0.84, 0.88], dtype=np.float64)
    iso_tar = np.array([0.36, 0.00, 0.44], dtype=np.float64)
    iso_xy = _lookat_to_xyaxes(iso_eye, iso_tar)
    cam_iso_xml = (
        f'<camera name="cam_iso" pos="{iso_eye[0]:.4f} {iso_eye[1]:.4f} {iso_eye[2]:.4f}" '
        f'xyaxes="{iso_xy[0]:.6f} {iso_xy[1]:.6f} {iso_xy[2]:.6f} {iso_xy[3]:.6f} {iso_xy[4]:.6f} {iso_xy[5]:.6f}" fovy="52"/>'
    )
    iso_l_eye = np.array([-0.78, 0.84, 0.88], dtype=np.float64)
    iso_l_xy = _lookat_to_xyaxes(iso_l_eye, iso_tar)
    cam_iso_left_xml = (
        f'<camera name="cam_iso_left" pos="{iso_l_eye[0]:.4f} {iso_l_eye[1]:.4f} {iso_l_eye[2]:.4f}" '
        f'xyaxes="{iso_l_xy[0]:.6f} {iso_l_xy[1]:.6f} {iso_l_xy[2]:.6f} {iso_l_xy[3]:.6f} {iso_l_xy[4]:.6f} {iso_l_xy[5]:.6f}" fovy="52"/>'
    )

    floor_z = float(mounted_task.floor_z_rb) if mounted_task is not None else -0.75
    # Exact FR3 kinematic chain matching franka_r3_cvx.urdf (with arm collision capsules for dynamic object disturbance!)
    xml = f"""<mujoco model="fetchbench_fr3_v2">
  <compiler angle="radian" autolimits="true"/>
  <size memory="64M"/>
  <option timestep="0.0027777778" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"
          impratio="10" noslip_iterations="4" iterations="40"/>
  <visual>
    <global offwidth="{max(1920, camera_width)}" offheight="{max(1080, camera_height)}"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2"/>
  </visual>
  <default>
    <joint armature="0.08" damping="4.0"/>
  </default>
  <asset>
    {' '.join(assets_lines)}
  </asset>
  <worldbody>
    <light pos="0.4 0.5 2.4" dir="-0.2 -0.2 -1.0" directional="true" diffuse="0.75 0.75 0.75"/>
    <light pos="-0.8 -0.6 1.8" dir="0.4 0.3 -1.0" directional="true" diffuse="0.35 0.35 0.35"/>
    <geom name="floor" type="plane" pos="0 0 {floor_z:.6f}" size="8 8 0.1" material="mat_floor" contype="1" conaffinity="3"/>

    <!-- Official-style dual calibrated RGB-D cameras + ISO/Top replay cameras -->
    {cam_left_xml}
    {cam_right_xml}
    {cam_iso_xml}
    {cam_iso_left_xml}
    <camera name="cam_top" pos="0.32 0.0 1.45" xyaxes="0 1 0 -1 0 0" fovy="50"/>

    {' '.join(static_xml)}

    <body name="panda_link0" pos="0 0 0" gravcomp="1">
      <inertial pos="-0.041 0 0.05" mass="0.63" diaginertia="0.0031 0.0039 0.0043"/>
      {_link_vis("panda_link0", '<geom name="vis_link0" type="cylinder" pos="0 0 0.06" size="0.065 0.06" material="mat_dark" contype="0" conaffinity="0"/>', "mat_dark")}
      <body name="panda_link1" pos="0 0 0.333" gravcomp="1">
        <inertial pos="0.0038 0.002 -0.0476" mass="4.97" diaginertia="0.703 0.706 0.009"/>
        <joint name="panda_joint1" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[0]:.5f} {FR3_Q_MAX[0]:.5f}"/>
        {_link_vis("panda_link1", '<geom name="vis_link1" type="capsule" fromto="0 0 -0.18 0 0 0" size="0.055" material="mat_robot" contype="0" conaffinity="0"/>')}
        <geom name="col_link1" type="capsule" fromto="0 0 -0.18 0 0 0" size="0.055" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
        <body name="panda_link2" pos="0 0 0" quat="{s2:.12f} {-s2:.12f} 0 0" gravcomp="1">
          <inertial pos="-0.003 -0.028 0.003" mass="0.65" diaginertia="0.008 0.028 0.026"/>
          <joint name="panda_joint2" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[1]:.5f} {FR3_Q_MAX[1]:.5f}"/>
          {_link_vis("panda_link2", '<geom name="vis_link2" type="capsule" fromto="0 0 0 0 -0.18 0" size="0.052" material="mat_robot" contype="0" conaffinity="0"/>')}
          <geom name="col_link2" type="capsule" fromto="0 0 0 0 -0.18 0" size="0.052" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
          <body name="panda_link3" pos="0 -0.316 0" quat="{s2:.12f} {s2:.12f} 0 0" gravcomp="1">
            <inertial pos="0.027 0.039 -0.066" mass="3.23" diaginertia="0.037 0.036 0.011"/>
            <joint name="panda_joint3" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[2]:.5f} {FR3_Q_MAX[2]:.5f}"/>
            {_link_vis("panda_link3", '<geom name="vis_link3" type="capsule" fromto="0 0 -0.15 0.05 0 0" size="0.05" material="mat_robot" contype="0" conaffinity="0"/>')}
            <geom name="col_link3" type="capsule" fromto="0 0 -0.15 0.05 0 0" size="0.05" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
            <body name="panda_link4" pos="0.0825 0 0" quat="{s2:.12f} {s2:.12f} 0 0" gravcomp="1">
              <inertial pos="-0.053 0.104 0.027" mass="3.59" diaginertia="0.026 0.020 0.028"/>
              <joint name="panda_joint4" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[3]:.5f} {FR3_Q_MAX[3]:.5f}"/>
              {_link_vis("panda_link4", '<geom name="vis_link4" type="capsule" fromto="0 0 0 -0.05 0.16 0" size="0.048" material="mat_robot" contype="0" conaffinity="0"/>')}
              <geom name="col_link4" type="capsule" fromto="0 0 0 -0.05 0.16 0" size="0.048" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
              <body name="panda_link5" pos="-0.0825 0.384 0" quat="{s2:.12f} {-s2:.12f} 0 0" gravcomp="1">
                <inertial pos="-0.012 0.041 -0.038" mass="1.23" diaginertia="0.035 0.029 0.009"/>
                <joint name="panda_joint5" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[4]:.5f} {FR3_Q_MAX[4]:.5f}"/>
                {_link_vis("panda_link5", '<geom name="vis_link5" type="capsule" fromto="0 0 -0.22 0 0 0" size="0.042" material="mat_robot" contype="0" conaffinity="0"/>')}
                <geom name="col_link5" type="capsule" fromto="0 0 -0.22 0 0 0" size="0.042" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
                <body name="panda_link6" pos="0 0 0" quat="{s2:.12f} {s2:.12f} 0 0" gravcomp="1">
                  <inertial pos="0.060 -0.014 -0.010" mass="1.67" diaginertia="0.002 0.004 0.005"/>
                  <joint name="panda_joint6" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[5]:.5f} {FR3_Q_MAX[5]:.5f}"/>
                  {_link_vis("panda_link6", '<geom name="vis_link6" type="capsule" fromto="0 0 0 0.08 0 0" size="0.04" material="mat_dark" contype="0" conaffinity="0"/>', "mat_dark")}
                  <geom name="col_link6" type="capsule" fromto="0 0 0 0.08 0 0" size="0.04" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
                  <body name="panda_link7" pos="0.088 0 0" quat="{s2:.12f} {s2:.12f} 0 0" gravcomp="1">
                    <inertial pos="0.010 -0.004 0.061" mass="0.74" diaginertia="0.012 0.010 0.005"/>
                    <joint name="panda_joint7" type="hinge" axis="0 0 1" range="{FR3_Q_MIN[6]:.5f} {FR3_Q_MAX[6]:.5f}"/>
                    {_link_vis("panda_link7", '<geom name="vis_link7" type="cylinder" pos="0 0 0.05" size="0.036 0.05" material="mat_robot" contype="0" conaffinity="0"/>')}
                    <geom name="col_link7" type="cylinder" pos="0 0 0.05" size="0.036 0.05" rgba="0 0 0 0" contype="1" conaffinity="2" group="3"/>
                    <body name="panda_hand" pos="0 0 0.107" quat="{c8:.12f} 0 0 {s8:.12f}" gravcomp="1">
                      <inertial pos="-0.01 0 0.03" mass="0.73" diaginertia="0.001 0.0025 0.0017"/>
                      {_link_vis("panda_hand", '<geom name="vis_hand" type="box" pos="0 0 0.028" size="0.030 0.098 0.037" material="mat_dark" contype="0" conaffinity="0"/>', "mat_dark")}
                      <geom name="col_hand" type="box" pos="0 0 0.028" size="0.030 0.098 0.037" rgba="0 0 0 0"
                            solref="0.002 1.0" solimp="0.99 0.999 0.0005" contype="1" conaffinity="2" group="3"/>
                      <body name="panda_leftfinger" pos="0 0 0.0584" gravcomp="1">
                        <inertial pos="0 0.01 0.025" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                        <joint name="panda_finger_joint1" type="slide" axis="0 1 0" range="0.0 0.04" damping="10.0"/>
                        {_link_vis("panda_leftfinger", '<geom name="vis_lf" type="box" pos="0 0.0085 0.027" size="0.0095 0.0085 0.0265" material="mat_robot" contype="0" conaffinity="0"/>')}
                        <geom name="col_leftfinger" type="box" pos="0 0.0085 0.038" size="0.0095 0.0085 0.0155"
                              rgba="0 0 0 0" condim="4" friction="1.5 0.02 0.005"
                              solref="0.006 1.0" solimp="0.95 0.99 0.001" contype="1" conaffinity="2" group="3"/>
                        <geom name="col_leftfinger_stem" type="box" pos="0 0.013 0.012" size="0.0095 0.012 0.012"
                              rgba="0 0 0 0" condim="4" friction="1.2 0.02 0.005"
                              solref="0.006 1.0" solimp="0.95 0.99 0.001" contype="1" conaffinity="2" group="3"/>
                      </body>
                      <body name="panda_rightfinger" pos="0 0 0.0584" gravcomp="1">
                        <inertial pos="0 -0.01 0.025" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                        <joint name="panda_finger_joint2" type="slide" axis="0 -1 0" range="0.0 0.04" damping="10.0"/>
                        {_link_vis("panda_rightfinger", '<geom name="vis_rf" type="box" pos="0 -0.0085 0.027" size="0.0095 0.0085 0.0265" material="mat_robot" contype="0" conaffinity="0"/>', extra='quat="0 0 0 1"')}
                        <geom name="col_rightfinger" type="box" pos="0 -0.0085 0.038" size="0.0095 0.0085 0.0155"
                              rgba="0 0 0 0" condim="4" friction="1.5 0.02 0.005"
                              solref="0.006 1.0" solimp="0.95 0.99 0.001" contype="1" conaffinity="2" group="3"/>
                        <geom name="col_rightfinger_stem" type="box" pos="0 -0.013 0.012" size="0.0095 0.012 0.012"
                              rgba="0 0 0 0" condim="4" friction="1.2 0.02 0.005"
                              solref="0.006 1.0" solimp="0.95 0.99 0.001" contype="1" conaffinity="2" group="3"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    {' '.join(dyn_xml)}
  </worldbody>
  <actuator>
    <position name="act_j1" joint="panda_joint1" kp="1000" kv="50" forcerange="-87 87"/>
    <position name="act_j2" joint="panda_joint2" kp="1000" kv="50" forcerange="-87 87"/>
    <position name="act_j3" joint="panda_joint3" kp="1000" kv="50" forcerange="-87 87"/>
    <position name="act_j4" joint="panda_joint4" kp="1000" kv="50" forcerange="-87 87"/>
    <position name="act_j5" joint="panda_joint5" kp="800" kv="40" forcerange="-12 12"/>
    <position name="act_j6" joint="panda_joint6" kp="800" kv="40" forcerange="-12 12"/>
    <position name="act_j7" joint="panda_joint7" kp="800" kv="40" forcerange="-12 12"/>
    <position name="act_f1" joint="panda_finger_joint1" kp="500" kv="50" ctrlrange="-0.03 0.04" forcerange="-35 35"/>
    <position name="act_f2" joint="panda_finger_joint2" kp="500" kv="50" ctrlrange="-0.03 0.04" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""
    return xml


class MuJoCoSimBackend(SimBackend):
    """High-speed C++ MuJoCo 3.x physics backend for FetchBench++ (1–2 min / 52 tasks on CPU).

    Implements full rigid-body contact dynamics, calibrated EGL depth+segmentation cameras
    for Partial-PC, true left/right finger contact forces, and compact offline replay traces.
    """

    DEFAULT_HOME = DryRunSimBackend.DEFAULT_HOME.copy()
    DEFAULT_APPROACH_Q = DryRunSimBackend.DEFAULT_APPROACH_Q.copy()

    def __init__(
        self,
        *,
        assets_root: Optional[str | Path] = None,
        robot_description_dir: Optional[str | Path] = None,
        record_replay: bool = False,
        render_mode: str = "none",  # "none" | "replay" | "live"
        camera_width: int = 320,
        camera_height: int = 240,
        # Optional fault-injection hooks for `fb.calibrate_backend(MuJoCoSimBackend)`
        inject_slip: bool = False,
        inject_retract_slip: bool = False,
        inject_approach_e_fail: bool = False,
        inject_final_e_fail: bool = False,
        inject_start_invalid: bool = False,
        inject_obstacle_pos: Optional[tuple[float, float, float]] = None,
        inject_empty_partial_retrieval_goal: bool = False,
    ) -> None:
        self._mj = _import_mujoco()
        self._asset_loader: Optional[FetchBenchAssetLoader] = (
            FetchBenchAssetLoader(assets_root) if assets_root is not None else None
        )
        self._mounted_task: Optional[MountedTaskSpec] = None
        self.record_replay = bool(record_replay or render_mode == "replay")
        self.render_mode = str(render_mode)
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)

        self.inject_slip = inject_slip
        self.inject_retract_slip = inject_retract_slip
        self.inject_approach_e_fail = inject_approach_e_fail
        self.inject_final_e_fail = inject_final_e_fail
        self.inject_start_invalid = inject_start_invalid
        self.inject_obstacle_pos = inject_obstacle_pos
        self.inject_empty_partial_retrieval_goal = inject_empty_partial_retrieval_goal

        self._robot_meshes: Optional[dict[str, str]] = None
        if robot_description_dir is not None:
            for src in ("fetchbench_collision_coacd", "fetchbench_collision_cvx"):
                try:
                    self._robot_meshes = resolve_robot_collision_meshes(Path(robot_description_dir), mesh_source=src)
                    break
                except FileNotFoundError:
                    continue
        if self._robot_meshes is None:
            try:
                self._robot_meshes = resolve_robot_collision_meshes(None, mesh_source="fetchbench_collision_coacd")
            except FileNotFoundError:
                self._robot_meshes = None

        self._scene_name = ""
        self._task_id = 0
        self._obs_kind = ObservationKind.MESH
        self._model = None
        self._data = None
        self._renderer = None
        self._live_viewer = None
        self._mjcf_xml = ""

        self._table_extents = (1.10, 1.40, 0.10)
        self._table_pos = (0.35, 0.0, -0.05)
        self._table_tf = np.eye(4, dtype=np.float64)
        self._table_tf[:3, 3] = list(self._table_pos)
        self._target_extents = (0.044, 0.044, 0.072)
        self._carried_mesh_path = ""
        self._static_boxes: list[dict[str, Any]] = []
        self._distractor_boxes: list[dict[str, Any]] = []
        self._target_com = np.zeros(3, dtype=np.float64)
        self._distractor_coms: list[np.ndarray] = []
        self._init_distractor_ref_world: list[np.ndarray] = []
        self._ga_grasps_pq7 = np.zeros((0, 7), dtype=np.float64)
        self._gt_static_app: list[dict[str, Any]] = []
        self._gt_static_ret: list[dict[str, Any]] = []
        self._goal_static: dict[str, Any] = {}
        self._approach_done = False
        self._in_retrieval = False
        self._target_body_id = -1
        self._target_geom_id = -1
        self._target_geom_ids: set[int] = set()
        self._lf_geom_ids: set[int] = set()
        self._rf_geom_ids: set[int] = set()
        self._hand_body_id = -1
        self._robot_geom_ids: set[int] = set()
        self._distractor_body_ids: list[int] = []

        self._replay_q: list[np.ndarray] = []
        self._replay_obj: list[np.ndarray] = []
        self._replay_phase: list[int] = []

    def backend_name(self) -> str:
        return f"mujoco_{self._mj.__version__}_cpu"

    def sim_invariants(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name(),
            "mujoco_version": str(self._mj.__version__),
            "assets_mounted": self._asset_loader is not None,
            "assets_root": str(self._asset_loader.root) if self._asset_loader is not None else None,
            "upstream_verified": False,
            "controller": dict(LOCKED_SIM_INVARIANTS),
            "contact_cone": "elliptic",
            "impratio": 10.0,
        }

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self._live_viewer is not None:
            try:
                self._live_viewer.close()
            except Exception:
                pass
            self._live_viewer = None

    def close(self) -> None:
        self._close_renderer()

    def load_scene(self, scene_name: str, num_tasks: int, observation_kind: ObservationKind) -> None:
        self._scene_name = scene_name
        self._obs_kind = observation_kind

    def _step_control(self, q7_target: np.ndarray, finger_target: float, n_substeps: int = 6) -> None:
        self._data.ctrl[:7] = q7_target
        self._data.ctrl[7] = finger_target
        self._data.ctrl[8] = finger_target
        for _ in range(n_substeps):
            self._mj.mj_step(self._model, self._data)
        if self._live_viewer is not None and self._live_viewer.is_running():
            self._live_viewer.sync()

    def _record_frame(self, phase_id: int) -> None:
        if not self.record_replay:
            return
        self._replay_q.append(self._data.qpos[:9].astype("<f4").copy())
        objs = []
        for bid in [self._target_body_id] + self._distractor_body_ids:
            pos = self._data.xpos[bid]
            quat = self._data.xquat[bid]  # wxyz in MuJoCo!
            objs.append(np.concatenate([pos, quat]).astype("<f4"))
        self._replay_obj.append(np.stack(objs, axis=0))
        self._replay_phase.append(int(phase_id))

    def _finger_target_contact_forces(self) -> tuple[float, float]:
        lf_f = 0.0
        rf_f = 0.0
        f6 = np.zeros(6, dtype=np.float64)
        for ci in range(int(self._data.ncon)):
            c = self._data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._target_geom_ids:
                other = g2
            elif g2 in self._target_geom_ids:
                other = g1
            else:
                continue
            if other in self._lf_geom_ids or other in self._rf_geom_ids:
                self._mj.mj_contactForce(self._model, self._data, ci, f6)
                mag = float(np.linalg.norm(f6[:3]))
                if other in self._lf_geom_ids:
                    lf_f = max(lf_f, mag)
                else:
                    rf_f = max(rf_f, mag)
        return lf_f, rf_f

    def reset_task(self, task_id: int) -> TaskInitState:
        self._close_renderer()
        self._task_id = int(task_id)
        self._approach_done = False
        self._in_retrieval = False
        self._replay_q, self._replay_obj, self._replay_phase = [], [], []
        self._mounted_task = None
        self._carried_mesh_path = ""
        target_friction = 0.005 if self.inject_slip else 1.4

        if self._asset_loader is not None:
            mt = self._asset_loader.load_task(self._scene_name, self._task_id)
            self._mounted_task = mt
            self._table_extents = mt.table_dim
            self._table_tf = mt.world_from_table.copy()
            self._table_pos = tuple(float(v) for v in mt.world_from_table[:3, 3])
            tq = tuple(float(v) for v in _mat_to_quat_wxyz(mt.world_from_table[:3, :3]))
            self._ga_grasps_pq7 = mt.ga_grasps_pq7.copy()
            self._carried_mesh_path = str(mt.objects[mt.goal_obj_index].mesh_path)
            self._target_com = mt.objects[mt.goal_obj_index].com_local.copy()
            self._distractor_coms = [
                obj.com_local.copy() for oi, obj in enumerate(mt.objects) if oi != mt.goal_obj_index
            ]
            self._mjcf_xml = build_fr3_scene_mjcf(
                table_extents=self._table_extents,
                table_pos=self._table_pos,
                table_quat_wxyz=tq,
                target_friction=target_friction,
                mounted_task=mt,
                robot_mesh_paths=self._robot_meshes,
                camera_width=self.camera_width,
                camera_height=self.camera_height,
            )
            n_distractors = len(mt.objects) - 1
            category = mt.category
        else:
            # Built-in parametric workspace scene (zero external asset dependency)
            q_pre = self.DEFAULT_APPROACH_Q.copy()
            q_pre[0] += 0.05 * (task_id - 1.5)
            T_pre = np.asarray(_core.hand_pose(q_pre), dtype=np.float64)
            pre_off = float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"])
            p_grasp = T_pre[:3, 3] + pre_off * T_pre[:3, 2]
            grasp_pose = GraspPose(translation_m=p_grasp, rotation=T_pre[:3, :3])
            self._ga_grasps_pq7 = grasp_pose.to_pq7_wxyz()[None, :]

            target_center = p_grasp + 0.106 * T_pre[:3, 2]
            ped_top_z = float(target_center[2] - 0.5 * self._target_extents[2])
            ped_h = max(0.02, ped_top_z)
            self._static_boxes = [
                {
                    "name": "support_pedestal",
                    "extents": [0.16, 0.16, ped_h],
                    "pos": [float(target_center[0]), float(target_center[1]), 0.5 * ped_h],
                }
            ]
            if self.inject_obstacle_pos is not None:
                self._static_boxes.append({
                    "name": "scene_0",
                    "extents": [0.16, 0.16, 0.16],
                    "pos": [float(v) for v in self.inject_obstacle_pos],
                })
            self._distractor_boxes = [
                {"name": "distractor_0", "extents": [0.06, 0.06, 0.08], "pos": [0.45, -0.35, 0.04]}
            ]
            self._target_com = np.zeros(3, dtype=np.float64)
            self._distractor_coms = [np.zeros(3, dtype=np.float64)]
            self._table_extents = (1.10, 1.40, 0.10)
            self._table_pos = (0.35, 0.0, -0.05)
            self._table_tf = np.eye(4, dtype=np.float64)
            self._table_tf[:3, 3] = list(self._table_pos)
            self._mjcf_xml = build_fr3_scene_mjcf(
                table_extents=self._table_extents,
                table_pos=self._table_pos,
                target_extents=self._target_extents,
                target_pos=(float(target_center[0]), float(target_center[1]), float(target_center[2])),
                target_friction=target_friction,
                static_boxes=self._static_boxes,
                distractor_boxes=self._distractor_boxes,
                robot_mesh_paths=self._robot_meshes,
                camera_width=self.camera_width,
                camera_height=self.camera_height,
            )
            n_distractors = len(self._distractor_boxes)
            category = PUBLIC_TASKS.get((self._scene_name, self._task_id), "on_table")

        self._model = self._mj.MjModel.from_xml_string(self._mjcf_xml)
        self._data = self._mj.MjData(self._model)

        self._target_body_id = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_BODY, "target_obj")
        self._target_geom_id = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_GEOM, "target_geom")
        self._target_geom_ids = {
            gid
            for gid in range(self._model.ngeom)
            if int(self._model.geom_bodyid[gid]) == self._target_body_id
        }
        self._lf_geom_ids = {
            gid for nm in ("col_leftfinger", "col_leftfinger_stem")
            if (gid := self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_GEOM, nm)) >= 0
        }
        self._rf_geom_ids = {
            gid for nm in ("col_rightfinger", "col_rightfinger_stem")
            if (gid := self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_GEOM, nm)) >= 0
        }
        self._hand_body_id = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_BODY, "panda_hand")
        self._distractor_body_ids = [
            self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_BODY, f"distractor_{i}")
            for i in range(n_distractors)
        ]
        self._robot_geom_ids = set()
        for gid in range(self._model.ngeom):
            gname = self._mj.mj_id2name(self._model, self._mj.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith(("vis_panda", "vis_link", "vis_hand", "vis_lf", "vis_rf", "col_link", "col_hand", "col_left", "col_right")):
                self._robot_geom_ids.add(gid)

        q_start = self.DEFAULT_HOME.copy()
        if self.inject_start_invalid:
            q_start[5] = 0.0
        self._data.qpos[:7] = np.clip(q_start, FR3_Q_MIN, FR3_Q_MAX)
        self._data.qpos[7:9] = [0.04, 0.04]
        self._data.qvel[:] = 0.0
        self._mj.mj_forward(self._model, self._data)

        if self.render_mode == "live":
            import mujoco.viewer
            self._live_viewer = mujoco.viewer.launch_passive(self._model, self._data)

        # Snapshot spawn COM positions BEFORE init_steps to monitor opening-frame settling stability ("开局掉落")
        pre_tgt_pos = (
            self._data.xpos[self._target_body_id]
            + _quat_wxyz_to_mat(self._data.xquat[self._target_body_id]) @ self._target_com
        )
        pre_dist_pos = [
            self._data.xpos[bid] + _quat_wxyz_to_mat(self._data.xquat[bid]) @ com
            for bid, com in zip(self._distractor_body_ids, self._distractor_coms)
        ]

        init_steps = int(LOCKED_SIM_INVARIANTS["init_steps"])
        for _ in range(init_steps):
            self._step_control(self._data.qpos[:7].copy(), 0.04)
        self._record_frame(0)

        post_tgt_pos = (
            self._data.xpos[self._target_body_id]
            + _quat_wxyz_to_mat(self._data.xquat[self._target_body_id]) @ self._target_com
        )
        post_dist_pos = [
            self._data.xpos[bid] + _quat_wxyz_to_mat(self._data.xquat[bid]) @ com
            for bid, com in zip(self._distractor_body_ids, self._distractor_coms)
        ]
        target_drop_z_m = float(pre_tgt_pos[2] - post_tgt_pos[2])
        target_disp_m = float(np.linalg.norm(post_tgt_pos - pre_tgt_pos))
        dist_drops = [float(p0[2] - p1[2]) for p0, p1 in zip(pre_dist_pos, post_dist_pos)]
        dist_disps = [float(np.linalg.norm(p1 - p0)) for p0, p1 in zip(pre_dist_pos, post_dist_pos)]
        max_dist_drop_z_m = max(dist_drops) if dist_drops else 0.0
        max_dist_disp_m = max(dist_disps) if dist_disps else 0.0
        settle_dropped = bool(
            target_drop_z_m > 0.03
            or target_disp_m > 0.05
            or max_dist_drop_z_m > 0.03
            or max_dist_disp_m > 0.05
        )
        self._last_settle_diag = {
            "target_drop_z_m": round(target_drop_z_m, 6),
            "target_disp_m": round(target_disp_m, 6),
            "max_distractor_drop_z_m": round(max_dist_drop_z_m, 6),
            "max_distractor_disp_m": round(max_dist_disp_m, 6),
            "dropped": settle_dropped,
        }

        # Record post-settling reference points (object COM in world frame) for official e_threshold!
        self._init_distractor_ref_world = [
            self._data.xpos[bid] + _quat_wxyz_to_mat(self._data.xquat[bid]) @ com
            for bid, com in zip(self._distractor_body_ids, self._distractor_coms)
        ]
        q_init = q_start.copy() if self.inject_start_invalid else self._data.qpos[:7].copy()

        # Recompute live GA grasps after settling if mounted from real FetchBench assets
        if self._mounted_task is not None:
            g_spec = self._mounted_task.objects[self._mounted_task.goal_obj_index]
            T_live_tgt = np.eye(4, dtype=np.float64)
            T_live_tgt[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id])
            T_live_tgt[:3, 3] = self._data.xpos[self._target_body_id]
            if len(g_spec.ga_grasps_local) > 0:
                pq_live = [
                    GraspPose((T_live_tgt @ Tl)[:3, 3], (T_live_tgt @ Tl)[:3, :3]).to_pq7_wxyz()
                    for Tl in g_spec.ga_grasps_local
                ]
                self._ga_grasps_pq7 = np.asarray(pq_live, dtype=np.float64).reshape(-1, 7)

        # Build GT static scene list for C++ ExactAuditor (exact triangle OBJs when mounted!)
        base_static = [{"name": "table", "box_extents": list(self._table_extents), "world_from_mesh": self._table_tf.copy()}]
        if self._mounted_task is not None:
            for sp in self._mounted_task.scene_parts:
                base_static.append({
                    "name": sp.name,
                    "mesh_path": str(sp.mesh_path),
                    "world_from_mesh": sp.world_from_part.copy(),
                })
            dist_specs = [o for oi, o in enumerate(self._mounted_task.objects) if oi != self._mounted_task.goal_obj_index]
            for idx, (bid, dspec) in enumerate(zip(self._distractor_body_ids, dist_specs)):
                tf = np.eye(4, dtype=np.float64)
                tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[bid])
                tf[:3, 3] = self._data.xpos[bid]
                base_static.append({"name": f"distractor_{idx}", "mesh_path": str(dspec.mesh_path), "world_from_mesh": tf})
            tgt_tf = np.eye(4, dtype=np.float64)
            tgt_tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id])
            tgt_tf[:3, 3] = self._data.xpos[self._target_body_id]
            self._goal_static = {"name": "target", "mesh_path": self._carried_mesh_path, "world_from_mesh": tgt_tf}
        else:
            for sb in self._static_boxes:
                tf = np.eye(4, dtype=np.float64)
                tf[:3, 3] = sb["pos"]
                base_static.append({"name": sb["name"], "box_extents": list(sb["extents"]), "world_from_mesh": tf})
            for idx, bid in enumerate(self._distractor_body_ids):
                tf = np.eye(4, dtype=np.float64)
                tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[bid])
                tf[:3, 3] = self._data.xpos[bid]
                base_static.append({"name": f"distractor_{idx}", "box_extents": list(self._distractor_boxes[idx]["extents"]), "world_from_mesh": tf})
            tgt_tf = np.eye(4, dtype=np.float64)
            tgt_tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id])
            tgt_tf[:3, 3] = self._data.xpos[self._target_body_id]
            self._goal_static = {"name": "target", "box_extents": list(self._target_extents), "world_from_mesh": tgt_tf}

        self._gt_static_ret = [dict(x) for x in base_static]
        self._gt_static_app = [dict(x) for x in base_static] + [dict(self._goal_static)]

        return TaskInitState(
            scene_name=self._scene_name,
            task_id=self._task_id,
            category=category,
            q_init=q_init,
            init_eval=self.eval_state(),
            ga_grasps_pq7=self._ga_grasps_pq7.copy(),
            gt_static_scene=self._gt_static_app,
            gt_goal_static=self._goal_static,
            gt_world_meta={"settle_diag": dict(self._last_settle_diag)},
        )

    def _render_partial_cameras(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render real dual calibrated EGL depth + segmentation clouds in robot base frame."""
        if self._renderer is None:
            self._renderer = self._mj.Renderer(self._model, height=self.camera_height, width=self.camera_width)

        h, w = self.camera_height, self.camera_width
        d_min = float(LOCKED_SIM_INVARIANTS["camera"]["depth_min"])
        d_max = float(LOCKED_SIM_INVARIANTS["camera"]["depth_max"])

        scene_parts, goal_parts, extrinsics = [], [], []
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

        for cam_name in ("cam_left", "cam_right"):
            cid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_CAMERA, cam_name)
            fovy_rad = math.radians(float(self._model.cam_fovy[cid]))
            fy = 0.5 * h / math.tan(0.5 * fovy_rad)
            fx = fy
            cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

            self._renderer.disable_segmentation_rendering()
            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self._data, camera=cam_name)
            depth = np.asarray(self._renderer.render(), dtype=np.float64)

            self._renderer.disable_depth_rendering()
            self._renderer.enable_segmentation_rendering()
            self._renderer.update_scene(self._data, camera=cam_name)
            seg = np.asarray(self._renderer.render(), dtype=np.int32)[:, :, 0]
            self._renderer.disable_segmentation_rendering()

            # MuJoCo camera looks along -Z, +X right, +Y up
            valid = np.isfinite(depth) & (depth >= d_min) & (depth <= d_max) & (seg >= 0)
            z_cam = -depth[valid]
            x_cam = (xx[valid] - cx) * depth[valid] / fx
            y_cam = -(yy[valid] - cy) * depth[valid] / fy
            pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

            R_wc = self._data.cam_xmat[cid].reshape(3, 3).copy()
            t_wc = self._data.cam_xpos[cid].copy()
            T_wc = np.eye(4, dtype=np.float64)
            T_wc[:3, :3] = R_wc
            T_wc[:3, 3] = t_wc
            extrinsics.append(T_wc)

            pts_world = (pts_cam @ R_wc.T + t_wc[None, :]).astype(np.float32)
            seg_v = seg[valid]

            is_goal = seg_v == self._target_geom_id
            is_robot = np.isin(seg_v, list(self._robot_geom_ids))
            is_scene = (~is_goal) & (~is_robot)
            if np.any(is_goal):
                goal_parts.append(pts_world[is_goal])
            if np.any(is_scene):
                # Uniform stride subsample to keep RPC payloads fast & realistic
                sc = pts_world[is_scene]
                if len(sc) > 6000:
                    sc = sc[:: max(1, len(sc) // 6000)]
                scene_parts.append(sc)

        scene_xyz = np.concatenate(scene_parts, axis=0) if scene_parts else np.zeros((0, 3), dtype=np.float32)
        goal_xyz = np.concatenate(goal_parts, axis=0) if goal_parts else np.zeros((0, 3), dtype=np.float32)
        return scene_xyz, goal_xyz, np.stack(extrinsics, axis=0)

    def _get_camera_extrinsics(self) -> np.ndarray:
        exts = []
        for cam_name in ("cam_left", "cam_right"):
            cid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_CAMERA, cam_name)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = self._data.cam_xmat[cid].reshape(3, 3)
            T[:3, 3] = self._data.cam_xpos[cid]
            exts.append(T)
        return np.stack(exts, axis=0)

    def observe_approach(self, observation_kind: ObservationKind) -> Observation:
        if observation_kind == ObservationKind.PARTIAL_PC:
            sc_xyz, g_xyz, cam_ext = self._render_partial_cameras()
            return Observation(
                kind=observation_kind,
                scene_xyz=sc_xyz,
                goal_xyz=g_xyz,
                finger_m=float(np.clip(np.mean(self._data.qpos[7:9]), 0.0, 0.04)),
                pre_offset_m=float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"]),
                camera_extrinsics=cam_ext,
            )

        if self._mounted_task is not None:
            mt = self._mounted_task
            rng = np.random.default_rng(1000 + self._task_id)
            sc_parts = [_sample_box_points(self._table_extents, np.asarray(self._table_pos), 2048, rng)]
            scene_meshes = []
            for sp_i, sp in enumerate(mt.scene_parts):
                sc_parts.append(
                    np.asarray(_core.sample_surface_points(str(sp.mesh_path), sp.world_from_part, 4096, 100 + sp_i), dtype=np.float32)
                )
                if observation_kind == ObservationKind.MESH:
                    v, f = _core.load_mesh(str(sp.mesh_path))
                    scene_meshes.append(MeshAsset(sp.name, v.astype(np.float32), f.astype(np.int32), sp.world_from_part.copy()))
            dist_specs = [o for oi, o in enumerate(mt.objects) if oi != mt.goal_obj_index]
            for idx, (bid, dspec) in enumerate(zip(self._distractor_body_ids, dist_specs)):
                tf = np.eye(4, dtype=np.float64)
                tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[bid])
                tf[:3, 3] = self._data.xpos[bid]
                sc_parts.append(
                    np.asarray(_core.sample_surface_points(str(dspec.mesh_path), tf, 1024, 300 + idx), dtype=np.float32)
                )
                if observation_kind == ObservationKind.MESH:
                    v, f = _core.load_mesh(str(dspec.mesh_path))
                    scene_meshes.append(MeshAsset(f"distractor_{idx}", v.astype(np.float32), f.astype(np.int32), tf))

            tgt_tf = np.eye(4, dtype=np.float64)
            tgt_tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id])
            tgt_tf[:3, 3] = self._data.xpos[self._target_body_id]
            goal_xyz = np.asarray(_core.sample_surface_points(self._carried_mesh_path, tgt_tf, 2048, 500 + self._task_id), dtype=np.float32)
            goal_mesh, cuboids = None, None
            if observation_kind == ObservationKind.MESH:
                tv, tf_idx = _core.load_mesh(self._carried_mesh_path)
                goal_mesh = MeshAsset("target", tv.astype(np.float32), tf_idx.astype(np.int32), tgt_tf)
                cuboids = [CuboidAsset("table", self._table_extents, self._table_tf.copy())]
            return Observation(
                kind=observation_kind,
                scene_xyz=np.concatenate(sc_parts, axis=0),
                goal_xyz=goal_xyz,
                finger_m=0.04,
                pre_offset_m=float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"]),
                camera_extrinsics=self._get_camera_extrinsics(),
                scene_meshes=scene_meshes if observation_kind == ObservationKind.MESH else None,
                goal_mesh=goal_mesh,
                cuboids=cuboids,
            )

        rng = np.random.default_rng(1000 + self._task_id)
        sc_parts = [_sample_box_points(self._table_extents, np.asarray(self._table_pos), 256, rng)]
        scene_meshes = []
        for sb in self._static_boxes:
            sc_parts.append(_sample_box_points(tuple(sb["extents"]), np.asarray(sb["pos"]), 128, rng))
            if observation_kind == ObservationKind.MESH:
                v, f = _box_mesh_arrays(tuple(sb["extents"]))
                tf = np.eye(4); tf[:3, 3] = sb["pos"]
                scene_meshes.append(MeshAsset(sb["name"], v, f, tf))
        for idx, bid in enumerate(self._distractor_body_ids):
            ext = tuple(self._distractor_boxes[idx]["extents"])
            sc_parts.append(_sample_box_points(ext, self._data.xpos[bid], 96, rng))
            if observation_kind == ObservationKind.MESH:
                v, f = _box_mesh_arrays(ext)
                tf = np.eye(4); tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[bid]); tf[:3, 3] = self._data.xpos[bid]
                scene_meshes.append(MeshAsset(f"distractor_{idx}", v, f, tf))

        tgt_pos = self._data.xpos[self._target_body_id].copy()
        goal_xyz = _sample_box_points(self._target_extents, tgt_pos, 256, rng)
        goal_mesh, cuboids = None, None
        if observation_kind == ObservationKind.MESH:
            tv, tf_idx = _box_mesh_arrays(self._target_extents)
            ttf = np.eye(4); ttf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id]); ttf[:3, 3] = tgt_pos
            goal_mesh = MeshAsset("target", tv, tf_idx, ttf)
            tb_tf = np.eye(4); tb_tf[:3, 3] = list(self._table_pos)
            cuboids = [CuboidAsset("table", self._table_extents, tb_tf)]

        return Observation(
            kind=observation_kind,
            scene_xyz=np.concatenate(sc_parts, axis=0),
            goal_xyz=goal_xyz,
            finger_m=0.04,
            pre_offset_m=float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"]),
            camera_extrinsics=self._get_camera_extrinsics(),
            scene_meshes=scene_meshes if observation_kind == ObservationKind.MESH else None,
            goal_mesh=goal_mesh,
            cuboids=cuboids,
        )

    def execute_arm(self, commands_f32: np.ndarray, gripper_state: int) -> np.ndarray:
        # Negative target (-0.025m) while closed maintains full 35 N aligned clamping force even on thin <10mm objects
        # (matching official FetchBench velocity-controlled gripper steady-state clamp 700*0.05 = 35 N; joint stops at 0.0m).
        f_target = 0.04 if (gripper_state >= 0 or self.inject_slip or self.inject_retract_slip) else -0.025
        phase_id = 1 if gripper_state == 0 else 5
        fingers = np.empty((len(commands_f32), 2), dtype="<f4")
        stride = max(2, len(commands_f32) // 90)
        for i in range(len(commands_f32)):
            fingers[i] = self._data.qpos[7:9].astype("<f4")
            self._step_control(commands_f32[i].astype(np.float64), f_target)
            if self.record_replay and (i % stride == 0 or i == len(commands_f32) - 1):
                self._record_frame(phase_id)
        if gripper_state == 0:
            self._approach_done = True
            if self.inject_approach_e_fail and self._distractor_body_ids:
                # Physically displace distractor beyond e_threshold (0.10m)
                adr = int(self._model.jnt_qposadr[self._model.body_jntadr[self._distractor_body_ids[0]]])
                self._data.qpos[adr] += 0.25
                self._mj.mj_forward(self._model, self._data)
        else:
            self._in_retrieval = True
            if self.inject_final_e_fail and self._distractor_body_ids:
                adr = int(self._model.jnt_qposadr[self._model.body_jntadr[self._distractor_body_ids[0]]])
                self._data.qpos[adr] += 0.25
                self._mj.mj_forward(self._model, self._data)
        return fingers

    def eval_state(self) -> EvalFlags:
        th = LOCKED_SIM_INVARIANTS["thresholds"]
        # Official FetchBench (fetch_base.py:1090-1110): evaluate object COM in robot base frame!
        obj_pos = (
            self._data.xpos[self._target_body_id]
            + _quat_wxyz_to_mat(self._data.xquat[self._target_body_id]) @ self._target_com
        )
        z_ok = bool(obj_pos[2] >= th["z_threshold"])
        x_ok = bool(obj_pos[0] <= th["x_threshold"])
        max_disp = 0.0
        for bid, com, init_ref in zip(self._distractor_body_ids, self._distractor_coms, self._init_distractor_ref_world):
            cur_ref = self._data.xpos[bid] + _quat_wxyz_to_mat(self._data.xquat[bid]) @ com
            max_disp = max(max_disp, float(np.linalg.norm(cur_ref - init_ref)))
        e_ok = bool(max_disp < th["e_threshold"])
        return EvalFlags(z=z_ok, x=x_ok, e=e_ok)

    def execute_grasp_sequence(self) -> GraspOutcome:
        pre_off = float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"])
        overshoot = float(LOCKED_SIM_INVARIANTS["grasp_overshoot_ratio"])
        retract_off = float(LOCKED_SIM_INVARIANTS["retract_offset"])
        n_cart = int(LOCKED_SIM_INVARIANTS["num_cartesian_steps"])
        n_rep = int(LOCKED_SIM_INVARIANTS["num_osc_repeat"])
        grip_steps = int(LOCKED_SIM_INVARIANTS["gripper_steps"])

        # 1. Smooth Cartesian linear insertion (+42 mm along panda_hand +Z)
        q_cur = self._data.qpos[:7].copy()
        T_cur = np.asarray(_core.hand_pose(q_cur), dtype=np.float64)
        total_ins = n_cart * n_rep
        step_k = 0
        for s in range(1, n_cart + 1):
            frac = float(s) / n_cart
            T_step = T_cur.copy()
            T_step[:3, 3] = T_cur[:3, 3] + (frac * pre_off * overshoot) * T_cur[:3, 2]
            q_prev = q_cur.copy()
            q_step = _solve_dls_ik_step(T_step, q_prev)
            for r_i in range(1, n_rep + 1):
                alpha = float(r_i) / n_rep
                self._step_control((1.0 - alpha) * q_prev + alpha * q_step, 0.04)
                step_k += 1
                if self.record_replay and (step_k % 2 == 0 or step_k == total_ins):
                    self._record_frame(2)
            q_cur = self._data.qpos[:7].copy()

        # 2. Close gripper (90 steps, velocity-capped ramp to -0.025m clamp target with 35 N force limit)
        q_hold = self._data.qpos[:7].copy()
        for k in range(grip_steps):
            f_cmd = 0.04 if self.inject_slip else max(-0.025, 0.04 - (k + 1) * (0.1 / 60.0))
            self._step_control(q_hold, f_cmd)
            if self.record_replay and ((k + 1) % 3 == 0 or k == grip_steps - 1):
                self._record_frame(3)

        lf_g, rf_g = self._finger_target_contact_forces()
        grasp_left = (lf_g > 1.0) and (not self.inject_slip)
        grasp_right = (rf_g > 1.0) and (not self.inject_slip)

        # 3. Smooth Cartesian retract (+20 mm along world +Z)
        if self.inject_slip or self.inject_retract_slip:
            # Physically keep fingers open during retract to trigger real drop!
            f_ret = 0.04
        else:
            f_ret = -0.025

        T_post_close = np.asarray(_core.hand_pose(q_hold), dtype=np.float64)
        q_r = q_hold.copy()
        step_r = 0
        for s in range(1, n_cart + 1):
            frac = float(s) / n_cart
            T_step = T_post_close.copy()
            T_step[2, 3] += frac * retract_off
            q_prev = q_r.copy()
            q_step = _solve_dls_ik_step(T_step, q_prev)
            for r_i in range(1, n_rep + 1):
                alpha = float(r_i) / n_rep
                self._step_control((1.0 - alpha) * q_prev + alpha * q_step, f_ret)
                step_r += 1
                if self.record_replay and (step_r % 2 == 0 or step_r == total_ins):
                    self._record_frame(4)
            q_r = self._data.qpos[:7].copy()

        lf_r, rf_r = self._finger_target_contact_forces()
        retract_left = (lf_r > 1.0) and (not self.inject_retract_slip)
        retract_right = (rf_r > 1.0) and (not self.inject_retract_slip)

        # Compute evaluator-private true hand_from_object
        T_hand = np.eye(4, dtype=np.float64)
        T_hand[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._hand_body_id])
        T_hand[:3, 3] = self._data.xpos[self._hand_body_id]
        T_obj = np.eye(4, dtype=np.float64)
        T_obj[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id])
        T_obj[:3, 3] = self._data.xpos[self._target_body_id]
        hfo_true = np.linalg.inv(T_hand) @ T_obj

        return GraspOutcome(
            grasp_contact_left=grasp_left,
            grasp_contact_right=grasp_right,
            retract_contact_left=retract_left,
            retract_contact_right=retract_right,
            q_post=self._data.qpos[:7].copy(),
            finger_m=float(np.clip(np.mean(self._data.qpos[7:9]), 0.0, 0.04)),
            hand_from_object_true=hfo_true,
            gt_static_scene_retrieval=[dict(x) for x in self._gt_static_ret],
            carried_mesh_path=self._carried_mesh_path,
            carried_box_extents=None if self._carried_mesh_path else self._target_extents,
        )

    def observe_retrieval(
        self, observation_kind: ObservationKind, grasp_outcome: GraspOutcome
    ) -> tuple[Observation, GraspContext]:
        T_hand = np.asarray(_core.hand_pose(grasp_outcome.q_post), dtype=np.float64)
        z_lift = float(LOCKED_SIM_INVARIANTS["attach_object_z_offset"])

        if observation_kind == ObservationKind.PARTIAL_PC:
            sc_xyz, goal_world, cam_ext = self._render_partial_cameras()
            if self.inject_empty_partial_retrieval_goal or len(goal_world) == 0:
                goal_in_hand = np.zeros((0, 3), dtype=np.float32)
            else:
                goal_in_hand = (
                    (goal_world.astype(np.float64) + np.array([[0.0, 0.0, z_lift]]) - T_hand[:3, 3]) @ T_hand[:3, :3]
                ).astype(np.float32)
            obs = Observation(
                kind=observation_kind,
                scene_xyz=sc_xyz,
                goal_xyz=goal_in_hand,
                finger_m=grasp_outcome.finger_m,
                pre_offset_m=float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"]),
                camera_extrinsics=cam_ext,
            )
            gctx = GraspContext(
                finger_m=grasp_outcome.finger_m,
                hand_pose_4x4=T_hand,
                attach_z_offset_m=z_lift,
                observed_goal_in_hand_xyz=goal_in_hand,
                goal_mesh_in_hand=None,
            )
            return obs, gctx

        # Mesh / Full-PC
        obs_app_like = self.observe_approach(observation_kind)
        if self._carried_mesh_path:
            tgt_tf = np.eye(4, dtype=np.float64)
            tgt_tf[:3, :3] = _quat_wxyz_to_mat(self._data.xquat[self._target_body_id])
            tgt_tf[:3, 3] = self._data.xpos[self._target_body_id]
            tgt_world = np.asarray(_core.sample_surface_points(self._carried_mesh_path, tgt_tf, 1024, 700 + self._task_id), dtype=np.float64)
        else:
            rng = np.random.default_rng(2000 + self._task_id)
            tgt_world = _sample_box_points(self._target_extents, self._data.xpos[self._target_body_id], 128, rng).astype(np.float64)
        goal_in_hand = (
            (tgt_world + np.array([[0.0, 0.0, z_lift]]) - T_hand[:3, 3]) @ T_hand[:3, :3]
        ).astype(np.float32)
        goal_mesh_in_hand = None
        if observation_kind == ObservationKind.MESH:
            if self._carried_mesh_path:
                tv, tf_idx = _core.load_mesh(self._carried_mesh_path)
                tv, tf_idx = tv.astype(np.float32), tf_idx.astype(np.int32)
            else:
                tv, tf_idx = _box_mesh_arrays(self._target_extents)
            T_shifted = grasp_outcome.hand_from_object_true.copy()
            T_shifted[:3, 3] += T_hand[:3, :3].T @ np.array([0.0, 0.0, z_lift])
            goal_mesh_in_hand = MeshAsset("carried_object", tv, tf_idx, T_shifted)

        obs = Observation(
            kind=observation_kind,
            scene_xyz=obs_app_like.scene_xyz,
            goal_xyz=goal_in_hand,
            finger_m=grasp_outcome.finger_m,
            pre_offset_m=obs_app_like.pre_offset_m,
            camera_extrinsics=obs_app_like.camera_extrinsics,
            scene_meshes=obs_app_like.scene_meshes,
            goal_mesh=goal_mesh_in_hand,
            cuboids=obs_app_like.cuboids,
        )
        gctx = GraspContext(
            finger_m=grasp_outcome.finger_m,
            hand_pose_4x4=T_hand,
            attach_z_offset_m=z_lift,
            observed_goal_in_hand_xyz=goal_in_hand,
            goal_mesh_in_hand=goal_mesh_in_hand,
        )
        return obs, gctx

    def hold_and_eval(self) -> EvalFlags:
        eval_steps = int(LOCKED_SIM_INVARIANTS["eval_steps"])
        q_hold = self._data.qpos[:7].copy()
        for k in range(eval_steps):
            self._step_control(q_hold, -0.025)
            if self.record_replay and (k % 20 == 0 or k == eval_steps - 1):
                self._record_frame(6)
        return self.eval_state()

    def get_replay_trace(self) -> Optional[dict[str, Any]]:
        if not self.record_replay or not self._replay_q:
            return None
        return {
            "q_actual": np.asarray(self._replay_q, dtype="<f4"),
            "obj_poses": np.asarray(self._replay_obj, dtype="<f4"),
            "phase_id": np.asarray(self._replay_phase, dtype=np.int32),
            "mjcf_xml": self._mjcf_xml,
            "scene_boxes": [
                {"name": "table", "extents": list(self._table_extents), "pos": list(self._table_pos)},
                *self._static_boxes,
            ],
            "target_box_extents": list(self._target_extents),
        }

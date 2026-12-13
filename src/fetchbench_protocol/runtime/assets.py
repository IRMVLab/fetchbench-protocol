"""Official FetchBench `assets/` directory mounter (compatible with InfiniSceneLoader format).

Supports mounting a real FetchBench `assets/` directory containing:
  - `Task/<scene_name>/{asset_config.json, rearrange_config.npz, task_config.npz}`
    (or `Task/benchmark_eval/<scene_name>/...`)
  - `benchmark_scenes/<SceneType>/assets/scene_<idx>/{metadata.npy, *.obj}`
  - `benchmark_objects/<Cat>/<ID>/{mesh.obj, metadata.npy, grasp_poses.{h5,npy}, isaac_label_cvx_4part.npy}`

Automatically transforms all actors from FetchBench world frame into robot base frame,
splits multi-component scene OBJs into separate convex parts for MuJoCo physics safety,
and filters GA grasp poses using official `isaac_label_cvx_4part` when present.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional
import xml.etree.ElementTree as ET

import numpy as np

from fetchbench_protocol.types import GraspPose

# Official FetchBench ACRONYM -> panda_hand +90 deg Z rotation (load_utils.py:198-201)
_GRASP_FRAME_FIX = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [1.0,  0.0, 0.0, 0.0],
    [0.0,  0.0, 1.0, 0.0],
    [0.0,  0.0, 0.0, 1.0],
], dtype=np.float64)


def _pose13_xyzw_to_tf(vec: np.ndarray) -> np.ndarray:
    """Convert Isaac Gym 7/13-element [x, y, z, qx, qy, qz, qw, ...] to 4x4 float64 transform."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    x, y, z, qx, qy, qz, qw = arr[:7]
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)
    T[:3, 3] = [x, y, z]
    return T


def _tf_to_pq7_wxyz(T: np.ndarray) -> np.ndarray:
    return GraspPose(translation_m=T[:3, 3], rotation=T[:3, :3]).to_pq7_wxyz()


# Official FetchBench-CORL2024 mapping: public scene name -> relative dir under assets/Task/
OFFICIAL_PUBLIC_SCENE_PATHS: dict[str, str] = {
    "RigidObjCellShelfDesk_0": "benchmark_eval/CellShelfDesk/CellShelfDeskSceneFactory_20",
    "RigidObjDeskWall_0": "benchmark_eval/DeskWall/DeskWallSceneFactory_25",
    "RigidObjDesk_0": "benchmark_eval/Desk/DeskSceneFactory_48",
    "RigidObjDoubleDoorCabinet_0": "benchmark_eval/DoubleDoorCabinet/DoubleDoorCabinetSceneFactory_40",
    "RigidObjDrawerShelf_0": "benchmark_eval/DrawerShelf/DrawerShelfSceneFactory_17",
    "RigidObjDrawer_0": "benchmark_eval/Drawer/DrawerSceneFactory_15",
    "RigidObjEketShelf_0": "benchmark_eval/EketShelf/EketShelfSceneFactory_18",
    "RigidObjLargeShelfDesk_0": "benchmark_eval/LargeShelfDesk/LargeShelfDeskSceneFactory_9",
    "RigidObjLargeShelf_0": "benchmark_eval/LargeShelf/LargeShelfSceneFactory_11",
    "RigidObjLayerShelf_0": "benchmark_eval/LayerShelf/LayerShelfSceneFactory_1",
    "RigidObjRoundTable_0": "benchmark_eval/RoundTable/RoundTableSceneFactory_31",
    "RigidObjSingleDoorCabinetDesk_0": "benchmark_eval/SingleDoorCabinetDesk/SingleDoorCabinetDeskSceneFactory_24",
    "RigidObjTriangleShelfDesk_0": "benchmark_eval/TriangleShelfDesk/TriangleShelfDeskSceneFactory_15",
}


def _ensure_valid_mujoco_collider(obj_path: Path, cache_dir: Path) -> Optional[Path]:
    """Ensure a collider OBJ has non-degenerate 3D volume for MuJoCo convex hull (thickening flat panels)."""
    raw_lines = obj_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    verts = []
    for ln in raw_lines:
        if ln.startswith("v "):
            parts = ln.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3:
        return None
    V = np.asarray(verts, dtype=np.float64)
    Vc = V - V.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(Vc, full_matrices=False)
    if len(s) < 2 or s[1] < 1e-5:
        return None  # Degenerate point/line sliver
    if len(s) >= 3 and s[2] >= 2e-4:
        return obj_path  # Already valid 3D convex mesh

    # Coplanar 2D panel -> thicken by +/-0.5 mm along plane normal into a cached 3D convex hull
    import trimesh

    h = hashlib.sha256(str(obj_path.resolve()).encode("utf-8")).hexdigest()[:12]
    out_dir = cache_dir / "coplanar_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{obj_path.stem}_{h}.obj"
    if out_p.is_file():
        return out_p
    normal = vt[-1] if len(vt) >= 3 else np.array([0.0, 0.0, 1.0])
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    pts3d = np.vstack([V + 0.0005 * normal[None, :], V - 0.0005 * normal[None, :]])
    hull = trimesh.Trimesh(vertices=pts3d, process=False).convex_hull
    if len(hull.faces) < 4:
        return None
    hull.export(str(out_p))
    return out_p


def _parse_urdf_collision_meshes(
    urdf_path: Path, cache_dir: Path, link_name: Optional[str] = None
) -> list[Path]:
    """Read official FetchBench pre-decomposed convex collision OBJs from `asset.urdf` or `mesh.urdf`."""
    if not urdf_path.is_file():
        return []
    try:
        root = ET.parse(str(urdf_path)).getroot()
    except ET.ParseError:
        return []
    base = urdf_path.parent
    out: list[Path] = []
    for lk in root.findall("link"):
        if link_name is not None and lk.get("name") != link_name:
            continue
        for col in lk.findall("collision"):
            mesh_el = col.find("./geometry/mesh")
            if mesh_el is None:
                continue
            fn = mesh_el.get("filename", "").strip()
            if not fn:
                continue
            p = (base / fn).resolve()
            if p.is_file():
                valid_p = _ensure_valid_mujoco_collider(p, cache_dir)
                if valid_p is not None:
                    out.append(valid_p)
    return out


@dataclass
class MountedObjectSpec:
    name: str
    mesh_path: Path
    world_from_obj: np.ndarray        # (4, 4) in robot base frame
    com_local: np.ndarray             # (3,) reference point for official e_threshold
    density: float = 150.0
    friction: float = 1.0
    ga_grasps_local: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 4), dtype=np.float64))
    collision_part_paths: list[Path] = field(default_factory=list)


@dataclass
class MountedScenePart:
    name: str
    mesh_path: Path                   # Original exact OBJ (for C++ ExactAuditor & visual)
    collision_part_paths: list[Path]  # Split convex/component OBJs (safe for MuJoCo physics!)
    world_from_part: np.ndarray       # (4, 4) in robot base frame


@dataclass
class MountedTaskSpec:
    scene_name: str
    task_id: int
    category: str
    goal_obj_index: int
    table_dim: tuple[float, float, float]
    world_from_table: np.ndarray      # (4, 4) in robot base frame
    scene_parts: list[MountedScenePart]
    objects: list[MountedObjectSpec]
    camera_lookats: list[tuple[np.ndarray, np.ndarray]]  # list of (eye_xyz, target_xyz) in robot base frame
    ga_grasps_pq7: np.ndarray         # (K, 7) wxyz in robot base frame
    floor_z_rb: float = -0.75         # World floor plane Z=0 expressed in robot base frame


def _decompose_concave_component(mesh: Any, trimesh_mod: Any) -> list[Any]:
    """Decompose a single welded non-convex mesh into convex sub-hulls so MuJoCo never seals cavities.

    Uses CoACD when installed; otherwise extracts coplanar planar face patches (`trimesh.graph.facets`)
    and converts each patch into an inward-offset thin convex slab so hollow shelves, drawers,
    baskets, and slanted triangle shelves keep 100% open interior cavities.
    """
    try:
        hull_vol = float(mesh.convex_hull.volume)
        mesh_vol = abs(float(mesh.volume)) if mesh.is_watertight else 0.0
        is_concave = (not bool(mesh.is_convex)) and (
            (not bool(mesh.is_watertight)) or (hull_vol > 1.15 * max(mesh_vol, 1e-9))
        )
    except Exception:
        is_concave = False

    if not is_concave:
        return [mesh]

    # Prefer CoACD if installed on the host
    try:
        import coacd

        c_mesh = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
        hulls = coacd.run_coacd(c_mesh, threshold=0.05)
        out = [trimesh_mod.Trimesh(vertices=v, faces=f, process=False) for v, f in hulls if len(f) >= 4]
        if out:
            return out
    except ImportError:
        pass
    except Exception:
        pass

    # Pure-Python trimesh coplanar-facet convex slab fallback (zero extra dependencies!)
    facets = trimesh_mod.graph.facets(mesh)
    grouped_faces: set[int] = set()
    face_groups: list[np.ndarray] = []
    for fgroup in facets:
        arr = np.asarray(fgroup, dtype=np.int64)
        if len(arr) > 0:
            face_groups.append(arr)
            grouped_faces.update(arr.tolist())
    # Include any remaining ungrouped single triangles
    all_faces = set(range(len(mesh.faces)))
    leftover = sorted(all_faces - grouped_faces)
    for fi in leftover:
        face_groups.append(np.array([fi], dtype=np.int64))

    slab_depth = 0.002  # 2mm inward slab thickness
    is_wt = bool(mesh.is_watertight)
    convex_parts: list[Any] = []
    for fg in face_groups:
        sub_faces = mesh.faces[fg]
        v_ids = np.unique(sub_faces.reshape(-1))
        pts = np.asarray(mesh.vertices[v_ids], dtype=np.float64)
        if len(pts) < 3:
            continue
        normals = np.asarray(mesh.face_normals[fg], dtype=np.float64)
        areas = np.asarray(mesh.area_faces[fg], dtype=np.float64)
        n_avg = np.sum(normals * areas[:, None], axis=0)
        n_norm = float(np.linalg.norm(n_avg))
        if n_norm < 1e-10:
            continue
        n_unit = n_avg / n_norm
        if is_wt:
            # Extrude strictly inward into the solid wall so interior cavity is NEVER intruded!
            slab_pts = np.vstack([pts, pts - slab_depth * n_unit[None, :]])
        else:
            slab_pts = np.vstack([pts + 0.5 * slab_depth * n_unit[None, :], pts - 0.5 * slab_depth * n_unit[None, :]])
        try:
            slab = trimesh_mod.Trimesh(vertices=slab_pts, process=False).convex_hull
            if len(slab.faces) >= 4 and float(slab.volume) > 1e-11:
                convex_parts.append(slab)
        except Exception:
            continue

    return convex_parts if convex_parts else [mesh]


def _split_obj_for_mujoco(obj_path: Path, cache_dir: Path) -> list[Path]:
    """Split disconnected & concave scene OBJs into convex sub-meshes so MuJoCo never seals cavities."""
    try:
        import trimesh
    except ImportError:
        return [obj_path]

    raw_bytes = obj_path.read_bytes()
    h = hashlib.sha256(str(obj_path.resolve()).encode("utf-8") + raw_bytes).hexdigest()[:14]
    part_dir = cache_dir / f"{obj_path.stem}_v2_{h}"
    marker = part_dir / "_done.json"
    if marker.is_file():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        paths = [Path(p) for p in saved]
        if paths and all(p.is_file() for p in paths):
            return paths

    loaded = trimesh.load(str(obj_path), process=False, skip_materials=True)
    meshes = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
    components: list[Any] = []
    for m in meshes:
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            continue
        sub = m.split(only_watertight=False)
        components.extend(sub if sub else [m])

    parts: list[Any] = []
    for comp in components:
        parts.extend(_decompose_concave_component(comp, trimesh))

    if len(parts) <= 1 and parts and parts[0] is components[0]:
        return [obj_path]

    part_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []
    for idx, p in enumerate(parts):
        if len(p.faces) < 4:
            continue
        fp = part_dir / f"part_{idx}.obj"
        p.export(str(fp))
        out_paths.append(fp)
    if not out_paths:
        return [obj_path]
    marker.write_text(json.dumps([str(p) for p in out_paths]), encoding="utf-8")
    return out_paths


class FetchBenchAssetLoader:
    """Mount an official FetchBench `assets/` directory cleanly without Isaac Gym."""

    def __init__(self, assets_root: str | Path, *, cache_dir: Optional[Path] = None) -> None:
        self.root = Path(assets_root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"FetchBench assets_root does not exist: {self.root}")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (self.root / ".fb_mj_cache")

    def _resolve_task_dir(self, scene_name: str) -> Path:
        candidates = [
            self.root / "Task" / scene_name,
            self.root / "Task" / "benchmark_eval" / scene_name,
            self.root / "Task" / "benchmark" / scene_name,
            self.root / scene_name,
        ]
        if scene_name in OFFICIAL_PUBLIC_SCENE_PATHS:
            rel = OFFICIAL_PUBLIC_SCENE_PATHS[scene_name]
            candidates.insert(0, self.root / "Task" / rel)
            candidates.insert(1, self.root / rel)
        for c in candidates:
            if (c / "asset_config.json").is_file() and (c / "task_config.npz").is_file():
                return c
        raise FileNotFoundError(
            f"FetchBench scene {scene_name!r} (asset_config.json + task_config.npz) not found under {self.root}/Task"
        )

    def _resolve_asset_subpath(self, raw_root: str, kind: str) -> Path:
        """Remap upstream paths like '/.../benchmark_scenes/X/assets/scene_0' onto local `self.root`."""
        p = Path(raw_root)
        if p.is_dir():
            return p
        parts = raw_root.replace("\\", "/").split("/")
        anchors = (
            ("benchmark_scenes", "scenes") if kind == "scene" else ("benchmark_objects", "objects")
        )
        for anchor in anchors:
            if anchor in parts:
                idx = parts.index(anchor)
                rel = Path(*parts[idx:])
                cand = self.root / rel
                if cand.is_dir():
                    return cand
        raise FileNotFoundError(f"Could not remap FetchBench {kind} asset path {raw_root!r} under {self.root}")

    @staticmethod
    def _load_object_grasps(obj_dir: Path, *, use_isaac_force_label: bool = True, max_grasps: int = 200) -> np.ndarray:
        h5_path = obj_dir / "grasp_poses.h5"
        npy_path = obj_dir / "grasp_poses.npy"
        if h5_path.is_file():
            import h5py
            with h5py.File(str(h5_path), "r") as f:
                T = np.asarray(f["grasps/transforms"], dtype=np.float64)
            T = T @ _GRASP_FRAME_FIX
        elif npy_path.is_file():
            raw = np.load(str(npy_path), allow_pickle=True)
            T = np.asarray(raw.tolist() if raw.ndim == 0 else raw, dtype=np.float64).reshape(-1, 4, 4)
            T = T @ _GRASP_FRAME_FIX
        else:
            return np.zeros((0, 4, 4), dtype=np.float64)

        lbl_path = obj_dir / "isaac_label_cvx_4part.npy"
        if use_isaac_force_label and lbl_path.is_file():
            lbl_raw = np.load(str(lbl_path), allow_pickle=True)
            lbl = lbl_raw.tolist() if lbl_raw.ndim == 0 else lbl_raw
            if isinstance(lbl, dict):
                mask = np.asarray(lbl.get("force_label", lbl.get("success", np.ones(len(T)))), dtype=bool).reshape(-1)
            else:
                mask = np.asarray(lbl, dtype=bool).reshape(-1)
            if len(mask) == len(T) and np.any(mask):
                T = T[mask]

        if len(T) > max_grasps:
            idx = np.linspace(0, len(T) - 1, num=max_grasps, dtype=int)
            T = T[idx]
        return T

    def load_task(self, scene_name: str, task_id: int, *, max_grasps: int = 200) -> MountedTaskSpec:
        tdir = self._resolve_task_dir(scene_name)
        asset_cfg = json.loads((tdir / "asset_config.json").read_text(encoding="utf-8"))
        task_npz = np.load(str(tdir / "task_config.npz"), allow_pickle=True)

        init_states = np.asarray(task_npz["task_init_state"], dtype=np.float64)
        obj_indices = np.asarray(task_npz["task_obj_index"], dtype=np.int64).reshape(-1)
        obj_labels = task_npz["task_obj_label"].reshape(-1)
        cam_poses_all = np.asarray(task_npz["task_camera_pose"], dtype=np.float64)

        if not (0 <= task_id < len(init_states)):
            raise IndexError(f"task_id={task_id} out of range for {scene_name} (n={len(init_states)})")

        # Actor ordering in official FetchBench: [0=robot, 1=table, 2=scene, 3..=objects]
        st_task = init_states[task_id]
        T_w_robot = _pose13_xyzw_to_tf(st_task[0])
        T_rb_w = np.linalg.inv(T_w_robot)
        T_rb_table = T_rb_w @ _pose13_xyzw_to_tf(st_task[1])
        T_rb_scene = T_rb_w @ _pose13_xyzw_to_tf(st_task[2])

        table_dim_raw = asset_cfg["robot_config"]["table_dim"]
        table_dim = (float(table_dim_raw[0]), float(table_dim_raw[1]), float(table_dim_raw[2]))

        # Scene mesh parts (prefer official pre-decomposed convex colliders from asset.urdf when present!)
        sc_dir = self._resolve_asset_subpath(asset_cfg["scene_config"]["asset_root"], "scene")
        sc_meta = np.load(str(sc_dir / "metadata.npy"), allow_pickle=True).tolist()
        sc_urdf = sc_dir / str(asset_cfg["scene_config"].get("urdf_file", "asset.urdf"))
        scene_parts: list[MountedScenePart] = []
        for j, stem in enumerate(sc_meta):
            obj_p = sc_dir / f"{stem}.obj"
            if not obj_p.is_file():
                raise FileNotFoundError(f"Scene mesh part missing: {obj_p}")
            urdf_cols = _parse_urdf_collision_meshes(sc_urdf, self.cache_dir, link_name=str(stem))
            col_parts = urdf_cols if urdf_cols else _split_obj_for_mujoco(obj_p, self.cache_dir)
            scene_parts.append(
                MountedScenePart(
                    name=f"scene_{j}",
                    mesh_path=obj_p,
                    collision_part_paths=col_parts,
                    world_from_part=T_rb_scene.copy(),
                )
            )

        # Objects (prefer official pre-decomposed convex colliders from mesh.urdf when present!)
        objects: list[MountedObjectSpec] = []
        for oi, ocfg in enumerate(asset_cfg["object_config"]):
            odir = self._resolve_asset_subpath(ocfg["asset_root"], "object")
            mesh_p = odir / "mesh.obj"
            if not mesh_p.is_file():
                raise FileNotFoundError(f"Object mesh missing: {mesh_p}")
            ometa_p = odir / "metadata.npy"
            if ometa_p.is_file():
                ometa = np.load(str(ometa_p), allow_pickle=True).tolist()
                com = np.asarray(ometa.get("com", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
            else:
                com = np.zeros(3, dtype=np.float64)
            T_rb_obj = T_rb_w @ _pose13_xyzw_to_tf(st_task[3 + oi])
            grasps_local = self._load_object_grasps(odir, max_grasps=max_grasps)
            obj_urdf = odir / str(ocfg.get("urdf_file", "mesh.urdf"))
            obj_cols = _parse_urdf_collision_meshes(obj_urdf, self.cache_dir)
            objects.append(
                MountedObjectSpec(
                    name=str(ocfg.get("name", f"obj_{oi}")),
                    mesh_path=mesh_p,
                    world_from_obj=T_rb_obj,
                    com_local=com,
                    density=float(ocfg.get("density", 150.0)),
                    friction=float(ocfg.get("friction", 1.0)),
                    ga_grasps_local=grasps_local,
                    collision_part_paths=obj_cols if obj_cols else [mesh_p],
                )
            )

        g_idx = int(obj_indices[task_id])
        g_obj = objects[g_idx]
        if len(g_obj.ga_grasps_local) > 0:
            pq_list = [_tf_to_pq7_wxyz(g_obj.world_from_obj @ T_loc) for T_loc in g_obj.ga_grasps_local]
            ga_grasps_pq7 = np.asarray(pq_list, dtype=np.float64).reshape(-1, 7)
        else:
            ga_grasps_pq7 = np.zeros((0, 7), dtype=np.float64)

        # Cameras (look-at eye + target in FetchBench world -> robot base frame)
        cam_lookats: list[tuple[np.ndarray, np.ndarray]] = []
        cam_t = cam_poses_all[task_id]
        for row in np.asarray(cam_t, dtype=np.float64).reshape(-1, 6):
            eye_rb = (T_rb_w[:3, :3] @ row[:3]) + T_rb_w[:3, 3]
            tar_rb = (T_rb_w[:3, :3] @ row[3:6]) + T_rb_w[:3, 3]
            cam_lookats.append((eye_rb, tar_rb))

        raw_label = str(obj_labels[task_id])
        category = raw_label.replace("rigid_obj_", "")

        return MountedTaskSpec(
            scene_name=scene_name,
            task_id=int(task_id),
            category=category,
            goal_obj_index=g_idx,
            table_dim=table_dim,
            world_from_table=T_rb_table,
            scene_parts=scene_parts,
            objects=objects,
            camera_lookats=cam_lookats,
            ga_grasps_pq7=ga_grasps_pq7,
            floor_z_rb=float(T_rb_w[2, 3]),
        )


def _make_hollow_container_mesh(
    trimesh_mod: Any,
    *,
    center_xy: tuple[float, float],
    floor_z: float,
    inner_w: float,
    inner_d: float,
    wall_h: float,
    wall_t: float = 0.014,
    open_front_x: bool = False,
    add_roof: bool = False,
) -> Any:
    """Create a multi-wall hollow basket / drawer / shelf container mesh."""
    cx, cy = center_xy
    pieces = []
    # Floor slab resting cleanly from 0 up to floor_z (pedestal + floor)
    if floor_z > 0.01:
        b_floor = trimesh_mod.creation.box(extents=[inner_d + 2 * wall_t, inner_w + 2 * wall_t, floor_z])
        b_floor.apply_translation([cx, cy, 0.5 * floor_z])
        pieces.append(b_floor)
    # Left & right side walls (Y-) and (Y+)
    for sgn in (-1.0, 1.0):
        side = trimesh_mod.creation.box(extents=[inner_d + 2 * wall_t, wall_t, wall_h])
        side.apply_translation([cx, cy + sgn * (0.5 * inner_w + 0.5 * wall_t), floor_z + 0.5 * wall_h])
        pieces.append(side)
    # Rear wall (+X, away from robot)
    rear = trimesh_mod.creation.box(extents=[wall_t, inner_w, wall_h])
    rear.apply_translation([cx + 0.5 * inner_d + 0.5 * wall_t, cy, floor_z + 0.5 * wall_h])
    pieces.append(rear)
    # Optional front lip (-X, facing robot) for baskets/drawers
    if not open_front_x:
        front_h = min(wall_h, 0.045)
        front = trimesh_mod.creation.box(extents=[wall_t, inner_w, front_h])
        front.apply_translation([cx - 0.5 * inner_d - 0.5 * wall_t, cy, floor_z + 0.5 * front_h])
        pieces.append(front)
    # Optional shelf roof above target clearance
    if add_roof:
        roof = trimesh_mod.creation.box(extents=[inner_d + 2 * wall_t, inner_w + 2 * wall_t, wall_t])
        roof.apply_translation([cx, cy, floor_z + wall_h + 0.5 * wall_t])
        pieces.append(roof)
    return trimesh_mod.util.concatenate(pieces)


def create_synthetic_fetchbench_assets(
    dest_dir: str | Path,
    *,
    scene_name: str = "RigidObjDesk_0",
    num_tasks: int = 2,
    scenes: Optional[str | list[str]] = None,
    num_distractors: Optional[int] = None,
) -> Path:
    """Create a schema-authentic FetchBench `assets/` tree on disk for mounting/CI & 52-task tests.

    Pass `scenes="public52"` to build all 13 official FetchBench scene names × 4 tasks (52 tasks)
    with category-authentic hollow baskets, shelves, drawers, and tables!
    """
    import trimesh
    from fetchbench_protocol import _core
    from fetchbench_protocol.constants import LOCKED_SIM_INVARIANTS, PUBLIC_SCENES, PUBLIC_TASKS
    from fetchbench_protocol.runtime.backend import DryRunSimBackend

    root = Path(dest_dir).resolve()
    tgt_dir = root / "benchmark_objects" / "BoxTarget" / "000"
    dist_dir = root / "benchmark_objects" / "BoxDistractor" / "001"
    for d in (tgt_dir, dist_dir):
        d.mkdir(parents=True, exist_ok=True)

    q_pre = DryRunSimBackend.DEFAULT_APPROACH_Q.copy()
    T_pre = np.asarray(_core.hand_pose(q_pre), dtype=np.float64)
    pre_off = float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"])
    p_grasp = T_pre[:3, 3] + pre_off * T_pre[:3, 2]
    tgt_ext = (0.044, 0.044, 0.072)
    # Place target center at Z_hand = 0.106 m so top face sits at 0.070 m (clean 4mm clearance below 0.066m palm)
    tgt_center = p_grasp + 0.106 * T_pre[:3, 2]
    ped_h = max(0.02, float(tgt_center[2] - 0.5 * tgt_ext[2]))

    # Target & distractor objects with official ACRONYM->panda_hand grasp_poses.npy
    tgt_mesh = trimesh.creation.box(extents=list(tgt_ext))
    tgt_mesh.export(str(tgt_dir / "mesh.obj"))
    np.save(str(tgt_dir / "metadata.npy"), {"com": [0.0, 0.0, 0.0]}, allow_pickle=True)

    T_obj_world = np.eye(4, dtype=np.float64)
    T_obj_world[:3, 3] = tgt_center
    T_grasp_world = np.eye(4, dtype=np.float64)
    T_grasp_world[:3, :3] = T_pre[:3, :3]
    T_grasp_world[:3, 3] = p_grasp
    T_grasp_local_panda = np.linalg.inv(T_obj_world) @ T_grasp_world
    T_grasp_local_acronym = T_grasp_local_panda @ np.linalg.inv(_GRASP_FRAME_FIX)
    np.save(str(tgt_dir / "grasp_poses.npy"), np.stack([T_grasp_local_acronym], axis=0))
    np.save(str(tgt_dir / "isaac_label_cvx_4part.npy"), {"force_label": np.array([True])}, allow_pickle=True)

    dist_mesh = trimesh.creation.box(extents=[0.06, 0.06, 0.08])
    dist_mesh.export(str(dist_dir / "mesh.obj"))
    np.save(str(dist_dir / "metadata.npy"), {"com": [0.0, 0.0, 0.0]}, allow_pickle=True)
    np.save(str(dist_dir / "grasp_poses.npy"), np.stack([T_grasp_local_acronym], axis=0))
    np.save(str(dist_dir / "isaac_label_cvx_4part.npy"), {"force_label": np.array([True])}, allow_pickle=True)

    robot_off = np.array([-0.45, 0.0, 0.60], dtype=np.float64)

    def _mk13(pos_rb: np.ndarray) -> np.ndarray:
        v = np.zeros(13, dtype=np.float64)
        v[:3] = pos_rb + robot_off
        v[6] = 1.0  # qw=1 in xyzw
        return v

    if scenes is None:
        scene_list = [(scene_name, num_tasks)]
        n_dist = 1 if num_distractors is None else int(num_distractors)
    elif isinstance(scenes, str) and scenes.strip().lower() == "public52":
        scene_list = [(sn, 4) for sn in PUBLIC_SCENES]
        n_dist = 2 if num_distractors is None else int(num_distractors)
    else:
        scene_list = [(sn, num_tasks) for sn in scenes]
        n_dist = 1 if num_distractors is None else int(num_distractors)

    table_dim = [1.10, 1.40, 0.10]

    for s_idx, (sn, n_t) in enumerate(scene_list):
        sc_dir = root / "benchmark_scenes" / f"SceneFactory_{s_idx:02d}" / "assets" / f"scene_{s_idx:03d}"
        task_dir = root / "Task" / sn
        sc_dir.mkdir(parents=True, exist_ok=True)
        task_dir.mkdir(parents=True, exist_ok=True)

        # Pick authentic container geometry matching the scene's primary FetchBench category
        primary_cat = PUBLIC_TASKS.get((sn, 0), "on_table")
        if primary_cat == "in_basket":
            cont = _make_hollow_container_mesh(
                trimesh,
                center_xy=(float(tgt_center[0]), float(tgt_center[1])),
                floor_z=ped_h,
                inner_w=0.28,
                inner_d=0.22,
                wall_h=0.065,
                open_front_x=False,
                add_roof=False,
            )
            cont.export(str(sc_dir / "basket_0.obj"))
            part_names = ["basket_0"]
        elif primary_cat == "in_drawer":
            cont = _make_hollow_container_mesh(
                trimesh,
                center_xy=(float(tgt_center[0]), float(tgt_center[1])),
                floor_z=ped_h,
                inner_w=0.30,
                inner_d=0.24,
                wall_h=0.070,
                open_front_x=False,
                add_roof=False,
            )
            cont.export(str(sc_dir / "drawer_0.obj"))
            part_names = ["drawer_0"]
        elif primary_cat == "on_shelf":
            # Open-front shelf bay with side walls, rear wall, and upper shelf tier above arm clearance
            cont = _make_hollow_container_mesh(
                trimesh,
                center_xy=(float(tgt_center[0]), float(tgt_center[1])),
                floor_z=ped_h,
                inner_w=0.36,
                inner_d=0.26,
                wall_h=0.46,
                open_front_x=True,
                add_roof=True,
            )
            cont.export(str(sc_dir / "shelf_0.obj"))
            part_names = ["shelf_0"]
        else:
            ped_mesh = trimesh.creation.box(extents=[0.22, 0.22, ped_h])
            ped_mesh.apply_translation([float(tgt_center[0]), float(tgt_center[1]), 0.5 * ped_h])
            ped_mesh.export(str(sc_dir / "pedestal_0.obj"))
            wall_mesh = trimesh.creation.box(extents=[0.04, 0.90, 0.65])
            wall_mesh.apply_translation([0.84, 0.0, 0.325])
            wall_mesh.export(str(sc_dir / "wall_0.obj"))
            part_names = ["pedestal_0", "wall_0"]

        np.save(str(sc_dir / "metadata.npy"), np.array(part_names, dtype=object))

        obj_cfgs = [{"asset_root": str(tgt_dir), "name": "obj_0", "density": 150.0, "friction": 1.4}]
        for di in range(n_dist):
            obj_cfgs.append({"asset_root": str(dist_dir), "name": f"obj_{di + 1}", "density": 150.0, "friction": 1.0})
        asset_cfg = {
            "robot_config": {"table_dim": table_dim, "friction": 1.0},
            "scene_config": {"asset_root": str(sc_dir), "name": f"support_{s_idx:03d}"},
            "object_config": obj_cfgs,
            "combo_config": [],
            "camera_config": {"num_cam": 2, "width": 640, "height": 480, "hov": 70},
        }
        (task_dir / "asset_config.json").write_text(json.dumps(asset_cfg, indent=2) + "\n", encoding="utf-8")

        dist_slots = [
            np.array([0.46, -0.38, 0.04]),
            np.array([0.46, 0.38, 0.04]),
            np.array([0.62, -0.34, 0.04]),
            np.array([0.62, 0.34, 0.04]),
        ]
        task_states, obj_idxs, obj_lbls, cam_poses = [], [], [], []
        for ti in range(n_t):
            dy = 0.025 * (ti - 0.5 * (n_t - 1))
            cat = PUBLIC_TASKS.get((sn, ti), primary_cat)
            actors = [
                _mk13(np.array([0.0, 0.0, 0.0])),                  # robot
                _mk13(np.array([0.35, 0.0, -0.05])),               # table
                _mk13(np.array([0.0, dy, 0.0])),                   # scene
                _mk13(tgt_center + np.array([0.0, dy, 0.0])),      # obj_0 (target)
            ]
            for di in range(n_dist):
                actors.append(_mk13(dist_slots[di % len(dist_slots)]))
            st = np.stack(actors, axis=0)
            task_states.append(st)
            obj_idxs.append(0)
            obj_lbls.append(f"rigid_obj_{cat}")
            # Dual cameras placed in front-left / front-right looking into open front of shelves/baskets/drawers
            c0 = np.concatenate([np.array([-0.05, 0.55, 0.72]) + robot_off, np.array([0.45, 0.0, 0.45]) + robot_off])
            c1 = np.concatenate([np.array([-0.05, -0.55, 0.72]) + robot_off, np.array([0.45, 0.0, 0.45]) + robot_off])
            cam_poses.append(np.stack([c0, c1], axis=0))

        np.savez(
            str(task_dir / "task_config.npz"),
            task_init_state=np.asarray(task_states, dtype=np.float64),
            task_obj_index=np.asarray(obj_idxs, dtype=np.int64),
            task_obj_label=np.asarray(obj_lbls, dtype=object),
            task_camera_pose=np.asarray(cam_poses, dtype=np.float64),
        )
        np.savez(
            str(task_dir / "rearrange_config.npz"),
            robot_pose=np.asarray([s[:2] for s in task_states]),
            scene_pose=np.asarray([s[2:3] for s in task_states]),
            object_poses=np.asarray([s[3:] for s in task_states]),
            camera_poses=np.asarray(cam_poses),
            object_labels=np.asarray([[lbl] * (1 + n_dist) for lbl in obj_lbls], dtype=object),
        )
    return root

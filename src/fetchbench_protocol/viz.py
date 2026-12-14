"""Offline 3D visualization, video export (MP4/GIF with audit HUD) & interactive MuJoCo replay.

Architecture:
  - Evaluation runs zero-render (`render_mode="none"` or `"replay"` with compact 30Hz state logs)
    so physics speed & multi-worker parallelism are never slowed down.
  - After evaluation completes, call `fb.export_video(...)` (headless EGL MP4/GIF) or
    `fb.replay(...)` (interactive 3D `mujoco.viewer`) on any task from any backend
    (Isaac Gym, MuJoCo, or DryRun) with C++ exact-mesh collision HUD overlay.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Optional

import numpy as np

from fetchbench_protocol.audit import resolve_robot_collision_meshes
from fetchbench_protocol.runtime.mujoco_backend import build_fr3_scene_mjcf

PHASE_LABELS = {
    0: "SETTLE",
    1: "APPROACH",
    2: "INSERT (+42mm)",
    3: "GRASP CLOSE",
    4: "RETRACT (+20mm)",
    5: "RETRIEVAL",
    6: "HOLD (600 steps)",
}


def _import_mujoco():
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    import mujoco
    return mujoco


def _load_hud_font(font_size: int):
    from PIL import ImageFont

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    )
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, font_size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def _draw_hud(
    frame_rgb: np.ndarray,
    *,
    task_key: str,
    phase_name: str,
    frame_idx: int,
    total_frames: int,
    task_record: Optional[dict[str, Any]],
) -> np.ndarray:
    """Overlay crisp resolution-scaled diagnostic HUD bar onto RGB frame."""
    bucket = task_record.get("failure_bucket", "?") if task_record else "?"
    ef = task_record.get("eval_flags", {}) if task_record else {}
    app_col = bool(task_record.get("app_gt_mesh_col", False)) if task_record else False
    ret_col = bool(task_record.get("ret_gt_mesh_col", False)) if task_record else False
    app_pen = float((task_record.get("app_audit") or {}).get("max_pen_mm", 0.0)) if task_record else 0.0
    ret_pen = float((task_record.get("ret_audit") or {}).get("max_pen_mm", 0.0)) if task_record else 0.0

    is_col_phase = (phase_name == "APPROACH" and app_col) or (phase_name == "RETRIEVAL" and ret_col)
    zxe_str = f"z={int(bool(ef.get('z')))} x={int(bool(ef.get('x')))} e={int(bool(ef.get('e')))}"
    col_str = f"GT-Col(A/R): {'YES' if app_col else 'no'}({app_pen:.1f}mm) / {'YES' if ret_col else 'no'}({ret_pen:.1f}mm)"

    line1 = f"FetchBench++ | {task_key} | {phase_name} [{frame_idx+1}/{total_frames}]"
    line2 = f"Bucket: {bucket} | {zxe_str} | {col_str}"

    out = frame_rgb.copy()
    h = int(out.shape[0])
    bar_h = max(44, min(h // 4, int(round(h * 0.085))))
    # Dark translucent header bar (tinted crimson when phase has C++ exact-mesh collision)
    bar_color = np.array([135, 22, 22], dtype=np.float32) if is_col_phase else np.array([18, 22, 30], dtype=np.float32)
    out[:bar_h] = (0.28 * out[:bar_h].astype(np.float32) + 0.72 * bar_color[None, None, :]).astype(np.uint8)
    accent = np.array([235, 65, 65], dtype=np.uint8) if is_col_phase else (
        np.array([80, 220, 130], dtype=np.uint8) if bucket == "success" else np.array([245, 185, 70], dtype=np.uint8)
    )
    border_h = max(2, bar_h // 24)
    out[max(0, bar_h - border_h) : bar_h] = accent

    pad_x = max(12, int(round(bar_h * 0.24)))
    y1 = max(5, int(round(bar_h * 0.14)))
    y2 = max(y1 + 16, int(round(bar_h * 0.54)))

    try:
        from PIL import Image, ImageDraw

        font_size = max(12, int(round(bar_h * 0.27)))
        font = _load_hud_font(font_size)
        img = Image.fromarray(out)
        draw = ImageDraw.Draw(img)
        draw.text((pad_x, y1), line1, fill=(245, 248, 255), font=font)
        draw.text(
            (pad_x, y2),
            line2,
            fill=(255, 210, 120) if bucket != "success" else (140, 255, 170),
            font=font,
        )
        return np.asarray(img)
    except ImportError:
        import cv2

        scale = max(0.45, h / 1080.0 * 0.85)
        thick = max(1, int(round(scale * 2.0)))
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, line1, (pad_x, int(bar_h * 0.40)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
        cv2.putText(bgr, line2, (pad_x, int(bar_h * 0.80)), cv2.FONT_HERSHEY_SIMPLEX, scale, (140, 255, 170), thick, cv2.LINE_AA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_replay_task(
    submission_dir: str | Path,
    task: Optional[str] = None,
    *,
    robot_description_dir: Optional[str | Path] = None,
) -> tuple[str, str, np.ndarray, Optional[np.ndarray], np.ndarray, Optional[dict[str, Any]]]:
    """Load rollout states (or fallback command trajectories) & MJCF scene XML for one task."""
    folder = Path(submission_dir).resolve()
    tasks_list = json.loads((folder / "per_task.json").read_text(encoding="utf-8")) if (folder / "per_task.json").is_file() else []
    task_map = {f"{t['scene_name']}__t{t['task_id']}": t for t in tasks_list}

    manifest_path = folder / "replay_manifest.json"
    rollout_path = folder / "rollout_states.npz"

    robot_meshes = None
    if robot_description_dir is not None:
        for src in ("fetchbench_collision_coacd", "fetchbench_collision_cvx"):
            try:
                robot_meshes = resolve_robot_collision_meshes(Path(robot_description_dir), mesh_source=src)
                break
            except FileNotFoundError:
                continue
    if robot_meshes is None:
        try:
            robot_meshes = resolve_robot_collision_meshes(None, mesh_source="fetchbench_collision_coacd")
        except FileNotFoundError:
            robot_meshes = None

    if rollout_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        avail = sorted(manifest.keys())
        if not avail:
            raise ValueError(f"replay_manifest.json in {folder} contains no recorded tasks")
        task_key = task if task is not None else avail[0]
        if task_key not in manifest:
            raise KeyError(f"Task {task_key!r} not in replay_manifest.json (available: {avail[:5]}...)")
        meta_t = manifest[task_key]
        with np.load(rollout_path, allow_pickle=False) as d:
            q_actual = np.asarray(d[f"{task_key}__q"], dtype=np.float64)
            obj_poses = np.asarray(d[f"{task_key}__obj"], dtype=np.float64) if f"{task_key}__obj" in d.files else None
            phase_id = np.asarray(d[f"{task_key}__phase"], dtype=np.int32)
        xml = meta_t.get("mjcf_xml")
        if not xml:
            # Build clean procedural FR3 + scene XML from recorded boxes (works for Isaac Gym / DryRun captures too!)
            boxes = meta_t.get("scene_boxes", [])
            table_box = next((b for b in boxes if b.get("name") == "table"), None)
            t_ext = tuple(table_box["extents"]) if table_box else (1.1, 1.4, 0.1)
            t_pos = tuple(table_box["pos"]) if (table_box and "pos" in table_box) else (
                tuple(np.asarray(table_box["world_from_mesh"])[:3, 3].tolist()) if table_box else (0.0, 0.0, -0.05)
            )
            others = [
                {
                    "name": b["name"],
                    "extents": b["extents"],
                    "pos": b["pos"] if "pos" in b else np.asarray(b["world_from_mesh"])[:3, 3].tolist(),
                }
                for b in boxes
                if b.get("name") != "table"
            ]
            tgt_ext = tuple(meta_t.get("target_box_extents", [0.05, 0.05, 0.07]))
            tgt_pos = tuple(obj_poses[0, 0, :3].tolist()) if (obj_poses is not None and obj_poses.size) else (0.48, 0.0, 0.30)
            xml = build_fr3_scene_mjcf(
                table_extents=t_ext,
                table_pos=t_pos,
                target_extents=tgt_ext,
                target_pos=tgt_pos,
                static_boxes=others,
                robot_mesh_paths=robot_meshes,
            )
        return task_key, xml, q_actual, obj_poses, phase_id, task_map.get(task_key)

    # Fallback: replay kinematic commands directly from trajectories.npz even if record_replay was False!
    traj_path = folder / "trajectories.npz"
    if not traj_path.is_file():
        raise FileNotFoundError(f"Neither rollout_states.npz nor trajectories.npz found in {folder}")
    with np.load(traj_path, allow_pickle=False) as d:
        keys = sorted(d.files)
        if task is None:
            task_key = keys[0].rsplit("__", 1)[0]
        else:
            task_key = task
        qs, phs = [], []
        for phase_name, pid, fval in (("approach", 1, 0.04), ("retrieval", 5, 0.02)):
            k = f"{task_key}__{phase_name}"
            if k in d.files:
                arr = np.asarray(d[k], dtype=np.float64)
                stride = max(1, len(arr) // 50)
                sub = arr[::stride]
                q9 = np.hstack([sub, np.full((len(sub), 2), fval)])
                qs.append(q9)
                phs.append(np.full(len(sub), pid, dtype=np.int32))
        if not qs:
            raise KeyError(f"No trajectory found for {task_key!r} in {traj_path}")
        q_actual = np.concatenate(qs, axis=0)
        phase_id = np.concatenate(phs, axis=0)

    xml = build_fr3_scene_mjcf(
        table_extents=(1.1, 1.4, 0.1),
        table_pos=(0.35, 0.0, -0.05),
        target_extents=(0.05, 0.05, 0.07),
        target_pos=(0.48, 0.0, 0.30),
        robot_mesh_paths=robot_meshes,
    )
    return task_key, xml, q_actual, None, phase_id, task_map.get(task_key)


def _ordered_replay_free_jnts(mj, model) -> list[int]:
    """Return freejoint IDs in exact `[target_obj, distractor_0, distractor_1, ...]` recording order."""
    ordered: list[int] = []
    seen: set[int] = set()
    tgt_j = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "target_free"))
    if tgt_j >= 0:
        ordered.append(tgt_j)
        seen.add(tgt_j)
    k = 0
    while True:
        dj = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"distractor_{k}_free"))
        if dj < 0:
            break
        ordered.append(dj)
        seen.add(dj)
        k += 1
    for j in range(model.njnt):
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE and j not in seen:
            ordered.append(j)
    return ordered


def _apply_replay_frame(mj, model, data, q9: np.ndarray, obj_frame: Optional[np.ndarray]) -> None:
    data.qpos[:9] = q9
    if obj_frame is not None and len(obj_frame) > 0:
        free_jnts = _ordered_replay_free_jnts(mj, model)
        for idx, jid in enumerate(free_jnts):
            if idx >= len(obj_frame):
                break
            adr = int(model.jnt_qposadr[jid])
            data.qpos[adr : adr + 7] = obj_frame[idx]
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    mj.mj_camlight(model, data)


def export_video(
    submission_dir: str | Path,
    *,
    task: Optional[str] = None,
    output_path: str | Path = "replay.mp4",
    camera: str = "cam_iso",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    codec: str = "avc1",
    overlay_hud: bool = True,
    robot_description_dir: Optional[str | Path] = None,
) -> Path:
    """Headless EGL offline 1080P H.264 video export (.mp4 or .gif) with FetchBench++ collision & metric HUD."""
    mj = _import_mujoco()
    task_key, xml, q_actual, obj_poses, phase_id, task_rec = _load_replay_task(
        submission_dir, task, robot_description_dir=robot_description_dir
    )
    w_i, h_i = int(width), int(height)
    model = mj.MjModel.from_xml_string(xml)
    # Ensure MuJoCo offscreen framebuffer can render 1080P (or larger) even on older saved XMLs
    if int(model.vis.global_.offwidth) < w_i:
        model.vis.global_.offwidth = w_i
    if int(model.vis.global_.offheight) < h_i:
        model.vis.global_.offheight = h_i
    data = mj.MjData(model)
    renderer = mj.Renderer(model, height=h_i, width=w_i)

    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    is_gif = out_p.suffix.lower() == ".gif"
    gif_frames: list[np.ndarray] = []
    vw = None
    cv2 = None

    if not is_gif:
        import cv2 as _cv2

        cv2 = _cv2
        codec_candidates: list[str] = []
        for cc in (codec, "avc1", "H264", "mp4v"):
            if cc and cc not in codec_candidates:
                codec_candidates.append(cc)

        used_codec = ""
        for cc in codec_candidates:
            cand = cv2.VideoWriter(str(out_p), cv2.VideoWriter_fourcc(*cc), float(fps), (w_i, h_i))
            if cand.isOpened():
                vw = cand
                used_codec = cc
                break
            cand.release()
        if vw is None:
            renderer.close()
            raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_p} (tried codecs: {codec_candidates})")

    try:
        n_frames = len(q_actual)
        for i in range(n_frames):
            obj_f = obj_poses[i] if (obj_poses is not None and i < len(obj_poses)) else None
            _apply_replay_frame(mj, model, data, q_actual[i], obj_f)
            renderer.update_scene(data, camera=camera)
            rgb = np.asarray(renderer.render(), dtype=np.uint8)
            if overlay_hud:
                pname = PHASE_LABELS.get(int(phase_id[i]), f"PHASE {phase_id[i]}")
                rgb = _draw_hud(
                    rgb,
                    task_key=task_key,
                    phase_name=pname,
                    frame_idx=i,
                    total_frames=n_frames,
                    task_record=task_rec,
                )
            if is_gif:
                gif_frames.append(rgb)
            else:
                assert vw is not None and cv2 is not None
                vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        renderer.close()
        if vw is not None:
            vw.release()

    if is_gif:
        from PIL import Image

        imgs = [Image.fromarray(f) for f in gif_frames]
        imgs[0].save(
            str(out_p),
            save_all=True,
            append_images=imgs[1:],
            duration=int(round(1000.0 / max(fps, 1.0))),
            loop=0,
        )
    else:
        # When ffmpeg is present, transcode non-H.264 fallback (e.g. mp4v from headless OpenCV wheels)
        # to universal browser/VLC-playable H.264 (avc1) + faststart; otherwise relocate moov atom only.
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None and out_p.is_file() and out_p.stat().st_size > 0:
            tmp_mp4 = out_p.with_name(f".{out_p.stem}.faststart{out_p.suffix}")
            need_h264 = (codec in ("avc1", "H264")) and (used_codec not in ("avc1", "H264"))
            cmd_primary = (
                [
                    ffmpeg_bin, "-y", "-v", "error", "-i", str(out_p),
                    "-c:v", "libx264", "-tag:v", "avc1", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
                    "-movflags", "+faststart", str(tmp_mp4),
                ]
                if need_h264
                else [ffmpeg_bin, "-y", "-v", "error", "-i", str(out_p), "-c", "copy", "-movflags", "+faststart", str(tmp_mp4)]
            )
            proc = subprocess.run(cmd_primary, capture_output=True, check=False)
            if proc.returncode != 0 and need_h264:
                proc = subprocess.run(
                    [ffmpeg_bin, "-y", "-v", "error", "-i", str(out_p), "-c", "copy", "-movflags", "+faststart", str(tmp_mp4)],
                    capture_output=True,
                    check=False,
                )
            if proc.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                tmp_mp4.replace(out_p)
            elif tmp_mp4.exists():
                tmp_mp4.unlink(missing_ok=True)

    if not out_p.is_file() or out_p.stat().st_size == 0:
        raise RuntimeError(f"Video export produced empty or missing output: {out_p}")
    return out_p


def replay(
    submission_dir: str | Path,
    *,
    task: Optional[str] = None,
    fps: float = 24.0,
    loop: bool = True,
    robot_description_dir: Optional[str | Path] = None,
) -> None:
    """Launch interactive 3D MuJoCo viewer to scrub/inspect any saved task rollout."""
    mj = _import_mujoco()
    import mujoco.viewer

    _, xml, q_actual, obj_poses, _, _ = _load_replay_task(
        submission_dir, task, robot_description_dir=robot_description_dir
    )
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    dt = 1.0 / max(float(fps), 1.0)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for i in range(len(q_actual)):
                if not viewer.is_running():
                    return
                obj_f = obj_poses[i] if (obj_poses is not None and i < len(obj_poses)) else None
                _apply_replay_frame(mj, model, data, q_actual[i], obj_f)
                viewer.sync()
                time.sleep(dt)
            if not loop:
                break

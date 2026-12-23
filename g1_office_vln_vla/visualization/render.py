"""Heading-up semantic map (policy input) and the multi-view overview video (for people).

The third-person and whole-floor cameras exist only in simulation, so they are never fed to the policy.
The policy's own overview is `render_bev`, built purely from what the robot has sensed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from g1_office_vln_vla.perception.grid import FREE, OCCUPIED

BG, INK, DIM = (17, 20, 26), (236, 240, 245), (150, 160, 174)
CYAN, AMBER, ORANGE, GREEN, RED = (40, 190, 255), (255, 200, 40), (255, 95, 40), (70, 225, 110), (240, 70, 70)


def _text(img, s, org, col=INK, scale=0.45, thick=1, shadow=True) -> None:
    if shadow:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


MAP_PARTS = ("geometry", "trail", "labels")


def render_bev(mapper, memory, pose, trail: Sequence[Tuple[float, float]], size: int = 336, window_m: float = 10.0,
               frontiers: bool = True, plan=(), waypoint=None, mirror: bool = False,
               parts: Sequence[str] = MAP_PARTS) -> np.ndarray:
    """Robot-centred, heading-up map: grey unknown, white free, black obstacles, blue trail, yellow frontiers, labels.

    `mirror` flips left and right but keeps the labels readable (training augmentation).
    `plan` and `waypoint` are for the dashboard only. Policy inputs must leave them empty: they contain the answer.
    `parts` is for ablations: "geometry" is the grid with glass, frontiers and people, "trail" the robot's own path,
    "labels" the remembered objects with their names. The default draws everything, which is what the LoRA was trained on.
    """
    grid = mapper.get_discrete_map()
    col = np.full((*grid.shape, 3), 112, np.uint8)
    if "geometry" in parts:
        col[grid == FREE] = (240, 242, 244)
        col[grid == OCCUPIED] = (28, 30, 36)
        col[mapper.glass > 0.9] = (80, 200, 230)
    k = size / window_m
    r0, c0 = pose[1] / mapper.resolution + mapper.origin, pose[0] / mapper.resolution + mapper.origin
    cy, sy = np.cos(pose[2]), np.sin(pose[2])
    s = mapper.resolution * k
    # image up = robot forward, image right = robot right
    A = np.array([[sy, -cy], [-cy, -sy]]) * s
    M = np.hstack([A, (np.array([size / 2, size / 2]) - A @ [c0, r0])[:, None]])
    img = cv2.warpAffine(col, M, (size, size), flags=cv2.INTER_NEAREST, borderValue=(112, 112, 112))
    if mirror:
        img = np.ascontiguousarray(img[:, ::-1])
    m = -1 if mirror else 1

    def px(p):
        dx, dy = p[0] - pose[0], p[1] - pose[1]
        return int(size / 2 + m * k * (sy * dx - cy * dy)), int(size / 2 - k * (cy * dx + sy * dy))

    if "trail" in parts and len(trail) > 1:
        cv2.polylines(img, [np.array([px(p) for p in trail], np.int32)], False, (30, 110, 240), 2, cv2.LINE_AA)
    if frontiers and "geometry" in parts:
        for f in mapper.frontiers():
            cv2.circle(img, px(f.xy), 5, (255, 190, 0), -1, cv2.LINE_AA)
    if len(plan) > 1:
        cv2.polylines(img, [np.array([px(p) for p in plan], np.int32)], False, (255, 150, 0), 2, cv2.LINE_AA)
    if waypoint is not None:
        cv2.circle(img, px(waypoint), 6, ORANGE, -1, cv2.LINE_AA)
    for hx, hy, *_ in mapper.humans if "geometry" in parts else ():
        cv2.circle(img, px((hx, hy)), int(0.35 * k), (220, 40, 160), -1, cv2.LINE_AA)
    for it in memory.items if "labels" in parts else ():
        if it.views < 2:
            continue
        u, v = px(it.xy)
        if 4 < u < size - 4 and 8 < v < size - 4:
            cv2.circle(img, (u, v), 3, (0, 130, 70), -1)
            cv2.putText(img, it.label, (min(u + 5, size - 7 * len(it.label)), v + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 95, 50), 1, cv2.LINE_AA)
    c = size // 2
    cv2.fillPoly(img, [np.array([[c, c - 11], [c - 8, c + 8], [c, c + 4], [c + 8, c + 8]], np.int32)], (225, 30, 30), cv2.LINE_AA)
    return img


class Dashboard:
    """1280x720 frame: third-person G1 (large), whole floor, what the robot sees, and its own map."""

    size = (720, 1280)

    def __init__(self, title: str, instruction: str) -> None:
        self.title, self.instruction = title, instruction

    @staticmethod
    def _wrap(s: str, n: int) -> List[str]:
        out, line = [], ""
        for w in s.split():
            if len(line) + len(w) + 1 > n:
                out.append(line); line = w
            else:
                line = (line + " " + w).strip()
        return out + [line]

    def frame(self, chase, top, ego, bev, detections=(), pixel: Optional[Tuple[int, int]] = None, info: Optional[Dict] = None) -> np.ndarray:
        info = info or {}
        F = np.full((*self.size, 3), BG, np.uint8)
        F[:450, :800] = cv2.resize(chase, (800, 450), interpolation=cv2.INTER_AREA)
        F[450:, :480] = cv2.resize(top, (480, 270), interpolation=cv2.INTER_AREA)
        ego = ego.copy()
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            c = (225, 70, 190) if d.label == "person" else (90, 200, 230) if "glass" in d.label else GREEN
            cv2.rectangle(ego, (x1, y1), (x2, y2), c, 1)
            _text(ego, f"{d.label} {d.conf:.2f}", (x1 + 2, max(12, y1 - 4)), c, 0.38)
        if pixel is not None:
            cv2.drawMarker(ego, pixel, ORANGE, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            cv2.circle(ego, pixel, 9, ORANGE, 2, cv2.LINE_AA)
        F[:360, 800:] = cv2.resize(ego, (480, 360), interpolation=cv2.INTER_AREA)
        F[360:, 920:] = cv2.resize(bev, (360, 360), interpolation=cv2.INTER_AREA)
        for x0, y0, name in ((0, 0, "OVERVIEW - Unitree G1"), (0, 450, "WHOLE FLOOR"), (800, 0, "ROBOT CAMERA"), (920, 360, "ROBOT'S OWN MAP")):
            w = 9 * len(name) + 12
            F[y0:y0 + 20, x0:x0 + w] = (F[y0:y0 + 20, x0:x0 + w] * 0.25).astype(np.uint8)
            _text(F, name, (x0 + 6, y0 + 14), INK, 0.42, 1, False)
        y = 474
        _text(F, self.title[:48], (492, y), DIM, 0.42, 1, False)
        for line in self._wrap(self.instruction, 50)[:5]:
            y += 19
            _text(F, line, (492, y), INK, 0.46, 1, False)
        y = max(y + 26, 580)
        for key, val, col in info.get("rows", []):
            _text(F, key, (492, y), DIM, 0.42, 1, False)
            _text(F, str(val), (592, y), col, 0.46, 1, False)
            y += 21
        for a, b in (((800, 0), (800, 450)), ((0, 450), (920, 450)), ((480, 450), (480, 720)), ((920, 360), (920, 720)), ((800, 360), (1280, 360))):
            cv2.line(F, a, b, (52, 58, 68), 1)
        return F


def save_mp4(frames: List[np.ndarray], path, fps: int = 8) -> Path:
    """H.264 through ffmpeg when available (plays in browsers and Colab), otherwise mp4v."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    exe = "ffmpeg"
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    try:
        p = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                              "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
        if p.wait() == 0:
            return path
    except (FileNotFoundError, BrokenPipeError):
        pass
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f[..., ::-1])
    vw.release()
    return path

"""Pixel-goal VLA interface: prompt, action grammar, labels and dataset writer.

The policy sees past ego frames, the current ego frame and its own heading-up map, reads the VLN instruction, and
answers with ONE of   GOAL(u,v)   |   TURN_LEFT(d) / TURN_RIGHT(d)   |   STOP().
u, v are 0-1000 image coordinates of the farthest visible floor point on the route (DualVLN, arXiv 2512.08186).
A pixel is turned into a floor waypoint with the depth image, then executed by the SafetyCage.

Unlike vla_interface.py, the prompt contains no planner hint: that hint was the training label in other words.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from g1_office_vln_vla.sim.base import resample, wrap

SYSTEM_PROMPT_V2 = (                                                      # short on purpose: every token is paid for at each training step
    "Follow the navigation instruction. Images: earlier camera views, the current camera view, the robot's map (red arrow = robot, facing up). "
    "Answer with one action: GOAL(u,v) = floor point to walk to in the current view, 0-1000; TURN_LEFT(deg); TURN_RIGHT(deg); STOP()."
)
TURNS = (15, 30, 60, 90)
_RE = re.compile(r"(GOAL)\s*\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)|(TURN_LEFT|TURN_RIGHT)\s*\(\s*(\d{1,3})\s*(?:deg)?\s*\)|(STOP)\s*\(\s*\)", re.I)


def parse_action(text: str) -> Optional[Tuple]:
    """('GOAL', u, v) | ('TURN', signed degrees) | ('STOP',) or None if the text is not a valid action."""
    m = _RE.search(text or "")
    if not m:
        return None
    if m.group(1):
        u, v = int(m.group(2)), int(m.group(3))
        return ("GOAL", u, v) if u <= 1000 and v <= 1000 else None
    if m.group(4):
        deg = min(90, max(5, int(m.group(5))))
        return ("TURN", float(deg if m.group(4).upper() == "TURN_LEFT" else -deg))
    return ("STOP",)


def decision_to_label(decision, pose, depth: np.ndarray, camera, max_m: float = 4.0, min_m: float = 0.45, old: bool = False) -> str:
    """Expert decision -> action text. GOAL is the farthest path point that is visible and not occluded.

    old=True gives the faulty labels of the first training round, for the experiment that measures what the correction is worth."""
    if decision.kind == "STOP":
        return "STOP()"
    if decision.kind == "TURN":
        return _turn(wrap(decision.yaw - pose[2]))
    pts = resample(decision.path if len(decision.path) > 1 else [pose[:2], decision.waypoint], 0.15)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    u, v, d = camera.project(pts[:, 0], pts[:, 1], np.zeros(len(pts)), pose)
    inside = (d > 0.3) & (u > 6) & (u < camera.w - 7) & (v > 6) & (v < camera.h - 7) & (s >= min_m) & (s <= max_m)
    best = None
    for i in np.nonzero(inside)[0]:
        z = depth[max(0, int(v[i]) - 3):int(v[i]) + 4, max(0, int(u[i]) - 6):int(u[i]) + 7].min()      # stay clear of door edges
        if np.isfinite(z) and z < d[i] - (0.25 if old else 0.10 + 4.0 * d[i] ** 2 / (camera.height * camera.f)):      # the patch itself spans that much floor depth
            if best is not None:
                break                                   # the route has gone behind something
            continue
        best = i
    if best is None:
        ahead = pts[min(len(pts) - 1, max(1, int(np.searchsorted(s, 0.9))))]
        err = wrap(np.arctan2(ahead[1] - pose[1], ahead[0] - pose[0]) - pose[2])
        if old or abs(err) > np.radians(30):
            return _turn(err)
        # Facing the route, but its next metre is below the image (blind zone) or hidden: walk to the nearest visible floor
        # that way. Answering with a turn here made the teacher swing left-right forever about 1.3 m before every goal.
        for near in np.arange(0.9, 2.0, 0.05):
            un, vn, _ = camera.project(pose[0] + near * np.cos(pose[2] + err), pose[1] + near * np.sin(pose[2] + err), 0.0, pose)
            if vn <= 0.985 * camera.h:
                break
        return f"GOAL({int(np.clip(round(float(un) / camera.w * 1000), 5, 995))},{int(np.clip(round(float(vn) / camera.h * 1000), 5, 985))})"
    # The route may start outside the image, go around something and come back into view behind it. A pixel there means
    # "walk straight through"; the robot then stands in front of the obstacle for good. Turn to the start of the route instead.
    ahead = pts[min(best, int(np.searchsorted(s, 0.9)))]
    err = wrap(np.arctan2(ahead[1] - pose[1], ahead[0] - pose[0]) - pose[2])
    straight = wrap(np.arctan2(pts[best][1] - pose[1], pts[best][0] - pose[0]) - pose[2])
    if not old and abs(wrap(straight - err)) > np.radians(45):
        return _turn(err)
    return f"GOAL({int(round(u[best] / camera.w * 1000))},{int(round(v[best] / camera.h * 1000))})"


def _turn(err: float) -> str:
    deg = min(TURNS, key=lambda t: abs(t - abs(np.degrees(err))))
    return f"TURN_{'LEFT' if err > 0 else 'RIGHT'}({deg})"


def pixel_to_waypoint(u1000: int, v1000: int, pose, depth: np.ndarray, camera, max_m: float = 4.5) -> Tuple[float, float]:
    """Pixel goal -> floor point: ray/floor intersection, pulled in front of whatever the depth image shows first."""
    u, v = u1000 / 1000 * camera.w, v1000 / 1000 * camera.h
    x0, y0, z0 = camera.unproject(u, v, 0.0, pose)
    x1, y1, z1 = camera.unproject(u, v, 1.0, pose)
    drop = z0 - z1
    t = z0 / drop if drop > 0.05 else np.inf
    ui, vi = min(camera.w - 1, int(u)), min(camera.h - 1, int(v))
    patch = depth[max(0, vi - 2):vi + 3, max(0, ui - 2):ui + 3]
    seen = patch[np.isfinite(patch)]
    if len(seen) and np.median(seen) < t - 0.25:
        t = float(np.median(seen)) - 0.45
    if not np.isfinite(t):
        t = max_m
    t = max(t, 0.35)                                    # right in front of something: a short step, the cage decides if it is safe
    p = np.array([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]) - pose[:2]
    n = np.hypot(*p)
    p *= min(1.0, max_m / max(n, 1e-6))
    return float(pose[0] + p[0]), float(pose[1] + p[1])


def build_messages(image_paths: Sequence[str], instruction: str, walked_m: float, last_action: str, blocked: bool) -> List[Dict]:
    content = [{"type": "image", "image": str(p)} for p in image_paths]
    state = f"Walked so far: {walked_m:.0f} m. Previous action: {last_action}." + (" The robot is stuck; choose another way." if blocked else "")
    content.append({"type": "text", "text": f"Instruction: {instruction}\n{state}\nNext action:"})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_V2}]}, {"role": "user", "content": content}]


def mirror_text(s: str) -> str:
    """Swap left and right in instructions and actions; GOAL(u, v) becomes GOAL(1000 - u, v)."""
    s = re.sub(r"left|right|LEFT|RIGHT|Left|Right", lambda m: {"left": "right", "right": "left", "LEFT": "RIGHT", "RIGHT": "LEFT", "Left": "Right", "Right": "Left"}[m[0]], s)
    return re.sub(r"GOAL\((\d+),", lambda m: f"GOAL({1000 - int(m[1])},", s)


class HistoryFrames:
    """Keeps the first view and evenly spaced later ones, so that turns made long ago stay visible."""

    def __init__(self, n: int = 3) -> None:
        self.n, self.all = n, []

    def push(self, path: str) -> List[str]:
        past = self.all[:]
        self.all.append(path)
        if len(past) <= self.n:
            return past
        return [past[i] for i in np.linspace(0, len(past) - 1, self.n).round().astype(int)]


class PixelGoalRecorder:
    def __init__(self, out_dir, scene_id: str, episode: int, camera, image_wh=(448, 336)) -> None:
        self.dir = Path(out_dir)
        self.tag = f"{scene_id}_e{episode:03d}"
        self.camera, self.wh = camera, image_wh
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self.history = HistoryFrames()
        self.samples: List[Dict] = []

    def prompt(self, step: int, rgb, bev, instruction, walked, last_action, blocked, mirrored=None) -> List[Dict]:
        ego, mp = self.dir / "images" / f"{self.tag}_{step:04d}.jpg", self.dir / "images" / f"{self.tag}_{step:04d}_map.png"
        cv2.imwrite(str(ego), cv2.resize(rgb, self.wh, interpolation=cv2.INTER_AREA)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(mp), bev[..., ::-1])
        if mirrored is not None:
            cv2.imwrite(str(mp.with_suffix(".flip.png")), mirrored[..., ::-1])
        return build_messages([*self.history.push(str(ego)), str(ego), str(mp)], instruction, walked, last_action, blocked)

    def add(self, messages, label: str, meta: Dict) -> None:
        self.samples.append({"messages": messages + [{"role": "assistant", "content": [{"type": "text", "text": label}]}], "meta": meta})

    def save(self) -> Path:
        path = self.dir / f"{self.tag}.jsonl"
        path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in self.samples), encoding="utf-8")
        return path

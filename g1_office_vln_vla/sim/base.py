"""Data types shared by the MuJoCo and Habitat back ends, plus footprint/geodesic helpers.

World frame everywhere: x forward at yaw 0, y left, z up, metres and radians.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from g1_office_vln_vla.embodiment import FOOTPRINT

XY = Tuple[float, float]


@dataclass
class Detection:
    label: str
    conf: float
    bbox: Tuple[int, int, int, int]            # x1, y1, x2, y2 in the ego RGB image
    mask: Optional[np.ndarray] = None          # optional boolean HxW instance mask


@dataclass
class Observation:
    rgb: np.ndarray                            # HxWx3 uint8
    depth: np.ndarray                          # HxW metres along the optical axis
    pose: Tuple[float, float, float]           # x, y, yaw
    detections: List[Detection] = field(default_factory=list)


@dataclass
class VLNEpisode:
    """One vision-language navigation episode: instruction + reference path + goal."""

    task: str                                  # "route" (VLN), "object" (ObjectNav) or "explore"
    instruction: str
    start: Tuple[float, float, float]
    goal_label: Optional[str] = None
    goal_points: List[XY] = field(default_factory=list)      # outline of every valid goal instance
    reference_path: List[XY] = field(default_factory=list)   # privileged shortest path
    shortest_m: float = 0.0
    goal_box: Optional[Tuple[float, float, float, float]] = None     # room of the goal (x0, y0, x1, y1): being close behind a wall does not count

    def in_goal_room(self, x: float, y: float) -> bool:
        b = self.goal_box
        return b is None or (b[0] <= x <= b[2] and b[1] <= y <= b[3])


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def footprint_clearance(sdf: np.ndarray, to_rc, resolution: float, pose: Sequence[float], shrink: float = 0.0) -> float:
    """Smallest signed clearance of the body discs against a ground-truth distance field."""
    x, y, yaw = pose
    best = np.inf
    for fx, fy, rad in FOOTPRINT:
        px = x + fx * np.cos(yaw) - fy * np.sin(yaw)
        py = y + fx * np.sin(yaw) + fy * np.cos(yaw)
        r, c = to_rc(px, py)
        inside = 0 <= r < sdf.shape[0] and 0 <= c < sdf.shape[1]
        best = min(best, (float(sdf[r, c]) if inside else 0.0) - (rad - shrink))
    return best


def distance_field(blocked: np.ndarray, resolution: float) -> np.ndarray:
    """Euclidean distance (m) from every cell to the nearest blocked cell."""
    if not blocked.any():
        return np.full(blocked.shape, 10.0, np.float32)
    return cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5) * resolution


class GridGraph:
    """8-connected shortest paths on a traversability grid, penalising low clearance."""

    def __init__(self, free: np.ndarray, sdf: np.ndarray, resolution: float, comfort_m: float = 0.55, weight: float = 2.0):
        self.shape, self.res = free.shape, resolution
        self.idx = np.full(free.shape, -1, np.int64)
        self.rc = np.argwhere(free)
        self.idx[free] = np.arange(len(self.rc))
        cost = 1.0 + weight * np.clip((comfort_m - sdf) / comfort_m, 0.0, 1.0) ** 2
        rows, cols, vals = [], [], []
        h, w = free.shape
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = (slice(0, h - dr), slice(max(0, -dc), w - max(0, dc)))
            b = (slice(dr, h), slice(max(0, dc), w + min(0, dc)))
            ok = free[a] & free[b]
            rows.append(self.idx[a][ok]); cols.append(self.idx[b][ok])
            vals.append(np.hypot(dr, dc) * resolution * 0.5 * (cost[a][ok] + cost[b][ok]))
        n = len(self.rc)
        self.g = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)) if n else None
        self.dist = self.pred = None

    def nearest(self, rc: Tuple[int, int], radius: int = 12, reachable: bool = False) -> int:
        """Index of the closest traversable (optionally: reachable from the solved start) cell, or -1."""
        r, c = rc
        r0, c0 = max(0, r - radius), max(0, c - radius)
        win = (self.goal_idx if reachable else self.idx)[r0:r + radius + 1, c0:c + radius + 1]
        cand = np.argwhere(win >= 0)
        if not len(cand):
            return -1
        k = np.argmin(((cand + [r0, c0] - [r, c]) ** 2).sum(1))
        return int(win[tuple(cand[k])])

    def solve(self, start_rc: Tuple[int, int]) -> bool:
        s = self.nearest(start_rc)
        if s < 0:
            return False
        self.dist, self.pred = dijkstra(self.g, directed=False, indices=s, return_predecessors=True)
        reach = np.isfinite(self.dist)
        self.goal_idx = np.where(self.idx >= 0, np.where(reach[np.maximum(self.idx, 0)], self.idx, -1), -1)
        return True

    def end_inside(self, rc0: Tuple[int, int], rc1: Tuple[int, int]) -> None:
        """After solve(): paths may only end between these two corners, so that a goal is not approached from behind its wall."""
        keep = np.zeros(self.shape, bool)
        keep[max(0, rc0[0]):rc1[0] + 1, max(0, rc0[1]):rc1[1] + 1] = True
        self.goal_idx = np.where(keep, self.goal_idx, -1)

    def cost_to(self, rc: Tuple[int, int], radius: int = 6) -> float:
        k = self.nearest(rc, radius, True)
        return float(self.dist[k]) if k >= 0 else np.inf

    def path_to(self, rc: Tuple[int, int], radius: int = 6) -> List[Tuple[int, int]]:
        k = self.nearest(rc, radius, True)
        if k < 0 or not np.isfinite(self.dist[k]):
            return []
        out = []
        while k >= 0:
            out.append(tuple(int(v) for v in self.rc[k]))
            k = int(self.pred[k])
        return out[::-1]


def path_length(path: Sequence[XY]) -> float:
    p = np.asarray(path, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def resample(path: Sequence[XY], step: float = 0.25) -> np.ndarray:
    p = np.asarray(path, float)
    if len(p) < 2:
        return p.reshape(-1, 2)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] < 1e-6:
        return p[:1]
    q = np.linspace(0.0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)

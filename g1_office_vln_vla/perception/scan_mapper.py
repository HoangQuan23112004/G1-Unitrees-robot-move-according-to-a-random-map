"""Occupancy mapping v2: depth image -> virtual laser scan -> log-odds grid + distance field.

Fixes three problems of OnlineOccupancyMapper (kept unchanged as the v1 baseline):
  * rays that pass ABOVE a desk no longer erase it: each image column is cleared only up to its nearest obstacle;
  * free space is carved densely instead of at 7 sample points per ray;
  * people are tracked separately, so they neither leave ghosts in the map nor get treated as walls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from g1_office_vln_vla.embodiment import FOOTPRINT
from g1_office_vln_vla.perception.grid import FREE, OCCUPIED, UNKNOWN

XY = Tuple[float, float]


@dataclass
class FrontierV2:
    xy: XY
    rc: Tuple[int, int]
    length_m: float
    gain_m2: float


class PinholeCamera:
    """Head camera: pixel <-> world conversions for a given robot pose."""

    def __init__(self, hw: Tuple[int, int], hfov_deg: float, height_m: float, pitch_rad: float = 0.0, forward_m: float = 0.0):
        self.h, self.w = hw
        self.f = (self.w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        self.height, self.pitch, self.forward = height_m, pitch_rad, forward_m

    def unproject(self, u, v, d, pose) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixels with optical-axis depth -> world x, y, z."""
        yc = -(np.asarray(u, float) + 0.5 - self.w / 2.0) / self.f * d
        zc = -(np.asarray(v, float) + 0.5 - self.h / 2.0) / self.f * d
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        fwd, z = c * d + s * zc + self.forward, self.height - s * d + c * zc
        cy, sy = np.cos(pose[2]), np.sin(pose[2])
        return pose[0] + cy * fwd - sy * yc, pose[1] + sy * fwd + cy * yc, z

    def project(self, x, y, z, pose) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World points -> u, v, optical depth (depth <= 0 is behind the camera)."""
        dx, dy = np.asarray(x, float) - pose[0], np.asarray(y, float) - pose[1]
        cy, sy = np.cos(pose[2]), np.sin(pose[2])
        fwd, left = cy * dx + sy * dy - self.forward, -sy * dx + cy * dy
        dz = np.asarray(z, float) - self.height
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        d, up = c * fwd - s * dz, s * fwd + c * dz
        safe = np.where(np.abs(d) < 1e-6, 1e-6, d)
        return self.w / 2.0 - left / safe * self.f - 0.5, self.h / 2.0 - up / safe * self.f - 0.5, d


class ScanMapper:
    def __init__(self, camera: PinholeCamera, map_size_m: float = 24.0, resolution: float = 0.05,
                 min_z: float = 0.12, max_z: float = 1.40, max_range_m: float = 5.0) -> None:
        self.cam = camera
        self.resolution = float(resolution)
        self.grid_size = int(round(map_size_m / resolution))
        self.origin = self.grid_size // 2
        self.min_z, self.max_z, self.max_range = min_z, max_z, max_range_m
        self.log_odds = np.zeros((self.grid_size,) * 2, np.float32)
        self.glass = np.zeros_like(self.log_odds)
        self.bumps = np.zeros_like(self.log_odds, bool)                       # felt, not seen: later depth images must not erase it
        self.humans: List[Tuple[float, float, float, float, float]] = []      # x, y, time last seen, vx, vy
        self._cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    # ---- coordinates -------------------------------------------------------------------------------------------------------------
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        return int(round(y / self.resolution)) + self.origin, int(round(x / self.resolution)) + self.origin

    def grid_to_world(self, r, c) -> XY:
        return (c - self.origin) * self.resolution, (r - self.origin) * self.resolution

    def _rc(self, x, y):
        r = np.rint(np.asarray(y) / self.resolution).astype(np.int32) + self.origin
        c = np.rint(np.asarray(x) / self.resolution).astype(np.int32) + self.origin
        ok = (r >= 0) & (r < self.grid_size) & (c >= 0) & (c < self.grid_size)
        return r[ok], c[ok]

    # ---- fusion ------------------------------------------------------------------------------------------------------------------
    def update(self, depth: np.ndarray, pose: Sequence[float], detections=(), now: float = 0.0, stride: int = 0) -> None:
        stride = stride or max(1, self.cam.h // 120)
        people = [d for d in detections if d.label == "person"]
        depth = depth.copy()
        self._update_humans(depth, pose, people, now)
        vs, us = np.mgrid[0:self.cam.h:stride, 0:self.cam.w:stride]
        d = depth[vs, us]
        ok = np.isfinite(d) & (d > 0.15)
        x, y, z = self.cam.unproject(us, vs, np.where(ok, d, 1.0), pose)
        rng = np.hypot(x - pose[0], y - pose[1])
        near = ok & (rng < self.max_range)
        obs, floor = near & (z > self.min_z) & (z < self.max_z), near & (z <= self.min_z) & (z > -0.15)

        # one range per image column = a virtual laser scan
        r_obs = np.where(obs, rng, np.inf).min(0)
        r_floor = np.where(floor & (rng < r_obs[None]), rng, 0.0).max(0)
        reach = np.where(np.isfinite(r_obs), r_obs - 1.5 * self.resolution, r_floor)
        cam_yaw = pose[2] - np.arctan2((us[0] + 0.5 - self.cam.w / 2.0), self.cam.f / max(0.5, np.cos(self.cam.pitch)))
        steps = np.arange(0.0, self.max_range, self.resolution * 0.7)
        rr, aa = np.meshgrid(steps, cam_yaw, indexing="ij")
        keep = rr < reach[None]
        free = np.zeros_like(self.log_odds, bool)
        free[self._rc(pose[0] + rr[keep] * np.cos(aa[keep]), pose[1] + rr[keep] * np.sin(aa[keep]))] = True
        free[self._rc(x[floor], y[floor])] = True
        hit = np.zeros_like(free)
        hit[self._rc(x[obs], y[obs])] = True
        self.log_odds[free & ~hit] -= 0.45
        self.log_odds[hit] += 0.9
        r, c = self.world_to_grid(pose[0], pose[1])
        k = int(0.22 / self.resolution)
        self.log_odds[r - k:r + k + 1, c - k:c + k + 1] = np.minimum(self.log_odds[r - k:r + k + 1, c - k:c + k + 1], -0.8)
        np.clip(self.log_odds, -4.0, 3.5, out=self.log_odds)
        self._mark_glass(pose, [q for q in detections if "glass" in q.label])
        self._cache = None

    def _update_humans(self, depth, pose, people, now) -> None:
        self.humans = [h for h in self.humans if now - h[2] < 2.0]
        for p in people:
            x1, y1, x2, y2 = p.bbox
            m = p.mask if p.mask is not None else None
            patch = depth[y1:y2 + 1, x1:x2 + 1]
            vals = depth[m] if m is not None else patch[:, patch.shape[1] // 4: max(1, 3 * patch.shape[1] // 4) + 1].ravel()
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                continue
            dist = float(np.percentile(vals, 30))
            hx, hy, _ = self.cam.unproject((x1 + x2) / 2, self.cam.h / 2, dist + 0.1, pose)
            old = min((h for h in self.humans if now > h[2]), key=lambda h: np.hypot(h[0] - hx, h[1] - hy), default=None)
            vel = np.zeros(2)
            if old is not None and np.hypot(old[0] - hx, old[1] - hy) < 0.9:
                raw = np.array([hx - old[0], hy - old[1]]) / (now - old[2])
                vel = 0.6 * np.array(old[3:]) + 0.4 * raw
                vel *= min(1.0, 1.2 / max(1e-6, np.hypot(*vel)))
            self.humans = [h for h in self.humans if np.hypot(h[0] - hx, h[1] - hy) > 0.9] + [(float(hx), float(hy), now, *map(float, vel))]
            if m is not None:
                depth[cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = np.nan
            else:
                patch[np.abs(patch - dist) < 0.6] = np.nan

    def _mark_glass(self, pose, panes) -> None:
        """Glass is invisible to depth: locate it from where its lower edge meets the floor."""
        for g in panes:
            x1, y1, x2, y2 = g.bbox
            us = np.arange(x1, x2 + 1, 4)
            if g.mask is not None:
                cols = g.mask[:, us]
                us, cols = us[cols.any(0)], cols[:, cols.any(0)]
                vs = self.cam.h - 1 - np.argmax(cols[::-1], 0)
            else:
                vs = np.full(len(us), y2)
            ok = vs < self.cam.h - 3
            if not ok.any():
                continue
            ray = self.cam.unproject(us[ok], vs[ok], np.ones(ok.sum()), pose)
            drop = self.cam.height - ray[2]
            good = drop > 0.12
            t = self.cam.height / np.where(good, drop, 1.0)
            ox, oy, _ = self.cam.unproject(self.cam.w / 2 - .5, self.cam.h / 2 - .5, 0.0, pose)
            gx, gy = ox + (ray[0] - ox) * t, oy + (ray[1] - oy) * t
            good &= np.hypot(gx - pose[0], gy - pose[1]) < 4.0
            self.glass[self._rc(gx[good], gy[good])] += 0.5

    def mark_blocked(self, pose, motion: Sequence[float]) -> None:
        """Bump memory: the robot touched something its sensors did not show while moving with body velocity `motion` (vx, vy)."""
        speed = float(np.hypot(motion[0], motion[1]))
        fx, fy = (motion[0] / speed, motion[1] / speed) if speed > 1e-3 else (1.0, 0.0)
        reach = max(ox * fx + oy * fy + rad for ox, oy, rad in FOOTPRINT) + self.resolution      # just outside the body on that side
        cy, sy = np.cos(pose[2]), np.sin(pose[2])
        r, c = self.world_to_grid(pose[0] + reach * (fx * cy - fy * sy), pose[1] + reach * (fx * sy + fy * cy))
        self.bumps[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = True
        self._cache = None

    def forget_bumps(self) -> None:
        self.bumps[:] = False
        self._cache = None

    # ---- derived maps ------------------------------------------------------------------------------------------------------------
    def grids(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(discrete map, distance to static obstacles [m], distance to unknown [m])."""
        if self._cache is None:
            grid = np.full(self.log_odds.shape, UNKNOWN, np.uint8)
            grid[self.log_odds < -0.4] = FREE
            grid[(self.log_odds > 0.6) | (self.glass > 0.9) | self.bumps] = OCCUPIED
            dt = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * self.resolution if m.any() else np.full(m.shape, 9.0, np.float32)
            self._cache = grid, dt(grid == OCCUPIED), dt(grid == UNKNOWN)
        return self._cache

    def get_discrete_map(self) -> np.ndarray:
        return self.grids()[0]

    def explored_area_m2(self) -> float:
        return float((self.grids()[0] == FREE).sum()) * self.resolution ** 2

    def line_of_sight(self, a: XY, b: XY, slack_m: float = 0.0) -> bool:
        """True if no occupied cell lies between a and b (ignoring the last slack_m before b)."""
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / (self.resolution * 0.8)))
        t = np.linspace(0, 1, n)
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        t = t[t * L <= max(0.0, L - slack_m)]
        r, c = self._rc(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        return not bool((self.grids()[0][r, c] == OCCUPIED).any())

    def _visible_unknown(self, grid, rc, reach_m: float = 1.6, rays: int = 32) -> float:
        """Unknown area (m2) a camera at rc could see: rays stop at the first obstacle, so cracks in walls score ~0."""
        a = np.arange(rays) * (2 * np.pi / rays)
        k = np.arange(1, int(reach_m / self.resolution) + 1)
        r = np.clip(np.rint(rc[0] + np.outer(np.sin(a), k)).astype(int), 0, self.grid_size - 1)
        c = np.clip(np.rint(rc[1] + np.outer(np.cos(a), k)).astype(int), 0, self.grid_size - 1)
        g = grid[r, c]
        open_ = np.cumsum(g == OCCUPIED, 1) == 0
        return float(((g == UNKNOWN) & open_).astype(float).dot(k).sum()) * (2 * np.pi / rays) * self.resolution ** 2

    def frontiers(self, min_len_m: float = 0.35, min_clear_m: float = 0.30) -> List[FrontierV2]:
        grid, sdf, _ = self.grids()
        unk = (grid == UNKNOWN).astype(np.uint8)
        edge = (grid == FREE) & (cv2.dilate(unk, np.ones((3, 3), np.uint8)) > 0) & (sdf > min_clear_m)
        n, lab = cv2.connectedComponents(edge.astype(np.uint8), connectivity=8)
        if n <= 1:
            return []
        out = []
        rs, cs = np.nonzero(lab)
        ids = lab[rs, cs]
        order = np.argsort(ids, kind="stable")
        rs, cs, ids = rs[order], cs[order], ids[order]
        for part in np.split(np.arange(len(ids)), np.nonzero(np.diff(ids))[0] + 1):
            length = len(part) * self.resolution
            if length < min_len_m:
                continue
            for seg in np.array_split(part[np.argsort(rs[part] + cs[part] * 1e-3)], max(1, int(length // 2.5))):
                r, c = rs[seg], cs[seg]
                k = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
                rc = int(r[k]), int(c[k])
                gain = self._visible_unknown(grid, rc)
                if gain > 0.30:
                    out.append(FrontierV2(self.grid_to_world(*rc), rc, len(seg) * self.resolution, gain))
        return out

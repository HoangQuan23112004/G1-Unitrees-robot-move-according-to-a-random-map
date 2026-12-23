"""Zero-prior Online 2D Occupancy Mapping, Frontier Detection, and Costmap from Depth + Pose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


from g1_office_vln_vla.perception.grid import FREE, OCCUPIED, UNKNOWN


@dataclass
class Frontier:
    world_xy: Tuple[float, float]
    grid_rc: Tuple[int, int]
    size_cells: int
    info_gain: float
    revisit_penalty: float


class OnlineOccupancyMapper:
    """Builds a 2D occupancy grid strictly online from scratch (Perception = empty at t=0).

    Designed for a Unitree G1 humanoid (~1.30 m tall, camera at ~1.22 m, body radius ~0.35 m).
    """

    def __init__(
        self,
        map_size_m: float = 24.0,
        resolution: float = 0.05,
        robot_radius_m: float = 0.35,
        safety_margin_m: float = 0.12,
        min_obstacle_z: float = 0.15,
        max_obstacle_z: float = 1.45,
        max_range_m: float = 5.5,
    ) -> None:
        self.resolution = float(resolution)
        self.grid_size = int(round(map_size_m / resolution))
        self.origin = self.grid_size // 2  # world (0, 0) maps to (origin, origin)
        self.robot_radius_m = float(robot_radius_m)
        self.safety_margin_m = float(safety_margin_m)
        self.min_obstacle_z = float(min_obstacle_z)
        self.max_obstacle_z = float(max_obstacle_z)
        self.max_range_m = float(max_range_m)

        # Log-odds map (0.0 = unknown, < -0.4 = free, > +0.6 = occupied)
        self.log_odds = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.visitation = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.temp_blocked = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        c = int(round(x / self.resolution)) + self.origin
        r = int(round(y / self.resolution)) + self.origin
        return r, c

    def grid_to_world(self, r: int, c: int) -> Tuple[float, float]:
        x = (c - self.origin) * self.resolution
        y = (r - self.origin) * self.resolution
        return float(x), float(y)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size

    def get_discrete_map(self) -> np.ndarray:
        """Return 2D grid with values {UNKNOWN=0, FREE=1, OCCUPIED=2}."""
        grid = np.full((self.grid_size, self.grid_size), UNKNOWN, dtype=np.uint8)
        grid[self.log_odds < -0.4] = FREE
        grid[(self.log_odds > 0.6) | (self.temp_blocked > 0.5)] = OCCUPIED
        return grid

    def update_from_depth(
        self,
        depth: np.ndarray,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        hfov_deg: float = 87.0,
        camera_height_m: float = 1.22,
        stride: int = 4,
    ) -> None:
        """Fuse an egocentric depth frame (meters, HxW) into the online occupancy grid.

        Convention: robot forward is +X at yaw=0, left is +Y, up is +Z.
        """
        h, w = depth.shape
        fx = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        fy = fx
        cx, cy = w / 2.0, h / 2.0

        # Decay temporary safety blocks gently over time
        self.temp_blocked *= 0.992

        # Mark robot footprint as visited & free
        rr, cc = self.world_to_grid(robot_x, robot_y)
        r_cells = max(1, int(round(self.robot_radius_m / self.resolution)))
        r0, r1 = max(0, rr - r_cells), min(self.grid_size, rr + r_cells + 1)
        c0, c1 = max(0, cc - r_cells), min(self.grid_size, cc + r_cells + 1)
        self.visitation[r0:r1, c0:c1] += 1.0
        self.log_odds[r0:r1, c0:c1] = np.minimum(self.log_odds[r0:r1, c0:c1], -1.0)

        # Subsample depth pixels for fast online raycasting
        vs = np.arange(0, h, stride)
        us = np.arange(0, w, stride)
        uu, vv = np.meshgrid(us, vs)
        d = depth[vv, uu].astype(np.float32)

        valid = np.isfinite(d) & (d > 0.12) & (d < self.max_range_m)
        if not np.any(valid):
            return

        d_v = d[valid]
        u_v = uu[valid].astype(np.float32)
        v_v = vv[valid].astype(np.float32)

        # Camera-frame coordinates (forward=+x_cam, left=+y_cam, up=+z_cam)
        x_cam = d_v
        y_cam = -((u_v - cx) / fx) * d_v
        z_world = camera_height_m - ((v_v - cy) / fy) * d_v

        cos_y, sin_y = np.cos(robot_yaw), np.sin(robot_yaw)
        x_w = robot_x + cos_y * x_cam - sin_y * y_cam
        y_w = robot_y + sin_y * x_cam + cos_y * y_cam

        # Floor points (< min_obstacle_z) indicate free space along their rays
        is_obs = (z_world >= self.min_obstacle_z) & (z_world <= self.max_obstacle_z)
        is_floor = (z_world >= -0.15) & (z_world < self.min_obstacle_z)

        # Carve free space along sampled points between robot and hit points
        free_mask = is_obs | is_floor
        if np.any(free_mask):
            xf, yf = x_w[free_mask], y_w[free_mask]
            # Vectorized ray marching at 8 intermediate fractions
            for alpha in (0.15, 0.30, 0.45, 0.60, 0.72, 0.84, 0.92):
                rx = robot_x + alpha * (xf - robot_x)
                ry = robot_y + alpha * (yf - robot_y)
                rc = np.rint(rx / self.resolution).astype(np.int32) + self.origin
                rr_i = np.rint(ry / self.resolution).astype(np.int32) + self.origin
                ib = (rr_i >= 0) & (rr_i < self.grid_size) & (rc >= 0) & (rc < self.grid_size)
                self.log_odds[rr_i[ib], rc[ib]] = np.clip(
                    self.log_odds[rr_i[ib], rc[ib]] - 0.35, -4.0, 6.0
                )

        # Mark obstacle endpoints
        if np.any(is_obs):
            xo, yo = x_w[is_obs], y_w[is_obs]
            oc = np.rint(xo / self.resolution).astype(np.int32) + self.origin
            or_i = np.rint(yo / self.resolution).astype(np.int32) + self.origin
            ib = (or_i >= 0) & (or_i < self.grid_size) & (oc >= 0) & (oc < self.grid_size)
            self.log_odds[or_i[ib], oc[ib]] = np.clip(
                self.log_odds[or_i[ib], oc[ib]] + 0.90, -4.0, 6.0
            )

    def mark_blocked_sector(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        sector_deg: Tuple[float, float] = (-20.0, 20.0),
        dist_m: float = 0.55,
    ) -> None:
        """Mark a temporary obstacle arc in front of the robot when Safety Shield triggers HARD_BLOCK."""
        angles = np.linspace(np.radians(sector_deg[0]), np.radians(sector_deg[1]), 9)
        for ang in angles:
            wx = robot_x + dist_m * np.cos(robot_yaw + ang)
            wy = robot_y + dist_m * np.sin(robot_yaw + ang)
            r, c = self.world_to_grid(wx, wy)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if self.in_bounds(r + dr, c + dc):
                        self.temp_blocked[r + dr, c + dc] = 2.0

    def get_inflated_obstacles(self) -> np.ndarray:
        """Return boolean mask of obstacles inflated by robot_radius + safety_margin."""
        grid = self.get_discrete_map()
        obs = grid == OCCUPIED
        inflate_cells = max(1, int(round((self.robot_radius_m + self.safety_margin_m) / self.resolution)))
        if not np.any(obs):
            return obs
        # Pure-NumPy circular dilation without SciPy dependency
        ys, xs = np.nonzero(obs)
        inflated = obs.copy()
        dy, dx = np.mgrid[-inflate_cells : inflate_cells + 1, -inflate_cells : inflate_cells + 1]
        disk = (dx * dx + dy * dy) <= (inflate_cells * inflate_cells)
        offsets_r = dy[disk]
        offsets_c = dx[disk]
        for dr, dc in zip(offsets_r, offsets_c):
            nr = np.clip(ys + dr, 0, self.grid_size - 1)
            nc = np.clip(xs + dc, 0, self.grid_size - 1)
            inflated[nr, nc] = True
        return inflated

    def detect_frontiers(self, min_cluster_cells: int = 6) -> List[Frontier]:
        """Find navigable frontier clusters (FREE cells adjacent to UNKNOWN, away from inflated obstacles)."""
        grid = self.get_discrete_map()
        free = grid == FREE
        unknown = grid == UNKNOWN
        inflated = self.get_inflated_obstacles()

        # 4-neighbor check: FREE & not inflated & adjacent to UNKNOWN
        adj_unknown = np.zeros_like(free)
        adj_unknown[1:, :] |= unknown[:-1, :]
        adj_unknown[:-1, :] |= unknown[1:, :]
        adj_unknown[:, 1:] |= unknown[:, :-1]
        adj_unknown[:, :-1] |= unknown[:, 1:]

        frontier_mask = free & (~inflated) & adj_unknown
        rs, cs = np.nonzero(frontier_mask)
        if len(rs) == 0:
            return []

        # Connected-component BFS clustering
        visited = np.zeros_like(frontier_mask)
        frontiers: List[Frontier] = []
        ig_radius = int(round(1.0 / self.resolution))

        for sr, sc in zip(rs, cs):
            if visited[sr, sc]:
                continue
            queue = [(int(sr), int(sc))]
            visited[sr, sc] = True
            cluster = []
            while queue:
                cr, cc = queue.pop()
                cluster.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if self.in_bounds(nr, nc) and frontier_mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            queue.append((nr, nc))

            if len(cluster) < min_cluster_cells:
                continue

            arr = np.asarray(cluster, dtype=np.float32)
            mean_r, mean_c = arr.mean(axis=0)
            # Pick the cluster cell closest to the centroid so it is guaranteed FREE
            dists = (arr[:, 0] - mean_r) ** 2 + (arr[:, 1] - mean_c) ** 2
            best_r, best_c = cluster[int(np.argmin(dists))]

            r0, r1 = max(0, best_r - ig_radius), min(self.grid_size, best_r + ig_radius + 1)
            c0, c1 = max(0, best_c - ig_radius), min(self.grid_size, best_c + ig_radius + 1)
            info_gain = float(np.mean(unknown[r0:r1, c0:c1]))
            revisit = float(np.mean(self.visitation[r0:r1, c0:c1]))

            frontiers.append(
                Frontier(
                    world_xy=self.grid_to_world(best_r, best_c),
                    grid_rc=(best_r, best_c),
                    size_cells=len(cluster),
                    info_gain=info_gain,
                    revisit_penalty=min(1.0, revisit / 10.0),
                )
            )

        return frontiers

    def explored_area_m2(self) -> float:
        grid = self.get_discrete_map()
        return float(np.sum(grid == FREE)) * (self.resolution ** 2)

"""Follows the route part of an instruction ("turn left, second door on the right") on the map the robot has built itself.

The walls of a building share two directions, so the hallway gets its own frame: s runs along the hallway in the direction
of travel, l points to the named side. Doors are the gaps in the wall line on that side; they are counted from the place
where the robot entered the hallway. Nothing here knows the floor plan. If the route cannot be followed (a door is not
recognised, the room does not contain the target), the tracker gives up and the navigator searches as if no route was given.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from g1_office_vln_vla.perception.grid import FREE, OCCUPIED
from g1_office_vln_vla.sim.base import wrap
from g1_office_vln_vla.vln_planner.instruction import RoutePlan

XY = Tuple[float, float]
unit = lambda a: np.array([np.cos(a), np.sin(a)])

LEAVE, HALL, ROOM, FREE_SEARCH = "leave", "hall", "room", "free"
NEXT_DOOR_M = 0.70                                    # a door right beside the starting point is not "the first door" ahead
PATIENCE = {LEAVE: 60, HALL: 60, ROOM: 45}            # decisions per stage before the route is given up


def wall_angle(grid: np.ndarray) -> float:
    """Direction of the walls in [0, pi/2): the rotation that packs the obstacle cells into the fewest rows and columns."""
    rc = np.argwhere(grid == OCCUPIED)
    if len(rc) < 40:
        return 0.0
    p = (rc[:: max(1, len(rc) // 2500)] - rc.mean(0))[:, ::-1]                      # x, y in cells
    score = lambda a: sum((np.bincount((q - q.min()).astype(int)).astype(float) ** 2).sum() for q in (p @ unit(a), p @ unit(a + np.pi / 2)))
    coarse = max(np.radians(np.arange(0, 90, 3)), key=score)
    return float(max(coarse + np.radians(np.arange(-2, 3)), key=score))


class RouteTracker:
    def __init__(self, mapper, plan: RoutePlan) -> None:
        self.mapper, self.plan = mapper, plan
        inside = plan.leave_first or plan.turn is not None
        known = plan.turn == "straight" or plan.turn in ("left", "right") and plan.door_side or not inside and plan.door_side
        self.stage = FREE_SEARCH if not known else LEAVE if inside else HALL
        self.origin: Optional[np.ndarray] = None            # where the robot entered the hallway
        self.ahead: Optional[float] = None                  # direction of travel along the hallway
        self.exit: Optional[Tuple[XY, float]] = None        # first door: centre and direction in which it was crossed
        self.door: Optional[np.ndarray] = None              # centre of the destination door
        self.into: Optional[np.ndarray] = None              # unit vector from the hallway into the destination room
        self.start_yaw: Optional[float] = None
        self._trail: List[np.ndarray] = []
        self._age = 0
        self._room: Optional[np.ndarray] = None
        self.line = 1.0                                     # distance from the origin to the wall with the destination door

    # ---- called at every decision ------------------------------------------------------------------------------------------------
    def update(self, pose) -> None:
        if self.stage == FREE_SEARCH:
            return
        here = np.asarray(pose[:2], float)
        if self.start_yaw is None:
            self.start_yaw = float(pose[2])
        if not self._trail or np.hypot(*(here - self._trail[-1])) > 0.05:
            self._trail.append(here)
        self._age += 1
        self._room = None
        if self._age > PATIENCE[self.stage]:
            self._go(FREE_SEARCH)
        elif self.stage == LEAVE:
            self._find_exit()
        elif self.stage == HALL:
            if self.ahead is None:
                self._hall_from_start()
            self._find_door()
        if self.stage == HALL and self.door is not None and (here - self.door) @ self.into > 0.35 and np.hypot(*(here - self.door)) < 1.6:
            self._go(ROOM)

    def give_up(self) -> None:
        self._go(FREE_SEARCH)

    def _go(self, stage: str) -> None:
        self.stage, self._age = stage, 0

    # ---- first door --------------------------------------------------------------------------------------------------------------
    def _cells(self, xy: np.ndarray) -> np.ndarray:
        """Map values at world points xy (2, ...); same shape as the points, the border value outside the map."""
        c, r = np.clip(np.rint(xy / self.mapper.resolution).astype(int) + self.mapper.origin, 0, self.mapper.grid_size - 1)
        return self.mapper.grids()[0][r, c]

    def _strip(self, s: np.ndarray, l: np.ndarray) -> np.ndarray:
        """Map values in the hallway frame, shape (len(l), len(s))."""
        h = unit(self.ahead)
        return self._cells(self.origin[:, None, None] + h[:, None, None] * s + self.into[:, None, None] * l[:, None])

    def _ray(self, p: np.ndarray, d: np.ndarray, reach: float = 1.2) -> float:
        t = np.arange(0.0, reach, 0.04)
        hit = np.nonzero(self._cells(p[:, None] + d[:, None] * t) == OCCUPIED)[0]
        return float(t[hit[0]]) if len(hit) else reach

    def _find_exit(self) -> None:
        """A door is a short narrow place on the robot's own path, with room to both sides before and after it."""
        if len(self._trail) < 4:
            return
        p = np.asarray(self._trail[-14:])
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        q = np.arange(0.0, s[-1], 0.05)
        path = np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)
        base = wall_angle(self.mapper.grids()[0])
        best = None
        for k in range(6, len(path) - 9):
            move = path[k + 6] - path[k - 6]
            yaw = base + np.round(wrap(np.arctan2(move[1], move[0]) - base) / (np.pi / 2)) * np.pi / 2
            d, n = unit(yaw), unit(yaw + np.pi / 2)
            if move @ d < 0.75 * np.hypot(*move):
                continue
            left, right = self._ray(path[k], n), self._ray(path[k], -n)
            width = left + right
            if not 0.75 < width < 1.55:
                continue
            around = [self._ray(path[k] + o * d, n) + self._ray(path[k] + o * d, -n) for o in (-0.45, 0.45)]
            if min(around) > width + 0.45 and (best is None or width < best[0]):
                best = (width, path[k] + n * (left - right) / 2, yaw)
        if best is None:
            return
        centre, yaw = best[1], float(best[2])
        self.exit = (tuple(centre), yaw)
        if self.plan.turn == "straight":
            self.ahead, side = yaw + np.pi / 2, yaw
        else:
            self.ahead = yaw + (np.pi / 2 if self.plan.turn == "left" else -np.pi / 2)
            side = self.ahead + (np.pi / 2 if self.plan.door_side == "left" else -np.pi / 2)
        self.origin, self.into = centre, np.round(unit(side - base)) @ np.array([unit(base), unit(base + np.pi / 2)])
        self._go(HALL)

    def _hall_from_start(self) -> None:
        """The route starts in the hallway: its direction is the longer free axis, its sense is where the robot looked at first."""
        base, here = wall_angle(self.mapper.grids()[0]), self._trail[0]
        length = [self._ray(here, unit(base + k * np.pi / 2), 6.0) + self._ray(here, unit(base + (k + 2) * np.pi / 2), 6.0) for k in (0, 1)]
        axis = base + (np.pi / 2 if length[1] > length[0] else 0.0)
        self.ahead = float(axis if np.cos(axis - self.start_yaw) > 0 else axis + np.pi)
        self.origin = np.array(here)
        self.into = unit(self.ahead + (np.pi / 2 if self.plan.door_side == "left" else -np.pi / 2))

    # ---- destination door --------------------------------------------------------------------------------------------------------
    def _wall_line(self) -> Optional[float]:
        """Distance from the origin to the hallway wall on the named side."""
        if self.exit is not None and self.into @ unit(self.exit[1]) < -0.5:
            return 0.0                                                                # the wall of the door the robot came through
        lo, hi = (1.5, 2.8) if self.exit is not None else (0.35, 2.0)
        l = np.arange(lo, hi, 0.05)
        hits = (self._strip(np.arange(-4.0, 6.0, 0.05), l) == OCCUPIED).sum(1)
        return float(l[hits.argmax()]) if hits.max() >= 16 else None

    def gaps(self) -> Tuple[List[float], float]:
        """(positions s of the doors on the named side, how far the wall is known without a hole big enough for a door)."""
        line = self._wall_line()
        if line is None:
            return [], 0.0
        self.line = line
        start = -1.2 if self.plan.turn == "straight" else NEXT_DOOR_M
        s = np.arange(start - 0.8, 12.0, 0.05)
        cells = self._strip(s, line + np.arange(-0.15, 0.16, 0.05))
        wall = (cells == OCCUPIED).any(0)
        open_ = ~wall & ((cells == FREE).mean(0) > 0.6)
        doors, known, k = [], start, 0
        while k < len(s):
            j = k
            kind = (wall[k], open_[k])
            while j < len(s) and (wall[j], open_[j]) == kind:
                j += 1
            length = (j - k) * 0.05
            mid = (s[k] + s[min(j, len(s)) - 1]) / 2
            if kind[1] and 0.70 <= length <= 1.7:
                if mid > start:
                    doors.append(float(mid))
            elif not kind[0] and length > 0.6 and s[j - 1] > start:                      # unknown stretch: a door could hide here
                break
            known = float(s[j - 1])
            k = j
        return doors, known

    def _find_door(self) -> None:
        doors, _ = self.gaps()
        if self.plan.turn == "straight":
            doors = [d for d in doors if abs(d) < 1.2]
            number = 1
        else:
            number = self.plan.door_number or 1
        if len(doors) < number:                                                       # the map has changed: that was no door
            self.door = None
            return
        door = self.origin + doors[number - 1] * unit(self.ahead) + self.line * self.into
        if self.door is None:
            self._age = 0
        self.door = door

    # ---- what the navigator asks -------------------------------------------------------------------------------------------------
    def entrance(self) -> List[XY]:
        """Where to walk once the destination door is known: just inside the room, else the doorway, else in front of it."""
        return [tuple(self.door + o * self.into) for o in (0.75, 0.0, -0.6)] if self.stage == HALL and self.door is not None else []

    def progress(self, xy: XY) -> float:
        """How well a frontier continues the route (-1..1), while the robot looks for the door."""
        rel = np.asarray(xy) - self.origin
        s, l = rel @ unit(self.ahead), rel @ self.into
        if self.door is not None:
            return float(np.clip(1.0 - np.hypot(*(np.asarray(xy) - self.door)) / 2.0, -1, 1))
        if not self.line - 2.4 < l < self.line + 0.1:                                 # inside a room, not in the hallway
            return -1.0
        return float(np.clip(s / 2.0, -1, 1) + 0.1 * np.clip(s, 0, 10))

    def in_room(self, xy: XY, slack_m: float = 0.7) -> bool:
        """Is this place in the destination room? The room is the free space behind the door, with the doorway closed."""
        if self._room is None:
            free = (self.mapper.grids()[0] == FREE).astype(np.uint8)
            h = unit(self.ahead)
            a, b = self.door - 0.9 * h, self.door + 0.9 * h
            cut = [tuple(int(v) for v in self.mapper.world_to_grid(*p)[::-1]) for p in (a, b)]
            cv2.line(free, cut[0], cut[1], 0, 3)
            _, lab = cv2.connectedComponents(free, connectivity=4)
            r, c = self.mapper.world_to_grid(*(self.door + 0.6 * self.into))
            here = lab[max(0, r - 6):r + 7, max(0, c - 6):c + 7]
            ids = here[here > 0]
            room = lab == np.bincount(ids).argmax() if len(ids) else np.zeros(lab.shape, bool)
            self._room = cv2.distanceTransform((~room).astype(np.uint8), cv2.DIST_L2, 5) * self.mapper.resolution
        beyond = (np.asarray(xy) - self.door) @ self.into > -0.05
        return bool(beyond and self._room[self.mapper.world_to_grid(*xy)] <= slack_m)

"""Procedural office floor plans + automatically generated VLN instructions.

A hallway with rooms on both sides, furnished by room type. Every seed gives a different
building, so train / validation / test splits never share a floor plan.

Two versions. Version 1 made the results published before December 2026. Its instructions are not needed to succeed: the
goal object is usually the only one of its kind, and about 15% of the texts name the room behind the wall of the goal.
Version 2 repeats two room types three times, so only the route tells the copies apart, and ends every path in the goal's room.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from g1_office_vln_vla.sim.base import GridGraph, VLNEpisode, XY, distance_field, path_length, resample, wrap

# label -> (length along wall, depth, height)
CATALOG: Dict[str, Tuple[float, float, float]] = {
    "desk": (1.4, 0.7, 0.75), "office chair": (0.5, 0.5, 0.95), "monitor": (0.55, 0.12, 0.42),
    "meeting table": (2.0, 1.0, 0.75), "whiteboard": (1.5, 0.08, 1.0), "bookshelf": (1.0, 0.35, 1.8),
    "plant": (0.45, 0.45, 1.2), "sofa": (1.8, 0.8, 0.8), "coffee table": (0.9, 0.5, 0.42),
    "television": (1.1, 0.08, 0.65), "kitchen counter": (1.8, 0.6, 0.9), "microwave": (0.5, 0.36, 0.3),
    "coffee machine": (0.28, 0.3, 0.4), "refrigerator": (0.7, 0.7, 1.75), "round table": (0.8, 0.8, 0.75),
    "printer": (0.7, 0.6, 1.05), "cabinet": (0.9, 0.45, 1.1), "trash can": (0.32, 0.32, 0.55), "person": (0.5, 0.5, 1.7),
}

# room type -> furniture; (item, "wall"/"center"/"on:<parent>"/"at:<parent>")
ROOMS: Dict[str, List[Tuple[str, str]]] = {
    "meeting room": [("meeting table", "center"), ("office chair", "at:meeting table"), ("office chair", "at:meeting table"),
                     ("whiteboard", "wall"), ("plant", "wall")],
    "workspace": [("desk", "wall"), ("monitor", "on:desk"), ("office chair", "at:desk"), ("desk", "wall"),
                  ("monitor", "on:desk"), ("office chair", "at:desk"), ("trash can", "wall")],
    "manager office": [("desk", "wall"), ("monitor", "on:desk"), ("office chair", "at:desk"), ("bookshelf", "wall"), ("plant", "wall")],
    "pantry": [("kitchen counter", "wall"), ("microwave", "on:kitchen counter"), ("coffee machine", "on:kitchen counter"),
               ("refrigerator", "wall"), ("round table", "wall")],
    "lounge": [("sofa", "wall"), ("coffee table", "at:sofa"), ("television", "wall"), ("plant", "wall")],
    "print room": [("printer", "wall"), ("cabinet", "wall"), ("bookshelf", "wall"), ("trash can", "wall")],
}
ROUND = ("plant", "round table", "trash can")
GOAL_ROOMS = ("meeting room", "manager office", "pantry", "lounge", "print room")      # room types that hold a goal object
GOAL_LABELS = ("microwave", "refrigerator", "printer", "sofa", "whiteboard", "bookshelf", "television", "coffee machine")


@dataclass
class Item:
    label: str
    cx: float
    cy: float
    sx: float                                  # full extents in world axes
    sy: float
    z0: float
    sz: float
    facing: float                              # yaw of the front side
    room: int

    def outline(self, n: int = 5) -> List[XY]:
        t = np.linspace(-0.5, 0.5, n)
        return [(self.cx + a * self.sx, self.cy + b * self.sy) for a in t for b in t if max(abs(a), abs(b)) > 0.49]


@dataclass
class Room:
    kind: str
    x0: float
    y0: float
    x1: float
    y1: float
    door: Optional[XY] = None                  # centre of the door onto the hallway
    side: int = 0                              # +1 north of the hallway, -1 south, 0 the hallway itself

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass
class OfficeLayout:
    seed: int
    rooms: List[Room] = field(default_factory=list)
    walls: List[Tuple[float, float, float, float]] = field(default_factory=list)   # x0, y0, x1, y1
    items: List[Item] = field(default_factory=list)
    glass: List[Tuple[float, float, float, float]] = field(default_factory=list)
    res: float = 0.05
    size_m: float = 24.0
    version: int = 1

    # ---- ground-truth grids (used for collisions, metrics and expert labels only) ----
    def to_rc(self, x: float, y: float) -> Tuple[int, int]:
        o = int(self.size_m / self.res) // 2
        return int(round(y / self.res)) + o, int(round(x / self.res)) + o

    def to_xy(self, r: int, c: int) -> XY:
        o = int(self.size_m / self.res) // 2
        return (c - o) * self.res, (r - o) * self.res

    def finalize(self) -> None:
        n = int(self.size_m / self.res)
        occ = np.zeros((n, n), bool)
        rects = self.walls + self.glass + [
            (i.cx - i.sx / 2, i.cy - i.sy / 2, i.cx + i.sx / 2, i.cy + i.sy / 2) for i in self.items
            if i.z0 < 1.35 and i.z0 + i.sz > 0.05 and i.label not in ROUND]
        for x0, y0, x1, y1 in rects:
            (r0, c0), (r1, c1) = self.to_rc(x0, y0), self.to_rc(x1, y1)
            occ[r0:r1 + 1, c0:c1 + 1] = True
        yy, xx = np.mgrid[0:n, 0:n]
        for i in self.items:
            if i.label in ROUND:
                r, c = self.to_rc(i.cx, i.cy)
                occ |= (yy - r) ** 2 + (xx - c) ** 2 <= (i.sx / 2 / self.res) ** 2
        inside = np.zeros_like(occ)
        for rm in self.rooms:
            (r0, c0), (r1, c1) = self.to_rc(rm.x0, rm.y0), self.to_rc(rm.x1, rm.y1)
            inside[r0:r1 + 1, c0:c1 + 1] = True
        self.floor = inside & ~occ
        self.sdf = distance_field(occ | ~inside, self.res)
        self.graph = GridGraph(self.sdf > 0.38, self.sdf, self.res)

    def room_at(self, x: float, y: float) -> int:
        return next((k for k, r in enumerate(self.rooms) if r.contains(x, y)), -1)

    def shortest(self, start: XY, targets: List[XY], box: Optional[Tuple[float, float, float, float]] = None) -> List[XY]:
        """Clearance-aware shortest path from start to the cheapest of the target points. With `box` it must end inside that room."""
        if not self.graph.solve(self.to_rc(*start)):
            return []
        if box:
            self.graph.end_inside(self.to_rc(box[0], box[1]), self.to_rc(box[2], box[3]))
        best = min(targets, key=lambda p: self.graph.cost_to(self.to_rc(*p), 16))
        return [self.to_xy(*rc) for rc in self.graph.path_to(self.to_rc(*best), 16)]


def generate_office(seed: int, with_glass: bool = True, version: int = 1) -> OfficeLayout:
    """Build a floor plan; retries internally until every room is reachable."""
    for attempt in range(50):
        lay = _try_generate(seed, np.random.default_rng([seed, attempt]), with_glass, version)
        lay.finalize()
        hall = lay.rooms[0]
        if not lay.graph.solve(lay.to_rc((hall.x0 + hall.x1) / 2, 0.0)):
            continue
        centres_ok = all(np.isfinite(lay.graph.cost_to(lay.to_rc((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2), 24)) for r in lay.rooms)
        items_ok = all(np.isfinite(lay.graph.cost_to(lay.to_rc(i.cx, i.cy), 18)) for i in lay.items if i.label in GOAL_LABELS)
        if centres_ok and items_ok:
            return lay
    raise RuntimeError(f"office seed {seed}: no valid layout in 50 attempts")


def _try_generate(seed: int, rng: np.random.Generator, with_glass: bool, version: int) -> OfficeLayout:
    lay = OfficeLayout(seed, version=version)
    hw, t = rng.uniform(0.95, 1.15), 0.06                              # hallway half width, wall half thickness
    length = rng.uniform(10.5, 13.0)
    x_lo, x_hi = -length / 2, length / 2
    lay.rooms.append(Room("hallway", x_lo, -hw, x_hi, hw))
    lay.walls += [(x_lo - t, -hw - t, x_lo + t, hw + t), (x_hi - t, -hw - t, x_hi + t, hw + t)]
    if version == 1:
        kinds = [str(k) for k in rng.permutation(list(ROOMS))]
        kinds.insert(int(rng.integers(0, 6)), "workspace")
    else:
        first = str(rng.choice(GOAL_ROOMS))
        second = str(rng.choice([k for k in ROOMS if k != first]))
        kinds = [str(k) for k in rng.permutation([first, second] * 3)]
    for side in (1, -1):
        n = min(3, len(kinds))
        cuts = np.linspace(x_lo, x_hi, n + 1)
        cuts[1:-1] += rng.uniform(-0.35, 0.35, n - 1)
        depth = rng.uniform(3.6, 4.6)
        y_in, y_out = side * hw, side * (hw + depth)
        lay.walls.append((x_lo - t, y_out - t, x_hi + t, y_out + t))
        lay.walls += [(e - t, min(y_in, y_out), e + t, max(y_in, y_out)) for e in (x_lo, x_hi)]
        for k in range(n):
            a, b = cuts[k], cuts[k + 1]
            half = rng.uniform(0.52, 0.62)
            dx = rng.uniform(a + half + 0.35, b - half - 0.35)
            room = Room(kinds.pop(), a, min(y_in, y_out), b, max(y_in, y_out), (float(dx), float(y_in)), side)
            lay.rooms.append(room)
            glass_wall = with_glass and room.kind == "meeting room"
            for u, v in ((a, dx - half), (dx + half, b)):
                (lay.glass if glass_wall and v - u > 0.5 else lay.walls).append((u, y_in - t, v, y_in + t))
            if k:
                lay.walls.append((a - t, min(y_in, y_out), a + t, max(y_in, y_out)))
            _furnish(lay, len(lay.rooms) - 1, rng)
    return lay


def _furnish(lay: OfficeLayout, ri: int, rng: np.random.Generator) -> None:
    room = lay.rooms[ri]
    placed: List[Item] = []

    def fits(it: Item, gap: float) -> bool:
        if not (room.x0 + 0.06 <= it.cx - it.sx / 2 and it.cx + it.sx / 2 <= room.x1 - 0.06
                and room.y0 + 0.06 <= it.cy - it.sy / 2 and it.cy + it.sy / 2 <= room.y1 - 0.06):
            return False
        dx = max(0.0, abs(room.door[0] - it.cx) - it.sx / 2)
        dy = max(0.0, abs(room.door[1] - it.cy) - it.sy / 2)
        if np.hypot(dx, dy) < 1.15:
            return False
        return all(abs(it.cx - o.cx) > (it.sx + o.sx) / 2 + gap or abs(it.cy - o.cy) > (it.sy + o.sy) / 2 + gap for o in placed)

    for label, where in ROOMS[room.kind]:
        ln, dp, h = CATALOG[label]
        mode, _, parent_label = where.partition(":")
        parent = next((o for o in reversed(placed) if o.label == parent_label), None)
        for _ in range(60):
            if mode == "wall":
                wall = int(rng.integers(0, 3))                          # never the hallway wall
                facing = (-np.pi / 2 * room.side, 0.0, np.pi)[wall]
                sx, sy = (ln, dp) if wall == 0 else (dp, ln)
                if wall == 0:
                    cy = (room.y1 - dp / 2 - 0.1) if room.side > 0 else (room.y0 + dp / 2 + 0.1)
                    cx = rng.uniform(room.x0 + ln / 2 + 0.1, room.x1 - ln / 2 - 0.1)
                else:
                    cx = room.x0 + dp / 2 + 0.1 if wall == 1 else room.x1 - dp / 2 - 0.1
                    cy = rng.uniform(room.y0 + ln / 2 + 0.1, room.y1 - ln / 2 - 0.1)
                z0 = {"whiteboard": 0.85, "television": 0.95}.get(label, 0.0)
                it, gap = Item(label, cx, cy, sx, sy, z0, h, facing, ri), 0.05
            elif mode == "center":
                cx, cy = (room.x0 + room.x1) / 2 + rng.uniform(-0.2, 0.2), (room.y0 + room.y1) / 2 + room.side * 0.35
                it, gap = Item(label, cx, cy, ln, dp, 0.0, h, 0.0, ri), 0.05
            elif parent is None:
                break
            elif mode == "on":
                f = np.array([np.cos(parent.facing), np.sin(parent.facing)])
                along = np.array([-f[1], f[0]])
                taken = sum(o.z0 > 0.5 and abs(o.cx - parent.cx) < 1 and abs(o.cy - parent.cy) < 1 for o in placed)
                off = along * (0.45 if taken % 2 else -0.35) if parent.label == "kitchen counter" else along * rng.uniform(-0.25, 0.25)
                sx, sy = (ln, dp) if abs(f[1]) > 0.5 else (dp, ln)
                it = Item(label, parent.cx + off[0] - 0.06 * f[0], parent.cy + off[1] - 0.06 * f[1], sx, sy, parent.sz, h, parent.facing, ri)
                placed.append(it)
                break
            else:                                                       # "at": in front of the parent
                ang = parent.facing if parent_label != "meeting table" else rng.choice([np.pi / 2, -np.pi / 2])
                f = np.array([np.cos(ang), np.sin(ang)])
                reach = (parent.sx if abs(f[0]) > 0.5 else parent.sy) / 2 + dp / 2 + (0.45 if label == "coffee table" else 0.03)
                lat = rng.uniform(-0.55, 0.55) if parent_label == "meeting table" else 0.0
                sx, sy = (ln, dp) if abs(f[1]) > 0.5 else (dp, ln)
                it = Item(label, parent.cx + reach * f[0] + lat * abs(f[1]), parent.cy + reach * f[1] + lat * abs(f[0]), sx, sy, 0.0, h, ang + np.pi, ri)
                gap = -0.01
            if fits(it, gap):
                placed.append(it)
                break
    lay.items += placed


# ------------------------------------------------------------------ language ---------------------------------------------------------

def _side(cross: float) -> str:
    return "left" if cross > 0 else "right"


def route_key(lay: OfficeLayout, path: List[XY]) -> Optional[tuple]:
    """What a description of this path tells: (turn, side of the door, number of the door, room type).

    None if the text would not say which door to take, or if nothing leads there. Two goals with the same key cannot be told apart by the instruction."""
    if not path:
        return None
    p = resample(path, 0.25)
    ids = [lay.room_at(*q) for q in p]
    start, end = ids[0], ids[-1]
    hall = [q for q, k in zip(p, ids) if k == 0]
    if end in (0, start) or len(hall) < 2:
        return None
    room, travel = lay.rooms[end], hall[-1][0] - hall[0][0]
    if abs(travel) <= 1.0:
        return ("straight", None, None, room.kind) if start != 0 and room.side == -lay.rooms[start].side else None
    going = np.sign(travel)
    turn = _side(lay.rooms[start].side * going) if start != 0 else None
    return turn, _side(room.side * going), _door_number(lay, hall, start, room, going), room.kind


def _door_number(lay: OfficeLayout, hall: List[XY], start: int, room: Room, going: float) -> int:
    """Number of the room's door along its side of the hallway, counted from where the robot enters the hallway."""
    lo, hi = sorted((hall[0][0], room.door[0]))
    same = [r for r in lay.rooms[1:] if r.side == room.side and lo - 0.01 + 0.7 * (going > 0) < r.door[0] < hi + 0.01 - 0.7 * (going < 0)
            and r is not lay.rooms[start]]
    return min(4, max(1, len(same)))


def describe_route(lay: OfficeLayout, path: List[XY], goal: Item, rng: np.random.Generator) -> str:
    """Turn a reference path into an R2R-style instruction that never leaks coordinates."""
    p = resample(path, 0.25)
    ids = [lay.room_at(*q) for q in p]
    start, end = ids[0], ids[-1]
    parts: List[str] = []
    pick = lambda *opts: str(rng.choice(opts))
    pts_hall = [q for q, k in zip(p, ids) if k == 0]
    going = np.sign(pts_hall[-1][0] - pts_hall[0][0]) if len(pts_hall) > 1 else 0.0     # +1 east / -1 west
    travel = abs(pts_hall[-1][0] - pts_hall[0][0]) if len(pts_hall) > 1 else 0.0

    if start != 0 and end != start:
        exit_dir = -lay.rooms[start].side                               # y direction when leaving through the door
        parts.append(pick("Leave the room through the door", "Walk out of this room", f"Exit the {lay.rooms[start].kind}"))
        if travel > 1.0:
            parts.append(pick("turn {} into the hallway", "go {} along the corridor").format(_side(-exit_dir * going)))
        elif lay.rooms[end].side == -lay.rooms[start].side and end != 0:
            parts.append(pick("cross the hallway", "go straight across the corridor"))
    if end not in (0, start):
        room = lay.rooms[end]
        if travel > 1.0:
            marks = [i.label for i in lay.items if i.room == 0 and min(np.hypot(*(p - [i.cx, i.cy]).T)) < 1.6 and i.label != "person"]
            if marks:
                parts.append(f"walk past the {marks[0]}")
            nth = ("first", "second", "third", "fourth")[_door_number(lay, pts_hall, start, room, going) - 1]
            parts.append(pick("enter the {} door on your {}", "take the {} doorway on the {}").format(nth, _side(room.side * going)))
        parts.append(pick(f"go into the {room.kind}", f"walk into the {room.kind}"))
    parts.append(pick("stop next to the {}", "stop in front of the {}", "wait by the {}").format(goal.label))
    text = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1] + "."
    return text[0].upper() + text[1:]


def _route_is_needed(lay: OfficeLayout, start: XY, path: List[XY], goal: Item, same: List[Item]) -> bool:
    """The instruction says which door to take, and no other object of the same kind fits it."""
    key = route_key(lay, path)
    if key is None:
        return False
    for other in same:
        if other is not goal:
            rm = lay.rooms[other.room]
            if route_key(lay, lay.shortest(start, other.outline(), (rm.x0, rm.y0, rm.x1, rm.y1))) == key:
                return False
    return True


def make_episode(lay: OfficeLayout, task: str, rng: np.random.Generator, min_len: float = 4.0) -> VLNEpisode:
    """Sample a start pose and goal. `route` is VLN proper, `object` is ObjectNav, `explore` covers the floor."""
    free = np.argwhere(lay.sdf > 0.5)
    for _ in range(200):
        r, c = free[rng.integers(len(free))]
        start = lay.to_xy(int(r), int(c))
        if lay.room_at(*start) < 0:
            continue
        yaw = float(rng.uniform(-np.pi, np.pi))
        if task == "explore":
            return VLNEpisode(task, "Explore every room of this unknown office and map it.", (*start, yaw))
        goals = [i for i in lay.items if i.label in GOAL_LABELS]
        if not goals:
            break
        goal = goals[int(rng.integers(len(goals)))]
        same = [i for i in goals if i.label == goal.label]
        targets = [goal] if task == "route" else same
        box = None
        if task == "route" and lay.version >= 2:
            rm = lay.rooms[goal.room]
            box = (rm.x0, rm.y0, rm.x1, rm.y1)
        path = lay.shortest(start, [q for i in targets for q in i.outline()], box)
        if path_length(path) < min_len or box and not _route_is_needed(lay, start, path, goal, same):
            continue
        if task == "route":
            text = describe_route(lay, path, goal, rng)
            ahead = path[min(len(path) - 1, 16)]
            yaw = float(wrap(np.arctan2(ahead[1] - start[1], ahead[0] - start[0]) + rng.normal(0.0, 0.5)))
        else:
            text = str(rng.choice(["Find the nearest {} in this office.", "Go to a {}.", "Look for a {} and stop next to it."])).format(goal.label)
        return VLNEpisode(task, text, (*start, yaw), goal.label, [q for i in targets for q in i.outline()], path, path_length(path), box)
    raise RuntimeError(f"no {task} episode for office seed {lay.seed}")

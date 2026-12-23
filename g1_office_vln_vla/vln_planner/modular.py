"""Modular VLN navigator: instruction -> sub-goals -> frontier / object / stop decisions on the online map.

Uses only what the robot has perceived. With follow_route=True (policy "follower") the turn, the side and the number of the door
are followed by route.py. Without it (policy "modular", the v3 baseline) they have no effect in practice: _track_door almost
never recognises the first doorway, so _language_bias stays 0. That is kept as it is, because published numbers depend on it.

It is (a) a zero-shot agent of its own and (b) the realizable teacher for
exploration and ObjectNav samples. Route-following labels come from RouteExpert, which is privileged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from g1_office_vln_vla.perception.object_memory import ROOM_FUNCTION, ObjectInstance, ObjectMemory, function_of, relevance
from g1_office_vln_vla.perception.grid import FREE
from g1_office_vln_vla.sim.base import GridGraph, wrap
from g1_office_vln_vla.vln_planner.instruction import RoutePlan, parse_instruction
from g1_office_vln_vla.vln_planner.route import FREE_SEARCH, HALL, LEAVE, ROOM, RouteTracker

XY = Tuple[float, float]

@dataclass
class Decision:
    kind: str                                  # GOAL | TURN | STOP
    waypoint: Optional[XY] = None
    yaw: Optional[float] = None
    path: List[XY] = field(default_factory=list)
    status: str = ""
    target_xy: Optional[XY] = None


def lookahead(mapper, pose, path: Sequence[XY], reach: float = 1.5, clear: float = 0.31) -> XY:
    """Farthest path point reachable in a straight line with body clearance."""
    sdf = mapper.grids()[1]
    best = path[min(len(path) - 1, 2)]
    for k in [*range(2, len(path) - 1, 2), len(path) - 1]:
        p = path[k]
        L = np.hypot(p[0] - pose[0], p[1] - pose[1])
        if L > reach:
            break
        t = np.linspace(0, 1, max(2, int(L / 0.08)))
        r, c = mapper._rc(pose[0] + t * (p[0] - pose[0]), pose[1] + t * (p[1] - pose[1]))
        if (sdf[r, c] < min(clear, sdf[r[0], c[0]] - 0.01)).any():
            break
        best = p
    return best


class MapPlanner:
    """Shortest paths on the part of the online map that is known to be free."""

    def __init__(self, mapper) -> None:
        self.mapper = mapper

    def graph(self, pose, clear_m: float = 0.36) -> Optional[GridGraph]:
        grid, sdf, _ = self.mapper.grids()
        known = np.argwhere(grid == FREE)
        (r0, c0), (r1, c1) = np.maximum(known.min(0) - 2, 0), known.max(0) + 3
        self._off = np.array([r0, c0])
        free = (grid[r0:r1, c0:c1] == FREE) & (sdf[r0:r1, c0:c1] > clear_m)
        for hx, hy, *_ in self.mapper.humans:
            r, c = self.mapper.world_to_grid(hx, hy)
            yy, xx = np.ogrid[r0:r1, c0:c1]
            free &= (yy - r) ** 2 + (xx - c) ** 2 > (0.75 / self.mapper.resolution) ** 2
        if not free.any():
            return None
        g = GridGraph(free, sdf[r0:r1, c0:c1], self.mapper.resolution)
        return g if g.solve(self._loc(pose[:2])) else None

    def _loc(self, xy) -> Tuple[int, int]:
        r, c = self.mapper.world_to_grid(*xy)
        return int(r - self._off[0]), int(c - self._off[1])

    def path(self, g: GridGraph, xy: XY, radius: int = 14) -> List[XY]:
        return [self.mapper.grid_to_world(r + self._off[0], c + self._off[1]) for r, c in g.path_to(self._loc(xy), radius)]


class ModularNavigator(MapPlanner):
    STOP_DIST = 0.80

    def __init__(self, mapper, memory: ObjectMemory, instruction: str, task: str, scan: bool = True, follow_route: bool = False) -> None:
        super().__init__(mapper)
        self.memory, self.task = memory, task
        self.plan_text = parse_instruction(instruction) if task != "explore" else RoutePlan()
        self.route = RouteTracker(mapper, self.plan_text) if follow_route and task == "route" else None
        self.scan_left = 2 * np.pi - np.radians(80) if scan else 0.0
        self._last_yaw: Optional[float] = None
        self._goal: Optional[Tuple[str, XY]] = None
        self._banned: List[XY] = []
        self._door: Optional[Tuple[XY, float]] = None      # where and in which direction the first door was crossed
        self._trail: List[Tuple[float, float, float, float]] = []
        self.rejected: Set[int] = set()
        self._face_steps = 0
        self.reobservations = 0
        self._empty = 0
        self._waited = 0
        self._unreachable = {}

    # ---- where the instruction points to ---------------------------------------------------------------------------------------
    def _track_door(self, pose) -> None:
        """Remember the first doorway: a local minimum of clearance between two wider places."""
        clear = float(self.mapper.grids()[1][self.mapper.world_to_grid(*pose[:2])])
        if not self._trail or np.hypot(self._trail[-1][0] - pose[0], self._trail[-1][1] - pose[1]) > 0.12:
            self._trail.append((pose[0], pose[1], pose[2], clear))
        if self._door is None and len(self._trail) >= 9:
            w = self._trail[-9:]
            if w[4][3] <= min(q[3] for q in w) + 0.02 and w[4][3] < 0.72:
                a, b, m = np.array(w[0][:2]), np.array(w[-1][:2]), np.array(w[4][:2])
                d = (b - a) / max(1e-6, np.hypot(*(b - a)))
                n = np.array([-d[1], d[0]])
                walls = [not self.mapper.line_of_sight(tuple(m), tuple(m + s * 0.95 * n)) for s in (1, -1)]
                if all(walls):
                    self._door = (tuple(m), float(np.arctan2(m[1] - a[1], m[0] - a[0])))

    def _language_bias(self, xy: XY) -> float:
        """Agreement (-1..1) of a frontier with the turn / door side named in the instruction."""
        p = self.plan_text
        if self._door is None:
            return 0.0
        (dx, dy), yaw = self._door
        if p.turn in ("left", "right"):
            s = 1.0 if p.turn == "left" else -1.0
            hall = yaw + s * np.pi / 2
            rel = np.array([xy[0] - dx, xy[1] - dy])
            along = rel @ [np.cos(hall), np.sin(hall)]
            score = float(np.clip(along / 2.0, -1, 1))
            if p.door_side:
                d = 1.0 if p.door_side == "left" else -1.0
                lateral = (rel - np.array([np.cos(yaw), np.sin(yaw)]) * 1.0) @ [np.cos(hall + d * np.pi / 2), np.sin(hall + d * np.pi / 2)]
                score = 0.7 * score + 0.3 * float(np.clip(lateral / 1.5, -1, 1))
            return score
        if p.turn == "straight":
            return float(np.clip(((xy[0] - dx) * np.cos(yaw) + (xy[1] - dy) * np.sin(yaw)) / 2.5, -1, 1))
        return 0.0

    def _semantic(self, xy: XY) -> Tuple[float, bool]:
        """(relevance of the surroundings to the target, True if they are clearly irrelevant)."""
        p = self.plan_text
        want = ROOM_FUNCTION.get(p.room) if p.room else None
        seen, best = 0.0, 0.0
        for it in self.memory.items:
            fn = function_of(it.label)
            if fn is None or np.hypot(it.xy[0] - xy[0], it.xy[1] - xy[1]) > 2.2 or not self.mapper.line_of_sight(xy, it.xy, 0.5):
                continue
            seen += it.share(it.label)
            best = max(best, 1.0 if fn == want else relevance(p.target, fn) if p.target else 0.0)
        return best, seen >= 1.5 and best < 0.25

    # ---- decision ---------------------------------------------------------------------------------------------------------------
    def decide(self, pose, replan_reason: str = "") -> Decision:
        self._track_door(pose)
        if self.route:
            self.route.update(pose)
        if self.scan_left > 0:
            if self._last_yaw is not None:
                self.scan_left -= abs(wrap(pose[2] - self._last_yaw))
            self._last_yaw = pose[2]
            if self.scan_left > 0:
                return Decision("TURN", yaw=wrap(pose[2] + 0.7), status="INITIAL_SCAN")
        if replan_reason and self._goal:
            self._banned.append(self._goal[1])
            self._goal = None
        g = self.graph(pose)
        if g is None:
            return Decision("TURN", yaw=wrap(pose[2] + 0.7), status="LOOK_AROUND")
        target = self.plan_text.target if self.task != "explore" else None
        stage = self.route.stage if self.route else FREE_SEARCH
        for spot in self.route.entrance() if stage == HALL else ():
            path = self.path(g, spot, 6)
            if len(path) > 2:
                self._goal = ("door", spot)
                return Decision("GOAL", lookahead(self.mapper, pose, path), path=path, status="TO_DOOR", target_xy=tuple(self.route.door))

        if target and stage in (ROOM, FREE_SEARCH):
            found = self._approach(pose, g, target)
            if found is not None:
                return found
            again = self._reobserve(pose, g, target)
            if again is not None:
                return again
        return self._explore(pose, g)

    def _approach(self, pose, g, target) -> Optional[Decision]:
        cands = [i for i in self.memory.find(target) if i.oid not in self.rejected and (i.label == target or i.share(target) > 0.3)]
        if self.route and self.route.stage == ROOM:
            cands = [i for i in cands if self.route.in_room(i.xy)]
        if not cands:
            self._face_steps = 0
            return None
        def key(i: ObjectInstance) -> float:
            sem, off = self._semantic(i.xy)
            return g.cost_to(self._loc(i.xy), 18) - 6.0 * i.verified(target) - 3.0 * self._language_bias(i.xy) - 2.0 * sem
        it = min(cands, key=key)
        want = ROOM_FUNCTION.get(self.plan_text.room) if self.plan_text.room else None
        if want and self._wrong_place(it, want) and self._other_options(pose, g):
            return None                                                   # right object, wrong room: keep following the instruction
        path = self.path(g, it.xy, 18)
        dist = float(np.hypot(it.xy[0] - pose[0], it.xy[1] - pose[1]))
        at_end = len(path) <= 5
        seen = self.mapper.line_of_sight(tuple(pose[:2]), it.xy, 0.55)
        if seen and (dist < self.STOP_DIST or (at_end and dist < 1.25)):
            bearing = float(np.arctan2(it.xy[1] - pose[1], it.xy[0] - pose[0]))
            if abs(wrap(bearing - pose[2])) > 0.35 and self._face_steps < 12:
                self._face_steps += 1
                return Decision("TURN", yaw=bearing, status="FACE_TARGET", target_xy=it.xy)
            if it.verified(target):
                return Decision("STOP", status="GOAL_REACHED", target_xy=it.xy)
            self._face_steps += 1
            if self._face_steps > 15:
                self.rejected.add(it.oid)
                self._face_steps = 0
                return None
            return Decision("TURN", yaw=bearing, status="VERIFY", target_xy=it.xy)
        if not path or at_end:                                            # wrong side of a wall, or nothing walkable near it yet
            self._unreachable[it.oid] = self._unreachable.get(it.oid, 0) + 1
            if self._unreachable[it.oid] > 6 and at_end and path:
                self.rejected.add(it.oid)
            return None
        self._goal = ("target", it.xy)
        status = "APPROACH" if it.verified(target) else "CHECK_CANDIDATE"
        return Decision("GOAL", lookahead(self.mapper, pose, path), path=path, status=status, target_xy=it.xy)

    def _wrong_place(self, it: ObjectInstance, want: str) -> bool:
        """The instruction names a room, but the objects around this candidate belong to another kind of room."""
        near = [o for o in self.memory.items if o is not it and o.views >= 2 and np.hypot(o.xy[0] - it.xy[0], o.xy[1] - it.xy[1]) < 3.2
                and self.mapper.line_of_sight(it.xy, o.xy, 0.5)]
        fns = [function_of(o.label) for o in near]
        return any(f and f != want for f in fns) and want not in fns

    def _other_options(self, pose, g) -> bool:
        return any(np.isfinite(g.cost_to(self._loc(f.xy), 8)) for f in self.mapper.frontiers())

    def _reobserve(self, pose, g, target) -> Optional[Decision]:
        """SAFARI-style second look at a relevant place that was only seen from afar."""
        for it in self.memory.items:
            if not it.inspected and np.hypot(it.xy[0] - pose[0], it.xy[1] - pose[1]) < 1.9 and it.best_dist < 2.2:
                it.inspected = True
        want = ROOM_FUNCTION.get(self.plan_text.room) if self.plan_text.room else None
        best, best_cost = None, 6.0
        for it in self.memory.items:
            fn = function_of(it.label)
            if it.inspected or fn is None or it.views < 2 or self.route and self.route.stage == ROOM and not self.route.in_room(it.xy):
                continue
            rel = 1.0 if fn == want else relevance(target, fn)
            cost = g.cost_to(self._loc(it.xy), 18) - 1.5 * self._language_bias(it.xy)
            if rel >= 0.9 and cost < best_cost:
                best, best_cost = it, cost
        if best is None:
            return None
        path = self.path(g, best.xy, 18)
        dist = np.hypot(best.xy[0] - pose[0], best.xy[1] - pose[1])
        if len(path) <= 6 or dist < 1.5:
            bearing = float(np.arctan2(best.xy[1] - pose[1], best.xy[0] - pose[0]))
            if abs(wrap(bearing - pose[2])) > 0.4:
                return Decision("TURN", yaw=bearing, status="REOBSERVE", target_xy=best.xy)
            best.inspected = True
            self.reobservations += 1
            return None
        self._goal = ("reobserve", best.xy)
        return Decision("GOAL", lookahead(self.mapper, pose, path), path=path, status="REOBSERVE", target_xy=best.xy)

    def _explore(self, pose, g) -> Decision:
        fronts = self.mapper.frontiers()
        stage = self.route.stage if self.route else FREE_SEARCH
        if stage == ROOM:
            fronts = [f for f in fronts if self.route.in_room(f.xy, 0.1)]
            if not any(np.isfinite(g.cost_to(self._loc(f.xy), 8)) for f in fronts):
                self.route.give_up()                                      # the whole room was seen and the target is not in it
                return self.decide(pose)
        for allow_banned in (False, True):
            best, best_s = None, -1e9
            for f in fronts:
                if not allow_banned and any(np.hypot(f.xy[0] - b[0], f.xy[1] - b[1]) < 0.6 for b in self._banned):
                    continue
                geo = g.cost_to(self._loc(f.xy), 8)
                if not np.isfinite(geo) or geo < 0.25:
                    continue
                s = 1.1 * min(1.0, f.gain_m2 / 3.5) + 0.25 * min(1.0, f.length_m / 1.5) - 0.16 * geo
                s -= 0.10 * abs(wrap(np.arctan2(f.xy[1] - pose[1], f.xy[0] - pose[0]) - pose[2]))
                if stage == HALL:
                    s += 2.5 * self.route.progress(f.xy)
                elif self.task != "explore" and stage != LEAVE:
                    sem, masked = self._semantic(f.xy)
                    s += 1.0 * sem - 1.2 * masked + 1.3 * self._language_bias(f.xy)
                if self._goal and self._goal[0] == "frontier" and np.hypot(f.xy[0] - self._goal[1][0], f.xy[1] - self._goal[1][1]) < 0.8:
                    s += 0.35                                             # hysteresis against flip-flopping
                if s > best_s:
                    best, best_s = f, s
            if best is not None:
                break
            self._banned.clear()
        if best is None:
            self._waited += bool(self.mapper.humans)
            if self.mapper.humans and self._waited < 24:                                        # someone may just be standing in the way
                return Decision("TURN", yaw=pose[2], status="WAIT_FOR_PERSON")
            self._empty += 1
            if self._empty < 14:                                          # look around once before giving up
                return Decision("TURN", yaw=wrap(pose[2] + 0.45), status="LOOK_AROUND")
            return Decision("STOP", status="NOTHING_LEFT")
        self._empty = self._waited = 0
        self._goal = ("frontier", best.xy)
        path = self.path(g, best.xy, 8)
        if len(path) < 3:
            self._banned.append(best.xy)
            return Decision("TURN", yaw=wrap(pose[2] + 0.7), status="LOOK_AROUND")
        return Decision("GOAL", lookahead(self.mapper, pose, path), path=path, status="EXPLORE")


class RouteExpert:
    """Privileged teacher for VLN routes: shortest path on the ground-truth floor plan. Never used at test time."""

    def __init__(self, layout, goal_points: List[XY], stop_dist: float = 0.75, box=None) -> None:
        self.layout, self.goals, self.stop = layout, goal_points, stop_dist
        self.box = box                                                    # room of the goal, see VLNEpisode.goal_box

    def _path(self, pose, mapper) -> List[XY]:
        lay = self.layout
        path = lay.shortest(tuple(pose[:2]), self.goals, self.box) if self.box else lay.shortest(tuple(pose[:2]), self.goals)
        if mapper is None or len(path) < 4:
            return path
        seen = mapper.grids()[1]
        r, c = mapper._rc(*np.asarray(path).T)
        if (seen[r[3:], c[3:]] > 0.34).all() or seen.shape != lay.sdf.shape:
            return path
        # the robot sees something the floor plan lacks (foliage, chair arms): plan around it as well
        sdf = np.minimum(lay.sdf, seen)
        g = GridGraph(sdf > 0.37, sdf, lay.res)
        if not g.solve(lay.to_rc(*pose[:2])):
            return path
        if self.box:
            g.end_inside(lay.to_rc(*self.box[:2]), lay.to_rc(*self.box[2:]))
        best = min(self.goals, key=lambda p: g.cost_to(lay.to_rc(*p), 18))
        return [lay.to_xy(*rc) for rc in g.path_to(lay.to_rc(*best), 18)] or path

    def decide(self, pose, mapper=None) -> Decision:
        q = np.asarray(self.goals)
        d = np.hypot(q[:, 0] - pose[0], q[:, 1] - pose[1])
        near = tuple(q[int(d.argmin())])
        path = self._path(pose, mapper)
        inside = self.box is None or (self.box[0] <= pose[0] <= self.box[2] and self.box[1] <= pose[1] <= self.box[3])
        if inside and (d.min() < self.stop or len(path) <= 3):
            bearing = float(np.arctan2(near[1] - pose[1], near[0] - pose[0]))
            if abs(wrap(bearing - pose[2])) > 0.6:
                return Decision("TURN", yaw=bearing, status="FACE_TARGET", target_xy=near)
            return Decision("STOP", status="GOAL_REACHED", target_xy=near)
        wp = lookahead(mapper, pose, path) if mapper is not None else path[min(len(path) - 1, 20)]
        return Decision("GOAL", wp, path=path, status="EXPERT", target_xy=near)

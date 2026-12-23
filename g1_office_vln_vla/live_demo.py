"""Real-time demo in the browser: click a point on the map, the G1 walks there and avoids what it meets.

    python -m g1_office_vln_vla.live_demo --seed 1000

Runs on a laptop without a CUDA GPU. No VLA is involved: the goal comes from the click, the path from Dijkstra on the
robot's own map, the velocity from the SafetyCage. The robot is given the walls (a floor plan); furniture, people and
boxes placed during the demo are unknown to it until its depth camera sees them.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from g1_office_vln_vla.perception.grid import FREE, OCCUPIED
from g1_office_vln_vla.perception.scan_mapper import PinholeCamera, ScanMapper
from g1_office_vln_vla.safety.cage import SafetyCage
from g1_office_vln_vla.sim.base import GridGraph, VLNEpisode, path_length, wrap
from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
from g1_office_vln_vla.vln_planner.modular import lookahead

DT = 0.25                                    # control period in simulated seconds, the same as in runner.py
BOX_HALF = 0.22
XY = Tuple[float, float]


def _lighten_meshes(m, cell: float = 0.006) -> None:
    """Merge mesh vertices closer than `cell`: the G1 has 370k triangles, far too many for an integrated GPU."""
    for i in range(m.nmesh):
        va, fa, fn = m.mesh_vertadr[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        cells = np.round(m.mesh_vert[va:va + m.mesh_vertnum[i]] / cell).astype(np.int64)
        _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
        f = first[inverse.ravel()][m.mesh_face[fa:fa + fn]]
        keep = np.nonzero((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]))[0]
        if len(keep) < 12:
            continue
        for arr, new in ((m.mesh_face, f[keep]), (m.mesh_facenormal, m.mesh_facenormal[fa + keep]), (m.mesh_facetexcoord, m.mesh_facetexcoord[fa + keep])):
            arr[fa:fa + len(keep)] = new
        m.mesh_facenum[i] = len(keep)


class LiveSim(MujocoOfficeSim):
    """The office simulator plus boxes that can be dropped and removed while it runs."""

    def __init__(self, seed: int, n_people: int = 1, max_boxes: int = 6, render_overview: bool = True) -> None:
        self.boxes: Dict[int, XY] = {}
        super().__init__(seed, n_people, ego_hw=(240, 320), chase_hw=(450, 800), render_overview=render_overview, n_props=max_boxes)
        self._empty_sdf = self.layout.sdf.copy()

    def _build(self, *args) -> None:
        super()._build(*args)
        _lighten_meshes(self.model)
        self.model.vis.quality.shadowsize = 2048

    def _place(self, u, dt: float) -> None:
        for p in self.people:                                            # people step round a box, or turn back if they cannot
            span = p["x1"] - p["x0"]
            s = p["s"] % (2 * span)
            px, way = p["x0"] + (s if s < span else 2 * span - s), 1 if s < span else -1
            for bx, by in self.boxes.values():
                if 0 < (bx - px) * way < 1.6 and abs(by - p["y"]) < 0.5 and abs(by) < p["hw"]:
                    p["y"] = -math.copysign(p["hw"] - 0.35, by)
            shut = {d: any(0 < (bx - px) * d < 0.75 and abs(by - p["now_y"]) < 0.45 for bx, by in self.boxes.values()) for d in (1, -1)}
            p["v"] = 0.0 if all(shut.values()) else 0.45
            p["held"] = p.get("held", 0.0) + dt if abs(p.get("last", 1e9) - px) < 1e-6 else 0.0
            p["last"] = px
            if not shut[-way] and (shut[way] or p["held"] > 3.0):          # or after giving way to the robot for 3 s
                p["s"], p["held"] = 2 * span - s, 0.0
        super()._place(u, dt)

    def _update_boxes(self) -> None:
        n = self.layout.sdf.shape[0]
        axis = (np.arange(n) - n // 2) * self.layout.res
        sdf = self._empty_sdf.copy()
        for x, y in self.boxes.values():
            dx, dy = np.maximum(np.abs(axis - x) - BOX_HALF, 0), np.maximum(np.abs(axis - y) - BOX_HALF, 0)
            sdf = np.minimum(sdf, np.hypot(dy[:, None], dx[None]))
        self.layout.sdf = sdf                                            # ground truth, only used to detect contacts
        for k in range(self.n_props):
            self.data.mocap_pos[self._mocap[f"prop{k}"]] = [*self.boxes[k], 0] if k in self.boxes else [0, 0, -5]

    def toggle_box(self, x: float, y: float) -> str:
        """Place a box, or remove the one that is already there. Returns a message for the user, empty if all is well."""
        for k, b in self.boxes.items():
            if math.hypot(b[0] - x, b[1] - y) < 0.35:
                del self.boxes[k]
                self._update_boxes()
                return ""
        if len(self.boxes) >= self.n_props:
            return f"Chỉ đặt được tối đa {self.n_props} vật cản. Bấm vào một thùng để bỏ nó đi."
        if self.layout.room_at(x, y) < 0 or self._empty_sdf[self.layout.to_rc(x, y)] < 0.10:
            return "Chỗ này đã có tường hoặc đồ đạc."
        if math.hypot(x - self.pose[0], y - self.pose[1]) < 0.85:
            return "Quá sát robot. Hãy đặt cách robot ít nhất 0,85 m."
        if any(math.hypot(x - p["xy"][0], y - p["xy"][1]) < 0.6 for p in self.people):
            return "Có người đang đứng ở đó."
        self.boxes[next(k for k in range(self.n_props) if k not in self.boxes)] = (x, y)
        self._update_boxes()
        return ""

    def clear_boxes(self) -> None:
        self.boxes.clear()
        self._update_boxes()


@dataclass
class NavState:
    status: str = "IDLE"                     # IDLE | WALK | TURN | WAIT | NO_PATH | ARRIVED
    path: List[XY] = field(default_factory=list)
    target: Optional[XY] = None              # reachable point closest to the click
    level: str = "OK"
    clearance: float = 9.0


class LiveNavigator:
    """Click -> Dijkstra on the robot's own map (unknown floor counts as free, replanned every tick) -> SafetyCage."""

    def __init__(self, sim: LiveSim) -> None:
        lay = sim.layout
        self.sim = sim
        self.mapper = ScanMapper(PinholeCamera(sim_hw(sim), sim.hfov_deg, sim.camera_height, sim.camera_pitch, 0.08))
        assert self.mapper.log_odds.shape == lay.sdf.shape and self.mapper.resolution == lay.res
        self.cage = SafetyCage()
        self.goal: Optional[XY] = None
        self.state = NavState()
        self.room = np.full(lay.sdf.shape, -1, np.int16)
        for k, r in enumerate(lay.rooms):
            self.room[self._cells(r.x0, r.y0, r.x1, r.y1)] = k
        for w in lay.walls:
            self.mapper.log_odds[self._cells(*w)] = 3.5
        self._floor_plan = self.mapper.log_odds.copy()
        for w in lay.glass:                                              # invisible to depth: only the floor plan tells
            self.mapper.glass[self._cells(*w)] = 1.0
        rows, cols = np.nonzero(self.room >= 0)
        self._crop = slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)
        self._escape = 0
        self._escape_yaw = 0.0
        self._lost = 0                                                   # ticks without a path
        self._waited = 0                                                 # ticks spent waiting for a person
        self._jams: List[XY] = []                                        # where the cage could not get through

    def _cells(self, x0, y0, x1, y1):
        (r0, c0), (r1, c1) = self.mapper.world_to_grid(x0, y0), self.mapper.world_to_grid(x1, y1)
        return slice(r0, r1 + 1), slice(c0, c1 + 1)

    def set_goal(self, goal: Optional[XY]) -> None:
        self.goal, self._escape, self._lost, self._waited = goal, 0, 0, 0
        self._jams = []
        self.mapper.forget_bumps()                                       # the box that was touched may be gone by now
        self.state = NavState("WALK" if goal else "IDLE")
        self.cage.reset()

    def recheck(self, pose) -> None:
        """Forget what was seen farther than 0.9 m away: an obstacle that shut the way may have been removed since."""
        m = self.mapper
        r, c = m.world_to_grid(*pose[:2])
        yy, xx = np.ogrid[:m.grid_size, :m.grid_size]
        far = (yy - r) ** 2 + (xx - c) ** 2 > (0.9 / m.resolution) ** 2
        m.log_odds[far] = self._floor_plan[far]
        m.bumps[far] = False
        self._jams = []
        m._cache = None

    def _see(self, obs, now: float) -> None:
        """Map update that believes a new obstacle at once. ScanMapper alone needs about five looks (0.75 m of walking)
        to turn floor it has often seen empty into an obstacle: fine for a static office, too slow for a dropped box."""
        m = self.mapper
        before = m.log_odds.copy()
        m.update(obs.depth, obs.pose, obs.detections, now)
        hit = m.log_odds > before + 0.5
        hit &= cv2.blur(hit.astype(np.float32), (3, 3)) > 0.3              # at least 3 cells together: single ones are depth noise
        m.log_odds[hit] = np.maximum(m.log_odds[hit], 0.9)
        np.minimum(m.log_odds, np.maximum(self._floor_plan, 2.0), out=m.log_odds)      # furniture that is taken away fades sooner
        m._cache = None

    def _plan(self, pose, person_m: float = 0.75) -> List[XY]:
        """Path to the reachable cell closest to the click, in the same room as the click."""
        m, crop = self.mapper, self._crop
        grid, sdf, _ = m.grids()
        r0, c0 = crop[0].start, crop[1].start
        room, sdf = self.room[crop], sdf[crop]
        open_ = (grid[crop] != OCCUPIED) & (room >= 0)
        rr, cc = np.ogrid[:room.shape[0], :room.shape[1]]
        for hx, hy, *_ in m.humans:
            r, c = m.world_to_grid(hx, hy)
            open_ &= (rr + r0 - r) ** 2 + (cc + c0 - c) ** 2 > (person_m / m.resolution) ** 2
        for jx, jy in {j for j in self._jams if self._jams.count(j) > 1}:      # jammed twice at the same place: count it as shut
            r, c = m.world_to_grid(jx, jy)
            open_ &= (rr + r0 - r) ** 2 + (cc + c0 - c) ** 2 > (0.25 / m.resolution) ** 2
        (sr, sc), (gr, gc) = m.world_to_grid(*pose[:2]), m.world_to_grid(*self.goal)
        off = np.where(room == room[gr - r0, gc - c0], (rr + r0 - gr) ** 2 + (cc + c0 - gc) ** 2, 10 ** 9)
        for clear in (0.36, 0.33):                                       # the cage needs 0.30 (body disc + margin) and some room to steer
            free = open_ & (sdf > clear)
            if not free.any():
                continue
            g = GridGraph(free, sdf, m.resolution)
            if not g.solve((sr - r0, sc - c0)):
                continue
            d = np.where(g.goal_idx >= 0, off, 10 ** 9)
            best = np.unravel_index(int(d.argmin()), d.shape)
            if d[best] <= (1.6 / m.resolution) ** 2:
                return [m.grid_to_world(r + r0, c + c0) for r, c in g.path_to(best, 0)]
        return []

    def tick(self, obs, now: float) -> Tuple[float, float, float]:
        """One control step: returns the body velocity to hold for DT seconds."""
        m, st, pose = self.mapper, self.state, obs.pose
        self._see(obs, now)
        if self.goal is None:
            return 0.0, 0.0, 0.0
        path = self._plan(pose, 0.75 if self._waited < 8 else 0.67)       # after 2 s pass closer; the cage keeps 0.62 m
        blocked_by_person = not path and bool(m.humans) and bool(self._plan(pose, 0.0))
        self._waited = self._waited + 1 if blocked_by_person else max(0, self._waited - 1) if self._waited < 8 or not m.humans else self._waited
        if not path:
            st.status, st.path = "WAIT" if blocked_by_person else "NO_PATH", []
            self._lost += not blocked_by_person
            if self._lost % 60 == 8:                                      # after 2 s, then every 15 s
                self.recheck(pose)
            # look around: what blocks the way may be gone, or may only be map noise
            u, rep = self.cage.command(m, pose, None, pose[2] if blocked_by_person else wrap(pose[2] + 0.12), DT)
            st.level, st.clearance = rep.level, rep.clearance_m
            return u
        st.path, st.target = path, path[-1]
        if math.hypot(path[-1][0] - pose[0], path[-1][1] - pose[1]) < 0.20:
            st.status, st.path, self.goal = "ARRIVED", [], None
            return 0.0, 0.0, 0.0
        wp = lookahead(m, pose, path) if len(path) > 2 else path[-1]
        err = wrap(math.atan2(wp[1] - pose[1], wp[0] - pose[0]) - pose[2])
        far = math.hypot(wp[0] - pose[0], wp[1] - pose[1]) > 0.35
        if self._escape > 0:
            self._escape -= 1
            u, rep = self.cage.command(m, pose, None, self._escape_yaw, DT)
            st.status = "TURN"
        elif far and abs(err) > (0.35 if st.status == "TURN" else 1.2):   # face the way first: the camera only looks ahead
            u, rep = self.cage.command(m, pose, None, pose[2] + err, DT)
            st.status = "TURN"
            if rep.level == "STOP":                                       # no room to turn on the spot
                u, rep = self.cage.command(m, pose, wp, None, DT, path)
        else:
            u, rep = self.cage.command(m, pose, wp, None, DT, path)
            st.status = "WALK"
        if rep.stuck:                                                     # look to both sides in turn, then try again
            ahead = path[min(len(path) - 1, 9)]
            self._jams.append(next((j for j in self._jams if math.dist(j, ahead) < 0.4), ahead))
            side = 1.0 if self._escape_yaw <= pose[2] else -1.0
            self._escape, self._escape_yaw = 5, wrap(pose[2] + side * 1.0)
        st.level, st.clearance = rep.level, rep.clearance_m
        return u


def sim_hw(sim) -> Tuple[int, int]:
    return sim.ego.height, sim.ego.width


def start_pose(layout) -> Tuple[float, float, float]:
    """The roomiest spot of the hallway, looking along it."""
    hall = layout.rooms[0]
    xs = np.linspace(hall.x0 + 1.5, hall.x1 - 1.5, 40)
    x = max(xs, key=lambda q: (round(float(layout.sdf[layout.to_rc(q, 0.0)]), 1), -abs(q)))
    return float(x), 0.0, 0.0 if x < 0 else math.pi


# ---------------------------------------------------------------------- web side ------------------------------------------------------

class Shared:
    """What the simulation loop publishes and the web threads read."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.jpeg: Dict[str, Tuple[int, bytes]] = {"chase": (0, b""), "ego": (0, b"")}
        self.state = b"{}"
        self.map_png = b""
        self.layout = b"{}"
        self.commands: "queue.Queue[dict]" = queue.Queue()

    def image(self, name: str, rgb: np.ndarray, quality: int = 80) -> None:
        data = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        with self.cond:
            self.jpeg[name] = self.jpeg[name][0] + 1, data
            self.cond.notify_all()


def make_handler(shared: Shared):
    page = Path(__file__).with_name("live_demo.html")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, kind: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, name: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            while True:
                with shared.cond:
                    shared.cond.wait_for(lambda: shared.jpeg[name][0] != seen, timeout=5)
                    seen, data = shared.jpeg[name]
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data) + data + b"\r\n")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    self._send(page.read_bytes(), "text/html; charset=utf-8")
                elif path == "/layout":
                    self._send(shared.layout, "application/json")
                elif path == "/state":
                    self._send(shared.state, "application/json")
                elif path == "/map.png":
                    self._send(shared.map_png, "image/png")
                elif path in ("/chase.mjpg", "/ego.mjpg"):
                    self._stream(path[1:-5])
                else:
                    self._send(b"not found", "text/plain", 404)
            except (ConnectionError, TimeoutError):
                pass                                                      # the browser closed the tab

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            if origin and origin.split("//")[-1] != self.headers.get("Host"):      # another web page must not steer the robot
                return self._send(b"wrong origin", "text/plain", 403)
            try:
                cmd = json.loads(self.rfile.read(min(4096, int(self.headers.get("Content-Length", 0)))))
                op = cmd["op"]
                if op not in ("goal", "box", "stop", "clear"):
                    raise ValueError(op)
                if op in ("goal", "box"):
                    cmd = dict(op=op, x=float(cmd["x"]), y=float(cmd["y"]))
                    if not (abs(cmd["x"]) < 11 and abs(cmd["y"]) < 11):    # also rejects NaN
                        raise ValueError("outside the map")
            except (ValueError, KeyError, TypeError):
                return self._send(b"bad command", "text/plain", 400)
            shared.commands.put(cmd)
            self._send(b"{}", "application/json")

        def log_message(self, *args) -> None:
            pass

    return Handler


def layout_json(lay) -> bytes:
    r = lambda seq: [round(float(v), 3) for v in seq]
    return json.dumps(dict(
        seed=lay.seed, rooms=[dict(kind=q.kind, box=r((q.x0, q.y0, q.x1, q.y1))) for q in lay.rooms], walls=[r(w) for w in lay.walls], glass=[r(w) for w in lay.glass],
        items=[dict(label=i.label, box=r((i.cx - i.sx / 2, i.cy - i.sy / 2, i.cx + i.sx / 2, i.cy + i.sy / 2))) for i in lay.items if i.z0 < 0.5], box=BOX_HALF)).encode()


class LiveDemo:
    """Owns the simulator. Must run in the main thread, because the OpenGL contexts belong to it."""

    def __init__(self, seed: int, n_people: int, shared: Shared) -> None:
        self.sim, self.shared = LiveSim(seed, n_people), shared
        self.obs = self.sim.reset(VLNEpisode("live", "", start_pose(self.sim.layout)))
        self.nav = LiveNavigator(self.sim)
        self.trail: List[XY] = [tuple(self.obs.pose[:2])]
        self.contacts, self.map_version, self.notice, self.notice_id = 0, 0, "", 0
        self.speed, self.fps, self._render_s = 1.0, 0.0, 0.05
        shared.layout = layout_json(self.sim.layout)
        self.nav.tick(self.obs, 0.0)
        self._publish_map()
        self._publish_state()

    def _handle(self, cmd: dict) -> None:
        say = ""
        if cmd["op"] == "goal":
            if self.sim.layout.room_at(cmd["x"], cmd["y"]) < 0:
                say = "Điểm này nằm ngoài toà nhà."
            else:
                self.nav.set_goal((cmd["x"], cmd["y"]))
                self.trail = self.trail[-1:]
        elif cmd["op"] == "stop":
            self.nav.set_goal(None)
        elif cmd["op"] == "box":
            say = self.sim.toggle_box(cmd["x"], cmd["y"])
        elif cmd["op"] == "clear":
            self.sim.clear_boxes()
        self.notice, self.notice_id = say, self.notice_id + 1

    def _publish_map(self) -> None:
        grid = self.nav.mapper.get_discrete_map()[self.nav._crop][::-1]    # image rows run north to south
        img = np.zeros((*grid.shape, 4), np.uint8)                          # BGRA
        img[grid == FREE] = (246, 206, 160, 70)
        img[grid == OCCUPIED] = (48, 38, 30, 235)
        self.shared.map_png = cv2.imencode(".png", img)[1].tobytes()
        self.map_version += 1

    def _publish_state(self) -> None:
        nav, st, res = self.nav, self.nav.state, self.nav.mapper.resolution
        rnd = lambda pts: [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]
        rows, cols = nav._crop
        o = nav.mapper.origin
        self.shared.state = json.dumps(dict(
            pose=[round(float(v), 3) for v in self.sim.pose], status=st.status, level=st.level, clearance=round(max(0.0, st.clearance), 2),
            path=rnd(st.path[::3] + st.path[-1:]),
            goal=rnd([nav.goal])[0] if nav.goal else None, target=rnd([st.target])[0] if st.target else None, trail=rnd(self.trail[-400:]),
            remaining=round(path_length(st.path), 1),
            people=rnd([p["xy"] for p in self.sim.people]), human=round(self.sim.human_distance(), 2) if self.sim.people else None,
            boxes=rnd(self.sim.boxes.values()), contacts=self.contacts,
            map=self.map_version, extent=[(cols.start - o - .5) * res, (rows.start - o - .5) * res, (cols.stop - o - .5) * res, (rows.stop - o - .5) * res],
            speed=round(self.speed, 2), fps=round(self.fps, 1), notice=self.notice, notice_id=self.notice_id)).encode()

    def _publish_ego(self) -> None:
        img = cv2.resize(self.obs.rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
        for d in self.obs.detections:
            c = {"person": (225, 70, 190), "box": (255, 140, 40)}.get(d.label, (90, 200, 230) if "glass" in d.label else (70, 210, 110))
            x1, y1, x2, y2 = (2 * v for v in d.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, d.label, (x1 + 3, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        self.shared.image("ego", img)

    def cycle(self) -> None:
        """One control period: command, a few rendered sub-steps, then a new observation. Paced to real time when possible."""
        t0 = time.perf_counter()
        while not self.shared.commands.empty():
            self._handle(self.shared.commands.get())
        u = self.nav.tick(self.obs, self.sim.time)
        busy = time.perf_counter() - t0 + self._observe_s
        n = int(np.clip((DT - busy) / max(self._render_s, 0.01), 1, 5))
        st = self.nav.state
        for i in range(n):
            hit = self.sim.step(u, DT / n)
            if hit:
                self.contacts += 1
                if self.sim.human_distance() > 0.6:
                    self.nav.mapper.mark_blocked(self.sim.pose, u)
            t = time.perf_counter()
            overlay = dict(trail=self.trail[-120:], plan=st.path[::3] + st.path[-1:], target=st.target if self.nav.goal else None)
            self.shared.image("chase", self.sim.render_chase(overlay))
            self._render_s = 0.8 * self._render_s + 0.2 * (time.perf_counter() - t)
            self._publish_state()
            time.sleep(max(0.0, t0 + (i + 1) / n * (DT - self._observe_s) - time.perf_counter()))
            if hit:
                break
        t = time.perf_counter()
        self.obs = self.sim.observe()
        self._observe_s = 0.8 * self._observe_s + 0.2 * (time.perf_counter() - t)
        if math.hypot(self.obs.pose[0] - self.trail[-1][0], self.obs.pose[1] - self.trail[-1][1]) > 0.04:
            self.trail.append(tuple(self.obs.pose[:2]))
        self._publish_ego()
        self._publish_map()
        took = time.perf_counter() - t0
        time.sleep(max(0.0, DT - took))
        took = time.perf_counter() - t0
        self.speed, self.fps = 0.9 * self.speed + 0.1 * DT / took, 0.9 * self.fps + 0.1 * n / took

    _observe_s = 0.06


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                                          # on Windows, True lets two demos share one port


def already_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/layout", timeout=1) as r:
            return "rooms" in json.loads(r.read())
    except (OSError, ValueError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1000, help="another number is another office")
    ap.add_argument("--people", type=int, default=1, help="people walking up and down the hallway")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    if already_running(url):
        print(f"the demo is already running: {url}")
        if not a.no_browser:
            webbrowser.open(url)
        return
    shared = Shared()
    server = Server(("127.0.0.1", a.port), make_handler(shared))          # fails here, before the slow part, if the port is taken
    print("loading the office ...", flush=True)
    demo = LiveDemo(a.seed, a.people, shared)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"open {url}   (Ctrl+C to quit)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        while True:
            demo.cycle()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        demo.sim.close()


if __name__ == "__main__":
    main()

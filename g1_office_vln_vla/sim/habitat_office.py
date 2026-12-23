"""Habitat-Sim back end (photo-realistic ReplicaCAD) with the same interface as MujocoOfficeSim.

Three cameras: the robot's own RGB-D camera, a chase camera and a whole-floor camera. The two overview cameras
use a near clipping plane to slice away the ceiling and whatever stands between the camera and the robot.
The G1 is drawn as one kinematic object per link, posed with MuJoCo forward kinematics.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import cv2
import numpy as np

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat_sim
import magnum as mn
import mujoco

from g1_office_vln_vla.embodiment import CAMERA_HEIGHT_M, CAMERA_PITCH_DEG, HFOV_DEG, G1Gait, find_g1_xml
from g1_office_vln_vla.embodiment.g1_glb import export_g1_links, export_person
from g1_office_vln_vla.sim.base import Detection, GridGraph, Observation, VLNEpisode, XY, distance_field, footprint_clearance, path_length, resample, wrap

M = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])       # world (x fwd, y left, z up) -> Habitat (y up, -z fwd)

# ReplicaCAD template -> label. Small clutter is left out on purpose.
LABELS = {"sofa": "sofa", "beanbag": "armchair", "chair": "office chair", "stool": "office chair", "table": "table", "tvstand": "cabinet",
          "tv_screen": "television", "tv_object": "television", "monitor": "monitor", "indoor_plant": "plant", "lamp": "lamp", "bin": "trash can",
          "bike": "bicycle", "wall_cabinet": "cabinet", "small_appliance": "coffee machine", "rack": "bookshelf", "fridge": "refrigerator",
          "kitchen_counter": "kitchen counter", "chestofdrawers": "cabinet", "cabinet": "cabinet"}
GOALS = ("sofa", "refrigerator", "television", "plant", "bicycle", "kitchen counter", "bookshelf", "lamp")

# Stages with different walls. All apt_* scenes share ONE floor plan, so they can never test generalisation to each other.
SPLITS = {"train": ("v3_sc0", "v3_sc1", "v3_sc2", "apt_"), "test": ("v3_sc3",)}


def label_of(handle: str) -> Optional[str]:
    h = Path(handle.split(":")[0]).name.lower().replace("frl_apartment_", "")
    if h.startswith("monitor_stand"):
        return None
    return next((v for k, v in sorted(LABELS.items(), key=lambda t: -len(t[0])) if h.startswith(k)), None)


def list_scenes(data_dir, split: str) -> List[str]:
    names = sorted(Path(p).name.split(".")[0] for p in glob.glob(str(Path(data_dir) / "configs/scenes/*.scene_instance.json")))
    return [n for n in names if n.startswith(SPLITS[split])]


class HabitatOfficeSim:
    camera_height = CAMERA_HEIGHT_M
    camera_pitch = np.radians(CAMERA_PITCH_DEG)
    hfov_deg = HFOV_DEG

    def __init__(self, scene: str, data_dir="/content/habitat_data/replica_cad", n_people: int = 1, ego_hw=(360, 480), chase_hw=(450, 800),
                 top_hw=(270, 480), render_overview: bool = True, detector=None, cache_dir=None, seed: int = 0,
                 people_yield: bool = True) -> None:
        self.scene_id, self.detector = scene, detector
        self.people_yield = people_yield                       # False: people keep their path and speed and never turn back
        self.rng = np.random.default_rng([seed, 5])
        self.overview, self.need_rgb = render_overview, True
        self.gait, self.pose, self.time = G1Gait(), np.zeros(3), 0.0
        self.ego_hw, self.chase_hw, self.top_hw = ego_hw, chase_hw, top_hw
        cache = Path(cache_dir or Path.home() / ".cache/g1_vln")
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_dataset_config_file = str(Path(data_dir) / "replicaCAD.scene_dataset_config.json")
        cfg.scene_id, cfg.enable_physics, cfg.gpu_device_id = scene, True, int(os.environ.get("HABITAT_GPU", -1))
        agent = lambda sensors: habitat_sim.agent.AgentConfiguration(height=1.3, radius=0.25, sensor_specifications=sensors)
        S = habitat_sim.SensorType
        ego = [self._camera(n, t, ego_hw, HFOV_DEG) for n, t in (("rgb", S.COLOR), ("depth", S.DEPTH), ("semantic", S.SEMANTIC))]
        agents = [agent(ego)]
        if render_overview:
            # the near plane removes everything closer to the camera than the robot (chase) or above ~2 m (top)
            agents += [agent([self._camera("chase", S.COLOR, chase_hw, 62.0, near=2.75)]), agent([self._camera("top", S.COLOR, top_hw, 50.0, near=1.0)])]
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, agents))
        self._prepare_scene()
        self._load_robot(cache, n_people)

    @staticmethod
    def _camera(uuid, kind, hw, hfov, near=0.05):
        c = habitat_sim.CameraSensorSpec()
        c.uuid, c.sensor_type, c.resolution, c.hfov, c.near, c.far = uuid, kind, list(hw), hfov, near, 60.0
        c.position, c.orientation = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        return c

    # ------------------------------------------------------------------ world --------------------------------------------------------
    def _prepare_scene(self) -> None:
        rom, aom = self.sim.get_rigid_object_manager(), self.sim.get_articulated_object_manager()
        for h in list(aom.get_object_handles()):
            if "door" in h.lower():                                        # room doors stand open
                aom.remove_object_by_handle(h)
        items = []
        for mgr in (rom, aom):
            for h in mgr.get_object_handles():
                o = mgr.get_object_by_handle(h)
                o.motion_type = habitat_sim.physics.MotionType.STATIC
                label = label_of(h)
                if label:
                    items.append((label, o, mgr is aom))
        nm = habitat_sim.NavMeshSettings()
        nm.set_defaults()
        nm.agent_radius, nm.agent_height, nm.cell_size, nm.cell_height, nm.agent_max_climb = 0.10, 1.35, 0.05, 0.05, 0.10
        nm.include_static_objects = True
        self.sim.recompute_navmesh(self.sim.pathfinder, nm)
        pf = self.sim.pathfinder
        pf.seed(0)
        pts = np.array([pf.get_random_navigable_point() for _ in range(300)])
        isl = np.array([pf.island_radius(p) for p in pts])
        self.floor_y = float(np.median(pts[isl > 0.8 * isl.max(), 1]))

        lo, hi = (np.array(b) for b in pf.get_bounds())
        self.offset = np.array([-(lo[2] + hi[2]) / 2, -(lo[0] + hi[0]) / 2])   # world origin = centre of the floor
        self.extent = hi - lo
        res = 0.05
        n = int(24.0 / res)
        o = n // 2
        rr, cc = np.mgrid[0:n, 0:n]
        walk = np.zeros((n, n), bool)
        hp = self.to_habitat((cc.ravel() - o) * res, (rr.ravel() - o) * res, 0.0)
        inside = (hp[:, 0] > lo[0] - .1) & (hp[:, 0] < hi[0] + .1) & (hp[:, 2] > lo[2] - .1) & (hp[:, 2] < hi[2] + .1)
        flat = walk.ravel()
        flat[inside] = [pf.is_navigable(p, 0.4) for p in hp[inside]]
        walk = flat.reshape(n, n)
        k, lab, stats, _ = cv2.connectedComponentsWithStats(walk.astype(np.uint8))
        floor = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if k > 1 else walk
        lay = SimpleNamespace(res=res, floor=floor, seed=0)
        lay.to_rc = lambda x, y: (int(round(y / res)) + o, int(round(x / res)) + o)
        lay.to_xy = lambda r, c: ((c - o) * res, (r - o) * res)
        lay.sdf = np.where(floor, distance_field(~floor, res) + 0.05, 0.0).astype(np.float32)
        lay.graph = GridGraph(lay.sdf > 0.38, lay.sdf, res)

        def shortest(start: XY, targets: List[XY]) -> List[XY]:
            if not lay.graph.solve(lay.to_rc(*start)):
                return []
            best = min(targets, key=lambda p: lay.graph.cost_to(lay.to_rc(*p), 16))
            return [lay.to_xy(*rc) for rc in lay.graph.path_to(lay.to_rc(*best), 16)]
        lay.shortest = shortest
        self.layout = lay
        self.items = []
        for k, (label, obj, art) in enumerate(items):
            bb = obj.aabb if art else obj.root_scene_node.cumulative_bb
            T = np.array(obj.transformation)
            corners = np.array([[x, y, z, 1.0] for x in (bb.min[0], bb.max[0]) for y in (bb.min[1], bb.max[1]) for z in (bb.min[2], bb.max[2])]) @ T.T
            w = np.array([self.to_world(c[:3]) for c in corners])
            _tag(obj, k + 1, art)
            a, b = w.min(0), w.max(0)
            self.items.append(SimpleNamespace(label=label, lo=a, hi=b, xy=tuple((a[:2] + b[:2]) / 2)))

    def to_habitat(self, x, y, z) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        return np.stack(np.broadcast_arrays(-(y + self.offset[1]), self.floor_y + np.asarray(z, float), -(x + self.offset[0])), -1)

    def to_world(self, p) -> np.ndarray:
        return np.array([-p[2] - self.offset[0], -p[0] - self.offset[1], p[1] - self.floor_y])

    def _load_robot(self, cache: Path, n_people: int) -> None:
        otm, rom = self.sim.get_object_template_manager(), self.sim.get_rigid_object_manager()

        def spawn(glb, name):
            t = otm.create_new_template(name)
            t.render_asset_handle = t.collision_asset_handle = str(glb)
            t.compute_COM_from_shape, t.com, t.is_collidable = False, mn.Vector3(0.0), False
            t.bounding_box_collisions = True
            t.force_flat_shading = False
            otm.register_template(t, name)
            obj = rom.add_object_by_template_handle(name)
            obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
            obj.collidable = False
            return obj
        self.model = mujoco.MjModel.from_xml_path(str(find_g1_xml()))
        self.data = mujoco.MjData(self.model)
        self.links = {self.model.body(n).id: spawn(p, f"g1_{n}") for n, p in export_g1_links(cache / "g1_glb").items()}
        self._feet = [g for g in range(self.model.ngeom) if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                      and "ankle_roll" in self.model.body(self.model.geom_bodyid[g]).name]
        self.people = []
        cells = np.argwhere(self.layout.sdf > 0.45)
        for k in range(n_people):
            obj = spawn(export_person(cache / "person.glb"), f"person_{k}")
            _tag(obj, 1000 + k)
            for _ in range(60):
                a, b = (self.layout.to_xy(*cells[self.rng.integers(len(cells))]) for _ in range(2))
                path = self.layout.shortest(a, [b])
                if path_length(path) > 4.0:
                    break
            self.people.append(dict(obj=obj, path=resample(path, 0.05), s=0.0, dir=1, xy=tuple(path[0]) if path else (99.0, 99.0)))

    # ------------------------------------------------------------------ episodes ----------------------------------------------------
    def make_episode(self, task: str, rng: np.random.Generator, min_len: float = 3.0) -> VLNEpisode:
        cells = np.argwhere(self.layout.sdf > 0.5)
        goals = [i for i in self.items if i.label in GOALS and i.lo[2] < 1.6]
        for _ in range(300):
            start = self.layout.to_xy(*cells[rng.integers(len(cells))])
            yaw = float(rng.uniform(-np.pi, np.pi))
            if task == "explore":
                return VLNEpisode(task, "Explore every room of this unknown home and map it.", (*start, yaw))
            goal = goals[int(rng.integers(len(goals)))]
            same = [goal] if task == "route" else [i for i in goals if i.label == goal.label]
            outline = [(float(x), float(y)) for i in same for x in np.linspace(i.lo[0], i.hi[0], 5) for y in np.linspace(i.lo[1], i.hi[1], 5)]
            path = self.layout.shortest(start, outline)
            end_gap = min(np.hypot(path[-1][0] - q[0], path[-1][1] - q[1]) for q in outline) if path else 9.0
            if path_length(path) < min_len or end_gap > 0.8:
                continue
            if task == "route":
                text = describe_by_landmarks(path, goal, self.items, rng)
                a = path[min(len(path) - 1, 16)]
                yaw = float(wrap(np.arctan2(a[1] - start[1], a[0] - start[0]) + rng.normal(0, .5)))
            else:
                text = str(rng.choice(["Find the nearest {}.", "Go to a {}.", "Look for a {} and stop next to it."])).format(goal.label)
            return VLNEpisode(task, text, (*start, yaw), goal.label, outline, path, path_length(path))
        raise RuntimeError(f"no {task} episode in {self.scene_id}")

    # ------------------------------------------------------------------ motion ---------------------------------------------------------
    def reset(self, ep: VLNEpisode) -> Observation:
        self.pose, self.time, self._cam_yaw, self.gait = np.array(ep.start, float), 0.0, float(ep.start[2]), G1Gait()
        for p in self.people:
            far = np.hypot(*(p["path"] - self.pose[:2]).T)                   # start well away from the robot
            p["s"], p["dir"], p["hold"] = 0.05 * float(np.argmax(far)), 1, 0.0
        self._place((0.0, 0.0, 0.0), 0.05)
        return self.observe()

    @staticmethod
    def _set(obj, R: np.ndarray, p: np.ndarray) -> None:
        obj.transformation = mn.Matrix4.from_(mn.Matrix3(*[mn.Vector3(*R[:, k]) for k in range(3)]), mn.Vector3(*p))

    def _place(self, u, dt: float, hide: bool = False) -> None:
        x, y, yaw = self.pose
        q = self.data.qpos
        if dt > 0:
            q[7:36] = self.gait.advance(u, dt)
        q[:3], q[3:7] = (x, y, 0.8), (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        mujoco.mj_kinematics(self.model, self.data)
        q[2] -= min(self.data.geom_xpos[g][2] - self.model.geom_size[g][0] for g in self._feet)
        mujoco.mj_kinematics(self.model, self.data)
        for p in self.people:
            if dt > 0 and len(p["path"]) > 1:
                i = int(np.clip(p["s"] / 0.05, 0, len(p["path"]) - 1))
                j = int(np.clip(i + p["dir"] * 4, 0, len(p["path"]) - 1))
                a, b = p["path"][i], p["path"][j]
                p["yaw"] = float(np.arctan2(b[1] - a[1], b[0] - a[0])) if i != j else p.get("yaw", 0.0)
                rel = np.array([x, y]) - a
                blocked = np.hypot(*rel) < 1.2 and rel @ [np.cos(p["yaw"]), np.sin(p["yaw"])] > 0
                p["hold"] -= dt
                if self.people_yield and blocked and p["hold"] <= 0:                             # turns back instead of standing in the way
                    p["dir"], p["hold"] = -p["dir"], 4.0
                p["s"] += p["dir"] * 0.45 * dt
                end = 0.05 * (len(p["path"]) - 1)
                if not 0 < p["s"] < end:
                    p["s"], p["dir"] = float(np.clip(p["s"], 0.01, end - 0.01)), 1 if p["s"] <= 0 else -1
                p["xy"] = tuple(float(v) for v in p["path"][int(np.clip(p["s"] / 0.05, 0, len(p["path"]) - 1))])
            c, s = np.cos(p.get("yaw", 0.0)), np.sin(p.get("yaw", 0.0))
            self._set(p["obj"], M @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), self.to_habitat(*p["xy"], 0.0))

    def _show_robot(self, visible: bool) -> None:
        for b, obj in self.links.items():
            pos = self.data.xpos[b]
            self._set(obj, M @ self.data.xmat[b].reshape(3, 3), self.to_habitat(pos[0], pos[1], pos[2] if visible else pos[2] - 50.0))

    def human_distance(self) -> float:
        return min((float(np.hypot(p["xy"][0] - self.pose[0], p["xy"][1] - self.pose[1])) for p in self.people), default=99.0)

    def clearance(self, pose=None) -> float:
        return footprint_clearance(self.layout.sdf, self.layout.to_rc, self.layout.res, self.pose if pose is None else pose)

    def step(self, u, dt: float = 0.25) -> bool:
        self.time += dt
        vx, vy, wz = u
        new = self.pose.copy()
        for _ in range(5):
            h = dt / 5
            new[2] = wrap(new[2] + wz * h)
            new[0] += (vx * np.cos(new[2]) - vy * np.sin(new[2])) * h
            new[1] += (vx * np.sin(new[2]) + vy * np.cos(new[2])) * h
        before, after = self.clearance(), self.clearance(new)
        hit = after < 0.0 and after < before
        if hit:
            new[:2] = self.pose[:2]
        self.pose = new
        self._place(u, dt)
        return bool(hit or ((abs(vx) > .02 or abs(vy) > .02) and self.human_distance() < 0.42))

    # ------------------------------------------------------------------ cameras ---------------------------------------------------------
    def _look(self, agent: int, eye: np.ndarray, forward: np.ndarray) -> np.ndarray:
        """Aim an agent's camera; eye/forward in world axes. Returns the camera basis (right, up, -forward) in world axes."""
        f = forward / np.linalg.norm(forward)
        right = np.cross(f, [0, 0, 1.0])
        right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-4 else np.array([0.0, -1.0, 0.0])
        B = np.stack([right, np.cross(right, f), -f], 1)
        st = habitat_sim.AgentState()
        st.position = self.to_habitat(*eye).astype(np.float32)
        st.rotation = habitat_sim.utils.common.quat_from_magnum(mn.Quaternion.from_matrix(mn.Matrix3(*[mn.Vector3(*(M @ B)[:, k]) for k in range(3)])))
        self.sim.get_agent(agent).set_state(st, reset_sensors=True)
        return B

    def observe(self) -> Observation:
        x, y, yaw = self.pose
        cp, sp = np.cos(self.camera_pitch), np.sin(self.camera_pitch)
        self._show_robot(False)
        self._look(0, np.array([x + .08 * np.cos(yaw), y + .08 * np.sin(yaw), self.camera_height]), np.array([cp * np.cos(yaw), cp * np.sin(yaw), -sp]))
        o = self.sim.get_sensor_observations(0)
        self._show_robot(True)
        rgb, depth = np.ascontiguousarray(o["rgb"][..., :3]), o["depth"].astype(np.float32).copy()
        depth[(depth <= 0.0) | (depth > 8.0)] = np.inf
        det = self._oracle(o["semantic"]) if self.detector is None else self.detector(rgb, o["semantic"], self)
        return Observation(rgb, depth, tuple(float(v) for v in self.pose), det)

    def _oracle(self, sem: np.ndarray, only_people: bool = False) -> List[Detection]:
        """Simulator labels with distance-dependent misses; replaced by YOLO-World when a detector is given."""
        out, scale = [], 360 * 480 / (self.ego_hw[0] * self.ego_hw[1])
        for k in np.unique(sem):
            k = int(k)
            if not (1000 <= k < 1000 + len(self.people) or (1 <= k <= len(self.items) and not only_people)):
                continue
            mask = sem == k
            px = mask.sum() * scale
            if px < 60:
                continue
            conf = float(1 / (1 + np.exp(-(np.sqrt(px) - 16) / 9)))
            if self.rng.random() > min(.97, conf + .12):
                continue
            ys, xs = np.nonzero(mask)
            out.append(Detection("person" if k >= 1000 else self.items[k - 1].label, conf, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), mask))
        return out

    def _draw(self, img: np.ndarray, eye, B, hfov: float, ov: Dict, thick: int) -> np.ndarray:
        """Trail, plan and goal drawn over the picture (the floor lines are not hidden by furniture)."""
        img = np.ascontiguousarray(img[..., :3])
        h, w = img.shape[:2]
        f = w / 2 / np.tan(np.radians(hfov) / 2)

        def px(p, z=0.02):
            c = B.T @ (np.array([p[0], p[1], z]) - eye)
            return None if -c[2] < 0.3 else (int(w / 2 + f * c[0] / -c[2]), int(h / 2 - f * c[1] / -c[2]))
        for key, col in (("trail", (30, 190, 255)), ("plan", (255, 190, 30))):
            pts = [px(p) for p in ov.get(key, [])]
            for a, b in zip(pts[:-1], pts[1:]):
                if a and b and max(map(abs, a + b)) < 5000:
                    cv2.line(img, a, b, col, thick, cv2.LINE_AA)
        for key, col, r in (("waypoint", (255, 90, 30), 5), ("target", (60, 230, 90), 8)):
            if ov.get(key) is not None and px(ov[key]):
                cv2.circle(img, px(ov[key]), r, col, 2 if key == "target" else -1, cv2.LINE_AA)
        return img

    def render_chase(self, overlay: Optional[Dict] = None) -> np.ndarray:
        self._cam_yaw = float(wrap(self._cam_yaw + 0.18 * float(wrap(self.pose[2] - self._cam_yaw))))
        c, s = np.cos(self._cam_yaw), np.sin(self._cam_yaw)
        look = np.array([self.pose[0] + .4 * c, self.pose[1] + .4 * s, 0.7])
        eye = look + 4.0 * np.array([-c * np.cos(np.radians(36)), -s * np.cos(np.radians(36)), np.sin(np.radians(36))])
        B = self._look(1, eye, look - eye)
        return self._draw(self.sim.get_sensor_observations(1)["chase"], eye, B, 62.0, overlay or {}, 3)

    def render_top(self, overlay: Optional[Dict] = None) -> np.ndarray:
        # world x is drawn upwards; the camera height is chosen so that the whole floor fits
        w, h = self.top_hw[1], self.top_hw[0]
        half = np.tan(np.radians(25.0))
        span_y, span_x = self.extent[0] + 0.6, self.extent[2] + 0.6
        turn = span_x > span_y                                              # long side along the image width
        across, up = (span_x, span_y) if turn else (span_y, span_x)
        height = max(across / 2 / half, up / 2 / (half * h / w)) + 1.0
        eye = np.array([0.0, 0.0, height])
        sensor = self.sim.get_agent(2)._sensors["top"]
        if not getattr(self, "_top_ready", False):
            sensor.near_plane_dist = height - 2.0                            # cut the ceiling off at 2 m
            self._top_ready = True
        B = self._look(2, eye, np.array([0.0, 1e-3, -1.0]) if turn else np.array([1e-3, 0.0, -1.0]))
        return self._draw(self.sim.get_sensor_observations(2)["top"], eye, B, 50.0, overlay or {}, 2)

    def close(self) -> None:
        self.sim.close()


def _tag(obj, semantic_id: int, articulated: bool = False) -> None:
    """Give every visual node of an object one semantic id, which the semantic camera then returns per pixel."""
    nodes = [n for link in [-1, *obj.get_link_ids()] for n in obj.get_link_visual_nodes(link)] if articulated else obj.visual_scene_nodes
    for n in nodes:
        n.semantic_id = semantic_id


def describe_by_landmarks(path: List[XY], goal, items, rng: np.random.Generator) -> str:
    """Route instruction from turns and nearby furniture, for scenes without room labels."""
    p = resample(path, 0.4)
    head = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    parts, i = [], 0
    named = [o for o in items if o is not goal and o.label not in ("cabinet",)]
    near = lambda q: next((o.label for o in sorted(named, key=lambda o: np.hypot(o.xy[0] - q[0], o.xy[1] - q[1])) if np.hypot(o.xy[0] - q[0], o.xy[1] - q[1]) < 1.6), None)
    used = set()
    while i + 4 < len(head) and len(parts) < 4:
        turn = head[i + 4] - head[i]
        mark = near(p[i + 2])
        if abs(turn) > np.radians(55):
            side = "left" if turn > 0 else "right"
            parts.append(f"turn {side} at the {mark}" if mark and mark not in used else f"turn {side}")
            used.add(mark)
            i += 5
        elif mark and mark not in used and i > 2:
            parts.append(str(rng.choice(["walk past the {}", "pass the {}"])).format(mark))
            used.add(mark)
            i += 3
        else:
            i += 1
    if not parts:
        parts = ["Go straight ahead"]
    parts.append(str(rng.choice(["stop next to the {}", "wait by the {}", "stop in front of the {}"])).format(goal.label))
    text = ", ".join(parts[:-1]) + ", and " + parts[-1] + "."
    return text[0].upper() + text[1:]

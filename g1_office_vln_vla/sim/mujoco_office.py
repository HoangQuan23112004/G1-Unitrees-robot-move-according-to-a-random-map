"""MuJoCo office with the real G1 meshes: ego camera + chase camera + whole-floor camera.

The base moves kinematically (velocity commands integrated with a footprint collision test) and the
legs are animated by G1Gait. Runs on any OpenGL machine, including Windows without a CUDA GPU.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from g1_office_vln_vla.embodiment import CAMERA_HEIGHT_M, CAMERA_PITCH_DEG, HFOV_DEG, G1Gait, find_g1_xml
from g1_office_vln_vla.sim.base import Detection, Observation, VLNEpisode, footprint_clearance, wrap
from g1_office_vln_vla.sim.office_layout import OfficeLayout, generate_office

ENV, UPPER, GLASS = 2, 3, 4                   # geom groups; the robot meshes live in groups 0 and 1
_COL = {"wood": (.62, .44, .28, 1), "dark": (.15, .16, .19, 1), "metal": (.62, .65, .7, 1), "white": (.93, .94, .95, 1),
        "blue": (.2, .36, .62, 1), "green": (.18, .5, .24, 1), "sofa": (.55, .25, .22, 1), "screen": (.05, .08, .14, 1),
        "pot": (.72, .5, .36, 1), "grey": (.45, .47, .5, 1), "skin": (.85, .66, .54, 1), "shirt": (.85, .55, .15, 1)}
_CONFUSED = {"microwave": "printer", "printer": "cabinet", "sofa": "desk", "whiteboard": "television",
             "television": "whiteboard", "refrigerator": "cabinet", "cabinet": "printer", "bookshelf": "cabinet",
             "coffee machine": "microwave", "monitor": "television"}


class MujocoOfficeSim:
    camera_height = CAMERA_HEIGHT_M
    camera_pitch = np.radians(CAMERA_PITCH_DEG)
    hfov_deg = HFOV_DEG

    def __init__(self, seed: int = 0, n_people: int = 1, ego_hw=(360, 480), chase_hw=(450, 800), top_hw=(270, 480),
                 render_overview: bool = True, detector_noise: bool = True, n_props: int = 0,
                 people_yield: bool = True, version: int = 1) -> None:
        self.layout: OfficeLayout = generate_office(seed, version=version)
        self.scene_id = f"office{'' if version == 1 else version}_{seed:04d}"
        self.rng = np.random.default_rng([seed, 77])
        self.noise, self.overview = detector_noise, render_overview
        self.people_yield = people_yield                       # False: people keep their line and speed and never make way
        self.time = 0.0
        self.need_rgb = True
        self._px_scale = 360 * 480 / (ego_hw[0] * ego_hw[1])     # detector behaviour independent of resolution
        self.pose = np.zeros(3)
        self.gait = G1Gait()
        self.n_props = n_props                                 # movable boxes for the live demo, parked below the floor
        self._build(n_people, ego_hw, chase_hw)
        self.ego = mujoco.Renderer(self.model, *ego_hw)
        self.chase = mujoco.Renderer(self.model, *chase_hw) if render_overview else None
        self.top = mujoco.Renderer(self.model, *top_hw) if render_overview else None
        self._opt_ego = self._option((ENV, UPPER, GLASS))
        self._opt_depth = self._option((ENV, UPPER))           # depth sensors see straight through glass
        self._opt_over = self._option((1, ENV, GLASS))         # overview: ceiling and upper walls cut away
        self._cam_yaw: Optional[float] = None
        self._confuser = {k: self.rng.random() < 0.35 for k in range(len(self.layout.items))}

    # ------------------------------------------------------------------ scene construction ------------------------------------------
    @staticmethod
    def _option(groups: Sequence[int]) -> mujoco.MjvOption:
        o = mujoco.MjvOption()
        o.geomgroup[:] = 0
        o.sitegroup[:] = 0
        for g in groups:
            o.geomgroup[g] = 1
        return o

    def _build(self, n_people: int, ego_hw, chase_hw) -> None:
        spec = mujoco.MjSpec.from_file(str(find_g1_xml()))
        spec.stat.extent, spec.stat.center = 6.0, [0, 0, 0.5]
        spec.visual.map.znear, spec.visual.map.zfar = 0.01, 12.0
        spec.visual.global_.offwidth = max(ego_hw[1], chase_hw[1])
        spec.visual.global_.offheight = max(ego_hw[0], chase_hw[0], 480)
        spec.visual.quality.shadowsize = 4096
        spec.visual.map.shadowclip = 2.0
        spec.visual.quality.offsamples = 4 if self.overview else 0
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [.38] * 3, [.42] * 3
        spec.visual.headlight.specular = [0, 0, 0]
        spec.add_texture(name="tile", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[.72, .7, .66], rgb2=[.66, .64, .6], width=256, height=256)
        mat = spec.add_material(name="tile", texrepeat=[1, 1], texuniform=True)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tile"
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         rgb1=[.09, .1, .12], rgb2=[.09, .1, .12], width=64, height=64)
        self.owner: List[int] = []                             # filled after compile: geom id -> item index
        names: Dict[str, int] = {}

        def geom(body, kind, pos, size, rgba, group=ENV, owner=-1, **kw):
            name = f"env{len(names)}"
            names[name] = owner
            body.add_geom(name=name, type=kind, pos=pos, size=size, rgba=rgba, group=group, contype=0, conaffinity=0, **kw)

        BOX, CYL, ELL, CAP = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                              mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CAPSULE)
        w = spec.worldbody
        w.add_light(pos=[2, -3, 9], dir=[-.2, .3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.45] * 3)
        geom(w, mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0], [12, 12, .1], [1, 1, 1, 1], material="tile")
        low, high = 1.0, 2.6
        for x0, y0, x1, y1 in self.layout.walls:
            c, h = [(x0 + x1) / 2, (y0 + y1) / 2], [(x1 - x0) / 2, (y1 - y0) / 2]
            geom(w, BOX, [*c, low / 2], [*h, low / 2], [.86, .87, .84, 1])
            geom(w, BOX, [*c, (low + high) / 2], [*h, (high - low) / 2], [.9, .91, .88, 1], UPPER)
        for r in self.layout.rooms[1:]:                        # lintels above the doors
            geom(w, BOX, [r.door[0], r.door[1], 2.35], [.65, .055, .25], [.55, .42, .3, 1], UPPER)
        for x0, y0, x1, y1 in self.layout.glass:
            geom(w, BOX, [(x0 + x1) / 2, (y0 + y1) / 2, 1.3], [(x1 - x0) / 2, .02, 1.3], [.55, .8, .95, .22], GLASS, -2)
        geom(w, BOX, [0, 0, 2.65], [8, 7, .04], [.95, .95, .95, 1], UPPER)

        for k, it in enumerate(self.layout.items):
            self._furniture(w, geom, k, it, BOX, CYL, ELL)
        self.people = []
        hall = self.layout.rooms[0]
        for k in range(n_people):
            b = w.add_body(name=f"person{k}", mocap=True)
            idx = 1000 + k
            geom(b, CAP, [0, .09, .42], [.075, .36, 0], _COL["dark"], owner=idx)
            geom(b, CAP, [0, -.09, .42], [.075, .36, 0], _COL["dark"], owner=idx)
            geom(b, CAP, [0, 0, 1.12], [.17, .22, 0], _COL["shirt"], owner=idx)
            geom(b, ELL, [0, 0, 1.6], [.1, .1, .13], _COL["skin"], owner=idx)
            lane = self.rng.uniform(-.25, .25)
            self.people.append(dict(x0=hall.x0 + 1.0, x1=hall.x1 - 1.0, y=float(lane), now_y=float(lane), hw=hall.y1, v=.45, s0=float(self.rng.uniform(0, 40)), xy=(0.0, 0.0)))
        for k in range(self.n_props):
            b = w.add_body(name=f"prop{k}", mocap=True, pos=[0, 0, -5])
            geom(b, BOX, [0, 0, .5], [.22, .22, .5], (.9, .42, .1, 1), owner=2000 + k)
            geom(b, BOX, [0, 0, .5], [.225, .225, .06], (.97, .95, .9, 1), owner=2000 + k)
        cam = w.add_body(name="ego_mount", mocap=True)
        h, wpx = ego_hw
        fovy = np.degrees(2 * np.arctan(np.tan(np.radians(HFOV_DEG) / 2) * h / wpx))
        cam.add_camera(name="ego", fovy=fovy)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.owner = np.full(self.model.ngeom + 1, -1)
        for name, o in names.items():
            self.owner[self.model.geom(name).id] = o
        self._feet = [g for g in range(self.model.ngeom) if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                      and "ankle_roll" in self.model.body(self.model.geom_bodyid[g]).name]
        self._mocap = {n: self.model.body(n).mocapid[0] for n in ["ego_mount"] + [f"person{k}" for k in range(n_people)] + [f"prop{k}" for k in range(self.n_props)]}

    @staticmethod
    def _furniture(w, geom, k, it, BOX, CYL, ELL) -> None:
        hx, hy, x, y, z, h = it.sx / 2, it.sy / 2, it.cx, it.cy, it.z0, it.sz
        fx, fy = np.cos(it.facing), np.sin(it.facing)
        g = lambda kind, pos, size, col: geom(w, kind, pos, size, _COL[col] if isinstance(col, str) else col, owner=k)
        front = lambda d: (x + fx * (abs(fx) * hx + abs(fy) * hy + d), y + fy * (abs(fx) * hx + abs(fy) * hy + d))
        side = (abs(fy), abs(fx))                                             # unit vector along the wall
        if it.label in ("desk", "meeting table", "coffee table"):
            g(BOX, [x, y, h - .02], [hx, hy, .02], "wood")
            for a in (-1, 1):
                for b in (-1, 1):
                    g(BOX, [x + a * (hx - .04), y + b * (hy - .04), h / 2 - .02], [.025, .025, h / 2 - .02], "metal")
        elif it.label == "round table":
            g(CYL, [x, y, h - .02], [hx, .02, 0], "white"); g(CYL, [x, y, h / 2], [.05, h / 2, 0], "metal")
        elif it.label == "office chair":
            g(BOX, [x, y, .46], [hx * .9, hy * .9, .04], "blue"); g(CYL, [x, y, .22], [.03, .22, 0], "dark"); g(CYL, [x, y, .04], [.22, .03, 0], "dark")
            g(BOX, [x - fx * hx * .85, y - fy * hy * .85, .74], [max(.03, abs(fy) * hx * .85), max(.03, abs(fx) * hy * .85), .22], "blue")
        elif it.label == "sofa":
            g(BOX, [x, y, .21], [hx, hy, .21], "sofa")
            g(BOX, [x - fx * (hx - .1), y - fy * (hy - .1), .6], [hx if abs(fy) > .5 else .1, hy if abs(fx) > .5 else .1, .2], "sofa")
        elif it.label == "plant":
            g(CYL, [x, y, .17], [.16, .17, 0], "pot"); g(ELL, [x, y, .78], [.24, .24, .44], "green")
        elif it.label == "bookshelf":
            g(BOX, [x, y, h / 2], [hx, hy, h / 2], "wood")
            fxy = front(.005)
            for lv in range(4):
                for c in range(5):
                    o = (c - 2) * .17
                    col = [(.7, .2, .2, 1), (.2, .4, .7, 1), (.85, .7, .25, 1), (.25, .55, .35, 1), (.5, .3, .6, 1)][(c + lv) % 5]
                    g(BOX, [fxy[0] + side[0] * o, fxy[1] + side[1] * o, .25 + lv * .42], [side[0] * .07 + .006, side[1] * .07 + .006, .13], col)
        else:
            col = {"monitor": "dark", "television": "screen", "whiteboard": "white", "kitchen counter": "white", "microwave": "dark",
                   "coffee machine": "sofa", "refrigerator": "metal", "printer": "white", "cabinet": "grey", "trash can": "dark"}[it.label]
            g(CYL if it.label == "trash can" else BOX, [x, y, z + h / 2], [hx, h / 2, 0] if it.label == "trash can" else [hx, hy, h / 2], col)
            f = front(.006)
            panel = lambda along, zc, wd, ht, c: g(BOX, [f[0] + side[0] * along, f[1] + side[1] * along, zc], [side[0] * wd + .006, side[1] * wd + .006, ht], c)
            if it.label == "monitor":
                panel(0, z + h / 2, .25, .18, (.25, .5, .8, 1))
            elif it.label == "whiteboard":
                panel(-.2, z + .65, .35, .015, (.1, .2, .7, 1)); panel(.1, z + .45, .5, .015, (.7, .1, .1, 1))
            elif it.label == "microwave":
                panel(-.06, z + .15, .16, .1, "screen"); panel(.19, z + .15, .035, .1, "metal")
            elif it.label == "coffee machine":
                panel(0, z + .15, .08, .09, "dark")
            elif it.label == "refrigerator":
                panel(-.25, z + 1.1, .015, .35, "dark"); panel(0, z + .62, .34, .008, "dark")
            elif it.label == "printer":
                panel(0, z + .7, .28, .05, "dark"); panel(.15, z + .95, .1, .04, (.2, .55, .85, 1))
            elif it.label == "kitchen counter":
                g(BOX, [x, y, z + h], [hx + .01, hy + .01, .015], "dark")
            elif it.label == "cabinet":
                panel(0, z + .55, .006, .5, "dark")

    # ------------------------------------------------------------------ episode + motion ---------------------------------------------
    def reset(self, ep: VLNEpisode) -> Observation:
        self.pose = np.array(ep.start, float)
        self.time, self._cam_yaw = 0.0, float(ep.start[2])
        self.gait = G1Gait()
        for p in self.people:
            p["s"], p["now_y"] = p["s0"], p["y"]
        self._place((0.0, 0.0, 0.0), 0.05)
        return self.observe()

    def _place(self, u, dt: float) -> None:
        x, y, yaw = self.pose
        q = self.data.qpos
        q[:3] = x, y, 0.79
        q[3:7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        q[7:36] = self.gait.advance(u, dt)
        for k, p in enumerate(self.people):
            span = p["x1"] - p["x0"]
            s = p["s"] % (2 * span)
            fwd = s < span
            px = p["x0"] + (s if fwd else 2 * span - s)
            ahead = (x - px) * (1 if fwd else -1)
            if not (self.people_yield and 0 < ahead < 1.1 and abs(y - p["now_y"]) < 0.65):            # yields to a robot right in front
                p["s"] += p["v"] * dt
            want = p["y"]
            if self.people_yield and -0.6 < ahead < 2.6 and abs(y) < p["hw"]:                    # and keeps to the free side of the hallway
                want = -np.sign(y - p["now_y"] or 1.0) * (p["hw"] - 0.35)
            p["now_y"] += float(np.clip(want - p["now_y"], -0.4 * dt, 0.4 * dt))
            p["xy"] = (px, p["now_y"])
            i = self._mocap[f"person{k}"]
            self.data.mocap_pos[i] = [*p["xy"], 0]
            self.data.mocap_quat[i] = [1, 0, 0, 0] if fwd else [0, 0, 0, 1]
        i = self._mocap["ego_mount"]
        self.data.mocap_pos[i] = [x + .08 * np.cos(yaw), y + .08 * np.sin(yaw), self.camera_height]
        cp, sp, c, s_ = np.cos(self.camera_pitch), np.sin(self.camera_pitch), np.cos(yaw), np.sin(yaw)
        fwd = np.array([cp * c, cp * s_, -sp])
        right = np.array([s_, -c, 0.0])
        mat = np.stack([right, np.cross(right, fwd), -fwd], 1)
        mujoco.mju_mat2Quat(self.data.mocap_quat[i], mat.ravel())
        mujoco.mj_kinematics(self.model, self.data)
        lowest = min(self.data.geom_xpos[g][2] - self.model.geom_size[g][0] for g in self._feet)
        q[2] -= lowest
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def human_distance(self) -> float:
        return min((float(np.hypot(p["xy"][0] - self.pose[0], p["xy"][1] - self.pose[1])) for p in self.people), default=99.0)

    def clearance(self, pose=None) -> float:
        return footprint_clearance(self.layout.sdf, self.layout.to_rc, self.layout.res, self.pose if pose is None else pose)

    def step(self, u: Tuple[float, float, float], dt: float = 0.25) -> bool:
        """Integrate a body-frame velocity; returns True (and does not move) on contact."""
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
        moving = abs(vx) > .02 or abs(vy) > .02
        self.pose = new
        self._place(u, dt)
        return bool(hit or (moving and self.human_distance() < 0.42))

    # ------------------------------------------------------------------ sensors --------------------------------------------------------
    def observe(self) -> Observation:
        r = self.ego
        rgb = np.zeros((r.height, r.width, 3), np.uint8)
        if self.need_rgb:
            r.update_scene(self.data, "ego", self._opt_ego)
            rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, "ego", self._opt_ego)
        seg = r.render()
        r.disable_segmentation_rendering()
        ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        r.enable_depth_rendering()
        r.update_scene(self.data, "ego", self._opt_depth)
        depth = r.render().copy()
        r.disable_depth_rendering()
        depth[depth > 8.0] = np.inf
        return Observation(rgb, depth, tuple(float(v) for v in self.pose), self._detect(self.owner[ids]))

    def _detect(self, own: np.ndarray) -> List[Detection]:
        """Imitates an open-vocabulary detector: small objects are missed and sometimes confused."""
        out = []
        for k in np.unique(own):
            if k == -1:
                continue
            mask = own == k
            px = int(mask.sum() * self._px_scale)
            if px < 40:
                continue
            ys, xs = np.nonzero(mask)
            box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            label = "glass wall" if k == -2 else "box" if k >= 2000 else "person" if k >= 1000 else self.layout.items[k].label
            size = np.sqrt(px)
            conf = float(1.0 / (1.0 + np.exp(-(size - 16.0) / 9.0)))
            if self.noise:
                if self.rng.random() > min(0.97, conf + 0.12):
                    continue
                if 0 <= k < 1000 and size < 30 and self._confuser[k] and label in _CONFUSED:
                    label = _CONFUSED[label]
                conf = float(np.clip(conf + self.rng.normal(0, .06), .05, .98))
            if conf >= 0.25:
                out.append(Detection(label, conf, box, mask))
        return out

    # ------------------------------------------------------------------ overview cameras ---------------------------------------------
    @staticmethod
    def _draw(scene, pts, rgba, radius, z) -> None:
        """Polyline of capsules drawn in 3-D, so furniture occludes it correctly."""
        for a, b in zip(pts[:-1], pts[1:]):
            if scene.ngeom >= scene.maxgeom or np.hypot(a[0] - b[0], a[1] - b[1]) < 1e-3:
                continue
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.array([*a, z]), np.array([*b, z]))
            scene.ngeom += 1

    def _overlay(self, scene, ov: Dict, thick: float) -> None:
        self._draw(scene, ov.get("trail", [])[::3] + ov.get("trail", [])[-1:], (.1, .75, 1, 1), .025 * thick, .03)
        self._draw(scene, ov.get("plan", []), (1, .78, .1, 1), .022 * thick, .05)
        for key, col, rad in (("waypoint", (1, .3, .1, 1), .1), ("target", (.2, 1, .35, .9), .16)):
            p = ov.get(key)
            if p is not None and scene.ngeom < scene.maxgeom:
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([rad * thick, .015, 0]), np.array([*p, .03]), np.eye(3).ravel(),
                                    np.asarray(col, np.float32))
                scene.ngeom += 1

    def render_chase(self, overlay: Optional[Dict] = None) -> np.ndarray:
        """Third-person camera that follows the robot from behind and above."""
        d = float(wrap(self.pose[2] - self._cam_yaw))
        self._cam_yaw = float(wrap(self._cam_yaw + 0.18 * d))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [self.pose[0] + .5 * np.cos(self._cam_yaw), self.pose[1] + .5 * np.sin(self._cam_yaw), .65]
        cam.distance, cam.azimuth, cam.elevation = 3.9, np.degrees(self._cam_yaw), -33
        self.chase.update_scene(self.data, cam, self._opt_over)
        self._overlay(self.chase.scene, overlay or {}, 1.0)
        return self.chase.render().copy()

    def render_top(self, overlay: Optional[Dict] = None) -> np.ndarray:
        """Fixed camera over the whole floor with the ceiling removed."""
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, 0, 0]
        cam.distance, cam.azimuth, cam.elevation = 14.2, 90, -78
        self.top.update_scene(self.data, cam, self._opt_over)
        self._overlay(self.top.scene, overlay or {}, 2.6)
        return self.top.render().copy()

    def close(self) -> None:
        for r in (self.ego, self.chase, self.top):
            if r is not None:
                r.close()

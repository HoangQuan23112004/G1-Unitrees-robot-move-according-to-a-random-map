"""Barrier-certified local controller: Bezier-MPPI + discrete exponential barrier check.

Follows "Caging Vision-Language Navigation for Legged Robots via Barrier-Certified Safety Architecture"
(arXiv 2611.04972): anything a VLN/VLA model proposes is only a GOAL. The command that reaches the legs is the
cheapest sampled rollout whose every transition satisfies h(x[k+1]) >= gamma * h(x[k]) for every body disc,
else a verified backup. The guarantee holds for obstacles that are in the map and for the planar velocity model;
it does not cover unmapped obstacles, balance, or tracking error of the real legs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from g1_office_vln_vla.embodiment import FOOTPRINT

XY = Tuple[float, float]


BARRIERS = ("hard", "soft", "none")


@dataclass
class CageConfig:
    max_vx: float = 0.60
    max_back: float = 0.20
    max_vy: float = 0.25
    max_wz: float = 0.90
    margin_m: float = 0.05               # added to every body disc
    human_radius_m: float = 0.62         # centre-to-centre distance kept from people
    gamma: float = 0.85                  # per rollout step; lower = may approach faster
    samples: int = 160
    iterations: int = 3
    horizon: int = 16
    dt: float = 0.15
    temperature: float = 0.12
    stuck_s: float = 4.0
    # Ablations: "hard" certifies every command; "soft" keeps the barrier only as a cost of MPPI; "none" removes it, so
    # that MPPI just follows the planned path. "soft" and "none" give no guarantee.
    barrier: str = "hard"
    step_aside: bool = False             # a turn that would touch something: first move away from it, instead of standing still


@dataclass
class CageReport:
    level: str                           # OK | SLOWED | BACKUP | STOP
    reason: str
    clearance_m: float
    human_m: float
    certified: bool
    stuck: bool
    rollout: List[XY]


class SafetyCage:
    def __init__(self, cfg: Optional[CageConfig] = None, seed: int = 0) -> None:
        self.cfg = cfg or CageConfig()
        if self.cfg.barrier not in BARRIERS:
            raise ValueError(f"barrier must be one of {BARRIERS}, not {self.cfg.barrier!r}")
        self.rng = np.random.default_rng(seed)
        s = np.linspace(0, 1, self.cfg.horizon)[:, None]
        self._basis = np.hstack([(1 - s) ** 2, 2 * s * (1 - s), s ** 2])       # quadratic Bezier
        self._hi = np.array([self.cfg.max_vx, self.cfg.max_vy, self.cfg.max_wz])
        self._lo = np.array([-self.cfg.max_back, -self.cfg.max_vy, -self.cfg.max_wz])
        self.reset()

    def reset(self) -> None:
        self._mean = np.zeros((3, 3))
        self._history: List[Tuple[float, float, float]] = []
        self._still_s = 0.0
        self.steps = self.backups = 0

    # ---- barrier -----------------------------------------------------------------------------------------------------------------
    def _barriers(self, mapper, states: np.ndarray, people: np.ndarray) -> np.ndarray:
        """h for every state (..., 3) and barrier; the last axis is the barrier index."""
        sdf, res, o = mapper.grids()[1], mapper.resolution, mapper.origin
        c, s = np.cos(states[..., 2]), np.sin(states[..., 2])
        out = []
        for fx, fy, rad in FOOTPRINT:
            gx = (states[..., 0] + fx * c - fy * s) / res + o
            gy = (states[..., 1] + fx * s + fy * c) / res + o
            x0 = np.clip(np.floor(gx).astype(int), 0, sdf.shape[1] - 2)
            y0 = np.clip(np.floor(gy).astype(int), 0, sdf.shape[0] - 2)
            ax, ay = np.clip(gx - x0, 0, 1), np.clip(gy - y0, 0, 1)
            val = (sdf[y0, x0] * (1 - ax) * (1 - ay) + sdf[y0, x0 + 1] * ax * (1 - ay)
                   + sdf[y0 + 1, x0] * (1 - ax) * ay + sdf[y0 + 1, x0 + 1] * ax * ay)
            out.append(val - rad - self.cfg.margin_m)
        t = np.minimum(np.arange(states.shape[-2]) * self.cfg.dt, 1.0) if states.ndim == 3 else 0.0
        for px, py, vx, vy in people:                                   # constant-velocity prediction, capped at 1 s
            out.append(np.hypot(states[..., 0] - px - vx * t, states[..., 1] - py - vy * t) - self.cfg.human_radius_m)
        return np.stack(out, -1)

    def _rollout(self, x0: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Integrate (N, H, 3) body velocities; returns (N, H+1, 3)."""
        dt = self.cfg.dt
        yaw = x0[2] + np.concatenate([np.zeros((len(u), 1)), np.cumsum(u[..., 2] * dt, 1)], 1)
        c, s = np.cos(yaw[:, 1:]), np.sin(yaw[:, 1:])
        dx = np.cumsum((u[..., 0] * c - u[..., 1] * s) * dt, 1)
        dy = np.cumsum((u[..., 0] * s + u[..., 1] * c) * dt, 1)
        z = np.zeros((len(u), 1))
        return np.stack([x0[0] + np.hstack([z, dx]), x0[1] + np.hstack([z, dy]), yaw], -1)

    def _certified(self, h: np.ndarray) -> np.ndarray:
        """Barrier condition per rollout. Already-violated barriers must not get worse."""
        now, nxt = h[:, :-1], h[:, 1:]
        ok = np.where(now >= 0, nxt >= self.cfg.gamma * now - 1e-6, nxt >= now - 1e-6)
        ok[..., len(FOOTPRINT):] |= nxt[..., len(FOOTPRINT):] >= 0.0      # people move: keep the distance, not its decay rate
        return ok.all((1, 2))

    def turn_rate(self, mapper, pose: Sequence[float], err: float, dt: float = 0.25) -> Tuple[float, bool]:
        """(turning speed towards a heading error, certified). Slower turns are tried when the body would touch something."""
        want = float(np.clip(err / dt, -self.cfg.max_wz, self.cfg.max_wz))
        for scale in (1.0, 0.5, 0.25) if self.cfg.barrier == "hard" else (1.0,):
            x = self._rollout(np.asarray(pose, float), np.tile([0.0, 0.0, want * scale], (1, 2, 1)))
            if self._certified(self._barriers(mapper, x, np.zeros((0, 4)))).all():
                return want * scale, True
        return want, False

    # ---- control ----------------------------------------------------------------------------------------------------------------
    def command(self, mapper, pose: Sequence[float], waypoint: Optional[XY], face_yaw: Optional[float] = None,
                dt: float = 0.25, path: Optional[Sequence[XY]] = None) -> Tuple[Tuple[float, float, float], CageReport]:
        """Best certified velocity along `path` to `waypoint` (or a pure turn to face_yaw when waypoint is None)."""
        cfg, x0 = self.cfg, np.asarray(pose, float)
        self.steps += 1
        people = np.array([(h[0], h[1], h[3], h[4]) for h in mapper.humans], float).reshape(-1, 4)
        h0 = self._barriers(mapper, x0[None], people)[0]
        human = float(np.hypot(*(people[:, :2] - x0[:2]).T).min()) if len(people) else 99.0
        clear = float(h0[:len(FOOTPRINT)].min())

        if waypoint is None:                                            # view adjustment / final facing
            err = 0.0 if face_yaw is None else (face_yaw - x0[2] + np.pi) % (2 * np.pi) - np.pi
            w, safe = self.turn_rate(mapper, x0, err, dt)
            if safe or cfg.barrier != "hard":
                self._still_s = 0.0
                return (0.0, 0.0, w), CageReport("OK", "turn", clear, human, safe, False, [])
            if cfg.step_aside:                                          # here the policy is also told when this goes on for stuck_s
                cmd = self._step_aside(mapper, x0, people, np.sign(err))
                level, reason = ("STOP", "turn blocked") if cmd is None else ("BACKUP", "step aside")
                return cmd or (0.0, 0.0, 0.0), self._report(level, reason, clear, human, cmd is not None, 0.0, dt, [], pose)
            return (0.0, 0.0, 0.0), self._report("STOP", "turn blocked", clear, human, False, 0.0, dt, [])

        goal = np.asarray(waypoint, float)
        gap = np.hypot(*(goal - x0[:2]))
        bearing = (np.arctan2(*(goal - x0[:2])[::-1]) - x0[2] + np.pi) % (2 * np.pi) - np.pi
        ref, togo = self._reference(x0, goal, path)
        mean = self._mean.copy()
        guess = np.tile([max(0.0, np.cos(bearing)) * min(cfg.max_vx, gap), 0.0, np.clip(1.5 * bearing, -.9, .9)], (3, 1))
        sigma = np.array([.22, .10, .45])
        for _ in range(cfg.iterations):
            ctrl = np.where(self.rng.random((cfg.samples, 1, 1)) < 0.3, guess, mean) + self.rng.normal(0, sigma, (cfg.samples, 3, 3))
            ctrl[0], ctrl[1] = mean, guess
            u = np.clip(np.einsum("hk,nkd->nhd", self._basis, ctrl), self._lo, self._hi)
            x = self._rollout(x0, u)
            h = self._barriers(mapper, x, people)
            gap2 = (x[..., 0, None] - ref[:, 0]) ** 2 + (x[..., 1, None] - ref[:, 1]) ** 2
            j = gap2.argmin(-1)
            off_path = np.sqrt(np.take_along_axis(gap2, j[..., None], -1)[..., 0])
            d = togo[j] + 1.6 * off_path                                     # distance still to go along the planned path
            aim = ref[np.minimum(j + 4, len(ref) - 1)]
            head = np.arctan2(aim[..., 1] - x[..., 1], aim[..., 0] - x[..., 0]) - x[..., 2]
            off = np.abs((head + np.pi) % (2 * np.pi) - np.pi) * np.clip(d / 0.4, 0, 1)
            viol = np.clip(cfg.gamma * h[:, :-1] - h[:, 1:] + 0.004, 0, None).sum((1, 2))
            near = np.clip(0.10 - h[:, 1:], 0, None).mean(1).sum(-1)
            cost = (d[:, 1:].mean(1) + 0.8 * d[:, -1] + 0.30 * off[:, 1:].mean(1) + 0.5 * np.abs(u[..., 1]).mean(1)
                    + 0.6 * np.clip(-u[..., 0], 0, None).mean(1) + 0.05 * np.abs(np.diff(u, axis=1)).sum((1, 2)))
            if cfg.barrier != "none":
                cost = cost + 30.0 * viol + 1.0 * near
            w = np.exp(-(cost - cost.min()) / cfg.temperature)
            mean = np.einsum("n,nkd->kd", w / w.sum(), ctrl)
        ok = self._certified(h)
        certified = True
        if ok.any() or cfg.barrier != "hard":
            k = int(np.argmin(np.where(ok, cost, np.inf) if cfg.barrier == "hard" else cost))
            certified = bool(ok[k])
            cmd, path = u[k, 0], [tuple(p) for p in x[k, ::2, :2]]
            nominal = min(cfg.max_vx, gap)
            level = "SLOWED" if cmd[0] < 0.5 * nominal and abs(bearing) < 0.5 else "OK"
            reason = "human nearby" if level == "SLOWED" and human < 1.5 else "tight space" if level == "SLOWED" else "clear"
        else:                                                           # backup: certified one-step escape or stand still
            self.backups += 1
            cand, good, room = self._small_steps(mapper, x0, people)
            certified = bool(good.any())
            cmd = cand[int(np.argmax(np.where(good, room.min(-1), -np.inf)))] if certified else np.zeros(3)
            level, reason, path = ("BACKUP", "no certified rollout", []) if certified else ("STOP", "boxed in", [])
        self._mean = np.vstack([mean[1:], mean[-1:]]) * 0.9
        cmd = tuple(float(v) for v in cmd)
        return cmd, self._report(level, reason, clear, human, certified, abs(cmd[0]) + abs(cmd[1]), dt, path, pose)

    def _small_steps(self, mapper, x0: np.ndarray, people: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(slow commands in all directions, whether each is certified, the barriers after it)."""
        vx, vy, wz = np.meshgrid([-.2, 0, .15], [-.2, 0, .2], [-.6, 0, .6], indexing="ij")
        cand = np.stack([vx, vy, wz], -1).reshape(-1, 1, 3)
        h = self._barriers(mapper, self._rollout(x0, cand), people)
        return cand[:, 0], self._certified(h), h[:, 1]

    def _step_aside(self, mapper, x0: np.ndarray, people: np.ndarray, side: float) -> Optional[Tuple[float, float, float]]:
        """The certified small step that makes most room for a turn to `side` (1 left, -1 right), or None if none makes room.

        It never turns the other way, and of equally good steps it takes the shortest."""
        cand, good, h = self._small_steps(mapper, x0, people)
        room = h[:, :len(FOOTPRINT)].min(-1)
        still = np.abs(cand).sum(-1) == 0
        good &= (cand[:, 2] * side >= 0) & (room > room[still][0] + 0.005)
        if not good.any():
            return None
        k = int(np.argmax(np.where(good, np.round(room, 3) - 1e-4 * np.hypot(cand[:, 0], cand[:, 1]), -np.inf)))
        return tuple(float(v) for v in cand[k])

    @staticmethod
    def _reference(x0: np.ndarray, goal: np.ndarray, path) -> Tuple[np.ndarray, np.ndarray]:
        """Path points from the robot onwards (at most 2.2 m) with the remaining length at each of them."""
        p = np.asarray(path if path is not None and len(path) > 1 else [x0[:2], goal], float)
        p = p[int(np.hypot(*(p - x0[:2]).T).argmin()):]
        if len(p) < 2:
            p = np.vstack([x0[:2], p])
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        q = np.linspace(0.0, min(2.2, s[-1]), 24)
        return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1), q[-1] - q

    def _report(self, level, reason, clear, human, cert, speed, dt, path, pose=None) -> CageReport:
        if pose is not None:
            self._history = (self._history + [tuple(pose)])[-int(self.cfg.stuck_s / dt):]
        full = len(self._history) >= int(self.cfg.stuck_s / dt)
        p = np.asarray(self._history)[:, :2] if self._history else np.zeros((1, 2))
        stuck = bool(full and np.hypot(*np.ptp(p, axis=0)) < 0.25)
        if stuck:
            self._history = []
        return CageReport(level, reason, clear, human, cert, stuck, path)

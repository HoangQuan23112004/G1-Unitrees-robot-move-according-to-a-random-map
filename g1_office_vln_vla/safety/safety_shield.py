"""Safety Shield interface connecting stochastic VLN/VLA commands to deterministic Safety Rules.

Provides:
  1. Velocity box clamping (Unitree G1 stability limits).
  2. Real-time CBF-style obstacle & human-proximity projection (<1 ms in pure NumPy).
  3. Structured SafetyFeedback loop back to VLN/Perception to prevent deadlocks!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class SafetyConfig:
    max_vx: float = 0.70          # m/s forward
    max_vx_back: float = 0.25     # m/s backward
    max_vy: float = 0.30          # m/s lateral
    max_wz: float = 0.80          # rad/s yaw rate
    min_obstacle_dist_m: float = 0.48
    slowdown_dist_m: float = 1.00
    min_human_dist_m: float = 0.85
    cbf_alpha: float = 1.5        # CBF decay rate alpha(h) = alpha * h
    stuck_timeout_s: float = 2.5


@dataclass
class SafetyFeedback:
    intervention_level: str       # NONE | SOFT_CLAMP | HARD_BLOCK | E_STOP
    u_nom: Tuple[float, float, float]
    u_safe: Tuple[float, float, float]
    min_front_dist_m: float
    blocked_sector_deg: Optional[Tuple[float, float]]
    trigger_reason: str
    stuck_duration_s: float
    needs_replan: bool


class SafetyShield:
    """Deterministic Safety Filter wrapping VLN/VLA velocity commands (AEGIS / CBF pattern)."""

    def __init__(self, cfg: Optional[SafetyConfig] = None) -> None:
        self.cfg = cfg or SafetyConfig()
        self._stuck_time_s = 0.0
        self.total_steps = 0
        self.intervention_steps = 0

    @property
    def intervention_rate(self) -> float:
        return (self.intervention_steps / self.total_steps) if self.total_steps > 0 else 0.0

    def reset(self) -> None:
        self._stuck_time_s = 0.0
        self.total_steps = 0
        self.intervention_steps = 0

    def _sector_min_distances(
        self, depth: np.ndarray, hfov_deg: float = 87.0
    ) -> Tuple[float, float, float]:
        """Compute minimum obstacle distance in (left, center, right) horizontal bands."""
        h, w = depth.shape
        # Middle vertical band avoids floor & ceiling false triggers
        band = depth[int(0.28 * h) : int(0.72 * h), :]
        valid = np.where(np.isfinite(band) & (band > 0.08), band, 10.0)

        w1, w2 = w // 3, (2 * w) // 3
        d_left = float(np.percentile(valid[:, :w1], 5))
        d_center = float(np.percentile(valid[:, w1:w2], 5))
        d_right = float(np.percentile(valid[:, w2:], 5))
        return d_left, d_center, d_right

    def filter(
        self,
        u_nom: Tuple[float, float, float],
        depth: np.ndarray,
        dt: float = 0.2,
        nearest_human_dist_m: float = 10.0,
        glass_detected_front: bool = False,
    ) -> Tuple[Tuple[float, float, float], SafetyFeedback]:
        """Project nominal VLA/VLN velocity u_nom=(vx, vy, wz) onto the safe control set."""
        self.total_steps += 1
        vx, vy, wz = float(u_nom[0]), float(u_nom[1]), float(u_nom[2])

        # 1. Kinematic stability box limits for Unitree G1
        vx_s = float(np.clip(vx, -self.cfg.max_vx_back, self.cfg.max_vx))
        vy_s = float(np.clip(vy, -self.cfg.max_vy, self.cfg.max_vy))
        wz_s = float(np.clip(wz, -self.cfg.max_wz, self.cfg.max_wz))

        d_left, d_center, d_right = self._sector_min_distances(depth)
        level = "NONE"
        reason = "OK"
        blocked_sector: Optional[Tuple[float, float]] = None

        # 2. Human proximity rule (higher safety margin)
        if nearest_human_dist_m < self.cfg.min_human_dist_m and vx_s > 0.0:
            vx_s = 0.0
            vy_s = 0.0
            level = "E_STOP"
            reason = f"HUMAN_WITHIN_{nearest_human_dist_m:.2f}M"
            blocked_sector = (-30.0, 30.0)
        # 3. Glass hazard rule (from open-vocab perception)
        elif glass_detected_front and d_center < 1.2 and vx_s > 0.0:
            vx_s = 0.0
            level = "HARD_BLOCK"
            reason = "GLASS_PARTITION_AHEAD"
            blocked_sector = (-25.0, 25.0)
        # 4. Control Barrier Function forward clearance rule: h(x) = d_center - d_min >= 0
        #    dh/dt = -vx >= -alpha * h  =>  vx <= alpha * (d_center - d_min)
        else:
            h_front = d_center - self.cfg.min_obstacle_dist_m
            if h_front <= 0.0 and vx_s > 0.0:
                vx_s = 0.0
                # Steer gently toward the more open side so the robot doesn't dead-stop blindly
                if abs(wz_s) < 0.25:
                    wz_s = 0.45 if d_left >= d_right else -0.45
                level = "HARD_BLOCK"
                reason = f"OBSTACLE_WITHIN_{d_center:.2f}M"
                blocked_sector = (-22.0, 22.0)
            elif d_center < self.cfg.slowdown_dist_m and vx_s > 0.0:
                v_cbf_max = max(0.0, self.cfg.cbf_alpha * h_front)
                if vx_s > v_cbf_max:
                    vx_s = v_cbf_max
                    level = "SOFT_CLAMP"
                    reason = f"CBF_SLOWDOWN_{d_center:.2f}M"

            # Lateral safety check for strafing
            if vy_s > 0.0 and d_left < self.cfg.min_obstacle_dist_m:
                vy_s = 0.0
                if level == "NONE":
                    level = "SOFT_CLAMP"
                    reason = "LEFT_OBSTACLE_CLAMP"
            elif vy_s < 0.0 and d_right < self.cfg.min_obstacle_dist_m:
                vy_s = 0.0
                if level == "NONE":
                    level = "SOFT_CLAMP"
                    reason = "RIGHT_OBSTACLE_CLAMP"

        # 5. Track intervention & deadlock duration for Safety -> VLN feedback loop
        intervened = (
            level in ("HARD_BLOCK", "E_STOP")
            or abs(vx_s - vx) > 0.05
            or abs(vy_s - vy) > 0.05
        )
        if intervened:
            self.intervention_steps += 1

        if level in ("HARD_BLOCK", "E_STOP"):
            self._stuck_time_s += dt
        else:
            self._stuck_time_s = max(0.0, self._stuck_time_s - 0.5 * dt)

        needs_replan = self._stuck_time_s >= self.cfg.stuck_timeout_s
        u_safe = (vx_s, vy_s, wz_s)
        feedback = SafetyFeedback(
            intervention_level=level,
            u_nom=(vx, vy, wz),
            u_safe=u_safe,
            min_front_dist_m=d_center,
            blocked_sector_deg=blocked_sector,
            trigger_reason=reason,
            stuck_duration_s=self._stuck_time_s,
            needs_replan=needs_replan,
        )
        return u_safe, feedback

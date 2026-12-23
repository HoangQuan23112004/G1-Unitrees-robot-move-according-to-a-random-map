"""Unitree G1 footprint, head-camera mount and a kinematic walking animation.

The gait is an ANIMATION driven by the commanded velocity (feet stay on the floor through
forward kinematics). It makes the robot readable in the overview video; it is not a dynamic
locomotion controller and says nothing about balance.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np

CAMERA_HEIGHT_M = 1.22
CAMERA_PITCH_DEG = 15.0   # tilted down so that the floor is visible from ~1 m onwards
HFOV_DEG = 87.0           # RealSense D435i

# Body-fixed discs (x forward, y left, radius) covering torso, hips and forearms.
FOOTPRINT: Tuple[Tuple[float, float, float], ...] = ((0.0, 0.0, 0.25), (0.12, 0.0, 0.21))

_HIP_P, _KNEE, _ANK_P = 0, 3, 4                    # offsets inside each 6-DoF leg
_L_LEG, _R_LEG, _WAIST, _L_ARM, _R_ARM = 0, 6, 12, 15, 22


def find_g1_xml() -> Path:
    """Locate the G1 29-DoF MJCF (env G1_XML, the bundled unitree_mujoco, or the Colab clone)."""
    root = Path(__file__).resolve().parents[2]
    rel = Path("unitree_robots/g1/g1_29dof.xml")
    for cand in (os.environ.get("G1_XML"), root / "unitree_mujoco" / rel, Path("/content/unitree_mujoco") / rel):
        if cand and Path(cand).exists():
            return Path(cand)
    raise FileNotFoundError("G1 MJCF not found: set G1_XML or clone unitree_mujoco next to the package.")


class G1Gait:
    """Turns (vx, vy, wz) into 29 joint angles of a plausible walking cycle."""

    def __init__(self, step_hz: float = 1.7) -> None:
        self.step_hz = step_hz
        self.phase = 0.0
        self._amp = 0.0

    def advance(self, u: Tuple[float, float, float], dt: float) -> np.ndarray:
        vx, vy, wz = u
        effort = min(1.0, abs(vx) / 0.5 + abs(vy) / 0.3 + abs(wz) / 1.0)
        self._amp += (effort - self._amp) * min(1.0, dt / 0.25)
        self.phase = (self.phase + 2.0 * np.pi * self.step_hz * 0.5 * dt * (0.6 + 0.4 * effort)) % (2.0 * np.pi)
        return self.joints(self.phase, self._amp, 1.0 if vx >= -0.02 else -1.0, abs(vx))

    @staticmethod
    def joints(phase: float, amp: float, direction: float = 1.0, speed: float = 0.5) -> np.ndarray:
        q = np.zeros(29)
        stride = amp * (0.12 + 0.36 * min(1.0, speed / 0.6))
        for base, ph in ((_L_LEG, phase), (_R_LEG, phase + np.pi)):
            swing = np.sin(ph) * direction
            lift = max(0.0, np.cos(ph)) * amp
            hip = -0.12 - stride * swing - 0.18 * lift
            knee = 0.28 + 0.62 * lift
            q[base + _HIP_P] = hip
            q[base + _KNEE] = knee
            q[base + _ANK_P] = -(hip + knee)     # keep the sole level
        q[_WAIST] = 0.08 * amp * np.sin(phase)
        for base, side, ph in ((_L_ARM, 1.0, phase + np.pi), (_R_ARM, -1.0, phase)):
            q[base + 0] = 0.15 - 0.9 * stride * np.sin(ph) * direction   # shoulder pitch
            q[base + 1] = 0.18 * side                                     # shoulder roll
            q[base + 3] = 0.95                                            # elbow, forearm lowered
        return q

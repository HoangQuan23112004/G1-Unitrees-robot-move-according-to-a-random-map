"""System 2: VLN Frontier Planner & Dual-Mode Unknown-Office Explorer.

Supports:
  - Mode 'explore': Autonomous office-wide patrol/exploration (maximizes Information Gain & room discovery).
  - Mode 'goal':    Language-conditioned navigation via VLFM Value Map (seeks target office room/object).

Outputs NaVILA-style mid-level spatial-linguistic sub-goals + nominal velocity commands
and consumes SafetyFeedback to blacklist blocked frontiers and backtrack via TopologicalSceneGraph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from g1_office_vln_vla.baselines.v1.occupancy_map import Frontier, OnlineOccupancyMapper
from g1_office_vln_vla.baselines.v1.semantic_memory import TopologicalSceneGraph, VLFMValueMap
from g1_office_vln_vla.baselines.v1.safety_shield import SafetyFeedback


@dataclass
class SubGoal:
    instruction_text: str                   # NaVILA-style mid-level command, e.g. "TURN_LEFT(30deg)"
    waypoint_xy: Optional[Tuple[float, float]]
    u_nom: Tuple[float, float, float]       # Nominal (vx, vy, wz)
    done: bool = False
    mode_status: str = "EXPLORING"


class VLNFrontierPlanner:
    """High-level VLN Planner (System 2) operating at 0.5-2 Hz with zero prior map."""

    def __init__(
        self,
        mapper: OnlineOccupancyMapper,
        value_map: VLFMValueMap,
        topo_graph: TopologicalSceneGraph,
        mode: str = "explore",              # "explore" | "goal"
        instruction: str = "Explore the entire unknown office room by room.",
        init_scan_steps: int = 12,
    ) -> None:
        self.mapper = mapper
        self.value_map = value_map
        self.topo_graph = topo_graph
        self.mode = mode
        self.instruction = instruction
        self.init_scan_steps = init_scan_steps

        self._step_idx = 0
        self._current_goal_xy: Optional[Tuple[float, float]] = None
        self._path_waypoints: List[Tuple[float, float]] = []
        self._blacklisted_xy: List[Tuple[float, float]] = []
        self._goal_reached = False

    def _is_blacklisted(self, xy: Tuple[float, float], radius_m: float = 0.65) -> bool:
        return any(np.hypot(xy[0] - bx, xy[1] - by) < radius_m for bx, by in self._blacklisted_xy)

    def _select_best_frontier(
        self, robot_xy: Tuple[float, float], frontiers: List[Frontier]
    ) -> Optional[Frontier]:
        valid = [f for f in frontiers if not self._is_blacklisted(f.world_xy)]
        if not valid:
            # Clear blacklist once if every frontier was temporarily blocked
            if self._blacklisted_xy:
                self._blacklisted_xy.clear()
                valid = frontiers
            else:
                return None

        best_f: Optional[Frontier] = None
        best_score = -1e9
        for f in valid:
            dist = float(np.hypot(f.world_xy[0] - robot_xy[0], f.world_xy[1] - robot_xy[1]))
            if dist < 0.45:
                continue
            sem_val = self.value_map.query(f.world_xy)
            if self.mode == "goal":
                score = 2.5 * sem_val + 0.6 * f.info_gain - 0.12 * dist - 0.8 * f.revisit_penalty
            else:
                # Explore/patrol mode: prioritize unseen information gain & unvisited rooms
                score = 1.8 * f.info_gain + 0.4 * sem_val - 0.18 * dist - 1.2 * f.revisit_penalty
            if score > best_score:
                best_score = score
                best_f = f
        return best_f

    def _velocity_to_waypoint(
        self, robot_x: float, robot_y: float, robot_yaw: float, wp_xy: Tuple[float, float]
    ) -> Tuple[str, Tuple[float, float, float]]:
        dx = wp_xy[0] - robot_x
        dy = wp_xy[1] - robot_y
        dist = float(np.hypot(dx, dy))
        target_yaw = float(np.arctan2(dy, dx))
        yaw_err = (target_yaw - robot_yaw + np.pi) % (2.0 * np.pi) - np.pi
        yaw_deg = float(np.degrees(yaw_err))

        if abs(yaw_deg) > 28.0:
            wz = 0.65 if yaw_err > 0 else -0.65
            cmd_str = f"TURN_LEFT({min(60, int(abs(yaw_deg)))}deg)" if yaw_err > 0 else f"TURN_RIGHT({min(60, int(abs(yaw_deg)))}deg)"
            return cmd_str, (0.05, 0.0, wz)

        vx = float(np.clip(0.55 * min(1.0, dist / 0.8), 0.18, 0.55))
        wz = float(np.clip(1.4 * yaw_err, -0.55, 0.55))
        step_m = min(0.75, dist)
        return f"MOVE_FORWARD({step_m:.2f}m)", (vx, 0.0, wz)

    def plan(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        safety_feedback: Optional[SafetyFeedback] = None,
        target_detected_dist_m: Optional[float] = None,
    ) -> SubGoal:
        """Compute next NaVILA-style sub-goal & nominal velocity command."""
        self._step_idx += 1
        robot_xy = (robot_x, robot_y)

        # 0. Goal termination if target object/room found and reached
        if self.mode == "goal" and target_detected_dist_m is not None and target_detected_dist_m <= 1.3:
            self._goal_reached = True
            return SubGoal("STOP()", robot_xy, (0.0, 0.0, 0.0), done=True, mode_status="GOAL_REACHED")

        # 1. Initial 360-degree zero-prior scan at t=0 so Perception discovers doors & hallways
        if self._step_idx <= self.init_scan_steps:
            return SubGoal(
                "TURN_LEFT(30deg)",
                None,
                (0.0, 0.0, 0.65),
                done=False,
                mode_status="INITIAL_360_SCAN",
            )

        # 2. Consume Safety -> VLN Feedback Loop to break deadlocks immediately!
        if safety_feedback is not None and safety_feedback.needs_replan:
            if safety_feedback.blocked_sector_deg is not None:
                self.mapper.mark_blocked_sector(
                    robot_x, robot_y, robot_yaw, safety_feedback.blocked_sector_deg
                )
            if self._current_goal_xy is not None:
                self._blacklisted_xy.append(self._current_goal_xy)
            self._current_goal_xy = None
            self._path_waypoints.clear()

        # 3. Check if current waypoint/goal is reached
        if self._path_waypoints:
            next_wp = self._path_waypoints[0]
            if np.hypot(next_wp[0] - robot_x, next_wp[1] - robot_y) < 0.45:
                self._path_waypoints.pop(0)

        # 4. Select a new frontier & build topological path if needed
        if not self._path_waypoints:
            frontiers = self.mapper.detect_frontiers()
            best = self._select_best_frontier(robot_xy, frontiers)
            if best is None:
                return SubGoal(
                    "STOP()",
                    robot_xy,
                    (0.0, 0.0, 0.0),
                    done=True,
                    mode_status="EXPLORATION_COMPLETE",
                )
            self._current_goal_xy = best.world_xy
            self._path_waypoints = self.topo_graph.shortest_path_xy(robot_xy, best.world_xy)

        active_wp = self._path_waypoints[0]
        cmd_str, u_nom = self._velocity_to_waypoint(robot_x, robot_y, robot_yaw, active_wp)
        return SubGoal(
            instruction_text=cmd_str,
            waypoint_xy=active_wp,
            u_nom=u_nom,
            done=False,
            mode_status="NAVIGATING_FRONTIER",
        )

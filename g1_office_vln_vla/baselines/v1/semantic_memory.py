"""VLFM Semantic Value Map + Hierarchical Topological Scene Graph for Unknown Offices."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from g1_office_vln_vla.baselines.v1.occupancy_map import OnlineOccupancyMapper


class VLFMValueMap:
    """2D Language-Grounded Frontier Value Map (inspired by VLFM, ICRA 2024).

    Fuses VLM image-text cosine similarity scores across the robot's camera FOV cone
    using confidence-weighted running averages so frontiers toward target concepts score highest.
    """

    def __init__(self, mapper: OnlineOccupancyMapper, max_range_m: float = 5.0) -> None:
        self.mapper = mapper
        self.max_range_m = float(max_range_m)
        n = mapper.grid_size
        self.values = np.zeros((n, n), dtype=np.float32)
        self.confidences = np.zeros((n, n), dtype=np.float32)

    def reset(self) -> None:
        self.values.fill(0.0)
        self.confidences.fill(0.0)

    def update(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        vlm_similarity: float,
        hfov_deg: float = 87.0,
    ) -> None:
        """Project scalar VLM similarity score into the camera FOV cone with cosine confidence."""
        half_fov = np.radians(hfov_deg) / 2.0
        r_cells = int(round(self.max_range_m / self.mapper.resolution))
        rr, cc = self.mapper.world_to_grid(robot_x, robot_y)
        r0, r1 = max(0, rr - r_cells), min(self.mapper.grid_size, rr + r_cells + 1)
        c0, c1 = max(0, cc - r_cells), min(self.mapper.grid_size, cc + r_cells + 1)

        ys, xs = np.mgrid[r0:r1, c0:c1]
        wx = (xs - self.mapper.origin) * self.mapper.resolution - robot_x
        wy = (ys - self.mapper.origin) * self.mapper.resolution - robot_y
        dist = np.hypot(wx, wy)
        angle = np.arctan2(wy, wx) - robot_yaw
        angle = (angle + np.pi) % (2.0 * np.pi) - np.pi

        in_fov = (dist >= 0.25) & (dist <= self.max_range_m) & (np.abs(angle) <= half_fov)
        if not np.any(in_fov):
            return

        # VLFM cosine confidence weighting: highest along camera optical axis
        conf = np.cos((angle[in_fov] / half_fov) * (np.pi / 2.0)) ** 2
        old_c = self.confidences[r0:r1, c0:c1][in_fov]
        old_v = self.values[r0:r1, c0:c1][in_fov]

        denom = np.maximum(old_c * old_c + conf * conf, 1e-6)
        new_v = (conf * conf * float(vlm_similarity) + old_c * old_c * old_v) / denom
        new_c = (conf * conf + old_c * old_c) / np.maximum(conf + old_c, 1e-6)

        self.values[r0:r1, c0:c1][in_fov] = new_v
        self.confidences[r0:r1, c0:c1][in_fov] = new_c

    def query(self, world_xy: Tuple[float, float], radius_m: float = 0.5) -> float:
        r, c = self.mapper.world_to_grid(*world_xy)
        rad = max(1, int(round(radius_m / self.mapper.resolution)))
        r0, r1 = max(0, r - rad), min(self.mapper.grid_size, r + rad + 1)
        c0, c1 = max(0, c - rad), min(self.mapper.grid_size, c + rad + 1)
        patch_c = self.confidences[r0:r1, c0:c1]
        if np.sum(patch_c) < 1e-4:
            return 0.0
        return float(np.sum(self.values[r0:r1, c0:c1] * patch_c) / np.sum(patch_c))


@dataclass
class TopoNode:
    node_id: int
    xy: Tuple[float, float]
    room_label: str = "unknown_room"
    objects: Set[str] = field(default_factory=set)
    visit_count: int = 1
    neighbors: Set[int] = field(default_factory=set)


class TopologicalSceneGraph:
    """Online Topological & Semantic Scene Graph (inspired by ETPNav & HOV-SG).

    Prevents cyclic wandering in repetitive office hallways and enables A* backtracking
    whenever the robot enters a dead-end room or meets a Safety Shield HARD_BLOCK.
    """

    def __init__(self, node_spacing_m: float = 1.2) -> None:
        self.node_spacing_m = float(node_spacing_m)
        self.nodes: Dict[int, TopoNode] = {}
        self.blocked_edges: Set[Tuple[int, int]] = set()
        self.current_node_id: Optional[int] = None
        self._next_id = 0

    def update(
        self,
        robot_xy: Tuple[float, float],
        detected_objects: Optional[List[str]] = None,
        room_label: Optional[str] = None,
    ) -> int:
        """Update or spawn a topological node at robot_xy and link it to the previous node."""
        nearest_id: Optional[int] = None
        nearest_dist = float("inf")
        for nid, node in self.nodes.items():
            d = float(np.hypot(robot_xy[0] - node.xy[0], robot_xy[1] - node.xy[1]))
            if d < nearest_dist:
                nearest_dist = d
                nearest_id = nid

        if nearest_id is not None and nearest_dist < self.node_spacing_m:
            node = self.nodes[nearest_id]
            if self.current_node_id is not None and self.current_node_id != nearest_id:
                self._connect(self.current_node_id, nearest_id)
                node.visit_count += 1
            if detected_objects:
                node.objects.update(detected_objects)
            if room_label and node.room_label == "unknown_room":
                node.room_label = room_label
            self.current_node_id = nearest_id
            return nearest_id

        # Spawn a new node
        nid = self._next_id
        self._next_id += 1
        node = TopoNode(
            node_id=nid,
            xy=(float(robot_xy[0]), float(robot_xy[1])),
            room_label=room_label or "unknown_room",
            objects=set(detected_objects or []),
        )
        self.nodes[nid] = node
        if self.current_node_id is not None:
            self._connect(self.current_node_id, nid)
        self.current_node_id = nid
        return nid

    def _connect(self, a: int, b: int) -> None:
        if a == b:
            return
        self.nodes[a].neighbors.add(b)
        self.nodes[b].neighbors.add(a)

    def mark_edge_blocked(self, a: int, b: int) -> None:
        self.blocked_edges.add((min(a, b), max(a, b)))

    def shortest_path_xy(
        self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]
    ) -> List[Tuple[float, float]]:
        """A* path across topological graph from nearest node to start_xy to nearest node to goal_xy."""
        if not self.nodes:
            return [goal_xy]
        start_id = min(
            self.nodes, key=lambda i: np.hypot(self.nodes[i].xy[0] - start_xy[0], self.nodes[i].xy[1] - start_xy[1])
        )
        goal_id = min(
            self.nodes, key=lambda i: np.hypot(self.nodes[i].xy[0] - goal_xy[0], self.nodes[i].xy[1] - goal_xy[1])
        )
        if start_id == goal_id:
            return [goal_xy]

        pq: List[Tuple[float, int]] = [(0.0, start_id)]
        g_cost: Dict[int, float] = {start_id: 0.0}
        parent: Dict[int, Optional[int]] = {start_id: None}

        while pq:
            _, cur = heapq.heappop(pq)
            if cur == goal_id:
                break
            for nb in self.nodes[cur].neighbors:
                if (min(cur, nb), max(cur, nb)) in self.blocked_edges:
                    continue
                step_d = float(
                    np.hypot(
                        self.nodes[nb].xy[0] - self.nodes[cur].xy[0],
                        self.nodes[nb].xy[1] - self.nodes[cur].xy[1],
                    )
                )
                ng = g_cost[cur] + step_d
                if ng < g_cost.get(nb, float("inf")):
                    g_cost[nb] = ng
                    parent[nb] = cur
                    h = float(
                        np.hypot(
                            self.nodes[nb].xy[0] - self.nodes[goal_id].xy[0],
                            self.nodes[nb].xy[1] - self.nodes[goal_id].xy[1],
                        )
                    )
                    heapq.heappush(pq, (ng + h, nb))

        if goal_id not in parent:
            return [goal_xy]

        path_ids: List[int] = []
        cur_id: Optional[int] = goal_id
        while cur_id is not None:
            path_ids.append(cur_id)
            cur_id = parent[cur_id]
        path_ids.reverse()
        return [self.nodes[i].xy for i in path_ids[1:]] + [goal_xy]

    def summary(self) -> Dict[str, object]:
        rooms = sorted({n.room_label for n in self.nodes.values() if n.room_label != "unknown_room"})
        objs = sorted({o for n in self.nodes.values() for o in n.objects})
        return {"num_nodes": len(self.nodes), "rooms_discovered": rooms, "objects_discovered": objs}

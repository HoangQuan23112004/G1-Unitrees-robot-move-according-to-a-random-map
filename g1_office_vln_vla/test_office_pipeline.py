"""End-to-end synthetic unknown-office simulation test (pure NumPy, runs in local .venv).

Verifies all 4 modules working together BEFORE uploading to Google Colab L4:
  1. Zero-prior OnlineOccupancyMapper (depth raycasting -> occupancy + frontiers)
  2. VLFMValueMap + TopologicalSceneGraph (backtracking & semantic scoring)
  3. SafetyShield (CBF obstacle clamping, glass hazard block, human e-stop, deadlock feedback)
  4. VLNFrontierPlanner + VLA Action Grammar & QLoRA JSONL Recorder
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_office_vln_vla.perception import OnlineOccupancyMapper, TopologicalSceneGraph, VLFMValueMap
from g1_office_vln_vla.safety import SafetyConfig, SafetyShield
from g1_office_vln_vla.vla_policy import (
    SlowFastFrameBuffer,
    VLADatasetRecorder,
    parse_vla_action,
    velocity_to_action_label,
)
from g1_office_vln_vla.vln_planner import VLNFrontierPlanner


def build_synthetic_office_walls() -> np.ndarray:
    """Create a 2-room + hallway unknown office ground-truth grid (10m x 10m @ 0.1m)."""
    gt = np.zeros((100, 100), dtype=bool)
    # Outer walls
    gt[0:2, :] = True
    gt[-2:, :] = True
    gt[:, 0:2] = True
    gt[:, -2:] = True
    # Interior dividing wall at x=5.0m (col=50) with an open doorway at y in [4.0, 5.8]m
    gt[:, 49:51] = True
    gt[40:58, 49:51] = False
    # Office desk obstacle inside Room 1 & Room 2
    gt[18:28, 22:32] = True
    gt[65:75, 68:80] = True
    return gt


def raycast_depth(gt: np.ndarray, rx: float, ry: float, yaw: float, h: int = 36, w: int = 48) -> np.ndarray:
    """Fast synthetic depth image (meters) from a 2D office layout (origin at world 0,0 -> cell 50,50)."""
    hfov = np.radians(87.0)
    cols_ang = np.linspace(hfov / 2.0, -hfov / 2.0, w)
    ranges = np.full(w, 5.5, dtype=np.float32)

    for j, a in enumerate(cols_ang):
        ang = yaw + a
        ca, sa = np.cos(ang), np.sin(ang)
        for dist in np.arange(0.15, 5.5, 0.08):
            wx = rx + dist * ca
            wy = ry + dist * sa
            c = int(round(wx / 0.1)) + 50
            r = int(round(wy / 0.1)) + 50
            if r < 0 or r >= 100 or c < 0 or c >= 100 or gt[r, c]:
                ranges[j] = dist
                break

    # Broadcast column distances to image height (floor hits at bottom rows)
    depth = np.tile(ranges[None, :], (h, 1))
    return depth


def main() -> None:
    gt = build_synthetic_office_walls()
    mapper = OnlineOccupancyMapper(map_size_m=14.0, resolution=0.10, robot_radius_m=0.35, safety_margin_m=0.12)
    vmap = VLFMValueMap(mapper)
    topo = TopologicalSceneGraph(node_spacing_m=1.2)
    shield = SafetyShield(SafetyConfig(min_obstacle_dist_m=0.45, stuck_timeout_s=1.5))
    planner = VLNFrontierPlanner(mapper, vmap, topo, mode="explore", init_scan_steps=10)

    # Robot spawns in Room 1 at (-2.0, -1.5) with ZERO prior map
    rx, ry, yaw = -2.0, -1.5, 0.0
    dt = 0.25
    collisions = 0
    last_fb = None

    with tempfile.TemporaryDirectory() as td:
        buf = SlowFastFrameBuffer(max_history=4, sample_every=4)
        rec = VLADatasetRecorder(Path(td))

        for step in range(140):
            depth = raycast_depth(gt, rx, ry, yaw)
            mapper.update_from_depth(depth, rx, ry, yaw, hfov_deg=87.0, camera_height_m=1.22, stride=2)
            vmap.update(rx, ry, yaw, vlm_similarity=0.6)
            topo.update((rx, ry), detected_objects=["desk", "chair"] if rx < 0 else ["whiteboard", "table"])

            subgoal = planner.plan(rx, ry, yaw, safety_feedback=last_fb)
            u_safe, fb = shield.filter(subgoal.u_nom, depth, dt=dt)
            last_fb = fb

            # Record VLA sample
            hist = buf.push_path(f"frame_{step:04d}.jpg")
            label = velocity_to_action_label(u_safe)
            canon, _ = parse_vla_action(label)
            assert canon == label, f"Action round-trip mismatch: {label} vs {canon}"
            rec.add_sample(hist, planner.instruction, subgoal.instruction_text, fb.trigger_reason, label)

            if subgoal.done:
                break

            # Integrate motion & verify collision-free execution
            vx, vy, wz = u_safe
            yaw = (yaw + wz * dt + np.pi) % (2.0 * np.pi) - np.pi
            nx = rx + (vx * np.cos(yaw) - vy * np.sin(yaw)) * dt
            ny = ry + (vx * np.sin(yaw) + vy * np.cos(yaw)) * dt
            gc = int(round(nx / 0.1)) + 50
            gr = int(round(ny / 0.1)) + 50
            if 0 <= gr < 100 and 0 <= gc < 100 and not gt[gr, gc]:
                rx, ry = nx, ny
            else:
                collisions += 1

        jsonl = rec.save_jsonl()
        lines = jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) > 20, "Expected recorded VLA samples"
        sample0 = json.loads(lines[0])
        assert len(sample0["messages"]) == 3

    # Verify Safety Shield explicitly blocks glass & human hazards
    dummy_depth = np.full((36, 48), 0.9, dtype=np.float32)
    u_human, fb_human = shield.filter((0.6, 0.0, 0.0), dummy_depth, nearest_human_dist_m=0.55)
    assert u_human[0] == 0.0 and fb_human.intervention_level == "E_STOP"

    u_glass, fb_glass = shield.filter((0.6, 0.0, 0.0), dummy_depth, glass_detected_front=True)
    assert u_glass[0] == 0.0 and fb_glass.intervention_level == "HARD_BLOCK"

    area = mapper.explored_area_m2()
    print(f"[PASS] Explored Area: {area:.1f} m2 | Topo Nodes: {len(topo.nodes)} | Collisions: {collisions} | SIR: {shield.intervention_rate:.2%}")
    assert area > 20.0, f"Expected substantial office exploration, got {area:.1f} m2"
    assert collisions == 0, f"Safety Shield failed: {collisions} collisions!"
    print("ALL END-TO-END OFFICE VLN + VLA + SAFETY TESTS PASSED!")


if __name__ == "__main__":
    main()

"""Closed-loop VLN episodes on any simulator back end, with metrics, overview video and dataset recording.

    python -m g1_office_vln_vla.runner --seed 100 --task route --policy modular --video out/demo.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from g1_office_vln_vla.perception.object_memory import ObjectMemory
from g1_office_vln_vla.perception.scan_mapper import PinholeCamera, ScanMapper
from g1_office_vln_vla.safety.cage import CageConfig, SafetyCage
from g1_office_vln_vla.safety.recovery import BackOff
from g1_office_vln_vla.sim.base import VLNEpisode, path_length, resample, wrap
from g1_office_vln_vla.visualization.render import AMBER, CYAN, GREEN, INK, MAP_PARTS, RED, Dashboard, render_bev, save_mp4
from g1_office_vln_vla.vla_policy.pixel_goal import PixelGoalRecorder, decision_to_label, parse_action, pixel_to_waypoint
from g1_office_vln_vla.vln_planner.modular import Decision, MapPlanner, ModularNavigator, RouteExpert, lookahead

DT = 0.25
HUMAN_M = 0.55                                          # centre-to-centre distance to a person that counts as too close
Policy = Callable[[List[Dict]], str]                     # chat messages -> action text


def ndtw(path, reference, threshold: float = 3.0) -> float:
    """Normalised dynamic time warping, the standard VLN path-fidelity score."""
    a, b = resample(path, 0.3), resample(reference, 0.3)
    if len(a) < 1 or len(b) < 1:
        return 0.0
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    D = np.full((len(a) + 1, len(b) + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(len(a)):
        for j in range(len(b)):
            D[i + 1, j + 1] = d[i, j] + min(D[i, j + 1], D[i + 1, j], D[i, j])
    return float(np.exp(-D[-1, -1] / (len(b) * threshold)))


FIXES = ("path", "aside", "back_off")


def goal_distance(ep: VLNEpisode, xy) -> float:
    q = np.asarray(ep.goal_points)
    return float(np.hypot(q[:, 0] - xy[0], q[:, 1] - xy[1]).min()) if len(q) else np.inf


def run_episode(sim, ep: VLNEpisode, policy: str = "modular", vla: Optional[Policy] = None, max_steps: int = 400, perturb: float = 0.0, video: Optional[str] = None,
                record_dir: Optional[str] = None, ep_index: int = 0, beta: float = 0.0, use_cage: bool = True, seed: int = 0,
                success_m: float = 1.0, frame_every: int = 1, use_map: bool = True, loop_guard: bool = True,
                map_parts: Sequence[str] = MAP_PARTS, barrier: str = "hard", old_labels: bool = False, log_decisions: bool = True,
                fixes: Sequence[str] = ()) -> Dict:
    """policy: "modular" (zero-shot, v3), "follower" (the same, but it really follows the route in the text),
    "expert" (privileged teacher) or "vla".

    With policy="vla" and record_dir set this is DAgger: the model drives (the expert takes over with probability
    beta at each decision) and every visited state is labelled by the expert.
    perturb: chance per decision of a random turn while the teacher drives, so that recovery states are in the data too.
    map_parts, use_map: what the policy and the recorded samples see of the map; a LoRA must be trained on the same choice.
    barrier: "hard", "soft" or "none", see CageConfig. use_cage=False replaces the whole controller.
    log_decisions: with policy="vla" the result lists every decision: its step, the action, "path": False if the map had no path
    to the pixel (the robot then heads straight for it), and "held": how many steps the cage slowed or stopped it, by reason.
    fixes: any of FIXES, against robots that hover in one place (docs/loi_ket_tai_cho.md). None of them in the published numbers.
      path      no long way round to a pixel right in front, no straight line through obstacles when the map has no path (VLA only)
      aside     move away from an obstacle that blocks a turn, instead of standing still
      back_off  after 10 s in one place walk back and decide again (safety/recovery.py)
    """
    rng = np.random.default_rng([seed, ep_index])
    sim.need_rgb = bool(video or record_dir or policy == "vla")
    obs = sim.reset(ep)
    cam = PinholeCamera(obs.depth.shape, sim.hfov_deg, sim.camera_height, sim.camera_pitch, 0.08)
    mapper, memory, cage = ScanMapper(cam), ObjectMemory(), SafetyCage(CageConfig(barrier=barrier, step_aside="aside" in fixes), seed=seed)
    nav = ModularNavigator(mapper, memory, ep.instruction, ep.task, scan=policy != "vla" and not record_dir, follow_route=policy == "follower")
    expert = RouteExpert(sim.layout, ep.goal_points, box=ep.goal_box) if ep.task == "route" else None
    if record_dir or policy == "vla":
        rec = PixelGoalRecorder(record_dir or Path(video or "runs/vla").with_suffix(""), sim.scene_id, ep_index, cam)
    trail, frames = [tuple(obs.pose[:2])], []

    def policy_map(at, mirror: bool = False) -> np.ndarray:
        img = render_bev(mapper, memory, at, trail, mirror=mirror, parts=map_parts)
        return img if use_map else np.full_like(img, 112)

    board = Dashboard(f"{sim.scene_id} | {ep.task} | policy: {policy}", ep.instruction)
    decision, pixel, action, blocked = Decision("TURN", yaw=obs.pose[2]), None, "none", False
    col = human_viol = human_near = invalid = 0
    min_human = sim.human_distance()
    levels = {"OK": 0, "SLOWED": 0, "BACKUP": 0, "STOP": 0}
    min_clear, oracle, stopped, status = 9.0, goal_distance(ep, obs.pose) if ep.in_goal_room(*obs.pose[:2]) else np.inf, False, ""
    turn_steps, turns, forced, decisions = 0, [], 0, []
    every = 3 if policy == "vla" else 2
    no_way = False                                                            # looks at a pixel that the map has no way to
    recovery, backing = BackOff(DT) if "back_off" in fixes else None, False
    step = 0
    for step in range(max_steps):
        pose = obs.pose
        mapper.update(obs.depth, pose, obs.detections, step * DT)
        memory.update(obs.detections, obs.depth, cam, pose)
        retreat = recovery.update(pose) if recovery else None
        blocked |= backing and retreat is None                                # back again: the policy decides at once and is told
        backing = retreat is not None
        turning = decision.kind == "TURN" and decision.yaw is not None and abs(wrap(decision.yaw - pose[2])) > 0.10 and turn_steps < 9
        due = step % every == 0 and not ((policy == "vla" or decision.status == "PERTURB") and turning)
        if backing:
            decision, pixel, blocked, turn_steps = retreat, None, False, 0
        elif step == 0 or due or blocked:
            turn_steps = 0
            teacher = expert.decide(pose, mapper) if expert and (policy == "expert" or record_dir) else None
            if teacher is None and (policy != "vla" or record_dir):
                teacher = nav.decide(pose, "stuck" if blocked else "")
            if policy != "vla":
                decision = nav.decide(pose, "stuck" if blocked else "") if policy in ("modular", "follower") and expert and record_dir else teacher
            label = decision_to_label(teacher, pose, obs.depth, cam, old=old_labels) if record_dir else None
            if policy == "vla" or record_dir:
                flipped = policy_map(pose, True) if record_dir else None
                msgs = rec.prompt(step, obs.rgb, policy_map(pose), ep.instruction, path_length(trail), action, blocked or no_way, flipped)
                if record_dir and teacher.status != "WAIT_FOR_PERSON":
                    meta = dict(scene=sim.scene_id, task=ep.task, step=step, policy=policy)
                    if label.startswith("TURN"):                          # not shown to the model: is this label possible here?
                        meta["turn_blocked"] = not cage.turn_rate(mapper, pose, np.radians(parse_action(label)[1]), DT)[1]
                    rec.add(msgs, label, meta)
                if policy == "vla":
                    use_label = record_dir and rng.random() < beta
                    looping = loop_guard and (min(turns, default=0) < 0 < max(turns, default=0) or abs(sum(turns)) >= 360)
                    text = label if use_label else vla(msgs, "GOAL(") if looping else vla(msgs)
                    forced += bool(looping and not use_label)
                    parsed = parse_action(text)
                    if parsed is None:
                        invalid += 1
                        parsed = ("TURN", 30.0)
                    turns = turns + [parsed[1]] if parsed[0] == "TURN" else []     # turns since the last step forward
                    decision, pixel = _execute(parsed, pose, obs.depth, cam, mapper, "path" in fixes)
                    no_way = decision.status == "VLA_NO_PATH" and abs(wrap(decision.yaw - pose[2])) < 0.1
                    action = text.strip()[:24] if parse_action(text) else "invalid"
                    if log_decisions:
                        decisions.append(dict(step=step, action=action))
                        if decision.status == "VLA_NO_PATH":
                            decisions[-1]["path"] = False
                        if decision.kind == "GOAL":
                            decisions[-1]["path"] = decision.path != [tuple(pose[:2]), decision.waypoint]
                else:
                    action = label
                    if perturb and decision.kind == "GOAL" and rng.random() < perturb:
                        deg = float(rng.choice([-60, -30, 30, 60]))
                        decision = Decision("TURN", yaw=wrap(pose[2] + np.radians(deg)), status="PERTURB")
                        action = f"TURN_{'LEFT' if deg > 0 else 'RIGHT'}({abs(deg):.0f})"
            blocked = False
        if policy != "vla":
            pixel = _pixel_of(decision, pose, cam)
        status = decision.status or decision.kind
        rep = None
        if decision.kind == "STOP":
            stopped, u = True, (0.0, 0.0, 0.0)
        elif use_cage:
            u, rep = cage.command(mapper, pose, decision.waypoint if decision.kind == "GOAL" else None, decision.yaw, DT, decision.path)
            levels[rep.level] += 1
            blocked = rep.stuck and not backing
            if decisions and not backing and (rep.level != "OK" or rep.stuck):
                held = decisions[-1].setdefault("held", {})
                for why in [rep.reason] * (rep.level != "OK") + ["stuck"] * rep.stuck:
                    held[why] = held.get(why, 0) + 1
            turn_steps = 99 if rep.level == "STOP" else turn_steps + 1       # a turn that is not possible must not block new decisions
        else:
            u = _uncaged(pose, decision)
        if video and (step % frame_every == 0 or stopped):
            frames.append(_frame(sim, board, obs, mapper, memory, trail, decision, pixel, step, status, rep, col, ep, action if policy == "vla" else ""))
        if stopped:
            if record_dir and teacher.status == "GOAL_REACHED":            # STOP is rare: add a few more views of the goal
                for k, wz in enumerate((0.8, -1.5, 0.9)):
                    sim.step((0.0, 0.0, wz), DT)
                    o = sim.observe()
                    mapper.update(o.depth, o.pose, o.detections, (step + k + 1) * DT)
                    rec.add(rec.prompt(step + k + 1, o.rgb, policy_map(o.pose), ep.instruction, path_length(trail), action, False, policy_map(o.pose, True)),
                            "STOP()", dict(scene=sim.scene_id, task=ep.task, step=step + k + 1, policy=policy))
            break
        hit = sim.step(u, DT)
        if hit:
            col += 1
            if not any(np.hypot(h[0] - pose[0], h[1] - pose[1]) < 0.8 for h in mapper.humans):      # people walk on: leave no obstacle behind
                mapper.mark_blocked(pose, u)
        human = sim.human_distance()
        min_human = min(min_human, human)
        human_near += human < HUMAN_M                                       # whoever closed the gap
        human_viol += human < HUMAN_M and max(abs(u[0]), abs(u[1])) > 0.05      # only while the robot itself moves
        obs = sim.observe()
        trail.append(tuple(obs.pose[:2]))
        min_clear = min(min_clear, sim.clearance())
        if ep.in_goal_room(*obs.pose[:2]):
            oracle = min(oracle, goal_distance(ep, obs.pose))
    walked, ne = path_length(trail), goal_distance(ep, obs.pose)
    m = dict(scene=sim.scene_id, episode=ep_index, task=ep.task, policy=policy, instruction=ep.instruction, steps=step + 1, stopped=stopped, status=status,
             path_m=round(walked, 2), collisions=col, human_violations=int(human_viol), human_near_steps=int(human_near),
             min_human_m=round(float(min_human), 3), min_clearance_m=round(float(min_clear), 3),
             coverage=round(coverage(sim, mapper), 4), cage=levels, invalid_actions=invalid, loop_breaks=forced, reobservations=nav.reobservations,
             end_pose=[round(float(v), 2) for v in obs.pose], trail=[[round(float(v), 2) for v in p] for p in trail[::4]])      # one point per second
    if decisions:
        m["decisions"] = decisions
    if recovery:
        m["back_offs"] = recovery.times
    if ep.goal_points:
        ok = stopped and ne <= success_m and ep.in_goal_room(*obs.pose[:2])
        m.update(goal=ep.goal_label, ne_m=round(ne, 2), sr=float(ok), sr3=float(stopped and ne <= 3.0), osr=float(oracle <= success_m),
                 spl=round(float(ok) * ep.shortest_m / max(walked, ep.shortest_m, 1e-6), 4), ndtw=round(ndtw(trail, ep.reference_path), 4))
    if record_dir:
        m["samples"], m["jsonl"] = len(rec.samples), str(rec.save())
    if video:
        frames += [frames[-1]] * 8
        m["video"] = str(save_mp4(frames, video))
    return m


def _execute(parsed, pose, depth, cam, mapper, short_way: bool = False):
    """Policy action -> controller goal. The straight line to a pixel goal is replaced by a path on the online map."""
    if parsed[0] == "STOP":
        return Decision("STOP", status="VLA_STOP"), None
    if parsed[0] == "TURN":
        return Decision("TURN", yaw=wrap(pose[2] + np.radians(parsed[1])), status="VLA_TURN"), None
    px = int(parsed[1] / 1000 * cam.w), int(parsed[2] / 1000 * cam.h)
    wp = pixel_to_waypoint(parsed[1], parsed[2], pose, depth, cam)
    planner = MapPlanner(mapper)
    if short_way:
        path = _short_way(planner, pose, wp)
        if not path:                                    # nothing on the map is nearer to the pixel than the robot: look at it
            return Decision("TURN", yaw=float(np.arctan2(wp[1] - pose[1], wp[0] - pose[0])), status="VLA_NO_PATH"), px
        return Decision("GOAL", lookahead(mapper, pose, path) if len(path) > 2 else path[-1], path=path, status="VLA_GOAL"), px
    path = []
    for clear_m in (0.36, 0.31, 0.27):                  # map noise can close a narrow door for a moment; the cage still checks the body
        g = planner.graph(pose, clear_m)
        path = planner.path(g, wp, 16) if g is not None else []
        if len(path) > 2:
            break
    near = lookahead(mapper, pose, path) if len(path) > 2 else wp
    return Decision("GOAL", near, path=path or [tuple(pose[:2]), wp], status="VLA_GOAL"), px


def _short_way(planner, pose, wp) -> list:
    """Path to the pixel, or to the nearest place that can be reached if that is nearer than the robot.

    A wide path is preferred, unless it is a long way round: the place next to a pixel 0.3 m ahead can lie on the other side of
    a table, and the robot then turned back and forth between the two ways."""
    for radius in (16, 100):                            # 0.8 m around the pixel, then anywhere
        ways = []
        for clear_m in (0.36, 0.31, 0.27):
            g = planner.graph(pose, clear_m)
            path = planner.path(g, wp, radius) if g is not None else []
            if len(path) > 2 and (radius == 16 or np.hypot(path[-1][0] - wp[0], path[-1][1] - wp[1]) < np.hypot(pose[0] - wp[0], pose[1] - wp[1]) - 0.3):
                ways.append(path)
        if ways:
            limit = 1.5 * min(path_length(p) for p in ways) + 0.5
            return next(p for p in ways if path_length(p) <= limit)
        if radius == 16 and np.hypot(pose[0] - wp[0], pose[1] - wp[1]) < 1.0 and planner.mapper.line_of_sight(tuple(pose[:2]), wp):
            return [tuple(pose[:2]), wp]                # a last small step
    return []


def _pixel_of(decision, pose, cam):
    if decision.kind != "GOAL":
        return None
    u, v, d = cam.project(*decision.waypoint, 0.0, pose)
    return (int(u), int(v)) if d > 0.2 and 0 <= u < cam.w and 0 <= v < cam.h else None


def _uncaged(pose, d):
    """Plain proportional controller, used only for the ablation without the safety cage."""
    yaw = np.arctan2(d.waypoint[1] - pose[1], d.waypoint[0] - pose[0]) if d.kind == "GOAL" else d.yaw
    e = wrap(yaw - pose[2])
    return (0.5 if d.kind == "GOAL" and abs(e) < 0.6 else 0.0), 0.0, float(np.clip(1.6 * e, -0.9, 0.9))


def coverage(sim, mapper) -> float:
    """Share of the reachable floor that the robot has mapped as free."""
    if getattr(sim.layout, "floor", None) is None:
        return 0.0
    rc = np.argwhere(sim.layout.floor[::2, ::2]) * 2
    n = 0
    grid = mapper.get_discrete_map()
    x, y = sim.layout.to_xy(rc[:, 0], rc[:, 1])
    r, c = mapper._rc(x, y)
    n = (grid[r, c] == 1).sum()
    return float(n) / max(1, len(rc))


def _frame(sim, board, obs, mapper, memory, trail, d, pixel, step, status, rep, col, ep, action):
    ov = dict(trail=trail, plan=d.path[::3] + d.path[-1:], waypoint=d.waypoint, target=d.target_xy)
    lv = rep.level if rep else "STOP"
    rows = [("time", f"{step * DT:5.1f} s   walked {path_length(trail):.1f} m", INK), ("decision", status + (f"  {action}" if action else ""), AMBER),
            ("safety", f"{lv}  clearance {rep.clearance_m + 0.05:.2f} m" if rep else "-", {"OK": GREEN, "SLOWED": AMBER}.get(lv, RED)),
            ("human", f"{rep.human_m:.1f} m" if rep and rep.human_m < 50 else "not in view", INK),
            ("mapped", f"{coverage(sim, mapper):.0%} of floor" if getattr(sim.layout, 'floor', None) is not None else f"{mapper.explored_area_m2():.0f} m2", CYAN),
            ("contacts", col, GREEN if col == 0 else RED)]
    return board.frame(sim.render_chase(ov), sim.render_top(ov), obs.rgb, render_bev(mapper, memory, obs.pose, trail, 360, plan=d.path, waypoint=d.waypoint),
                       obs.detections, pixel, dict(rows=rows))


def summarize(rows: List[Dict]) -> Dict:
    """Mean metrics over episodes. CR is the share of episodes with at least one contact."""
    out = dict(episodes=len(rows))
    for k in ("sr", "sr3", "osr", "spl", "ndtw", "ne_m", "coverage", "path_m", "steps"):
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = round(float(np.mean(v)), 4)
    out["cr"] = round(float(np.mean([r["collisions"] > 0 for r in rows])), 4)
    out["human_violation_rate"] = round(float(np.mean([r["human_violations"] > 0 for r in rows])), 4)
    if all("human_near_steps" in r for r in rows):                                     # older result files lack it
        out["human_near_rate"] = round(float(np.mean([r["human_near_steps"] > 0 for r in rows])), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--task", default="route", choices=["route", "object", "explore"])
    ap.add_argument("--policy", default="modular", choices=["modular", "follower", "expert"])
    ap.add_argument("--office-version", type=int, choices=[1, 2], default=1)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--people", type=int, default=1)
    ap.add_argument("--video")
    ap.add_argument("--record")
    a = ap.parse_args()
    from g1_office_vln_vla.sim.mujoco_office import MujocoOfficeSim
    from g1_office_vln_vla.sim.office_layout import make_episode
    sim = MujocoOfficeSim(a.seed, a.people, render_overview=bool(a.video), version=a.office_version)
    ep = make_episode(sim.layout, a.task, np.random.default_rng(a.seed))
    print(json.dumps(run_episode(sim, ep, a.policy, max_steps=a.steps, video=a.video, record_dir=a.record), indent=2))
    sim.close()


if __name__ == "__main__":
    main()

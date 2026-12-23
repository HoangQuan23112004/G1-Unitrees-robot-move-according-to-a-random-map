"""Where did the robot stop when it failed, and what was the first wrong choice? Works on saved metrics, runs no simulation.

    python -m g1_office_vln_vla.failures runs/x/metrics_mujoco_test_vla.json

Only for the offices of version 2 (one episode per office), whose instruction names a direction in the hallway, a side and the
number of a door. The offices are drawn again from their seeds; the trail of the robot comes from the metrics (one point per second).
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from g1_office_vln_vla.rollout import SPLITS
from g1_office_vln_vla.sim.office_layout import OfficeLayout, generate_office, make_episode

PLACES = ("goal room", "same object in a wrong room", "wrong room, elsewhere", "hallway")
ERRORS = ("wrong way along the hallway", "wrong side of the hallway", "right way and side, wrong door", "entered no room", "entered the goal room first")


def rooms_entered(lay: OfficeLayout, trail: np.ndarray, stay: int = 2) -> List[int]:
    """Rooms in the order they were entered, the start included. A room counts after `stay` points in a row: looking through a door does not."""
    ids, out = [lay.room_at(*p) for p in trail], []
    for i in range(len(ids)):
        if ids[i] >= 0 and ids[i:i + stay] == [ids[i]] * min(stay, len(ids) - i) and (not out or out[-1] != ids[i]):
            out.append(ids[i])
    return out


def classify(lay: OfficeLayout, goal_label: str, goal_room: int, trail: np.ndarray, near_m: float = 1.0) -> Dict[str, str]:
    """Place of the end of the trail and the first choice that differs from the route."""
    end = trail[-1]
    room = lay.room_at(*end)
    beside = any(i.label == goal_label and i.room == room and np.min(np.hypot(*(np.array(i.outline()) - end).T)) <= near_m for i in lay.items)
    place = PLACES[0] if room == goal_room else PLACES[3] if room <= 0 else PLACES[1] if beside else PLACES[2]
    seen = rooms_entered(lay, trail)
    start, first = seen[0], next((r for r in seen[1:] if r not in (0, seen[0])), None)
    if first is None:
        return dict(place=place, error=ERRORS[3])
    if first == goal_room:
        return dict(place=place, error=ERRORS[4])
    x0 = lay.rooms[start].door[0] if start else trail[0][0]
    want, got = lay.rooms[goal_room].door[0] - x0, lay.rooms[first].door[0] - x0
    way = lambda d: 0 if abs(d) <= 1.0 else np.sign(d)                      # 0: straight across, as in describe_route
    wrong_side = lay.rooms[first].side != lay.rooms[goal_room].side
    return dict(place=place, error=ERRORS[0] if way(want) != way(got) else ERRORS[1] if wrong_side else ERRORS[2])


def analyse(rows: List[Dict]) -> List[Dict]:
    """One record per failed episode."""
    out = []
    for r in rows:
        version, seed = r["scene"].split("_")
        assert version == "office2", "only offices of version 2 have an unambiguous route"
        if r["sr"]:
            continue
        first = next(s for s in SPLITS.values() if int(seed) in s)[0]
        lay = generate_office(int(seed), version=2)
        ep = make_episode(lay, "route", np.random.default_rng([int(seed) - first, 0]))
        assert r.get("wording", "full") != "full" or ep.instruction == r["instruction"], r["scene"]
        trail = np.array(r["trail"] + [r["end_pose"][:2]])
        out.append(dict(scene=r["scene"], ended_by="own stop" if r["stopped"] else "time limit", ne_m=r["ne_m"],
                        **classify(lay, ep.goal_label, lay.room_at(*np.mean([ep.goal_box[:2], ep.goal_box[2:]], 0)), trail)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metrics", nargs="+")
    for f in ap.parse_args().metrics:
        rows = json.loads(Path(f).read_text(encoding="utf-8"))["episodes"]
        for w in sorted({r.get("wording", "full") for r in rows}):
            part = [r for r in rows if r.get("wording", "full") == w]
            bad = analyse(part)
            print(f"{f} [{w}]: {len(bad)} of {len(part)} failed")
            for key, names in (("place", PLACES), ("error", ERRORS), ("ended_by", ("own stop", "time limit"))):
                count = collections.Counter(b[key] for b in bad)
                print(f"  {key}: " + ", ".join(f"{n} {count[n]}" for n in names))


if __name__ == "__main__":
    main()

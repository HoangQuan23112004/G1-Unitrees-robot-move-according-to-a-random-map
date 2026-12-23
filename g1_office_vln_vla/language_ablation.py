"""Does the score need the route instruction? Same buildings, starts, goals and detector noise; only the text changes.

  full        the original instruction
  label_only  "Go to the <target>."  (no route, room, door or turn)
  lr_swapped  left and right exchanged in the original instruction

A benchmark that measures instruction following must lose success under label_only and lr_swapped, and so must a policy that
follows the route. Reported besides all offices, because these groups were fixed before the VLA was measured:
  unique / repeated   the goal is the only object of its kind in the building, or not (only version 1 has unique goals)
  changed             offices whose text contains left or right, so that lr_swapped is a different instruction

An interrupted run continues where it stopped when the same command is started again.

    python -m g1_office_vln_vla.language_ablation --split val --policy modular --n 100
    python -m g1_office_vln_vla.language_ablation --split test --seed-offset 1000 --n 200 --policy vla --workers 16   # needs vla_policy.serve
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

from g1_office_vln_vla import rollout
from g1_office_vln_vla.sim.base import VLNEpisode
from g1_office_vln_vla.vla_policy.pixel_goal import mirror_text

WORDINGS = ("full", "label_only", "lr_swapped")


def reword(ep: VLNEpisode, wording: str) -> VLNEpisode:
    """The same episode with another instruction."""
    if wording == "full" or not ep.goal_label:
        return ep
    text = {"label_only": f"Go to the {ep.goal_label}.", "lr_swapped": mirror_text(ep.instruction)}[wording]
    return dataclasses.replace(ep, instruction=text)


def compare(rows: List[Dict], key: str = "sr", keep=lambda full, swapped: True) -> Dict[str, Dict]:
    """Share of episodes with rows[key] > 0 per wording, and the exact McNemar test against the original instruction.

    Only scenes that finished under every wording are used, so that the comparison stays paired. `keep` selects offices by
    their episodes under the original and the swapped text."""
    from scipy.stats import binomtest
    by = {w: {(r["scene"], r["episode"] % 100): r for r in rows if r["wording"] == w} for w in WORDINGS}
    scenes = [s for s in sorted(set.intersection(*(set(v) for v in by.values()))) if keep(by["full"][s], by["lr_swapped"][s])]
    ok = {w: np.array([by[w][s][key] > 0 for s in scenes], bool) for w in WORDINGS}
    out = {}
    for w in WORDINGS:
        lost, won = int((ok["full"] & ~ok[w]).sum()), int((~ok["full"] & ok[w]).sum())
        out[w] = dict(n=len(scenes), rate=round(float(ok[w].mean()), 4) if scenes else float("nan"), lost=lost, won=won,
                      p=round(float(binomtest(lost, lost + won).pvalue), 5) if lost + won else 1.0)
    return out


GROUPS = {"all": lambda f, s: True, "unique": lambda f, s: f["same_kind"] == 1, "repeated": lambda f, s: f["same_kind"] > 1,
          "changed": lambda f, s: f["instruction"] != s["instruction"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val", help="val while the benchmark or the policy is still being changed")
    ap.add_argument("--policy", choices=["modular", "follower", "vla"], default="modular")
    ap.add_argument("--seed-offset", type=int, default=0, help="test offices 0-44 were used in the paper; take fresh ones for new claims")
    ap.add_argument("--office-version", type=int, choices=[1, 2], default=1)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument("--out", default="runs/language_ablation")
    a = ap.parse_args()
    try:
        seeds = rollout.office_seeds(a.split, a.seed_offset, a.n)
    except ValueError as e:
        ap.error(str(e))
    base = rollout.defaults(split=a.split, policy=a.policy, url=a.url, workers=a.workers, out=a.out, per_scene=1, episodes=a.n, seed_offset=a.seed_offset,
                            office_version=a.office_version)
    # ep_offset keeps the image files of the three wordings apart; it does not change the episode
    jobs = [dict(base, scene=s, seed=a.seed_offset + i, tasks=["route"], videos=0, wording=w, ep_offset=100 * k)
            for i, s in enumerate(seeds) for k, w in enumerate(WORDINGS)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"language_{a.split}_{a.policy}_v{a.office_version}"
    rows, failed = rollout.run_jobs(jobs, a.workers, out / f"{name}.jsonl")
    if not rows:
        sys.exit("every scene failed")
    result = {g: {k: compare(rows, k, keep) for k in ("sr", "osr")} for g, keep in GROUPS.items()}
    for g, tables in result.items():
        for k, table in tables.items():
            for w, t in table.items():
                if t["n"]:
                    print(f"{g:8s} {k.upper():3s} {w:11s} {100 * t['rate']:5.1f}%  n={t['n']}  lost/won against full: {t['lost']}/{t['won']}  McNemar p = {t['p']:.4f}")
    text = json.dumps(dict(args=base, summary=result, failed=failed, episodes=rows), indent=1)
    (out / f"{name}.json").write_text(text, encoding="utf-8")
    sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()

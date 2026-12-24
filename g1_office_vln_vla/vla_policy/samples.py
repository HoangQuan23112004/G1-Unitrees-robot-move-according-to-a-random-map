"""Reading recorded samples. Needs no GPU library, so it can be tested everywhere."""

from __future__ import annotations

import glob
import json
import random
from typing import Dict, List, Optional, Sequence, Tuple


def read(patterns: Sequence[str]) -> List[Dict]:
    files = sorted({f for p in patterns for f in glob.glob(p)})
    return [json.loads(line) for f in files for line in open(f, encoding="utf-8") if line.strip()]


def read_matched(data: Sequence[str], match: Optional[Sequence[str]] = None) -> Tuple[List[Dict], List[Dict]]:
    """Samples of all patterns in `data` and, per pattern, how many there were and how many are used.

    `match` names one other data set per pattern. Each part is then cut at random to the size of the smaller of the two, so
    that two models that are compared choose from equally many samples. The cut does not depend on the training seed."""
    if not match:
        samples = read(data)
        return samples, [dict(data=list(data), found=len(samples), used=len(samples))]
    if len(match) != len(data):
        raise ValueError(f"--match needs one data set for each of the {len(data)} in --data, not {len(match)}")
    out, parts = [], []
    for mine, other in zip(data, match):
        samples, n = read([mine]), len(read([other]))
        if not samples or not n:
            raise ValueError(f"no samples in {mine if not samples else other}")
        keep = sorted(random.Random(0).sample(range(len(samples)), min(n, len(samples))))
        out += [samples[i] for i in keep]
        blocked = [s["meta"]["turn_blocked"] for s in out[-len(keep):] if "turn_blocked" in s.get("meta", {})]
        parts.append(dict(data=mine, found=len(samples), used=len(keep), matched_to=other, found_there=n, turns=len(blocked), turns_that_are_blocked=sum(blocked)))
    return out, parts

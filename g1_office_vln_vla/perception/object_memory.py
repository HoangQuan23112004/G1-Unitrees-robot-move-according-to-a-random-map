"""Persistent object memory with multi-view label fusion, and functional relevance between objects.

SAFARI (arXiv 2612.18237) shows two effects that matter here: far detections must be re-checked from close by,
and what a place is USED for tells whether the target is worth searching there. SAFARI asks a VLM for the second
part; here a small hand-written table does it, so the module runs without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

XY = Tuple[float, float]

FUNCTIONS: Dict[str, Tuple[str, ...]] = {
    "cooking": ("kitchen counter", "refrigerator", "microwave", "coffee machine", "sink", "oven"),
    "working": ("desk", "monitor", "office chair", "keyboard", "laptop"),
    "meeting": ("meeting table", "whiteboard"),
    "relaxing": ("sofa", "coffee table", "television", "armchair"),
    "storage": ("printer", "cabinet", "bookshelf", "shelf"),
}
ROOM_FUNCTION = {"pantry": "cooking", "kitchen": "cooking", "workspace": "working", "manager office": "working", "meeting room": "meeting",
                 "lounge": "relaxing", "living room": "relaxing", "print room": "storage"}
_SOFT = {"bookshelf": {"working": .5}, "television": {"meeting": .3}, "printer": {"working": .4}, "monitor": {"meeting": .3}}


def function_of(label: str) -> Optional[str]:
    return next((f for f, objs in FUNCTIONS.items() if label in objs), None)


def relevance(target: str, function: str) -> float:
    """How likely `target` is found where objects of `function` stand (0..1)."""
    if function_of(target) == function:
        return 1.0
    return _SOFT.get(target, {}).get(function, 0.0)


@dataclass
class ObjectInstance:
    oid: int
    xy: XY
    z: float
    votes: Dict[str, float] = field(default_factory=dict)
    views: int = 0
    best_dist: float = 99.0
    inspected: bool = False                 # already re-observed from close by

    @property
    def label(self) -> str:
        return max(self.votes, key=self.votes.get)

    def share(self, label: str) -> float:
        return self.votes.get(label, 0.0) / max(1e-6, sum(self.votes.values()))

    def verified(self, label: str) -> bool:
        """Trusted only after agreeing views, at least one of them close enough to be reliable."""
        return self.label == label and self.share(label) > 0.6 and self.views >= 3 and (self.best_dist < 2.8 or self.votes[label] > 4.0)


class ObjectMemory:
    def __init__(self, merge_m: float = 0.55) -> None:
        self.merge_m = merge_m
        self.items: List[ObjectInstance] = []

    def update(self, detections, depth: np.ndarray, camera, pose: Sequence[float]) -> None:
        for d in detections:
            if d.label == "person" or "glass" in d.label:
                continue
            x1, y1, x2, y2 = d.bbox
            if d.mask is not None:
                vals = depth[d.mask]
            else:
                qx, qy = max(1, (x2 - x1) // 4), max(1, (y2 - y1) // 4)
                vals = depth[y1 + qy:y2 - qy + 1, x1 + qx:x2 - qx + 1].ravel()
            vals = vals[np.isfinite(vals) & (vals > 0.2)]
            if len(vals) < 8:
                continue
            dist = float(np.percentile(vals, 25))
            if dist > 7.0:
                continue
            x, y, z = (float(v) for v in camera.unproject((x1 + x2) / 2, (y1 + y2) / 2, dist, pose))
            gate = self.merge_m + 0.08 * dist
            near = [(np.hypot(i.xy[0] - x, i.xy[1] - y) + (0.0 if i.label == d.label else 0.25), i) for i in self.items if abs(i.z - z) < 0.6]
            best = min(near, key=lambda t: t[0], default=(9e9, None))
            if best[0] < gate:
                it = best[1]
            else:
                it = ObjectInstance(len(self.items), (x, y), z)
                self.items.append(it)
            weight = d.conf * float(np.clip(2.5 / dist, 0.15, 1.5))
            total = sum(it.votes.values())
            k = weight / (weight + min(total, 3.0))
            it.xy = (it.xy[0] + k * (x - it.xy[0]), it.xy[1] + k * (y - it.xy[1]))
            it.votes[d.label] = it.votes.get(d.label, 0.0) + weight
            it.views += 1
            it.best_dist = min(it.best_dist, dist)

    def find(self, label: str) -> List[ObjectInstance]:
        return [i for i in self.items if i.votes.get(label, 0.0) > 0.0]

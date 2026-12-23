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
        """Assign the detections of one image to remembered objects, best match first. Two boxes in one image are two
        objects, so each object takes at most one of them: a microwave must not be merged into the counter it stands on."""
        seen = [s for s in (self._locate(d, depth, camera, pose) for d in detections if d.label != "person" and "glass" not in d.label) if s]
        pairs = []
        for k, (d, dist, (x, y, z)) in enumerate(seen):
            for it in self.items:
                cost = np.hypot(it.xy[0] - x, it.xy[1] - y) + (0.0 if it.label == d.label else 0.25)
                if abs(it.z - z) < 0.6 and cost < self.merge_m + 0.08 * dist:
                    pairs.append((cost, k, it))
        match, taken = {}, set()
        for _, k, it in sorted(pairs, key=lambda t: t[:2]):
            if k not in match and it.oid not in taken:
                match[k] = it
                taken.add(it.oid)
        for k, (d, dist, (x, y, z)) in enumerate(seen):
            it = match.get(k)
            if it is None:
                it = ObjectInstance(len(self.items), (x, y), z)
                self.items.append(it)
            weight = d.conf * float(np.clip(2.5 / dist, 0.15, 1.5))
            share = weight / (weight + min(sum(it.votes.values()), 3.0))
            it.xy = (it.xy[0] + share * (x - it.xy[0]), it.xy[1] + share * (y - it.xy[1]))
            it.votes[d.label] = it.votes.get(d.label, 0.0) + weight
            it.views += 1
            it.best_dist = min(it.best_dist, dist)

    @staticmethod
    def _locate(d, depth, camera, pose):
        """(detection, distance, world position), or None if the depth image cannot place it."""
        x1, y1, x2, y2 = d.bbox
        if d.mask is not None:
            vals = depth[d.mask]
        else:
            qx, qy = max(1, (x2 - x1) // 4), max(1, (y2 - y1) // 4)
            vals = depth[y1 + qy:y2 - qy + 1, x1 + qx:x2 - qx + 1].ravel()
        vals = vals[np.isfinite(vals) & (vals > 0.2)]
        if len(vals) < 8:
            return None
        dist = float(np.percentile(vals, 25))
        if dist > 7.0:
            return None
        return d, dist, tuple(float(v) for v in camera.unproject((x1 + x2) / 2, (y1 + y2) / 2, dist, pose))

    def find(self, label: str) -> List[ObjectInstance]:
        return [i for i in self.items if i.votes.get(label, 0.0) > 0.0]

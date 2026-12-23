"""YOLO-World open-vocabulary detector for the Habitat back end (needs ultralytics and a GPU)."""

from __future__ import annotations

from typing import List

import numpy as np

from g1_office_vln_vla.sim.base import Detection

VOCAB = ("sofa", "armchair", "office chair", "table", "desk", "refrigerator", "kitchen counter", "television", "monitor", "plant", "lamp",
         "trash can", "bicycle", "cabinet", "bookshelf", "coffee machine", "microwave", "printer", "whiteboard", "glass door", "glass wall", "person")


class YoloWorldDetector:
    def __init__(self, weights: str = "yolov8s-worldv2.pt", conf: float = 0.25) -> None:
        from ultralytics import YOLOWorld
        self.model, self.conf = YOLOWorld(weights), conf
        self.model.set_classes(list(VOCAB))

    def __call__(self, rgb: np.ndarray, semantic=None, sim=None) -> List[Detection]:
        r = self.model.predict(rgb[..., ::-1], conf=self.conf, verbose=False)[0]        # ultralytics expects BGR arrays
        out = [Detection(VOCAB[int(b.cls[0])], float(b.conf[0]), tuple(int(v) for v in b.xyxy[0].tolist())) for b in r.boxes]
        if sim is not None:                                               # the mannequin is no real person: keep it visible to safety
            out = [d for d in out if d.label != "person"] + [d for d in sim._oracle(semantic, only_people=True)]
        return out

"""Writes the reference prompt and map image. Run it only together with a retrained LoRA:  python -m g1_office_vln_vla.tests.make_golden

OpenCV 5 draws the object names with another font than OpenCV 4, so there is one set of images for each. The published LoRA
was trained and evaluated on Colab with OpenCV 4: run the VLA only there."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from g1_office_vln_vla.perception.object_memory import ObjectMemory
from g1_office_vln_vla.perception.scan_mapper import PinholeCamera, ScanMapper
from g1_office_vln_vla.sim.base import Detection
from g1_office_vln_vla.vla_policy.pixel_goal import build_messages
from g1_office_vln_vla.visualization.render import render_bev

GOLDEN = Path(__file__).with_name("golden")
CV = "cv" + cv2.__version__.split(".")[0]


def made_up_scene():
    """(mapper, memory, pose, trail) with walls, glass, a person, an object and a path."""
    cam = PinholeCamera((240, 320), 87.0, 1.22, np.radians(15), 0.08)
    mapper, memory = ScanMapper(cam), ObjectMemory()
    v, u = np.mgrid[0:cam.h, 0:cam.w]
    floor = cam.height / np.maximum(1e-6, np.sin(cam.pitch) + np.cos(cam.pitch) * (v + 0.5 - cam.h / 2) / cam.f)
    depth = np.where(floor > 6, np.inf, floor).astype(np.float32)
    depth[60:150, 200:260] = 2.4
    seen = [Detection("microwave", 0.9, (205, 70, 250, 120)), Detection("person", 0.9, (60, 60, 90, 180))]
    trail = [(0.1 * k, 0.02 * k) for k in range(6)]
    for k, (x, y) in enumerate(trail):
        pose = (x, y, 0.1 * k)
        mapper.update(depth, pose, seen, 0.25 * k)
        memory.update(seen, depth, cam, pose)
    mapper.glass[mapper.world_to_grid(1.5, -1.0)[0], :][240:270] = 1.0
    mapper._cache = None
    return mapper, memory, pose, trail


def policy_inputs():
    """(map image, mirrored map image, prompt) of the made-up scene."""
    mapper, memory, pose, trail = made_up_scene()
    prompt = build_messages(["a.jpg", "b.jpg", "map.png"], "Turn left, and stop next to the microwave.", 3.4, "GOAL(500,700)", True)
    return render_bev(mapper, memory, pose, trail), render_bev(mapper, memory, pose, trail, mirror=True), prompt


def main() -> None:
    GOLDEN.mkdir(exist_ok=True)
    bev, flipped, prompt = policy_inputs()
    cv2.imwrite(str(GOLDEN / f"bev_{CV}.png"), bev[..., ::-1])
    cv2.imwrite(str(GOLDEN / f"bev_flip_{CV}.png"), flipped[..., ::-1])
    (GOLDEN / "prompt.json").write_text(json.dumps(prompt, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

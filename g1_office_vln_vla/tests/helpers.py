"""Synthetic depth camera shared by the tests."""

from __future__ import annotations

import numpy as np

from g1_office_vln_vla.perception.scan_mapper import PinholeCamera

CAM = PinholeCamera((240, 320), 87.0, 1.22, np.radians(15), 0.08)


def box_depth(pose, boxes, cam=CAM):
    """Depth image of a floor plus axis-aligned boxes (x0, y0, x1, y1, z1), by ray casting."""
    v, u = np.mgrid[0:cam.h, 0:cam.w]
    o = np.stack(cam.unproject(u, v, np.zeros(u.shape), pose), -1)
    d = np.stack(cam.unproject(u, v, np.ones(u.shape), pose), -1) - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < -1e-6, -o[..., 2] / d[..., 2], np.inf)
        for x0, y0, x1, y1, z1 in boxes:
            a = (np.array([x0, y0, 0.0]) - o) / d
            b = (np.array([x1, y1, z1]) - o) / d
            lo, hi = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            t = np.where((lo < hi) & (lo > 0), np.minimum(t, lo), t)
    t[t > 8] = np.inf
    return t.astype(np.float32)

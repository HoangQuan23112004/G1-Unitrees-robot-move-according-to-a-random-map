"""Exports each G1 link as one light GLB so that any mesh-based simulator can draw the robot."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import mujoco
import numpy as np
import trimesh

from g1_office_vln_vla.embodiment.g1_body import find_g1_xml


def _colored(mesh: trimesh.Trimesh, rgba) -> trimesh.Trimesh:
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[int(255 * c) for c in rgba[:3]] + [255], metallicFactor=0.1, roughnessFactor=0.7))
    return mesh


def _cluster(mesh: trimesh.Trimesh, cell: float) -> trimesh.Trimesh:
    """Vertex-clustering simplification (no extra dependency, works on Python 3.9)."""
    key = np.round(mesh.vertices / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    v = np.stack([np.bincount(inv, mesh.vertices[:, k], n) for k in range(3)], 1) / np.bincount(inv, minlength=n)[:, None]
    f = inv[mesh.faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, keep = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return trimesh.Trimesh(v, f[np.sort(keep)], process=False)


def export_g1_links(out_dir, max_faces: int = 2500) -> Dict[str, Path]:
    """link name -> GLB path, vertices in the MuJoCo body frame. Cached on disk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(find_g1_xml()))
    files: Dict[str, Path] = {}
    for b in range(1, m.nbody):
        name = m.body(b).name
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1]
        if not geoms:
            continue
        path = out / f"{name}.glb"
        files[name] = path
        if path.exists():
            continue
        scene = trimesh.Scene()
        for g in geoms:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
            f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            mesh = trimesh.Trimesh(v @ R.reshape(3, 3).T + m.geom_pos[g], f, process=True)
            cell = 0.003
            while len(mesh.faces) > max_faces:
                mesh, cell = _cluster(mesh, cell), cell * 1.35
            scene.add_geometry(_colored(mesh, m.geom_rgba[g]))
        scene.export(path)
    return files


def export_person(path) -> Path:
    """A plain mannequin (z up, facing +x) used as a bystander."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        s = trimesh.Scene()
        T = trimesh.transformations.translation_matrix
        for y in (-.09, .09):
            s.add_geometry(_colored(trimesh.creation.capsule(.7, .075, transform=T([0, y, .08])), (.15, .16, .2)))
            s.add_geometry(_colored(trimesh.creation.capsule(.5, .05, transform=T([0, 2.5 * y, .85])), (.85, .55, .15)))
        s.add_geometry(_colored(trimesh.creation.capsule(.44, .17, transform=T([0, 0, .9])), (.85, .55, .15)))
        s.add_geometry(_colored(trimesh.creation.icosphere(2, .12).apply_transform(T([0, 0, 1.6])), (.85, .66, .54)))
        s.export(path)
    return path

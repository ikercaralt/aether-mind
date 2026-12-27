"""Exact ISO 53 Involute Gear, Box, 2-Manifold check, Mirtich (1996) volume/mass/CoG & Binary STL."""

from __future__ import annotations
import struct
from typing import Tuple
import numpy as np


def make_box(dx: float, dy: float, dz: float) -> Tuple[np.ndarray, np.ndarray]:
    x, y, z = dx * 0.5, dy * 0.5, dz * 0.5
    v = np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]], dtype=np.float64)
    f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], dtype=np.int32)
    return v, f


def make_involute_gear(module: float = 0.003, num_teeth: int = 20, face_width: float = 0.012, pressure_deg: float = 20.0, bore_r: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    alpha = np.radians(pressure_deg)
    rp = 0.5 * module * num_teeth
    rb = rp * np.cos(alpha)
    ra = rp + module
    rf = max(rp - 1.25 * module, 0.1 * module)
    bore_r = min(bore_r, 0.6 * rf) if bore_r > 0.0 else 0.0
    pitch_a = 2.0 * np.pi / num_teeth
    half_t = np.pi / (2.0 * num_teeth)
    inv_a = np.tan(alpha) - alpha

    r_flank = np.linspace(max(rb, rf), ra, 7)
    phi = np.arccos(np.clip(rb / r_flank, 0.0, 1.0))
    th_f = half_t + inv_a - (np.tan(phi) - phi)
    th_f[-1] = max(th_f[-1], 0.001 * pitch_a)

    th_one: list[float] = []
    r_one: list[float] = []
    for th in np.linspace(-pitch_a * 0.5, -th_f[0], 3, endpoint=False):
        th_one.append(float(th)); r_one.append(rf)
    if rf < rb:
        th_one[-1] = float(-th_f[0] - 0.004 * pitch_a)
        th_one.append(float(-th_f[0])); r_one.append(rb)
    for i in range(1, len(r_flank)):
        th_one.append(float(-th_f[i])); r_one.append(float(r_flank[i]))
    for th in np.linspace(-th_f[-1], th_f[-1], 3)[1:-1]:
        th_one.append(float(th)); r_one.append(ra)
    for i in range(len(r_flank) - 1, -1, -1):
        th_one.append(float(th_f[i])); r_one.append(float(r_flank[i]))
    if rf < rb:
        th_one.append(float(th_f[0] + 0.004 * pitch_a)); r_one.append(rf)
    for th in np.linspace(th_one[-1], pitch_a * 0.5, 3, endpoint=False)[1:]:
        th_one.append(float(th)); r_one.append(rf)

    all_th = np.array([t + k * pitch_a for k in range(num_teeth) for t in th_one], dtype=np.float64)
    all_r = np.array([r for _ in range(num_teeth) for r in r_one], dtype=np.float64)
    n = len(all_th)
    xo, yo = all_r * np.cos(all_th), all_r * np.sin(all_th)
    zb, zt = -0.5 * face_width, 0.5 * face_width

    verts = [[xo[i], yo[i], zb] for i in range(n)] + [[xo[i], yo[i], zt] for i in range(n)]
    faces = []
    if bore_r > 0.0:
        xi, yi = bore_r * np.cos(all_th), bore_r * np.sin(all_th)
        verts += [[xi[i], yi[i], zb] for i in range(n)] + [[xi[i], yi[i], zt] for i in range(n)]
        ob, ot, ib, it = 0, n, 2 * n, 3 * n
        for i in range(n):
            j = (i + 1) % n
            faces += [[ob+i, ib+i, ob+j], [ib+i, ib+j, ob+j], [ot+i, ot+j, it+i], [it+i, ot+j, it+j],
                      [ob+i, ob+j, ot+i], [ot+i, ob+j, ot+j], [ib+i, it+i, ib+j], [it+i, it+j, ib+j]]
    else:
        cb, ct = 2 * n, 2 * n + 1
        verts += [[0.0, 0.0, zb], [0.0, 0.0, zt]]
        for i in range(n):
            j = (i + 1) % n
            faces += [[cb, j, i], [ct, n+i, n+j], [i, j, n+i], [n+i, j, n+j]]
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def is_watertight(faces: np.ndarray) -> bool:
    counts: dict[Tuple[int, int], int] = {}
    for f in faces:
        for u, v in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))):
            counts[(u, v)] = counts.get((u, v), 0) + 1
    return all(c == 1 and counts.get((v, u), 0) == 1 for (u, v), c in counts.items())


def mass_properties(verts: np.ndarray, faces: np.ndarray, density: float = 8000.0) -> Tuple[float, float, np.ndarray]:
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    dets = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    raw_vol = float(np.sum(dets) / 6.0)
    cog = np.sum(((p0 + p1 + p2) * 0.25) * (dets[:, None] / 6.0), axis=0) / raw_vol if abs(raw_vol) > 1e-15 else np.zeros(3)
    vol = abs(raw_vol)
    return vol, vol * density, cog


def export_stl(path: str, verts: np.ndarray, faces: np.ndarray) -> int:
    p0, p1, p2 = verts[faces[:, 0]].astype(np.float32), verts[faces[:, 1]].astype(np.float32), verts[faces[:, 2]].astype(np.float32)
    n = np.cross(p1 - p0, p2 - p0)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.empty(len(faces), dtype=[("n", "<f4", (3,)), ("v0", "<f4", (3,)), ("v1", "<f4", (3,)), ("v2", "<f4", (3,)), ("a", "<u2")])
    rec["n"], rec["v0"], rec["v1"], rec["v2"], rec["a"] = n, p0, p1, p2, 0
    with open(path, "wb") as f:
        f.write(b"AETHER-MIND Binary STL - By Iker Caralt Amaro".ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(faces)))
        rec.tofile(f)
    return len(faces)


def to_pyvista(verts: np.ndarray, faces: np.ndarray):
    import pyvista as pv
    pv_f = np.empty((len(faces), 4), dtype=np.int64)
    pv_f[:, 0] = 3
    pv_f[:, 1:] = faces
    m = pv.PolyData(verts, pv_f.ravel())
    m.compute_normals(inplace=True)
    return m

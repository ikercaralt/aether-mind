"""Extended CAD: ISO 53 Gear Pair (meshing + Lewis stress), Drilled Plate (Delaunay) & OBJ Export."""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
from scipy.spatial import Delaunay

from .cad_geometry import is_watertight, make_involute_gear, mass_properties


def export_obj(path: str, verts: np.ndarray, faces: np.ndarray) -> int:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# AETHER-MIND OBJ Export — By Iker Caralt Amaro\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0])+1} {int(tri[1])+1} {int(tri[2])+1}\n")
    return len(faces)


def make_gear_pair(
    module: float = 0.003,
    z1: int = 18,
    z2: int = 36,
    face_width: float = 0.012,
    torque_in_nm: float = 20.0,
    bore_r: float = 0.004,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    v1, f1 = make_involute_gear(module, z1, face_width, bore_r=bore_r)
    v2, f2 = make_involute_gear(module, z2, face_width, bore_r=bore_r)

    center_dist = 0.5 * module * (z1 + z2)
    phase = (np.pi / z2) if (z2 % 2 == 0) else 0.0
    c, s = np.cos(phase), np.sin(phase)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    v2_t = (v2 @ R.T) + np.array([center_dist, 0.0, 0.0])

    verts = np.vstack([v1, v2_t])
    faces = np.vstack([f1, f2 + len(v1)])
    # Esfuerzo de flexion Lewis en el pinon (Y approx 0.30 para 20 deg z=18)
    y_lewis = 0.154 - 0.912 / max(z1, 10)
    ft = (2.0 * torque_in_nm) / max(module * z1, 1e-6)
    lewis_mpa = (ft / max(face_width * module * max(y_lewis, 0.1), 1e-9)) / 1e6
    _, mass, _ = mass_properties(verts, faces, 8000.0)
    meta = {
        "center_dist_mm": round(center_dist * 1000.0, 3),
        "ratio": round(z2 / float(z1), 3),
        "lewis_stress_mpa": round(float(lewis_mpa), 2),
        "mass_kg": round(mass, 4),
        "watertight": float(is_watertight(faces)),
    }
    return verts, faces, meta


def make_drilled_plate(lx: float = 0.10, ly: float = 0.10, tz: float = 0.008, nx: int = 2, ny: int = 2, hole_r: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    px, py = lx / float(nx + 1), ly / float(ny + 1)
    sx, sy = -0.5 * (nx - 1) * px, -0.5 * (ny - 1) * py
    holes = [(sx + i * px, sy + j * py) for i in range(nx) for j in range(ny) if abs(sx + i * px) + hole_r < 0.5 * lx and abs(sy + j * py) + hole_r < 0.5 * ly]

    ne, rh = 12, 16
    b_pts = (
        [[x, -ly / 2] for x in np.linspace(-lx / 2, lx / 2, ne, endpoint=False)]
        + [[lx / 2, y] for y in np.linspace(-ly / 2, ly / 2, ne, endpoint=False)]
        + [[x, ly / 2] for x in np.linspace(lx / 2, -lx / 2, ne, endpoint=False)]
        + [[-lx / 2, y] for y in np.linspace(ly / 2, -ly / 2, ne, endpoint=False)]
    )
    nb = len(b_pts)
    pts = list(b_pts)
    h_ranges = []
    for hx, hy in holes:
        st = len(pts)
        for th in np.linspace(0, 2 * np.pi, rh, endpoint=False):
            pts.append([hx + hole_r * np.cos(th), hy + hole_r * np.sin(th)])
        h_ranges.append((st, len(pts)))
    for x in np.linspace(-lx * 0.42, lx * 0.42, 8):
        for y in np.linspace(-ly * 0.42, ly * 0.42, 8):
            if all((x - hx) ** 2 + (y - hy) ** 2 > (hole_r * 1.35) ** 2 for hx, hy in holes):
                pts.append([x, y])

    pa = np.array(pts, dtype=np.float64)
    tris = Delaunay(pa).simplices
    cents = np.mean(pa[tris], axis=1)
    keep = [i for i, c in enumerate(cents) if all((c[0] - hx) ** 2 + (c[1] - hy) ** 2 >= (hole_r * 0.999) ** 2 for hx, hy in holes)]
    top = tris[keep].copy()
    for i in range(len(top)):
        a, b, c_i = top[i]
        if (pa[b, 0] - pa[a, 0]) * (pa[c_i, 1] - pa[a, 1]) - (pa[b, 1] - pa[a, 1]) * (pa[c_i, 0] - pa[a, 0]) < 0:
            top[i] = [a, c_i, b]

    N = len(pa)
    verts = np.zeros((2 * N, 3), dtype=np.float64)
    verts[:N, :2] = pa; verts[:N, 2] = -0.5 * tz
    verts[N:, :2] = pa; verts[N:, 2] = 0.5 * tz
    faces = [[t[0] + N, t[1] + N, t[2] + N] for t in top] + [[t[0], t[2], t[1]] for t in top]
    for i in range(nb):
        j = (i + 1) % nb
        faces += [[i, j, j + N], [i, j + N, i + N]]
    for hs, he in h_ranges:
        nh = he - hs
        for k in range(nh):
            cb, nxb = hs + k, hs + (k + 1) % nh
            faces += [[cb, cb + N, nxb + N], [cb, nxb + N, nxb]]
    return verts, np.array(faces, dtype=np.int32)

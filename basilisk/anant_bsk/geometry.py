"""Spacecraft geometry and mass properties: port of src/geometry.hpp and the
mass model in src/adcs.hpp. Ray-cast self-shadowing is vectorised with numpy.

Body frame: +Z along the 3U long axis; panels hinge on the four long edges at
the hinge end. Deploy angle from stowed: 0 flat on the side, 90 straight out
(cells face the hinge end), 135 swept 45 deg further (a cup opening to +Z).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .astro import DEG, unit


@dataclass
class GeometryConfig:
    """Spacecraft shape: body size, panel size and deploy angle, cell layout."""
    body_w: float = 0.100
    body_l: float = 0.3405
    panel_w: float = 0.098
    panel_l: float = 0.311
    hinge_end: int = +1
    angles_deg: list = field(default_factory=lambda: [135.0, 135.0, 135.0, 135.0])
    cells_front: float = 7
    cells_back: float = 7
    cell_area_cm2: float = 30.18
    body_cells: list = field(default_factory=lambda: [0, 0, 0, 0, 0, 0])
    samples_u: int = 12
    samples_v: int = 6


@dataclass
class Plate:
    """Flat plate for drag and SRP: centre, outward normal, size."""
    c: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray
    hu: float
    hv: float
    id: int

    @property
    def area(self):
        return 4 * self.hu * self.hv


@dataclass
class CellFace:
    """A face that carries solar cells."""
    name: str
    plate_id: int
    panel: int
    n: np.ndarray
    area: float
    cell_area: float
    samples: np.ndarray  # (S,3)


def _plate(c, u, v, hu, hv, pid):
    u, v = unit(np.asarray(u, float)), unit(np.asarray(v, float))
    return Plate(np.asarray(c, float), u, v, unit(np.cross(u, v)), hu, hv, pid)


class Geometry:
    """Plates and cell faces of the spacecraft, deployed or stowed."""
    def __init__(self, cfg: GeometryConfig):
        self.cfg = cfg
        self.plates: list[Plate] = []
        self.faces: list[CellFace] = []
        w, l = cfg.body_w / 2, cfg.body_l / 2
        cell_m2 = cfg.cell_area_cm2 * 1e-4
        X, Y, Z = np.eye(3)
        box = [("+X body", X * w, Y, Z, w, l), ("-X body", -X * w, Z, Y, l, w),
               ("+Y body", Y * w, Z, X, l, w), ("-Y body", -Y * w, X, Z, w, l),
               ("+Z body", Z * l, X, Y, w, w), ("-Z body", -Z * l, Y, X, w, w)]
        for k, (name, c, u, v, hu, hv) in enumerate(box):
            p = _plate(c, u, v, hu, hv, len(self.plates))
            self.plates.append(p)
            if cfg.body_cells[k] > 0:
                self._add_face(name, p, False, cfg.body_cells[k], -1, cell_m2)
        sides = [X, Y, -X, -Y]
        names = ["+X", "+Y", "-X", "-Y"]
        sg = 1.0 if cfg.hinge_end >= 0 else -1.0
        for k in range(4):
            th = cfg.angles_deg[k] * DEG
            s = sides[k]
            hinge = s * (w + 0.0015) + Z * (sg * l)
            d = s * np.sin(th) - Z * (sg * np.cos(th))
            n = s * np.cos(th) + Z * (sg * np.sin(th))
            t = unit(np.cross(n, d))
            p = _plate(hinge + d * (cfg.panel_l / 2), d, t, cfg.panel_l / 2, cfg.panel_w / 2, len(self.plates))
            self.plates.append(p)
            self._add_face(f"{names[k]} panel front", p, False, cfg.cells_front, k, cell_m2)
            if cfg.cells_back > 0:
                self._add_face(f"{names[k]} panel back", p, True, cfg.cells_back, k, cell_m2)
        # stacked arrays for vectorised ray casting
        self._pc = np.array([p.c for p in self.plates])
        self._pu = np.array([p.u for p in self.plates])
        self._pv = np.array([p.v for p in self.plates])
        self._pn = np.array([p.n for p in self.plates])
        self._phu = np.array([p.hu for p in self.plates])
        self._phv = np.array([p.hv for p in self.plates])

    def _add_face(self, name, p, flip, cells, panel, cell_m2):
        n = -p.n if flip else p.n
        nu, nv = self.cfg.samples_u, self.cfg.samples_v
        a = ((np.arange(nu) + 0.5) / nu * 2 - 1) * p.hu
        b = ((np.arange(nv) + 0.5) / nv * 2 - 1) * p.hv
        A, B = np.meshgrid(a, b, indexing="ij")
        S = p.c + A.reshape(-1, 1) * p.u + B.reshape(-1, 1) * p.v + n * 1e-6
        self.faces.append(CellFace(name, p.id, panel, n, p.area, cells * cell_m2, S))

    def lit_fraction(self, face: CellFace, sun_b: np.ndarray) -> float:
        """Fraction of sample points with an unobstructed line to the Sun."""
        if float(np.dot(face.n, sun_b)) <= 0:
            return 0.0
        mask = np.arange(len(self.plates)) != face.plate_id
        pc, pu, pv, pn = self._pc[mask], self._pu[mask], self._pv[mask], self._pn[mask]
        hu, hv = self._phu[mask], self._phv[mask]
        den = pn @ sun_b                                    # (P,)
        ok = np.abs(den) >= 1e-12
        o = face.samples                                    # (S,3)
        # t[s,p] = dot(pc - o, pn) / den
        num = np.einsum("pk,pk->p", pc, pn)[None, :] - o @ pn.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / den[None, :]
        q = o[:, None, :] + t[:, :, None] * sun_b[None, None, :] - pc[None, :, :]
        hit = ((t > 1e-9) & ok[None, :]
               & (np.abs(np.einsum("spk,pk->sp", q, pu)) <= hu[None, :])
               & (np.abs(np.einsum("spk,pk->sp", q, pv)) <= hv[None, :]))
        return float(np.mean(~hit.any(axis=1)))

    def projected_area(self, d):
        """Area projected along direction d."""
        a = 0.0
        for k, p in enumerate(self.plates):
            c = float(np.dot(p.n, d))
            a += (max(0.0, c) if k < 6 else abs(c)) * p.area
        return a


# ------------------------------------------------------------- mass model
@dataclass
class MassItem:
    """One mass item: name, mass, position."""
    name: str
    m: float
    c: np.ndarray
    size: np.ndarray
    shell: bool = False


@dataclass
class MassProps:
    """Mass, centre of mass and inertia."""
    mass: float
    com: np.ndarray
    inertia: np.ndarray


def _box_I(m, s):
    return np.diag([m / 12 * (s[1] ** 2 + s[2] ** 2), m / 12 * (s[0] ** 2 + s[2] ** 2),
                    m / 12 * (s[0] ** 2 + s[1] ** 2)])


def _panel_parts(g: Geometry, panel_kg):
    parts = []
    for p in g.plates[6:]:
        L, W = 2 * p.hu, 2 * p.hv
        I = (panel_kg * W * W / 12) * np.outer(p.u, p.u) + (panel_kg * L * L / 12) * np.outer(p.v, p.v) \
            + (panel_kg * (L * L + W * W) / 12) * np.outer(p.n, p.n)
        parts.append((panel_kg, p.c, I))
    return parts


def _combine(parts) -> MassProps:
    M = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / M
    I = np.zeros((3, 3))
    for m, c, Ip in parts:
        d = c - com
        I += Ip + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return MassProps(M, com, I)


def mass_properties_simple(g: Geometry, total_kg, panel_kg, body_com_offset) -> MassProps:
    """Mass properties from a uniform body plus panel masses."""
    w, l = g.cfg.body_w, g.cfg.body_l
    mb = total_kg - 4 * panel_kg
    Ib = np.diag([mb / 12 * (w * w + l * l), mb / 12 * (w * w + l * l), mb / 12 * (2 * w * w)])
    return _combine([(mb, np.asarray(body_com_offset, float), Ib)] + _panel_parts(g, panel_kg))


def mass_properties_items(g: Geometry, items: list[MassItem], panel_kg) -> MassProps:
    """Mass properties from a list of mass items plus panel masses."""
    parts = []
    for it in items:
        if not it.shell:
            parts.append((it.m, it.c, _box_I(it.m, it.size)))
            continue
        s = it.size
        ax, ay, az = s[1] * s[2], s[0] * s[2], s[0] * s[1]
        tot = 2 * (ax + ay + az)
        faces = [((s[0] / 2, 0, 0), (0, s[1], s[2]), ax), ((-s[0] / 2, 0, 0), (0, s[1], s[2]), ax),
                 ((0, s[1] / 2, 0), (s[0], 0, s[2]), ay), ((0, -s[1] / 2, 0), (s[0], 0, s[2]), ay),
                 ((0, 0, s[2] / 2), (s[0], s[1], 0), az), ((0, 0, -s[2] / 2), (s[0], s[1], 0), az)]
        for off, dim, a in faces:
            m = it.m * a / tot
            parts.append((m, it.c + np.array(off), _box_I(m, np.array(dim))))
    return _combine(parts + _panel_parts(g, panel_kg))

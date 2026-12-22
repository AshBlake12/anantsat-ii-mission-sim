"""IGRF-14 geomagnetic field. The coefficient table is read from src/igrf.hpp
(kept in the repository for this reason).
"""
from __future__ import annotations

import math
import os
import re

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_IGRF_HPP = os.path.normpath(os.path.join(_HERE, "..", "..", "src", "igrf.hpp"))
NMAX = 13
A_REF = 6371.2  # km


def _load_coeffs(path=_IGRF_HPP):
    rows = []
    pat = re.compile(r"^\{(\d+),(\d+),([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)\},?\s*$")
    with open(path) as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                n, mm = int(m.group(1)), int(m.group(2))
                rows.append((n, mm, *(float(m.group(k)) for k in range(3, 7))))
    if not rows:
        raise RuntimeError(f"no IGRF coefficients found in {path}")
    return rows


class Igrf:
    """IGRF-14 geomagnetic field model, evaluated in the Earth-fixed frame."""
    def __init__(self, decimal_year: float, nmax: int = NMAX):
        self.nmax = min(nmax, NMAX)
        dy = decimal_year - 2025.0
        self.g = np.zeros((NMAX + 1, NMAX + 1))
        self.h = np.zeros((NMAX + 1, NMAX + 1))
        for n, m, g, h, gd, hd in _load_coeffs():
            self.g[n, m] = g + gd * dy
            self.h[n, m] = h + hd * dy
        N = self.nmax
        # recursion constants
        self._a = np.zeros((N + 1, N + 1))
        self._b = np.zeros((N + 1, N + 1))
        for n in range(2, N + 1):
            for m in range(n):
                self._a[n, m] = math.sqrt(n * n - m * m)
                self._b[n, m] = math.sqrt((n - 1) ** 2 - m * m) if n - 2 >= m else 0.0
        self._kdiag = np.array([0.0, 0.0] + [math.sqrt((2.0 * n - 1.0) / (2.0 * n)) for n in range(2, N + 1)])
        self._m = np.arange(N + 1)
        self._n = np.arange(N + 1)

    def field_ecef(self, r_ecef_km) -> np.ndarray:
        """Field (tesla, ECEF) at an ECEF position (km). Same maths as src/igrf.hpp."""
        x, y, z = (float(v) for v in r_ecef_km)
        r = math.sqrt(x * x + y * y + z * z)
        ct = z / r
        st = max(math.sqrt(max(0.0, 1.0 - ct * ct)), 1e-10)
        ph = math.atan2(y, x)
        N = self.nmax
        P = np.zeros((N + 1, N + 1))
        dP = np.zeros((N + 1, N + 1))
        P[0, 0] = 1.0
        P[1, 1], dP[1, 1] = st, ct
        for n in range(1, N + 1):
            if n >= 2:
                k = self._kdiag[n]
                P[n, n] = k * st * P[n - 1, n - 1]
                dP[n, n] = k * (st * dP[n - 1, n - 1] + ct * P[n - 1, n - 1])
            ms = np.arange(n)
            a = np.sqrt(n * n - ms * ms).astype(float)
            if n >= 2:
                b = self._b[n, :n]
                p2, dp2 = P[n - 2, :n], dP[n - 2, :n]
            else:
                b = np.zeros(n)
                p2 = dp2 = np.zeros(n)
            P[n, :n] = ((2.0 * n - 1.0) * ct * P[n - 1, :n] - b * p2) / a
            dP[n, :n] = ((2.0 * n - 1.0) * (ct * dP[n - 1, :n] - st * P[n - 1, :n]) - b * dp2) / a
        m = self._m
        cm, sm = np.cos(m * ph), np.sin(m * ph)
        ar = A_REF / r
        arn = ar ** (self._n + 2)  # (a/r)^(n+2)
        g, h = self.g[: N + 1, : N + 1], self.h[: N + 1, : N + 1]
        gh = g * cm + h * sm
        ghp = -g * sm + h * cm
        mask = np.tril(np.ones((N + 1, N + 1)))
        mask[0, :] = 0
        nn = self._n[:, None]
        br = np.sum(mask * (nn + 1) * arn[:, None] * gh * P)
        bt = -np.sum(mask * arn[:, None] * gh * dP)
        bp = -np.sum(mask * arn[:, None] * m[None, :] * ghp * P) / st
        cp, sp = math.cos(ph), math.sin(ph)
        er = np.array([st * cp, st * sp, ct])
        et = np.array([ct * cp, ct * sp, -st])
        ep = np.array([-sp, cp, 0.0])
        return (er * br + et * bt + ep * bp) * 1e-9

    def dipole_axis_ecef(self) -> np.ndarray:
        """Unit vector of the dipole axis (degree-1 terms), Earth-fixed."""
        v = np.array([self.g[1, 1], self.h[1, 1], self.g[1, 0]])
        return v / np.linalg.norm(v)

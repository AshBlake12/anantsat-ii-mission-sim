"""Earth gravity for Basilisk: EGM-96 zonal terms J2..Jn, loaded straight into
Basilisk's spherical-harmonics model."""
from __future__ import annotations

import math

from Basilisk.simulation.gravityEffector import SphericalHarmonicsGravityModel
from Basilisk.utilities import simIncludeGravBody

from .astro import J_ZONAL, MU_EARTH, R_EARTH


def add_zonal_earth(sc, jmax: int):
    """Add the Earth with zonal harmonics J2..J<jmax> to spacecraft sc."""
    grav = simIncludeGravBody.gravBodyFactory()
    earth = grav.createEarth()
    earth.isCentralBody = True
    earth.mu = MU_EARTH * 1e9
    earth.radEquator = R_EARTH * 1e3
    if jmax >= 2:
        sh = SphericalHarmonicsGravityModel()
        n_max = int(jmax)
        c = [[0.0] * (n + 1) for n in range(n_max + 1)]
        s = [[0.0] * (n + 1) for n in range(n_max + 1)]
        c[0][0] = 1.0
        for n in range(2, n_max + 1):
            c[n][0] = -J_ZONAL[n] / math.sqrt(2 * n + 1)   # fully normalised C_n0
        sh.muBody = MU_EARTH * 1e9
        sh.radEquator = R_EARTH * 1e3
        sh.cBar = c
        sh.sBar = s
        sh.maxDeg = n_max
        earth.gravityModel = sh
    grav.addBodiesTo(sc)
    return grav, earth

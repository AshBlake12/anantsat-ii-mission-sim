"""Time, Earth rotation, Sun ephemeris, geodesy, eclipse and orbit helpers.
Units are km and rad unless a name says otherwise. Every function accepts numpy arrays where it
makes sense so the planner can work on a whole trajectory at once.
"""
from __future__ import annotations

import math

import numpy as np

DEG = math.pi / 180.0
RAD = 180.0 / math.pi
TWO_PI = 2 * math.pi

MU_EARTH = 398600.4418          # km^3/s^2
R_EARTH = 6378.1363             # km
R_EARTH_MEAN = 6371.0088
WGS84_F = 1.0 / 298.257223563
OMEGA_EARTH = 7.292115146706979e-5
R_SUN = 696000.0
AU_KM = 149597870.7
SOLAR_CONST_1AU = 1361.0
SIGMA_SB = 5.670374419e-8
C_LIGHT = 299792458.0
K_BOLTZ_DB = -228.6

# EGM-96 unnormalised zonal coefficients J2..J6 (src/orbit.hpp)
J_ZONAL = [0, 0, 1.08262668355e-3, -2.53265648533e-6, -1.61962159137e-6,
           -2.27296082869e-7, 5.40681239107e-7]


def julian_date(yr, mon, day, hr, mi, sec):
    return (367.0 * yr - math.floor(7 * (yr + math.floor((mon + 9) / 12.0)) * 0.25)
            + math.floor(275 * mon / 9.0) + day + 1721013.5 + ((sec / 60.0 + mi) / 60.0 + hr) / 24.0)


def parse_iso(s: str):
    date, _, time = s.partition("T")
    y, mo, d = (int(x) for x in date.split("-"))
    h, mi, sec = 0, 0, 0.0
    if time:
        parts = time.rstrip("Z").split(":")
        h = int(parts[0])
        mi = int(parts[1]) if len(parts) > 1 else 0
        sec = float(parts[2]) if len(parts) > 2 else 0.0
    return y, mo, d, h, mi, sec


def jd_to_iso(jd: float) -> str:
    z = math.floor(jd + 0.5)
    f = jd + 0.5 - z
    # civil-from-days (Howard Hinnant), days since 1970-01-01
    days = int(z - 2440588)
    zz = days + 719468
    era = (zz if zz >= 0 else zz - 146096) // 146097
    doe = zz - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    y += m <= 2
    secs = f * 86400.0
    h = int(secs // 3600)
    mi = int((secs - h * 3600) // 60)
    s = secs - h * 3600 - mi * 60
    return f"{y:04d}-{m:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:06.3f}"


def wrap_2pi(x):
    return np.mod(x, TWO_PI)


def gmst(jd_ut1):
    """IAU-82 GMST, radians (UT1 = UTC)."""
    T = (np.asarray(jd_ut1) - 2451545.0) / 36525.0
    sec = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * T + 0.093104 * T * T
           - 6.2e-6 * T * T * T)
    sec = np.fmod(sec, 86400.0)
    return wrap_2pi(sec / 240.0 * DEG)


def sun_position_eci(jd):
    """Geocentric Sun (km), mean-of-date equator (Vallado Alg. 29)."""
    T = (np.asarray(jd, dtype=float) - 2451545.0) / 36525.0
    lam_m = 280.460 + 36000.771 * T
    M = (357.5291092 + 35999.05034 * T) * DEG
    lam = (lam_m + 1.914666471 * np.sin(M) + 0.019994643 * np.sin(2 * M)) * DEG
    r_au = 1.000140612 - 0.016708617 * np.cos(M) - 0.000139589 * np.cos(2 * M)
    eps = (23.439291 - 0.0130042 * T) * DEG
    r = r_au * AU_KM
    return np.stack([r * np.cos(lam), r * np.cos(eps) * np.sin(lam), r * np.sin(eps) * np.sin(lam)], axis=-1)


def rot_z(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def eci_to_ecef(r, th):
    """r (...,3), th scalar or (...)"""
    r = np.asarray(r, dtype=float)
    c, s = np.cos(th), np.sin(th)
    x = c * r[..., 0] + s * r[..., 1]
    y = -s * r[..., 0] + c * r[..., 1]
    return np.stack([x, y, r[..., 2]], axis=-1)


def ecef_to_eci(r, th):
    return eci_to_ecef(r, -np.asarray(th))


def dcm_pn(th):
    """Inertial -> Earth-fixed DCM [PN] (what Basilisk calls J20002Pfix)."""
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def dcm_pn_dot(th):
    c, s = math.cos(th), math.sin(th)
    return OMEGA_EARTH * np.array([[-s, c, 0.0], [-c, -s, 0.0], [0.0, 0.0, 0.0]])


def geodetic_to_ecef(lat, lon, alt_km):
    e2 = WGS84_F * (2 - WGS84_F)
    sl, cl = np.sin(lat), np.cos(lat)
    N = R_EARTH / np.sqrt(1 - e2 * sl * sl)
    return np.stack([(N + alt_km) * cl * np.cos(lon), (N + alt_km) * cl * np.sin(lon),
                     (N * (1 - e2) + alt_km) * sl], axis=-1)


def ecef_to_geodetic(r):
    r = np.asarray(r, dtype=float)
    e2 = WGS84_F * (2 - WGS84_F)
    p = np.hypot(r[..., 0], r[..., 1])
    lon = np.arctan2(r[..., 1], r[..., 0])
    lat = np.arctan2(r[..., 2], p * (1 - e2))
    for _ in range(6):
        sl = np.sin(lat)
        N = R_EARTH / np.sqrt(1 - e2 * sl * sl)
        lat = np.arctan2(r[..., 2] + N * e2 * sl, p)
    sl = np.sin(lat)
    N = R_EARTH / np.sqrt(1 - e2 * sl * sl)
    cl = np.cos(lat)
    with np.errstate(divide="ignore", invalid="ignore"):
        alt = np.where(np.abs(cl) > 1e-8, p / cl - N, np.abs(r[..., 2]) - N * (1 - e2))
    return lat, lon, alt


def enu_basis(lat, lon):
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    e = np.stack([-so, co, np.zeros_like(so)], axis=-1)
    n = np.stack([-sl * co, -sl * so, cl], axis=-1)
    u = np.stack([cl * co, cl * so, sl], axis=-1)
    return e, n, u


def look_angles(lat, lon, site_ecef, target_ecef):
    e, n, u = enu_basis(lat, lon)
    rho = np.asarray(target_ecef) - site_ecef
    rng = np.linalg.norm(rho, axis=-1)
    re, rn, ru = rho @ e, rho @ n, rho @ u
    el = np.arcsin(ru / rng)
    az = wrap_2pi(np.arctan2(re, rn))
    return az, el, rng


def sunlight_fraction(r_sat, r_sun):
    """Conical penumbra (Montenbruck & Gill 3.4.2); vectorised over leading axes."""
    r_sat = np.atleast_2d(r_sat)
    r_sun = np.atleast_2d(r_sun)
    d = r_sun - r_sat
    dn = np.linalg.norm(d, axis=-1)
    rn = np.linalg.norm(r_sat, axis=-1)
    a = np.arcsin(np.minimum(1.0, R_SUN / dn))
    b = np.arcsin(np.minimum(1.0, R_EARTH / rn))
    c = np.arccos(np.clip(np.sum(-r_sat * d, axis=-1) / (rn * dn), -1.0, 1.0))
    out = np.ones_like(c)
    full = c >= a + b
    umbra = c < b - a
    annular = (c < a - b) & ~umbra
    part = ~(full | umbra | annular)
    out[umbra] = 0.0
    out[annular] = 1.0 - (b[annular] ** 2) / (a[annular] ** 2)
    if np.any(part):
        cc, aa, bb = c[part], a[part], b[part]
        x = (cc * cc + aa * aa - bb * bb) / (2 * cc)
        y = np.sqrt(np.maximum(0.0, aa * aa - x * x))
        A = (aa * aa * np.arccos(np.clip(x / aa, -1, 1)) + bb * bb * np.arccos(np.clip((cc - x) / bb, -1, 1))
             - cc * y)
        out[part] = np.clip(1.0 - A / (math.pi * aa * aa), 0.0, 1.0)
    return out


# ------------------------------------------------------------------ orbit
def sso_inclination(a, e):
    rate = TWO_PI / (365.2421897 * 86400.0)
    n = math.sqrt(MU_EARTH / a ** 3)
    p = a * (1 - e * e)
    c = -rate / (1.5 * n * J_ZONAL[2] * (R_EARTH / p) ** 2)
    return math.acos(max(-1.0, min(1.0, c)))


def raan_for_ltan(jd_utc, ltan_hours):
    ut_hours = math.fmod(jd_utc - 0.5, 1.0) * 24.0
    return float(wrap_2pi(gmst(jd_utc) + (ltan_hours - ut_hours) * 15.0 * DEG))


def elements_to_state(a, e, i, raan, argp, nu):
    p = a * (1 - e * e)
    r = p / (1 + e * math.cos(nu))
    r_pqw = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    k = math.sqrt(MU_EARTH / p)
    v_pqw = np.array([-k * math.sin(nu), k * (e + math.cos(nu)), 0.0])
    cO, sO, cw, sw, ci, si = (math.cos(raan), math.sin(raan), math.cos(argp), math.sin(argp),
                              math.cos(i), math.sin(i))
    R = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                  [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                  [sw * si, cw * si, ci]])
    return R @ r_pqw, R @ v_pqw


# Exponential atmosphere (Vallado Table 8-4), kg/m^3 -- same table as src/orbit.hpp
_ATM = np.array([
    [0, 1.225, 7.249], [25, 3.899e-2, 6.349], [30, 1.774e-2, 6.682], [40, 3.972e-3, 7.554],
    [50, 1.057e-3, 8.382], [60, 3.206e-4, 7.714], [70, 8.770e-5, 6.549], [80, 1.905e-5, 5.799],
    [90, 3.396e-6, 5.382], [100, 5.297e-7, 5.877], [110, 9.661e-8, 7.263], [120, 2.438e-8, 9.473],
    [130, 8.484e-9, 12.636], [140, 3.845e-9, 16.149], [150, 2.070e-9, 22.523], [180, 5.464e-10, 29.740],
    [200, 2.789e-10, 37.105], [250, 7.248e-11, 45.546], [300, 2.418e-11, 53.628], [350, 9.518e-12, 53.298],
    [400, 3.725e-12, 58.515], [450, 1.585e-12, 60.828], [500, 6.967e-13, 63.822], [600, 1.454e-13, 71.835],
    [700, 3.614e-14, 88.667], [800, 1.170e-14, 124.64], [900, 5.245e-15, 181.05], [1000, 3.019e-15, 268.00]])


def atmos_density(h_km):
    h = np.asarray(h_km, dtype=float)
    k = np.clip(np.searchsorted(_ATM[:, 0], h, side="right") - 1, 0, len(_ATM) - 1)
    return _ATM[k, 1] * np.exp(-(h - _ATM[k, 0]) / _ATM[k, 2])


# --------------------------------------------------------------- vectors
def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def angle_between(a, b):
    a, b = unit(a), unit(b)
    return np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0))


def any_perp(v):
    v = unit(v)
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    return unit(np.cross(v, a))


def parse_axis(s: str) -> np.ndarray:
    if len(s) == 2 and s[0] in "+-" and s[1].upper() in "XYZ":
        v = np.zeros(3)
        v["XYZ".index(s[1].upper())] = -1.0 if s[0] == "-" else 1.0
        return v
    raise ValueError(f"bad axis '{s}', expected one of +X -X +Y -Y +Z -Z")

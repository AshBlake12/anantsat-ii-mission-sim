"""Subsystem models: port of src/models.hpp, src/earth_radiation.hpp and the
CubeSpace hardware tables in src/adcs.hpp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .astro import C_LIGHT, K_BOLTZ_DB, R_EARTH, RAD, SIGMA_SB, any_perp, unit

PI = math.pi


# ---------------------------------------------------------------- solar cells
@dataclass
class SolarCellModel:
    """Solar cell efficiency with temperature and the incidence-angle modifier."""
    eff_ref: float = 0.295
    t_ref_c: float = 28.0
    temp_coeff: float = -0.0023
    iam_ar: float = 0.16
    iam_diffuse: float = 0.90
    derate: float = 0.95
    degradation: float = 1.00

    def efficiency(self, t_c):
        """Cell efficiency at cell temperature t_c [deg C]."""
        return max(0.0, self.eff_ref * (1.0 + self.temp_coeff * (t_c - self.t_ref_c)))

    def iam(self, cos_inc):
        """Incidence-angle modifier for direct light (Martin & Ruiz), 1 at normal incidence."""
        if cos_inc <= 0:
            return 0.0
        return (1.0 - math.exp(-cos_inc / self.iam_ar)) / (1.0 - math.exp(-1.0 / self.iam_ar))


# -------------------------------------------------------------------- battery
@dataclass
class Battery:
    """Battery energy store with charge/discharge efficiencies and power limits."""
    capacity_wh: float = 40.0
    energy_wh: float = 32.0
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    max_charge_w: float = 20.0
    max_discharge_w: float = 40.0

    def soc(self):
        """State of charge, 0..1."""
        return self.energy_wh / self.capacity_wh

    def step(self, net_bus_w, dt):
        """Returns (curtailed_w, unmet_w); updates energy."""
        unmet = 0.0
        curtailed = 0.0
        if net_bus_w >= 0:
            p_in = min(net_bus_w, self.max_charge_w)
            room = self.capacity_wh - self.energy_wh
            e_in = min(p_in * self.charge_eff * dt / 3600.0, room)
            self.energy_wh += e_in
            curtailed = net_bus_w - e_in * 3600.0 / (self.charge_eff * dt)
        else:
            p_out = min(-net_bus_w, self.max_discharge_w)
            e_out = min(p_out / self.discharge_eff * dt / 3600.0, self.energy_wh)
            self.energy_wh -= e_out
            unmet = -net_bus_w - e_out * self.discharge_eff * 3600.0 / dt
        return max(0.0, curtailed), unmet


# ------------------------------------------------------------- panel thermal
@dataclass
class PanelThermal:
    """Lumped thermal model of one deployed panel (front and back faces)."""
    mass_kg: float = 0.12
    cp: float = 900.0
    alpha_front: float = 0.92
    eps_front: float = 0.85
    alpha_back: float = 0.92
    eps_back: float = 0.85
    t_k: float = 293.15

    def step(self, area, q_sol_f, q_ir_f, q_sol_b, q_ir_b, p_elec, dt):
        """Advance the panel temperature by dt [s] (sub-stepped at <= 2 s)."""
        sub = max(1, int(math.ceil(dt / 2.0)))
        h = dt / sub
        for _ in range(sub):
            q_in = area * (self.alpha_front * q_sol_f + self.eps_front * q_ir_f + self.alpha_back * q_sol_b
                           + self.eps_back * q_ir_b) - p_elec
            q_out = area * (self.eps_front + self.eps_back) * SIGMA_SB * self.t_k ** 4
            self.t_k += (q_in - q_out) * h / (self.mass_kg * self.cp)


# ------------------------------------------------------------------ RF link
@dataclass
class LinkModel:
    """S-band downlink budget: antenna pattern, C/N0 and rate selection."""
    freq_hz: float = 2.245e9
    tx_power_w: float = 2.0
    ant_gain_dbi: float = 6.5
    ant_hpbw_deg: float = 70.0
    tx_losses_db: float = 2.0
    gs_g_over_t: float = 10.0
    path_losses_db: float = 2.0
    req_ebn0_db: float = 4.5
    impl_loss_db: float = 2.0
    margin_db: float = 3.0
    max_off_boresight_deg: float = 60.0
    rates_mbps: list = field(default_factory=lambda: [0.5, 1, 2, 4, 8])
    code_rate: float = 0.5
    bits_per_symbol: float = 2
    max_symbol_rate: float = 5e6
    frame_efficiency: float = 0.97

    def set_coding(self, c):
        """Set code rate and required Eb/N0 for a CCSDS coding option."""
        table = {"uncoded": (1.0, 10.5), "conv_rs": (0.5 * 223.0 / 255.0, 2.5), "turbo_1_2": (0.5, 1.0),
                 "turbo_1_3": (1.0 / 3.0, 0.5), "ldpc_7_8": (7136.0 / 8160.0, 4.0)}
        if c not in table:
            raise ValueError(f"unknown link.coding '{c}' ({', '.join(table)})")
        self.code_rate, self.req_ebn0_db = table[c]

    def max_info_rate(self):
        """Information rate at the allowed symbol rate [bit/s]."""
        return self.max_symbol_rate * self.bits_per_symbol * self.code_rate * self.frame_efficiency

    def tx_gain(self, off_rad):
        """Transmit gain [dBi] at off_rad from boresight (parabolic main lobe, floor 25 dB down)."""
        r = off_rad * RAD / self.ant_hpbw_deg
        return max(self.ant_gain_dbi - 12.0 * r * r, self.ant_gain_dbi - 25.0)

    def cn0(self, range_km, off_rad):
        """Carrier-to-noise density [dB-Hz] at the ground station."""
        eirp = 10 * math.log10(self.tx_power_w) + self.tx_gain(off_rad) - self.tx_losses_db
        fspl = 20 * math.log10(4 * PI * range_km * 1e3 * self.freq_hz / C_LIGHT)
        return eirp - fspl - self.path_losses_db + self.gs_g_over_t - K_BOLTZ_DB

    def select_rate(self, cn0_dbhz):
        """Highest configured rate [Mbit/s] that closes with the required margin; (rate, margin)."""
        best, margin = 0.0, -99.0
        for r in self.rates_mbps:
            if r * 1e6 > self.max_info_rate() + 1:
                continue
            m = cn0_dbhz - 10 * math.log10(r * 1e6) - self.req_ebn0_db - self.impl_loss_db
            if m >= self.margin_db and r > best:
                best, margin = r, m
        return best, margin


# ------------------------------------------------------------- payload
def roll_to_swath(roll_centre, half_fov):
    """Smallest roll that brings a target at roll_centre inside the swath of half-width half_fov."""
    r = abs(roll_centre) - half_fov
    return 0.0 if r <= 0 else math.copysign(r, roll_centre)


@dataclass
class PayloadStore:
    """Camera flash and OBC storage, and the read-out between them."""
    cam_bits: float = 0.0
    cam_cap: float = 128 * 8e9
    obc_bits: float = 0.0
    obc_cap: float = 32 * 8e9
    readout_bps: float = 100e6
    select: float = 1.0
    discarded: float = 0.0
    cr: float = 1.65             # lossless CCSDS 123.0-B-1 ratio (PDR v2 s09 planning value)
    encoder_bps: float = 109.2e6  # encoder input: 9.1 Msample/s x 12 bit (PDR v2 s07)

    def readout(self, dt):
        """Read up to dt seconds of the raw scene out of the camera (LVDS), keep the selected
        bands/lines, compress them in the PL encoder and store them on the OBC.
        Rate: the slower of the LVDS link and the encoder input. Returns compressed bits stored."""
        room = self.obc_cap - self.obc_bits
        if self.cam_bits <= 0 or room <= 0 or self.select <= 0:
            return 0.0
        raw_rate = min(self.readout_bps, self.encoder_bps)
        kept_raw = min(raw_rate * dt * self.select, self.cam_bits * self.select, room * self.cr)
        scanned = kept_raw / self.select
        self.cam_bits -= scanned
        self.obc_bits += kept_raw / self.cr
        self.discarded += scanned - kept_raw
        return kept_raw / self.cr


# ------------------------------------------------------------ pointing laws
def align_constrain(b1, t1, b2, t2) -> np.ndarray:
    """DCM [NB] putting body axis b1 on t1 and b2 as close as possible to t2."""
    b1, t1 = unit(b1), unit(t1)
    b2, t2 = np.asarray(b2, float), np.asarray(t2, float)
    if np.linalg.norm(np.cross(b1, b2)) < 1e-6:
        b2 = any_perp(b1)
    if np.linalg.norm(np.cross(t1, t2)) < 1e-6:
        t2 = any_perp(t1)
    bx, tx = unit(np.cross(b1, b2)), unit(np.cross(t1, t2))
    B = np.column_stack([b1, bx, np.cross(b1, bx)])
    T = np.column_stack([t1, tx, np.cross(t1, tx)])
    return T @ B.T


def secondary_axis(primary, preferred):
    """The preferred secondary axis, or another body axis if it is parallel to the primary."""
    if np.linalg.norm(np.cross(primary, preferred)) > 0.1:
        return np.asarray(preferred, float)
    return np.array([1.0, 0, 0]) if abs(primary[0]) < 0.9 else np.array([0, 1.0, 0])


# ------------------------------------------------------ Earth albedo / IR
class EarthRadiation:
    """Albedo and Earth IR on flat faces, by integration over the visible cap."""

    def __init__(self, albedo=0.30, olr=237.0, n_lambda=48, n_phi=96):
        self.albedo, self.olr, self.n_lambda, self.n_phi = albedo, olr, n_lambda, n_phi
        self.init()

    def init(self):
        ph = (np.arange(self.n_phi) + 0.5) * 2 * PI / self.n_phi
        self.cphi, self.sphi = np.cos(ph), np.sin(ph)

    def irradiance(self, r_sat, sun_hat, solar_flux, normals):
        """normals (F,3) ECI -> (e_alb, e_ir) per face, W/m^2."""
        normals = np.atleast_2d(normals)
        rn = float(np.linalg.norm(r_sat))
        k = r_sat / rn
        e1 = any_perp(k)
        e2 = np.cross(k, e1)
        lam_max = math.acos(R_EARTH / rn)
        dl, dp = lam_max / self.n_lambda, 2 * PI / self.n_phi
        lam = (np.arange(self.n_lambda) + 0.5) * dl
        cl, sl = np.cos(lam), np.sin(lam)
        dA = R_EARTH * R_EARTH * sl * dl * dp * 1e6                       # (L,)
        c = (cl[:, None, None] * k[None, None, :]
             + sl[:, None, None] * (self.cphi[None, :, None] * e1 + self.sphi[None, :, None] * e2))  # (L,P,3)
        d = c * R_EARTH - r_sat
        dist = np.linalg.norm(d, axis=-1)
        dh = d / dist[..., None]
        cos_e = -np.sum(c * dh, axis=-1)
        w = np.where(cos_e > 0, cos_e * dA[:, None] / (dist * dist * 1e6), 0.0)
        cos_s = c @ sun_hat
        La = np.where(cos_s > 0, self.albedo * solar_flux / PI * cos_s, 0.0)
        Lir = self.olr / PI
        cf = np.maximum(0.0, dh.reshape(-1, 3) @ normals.T)                # (LP,F)
        wf = w.reshape(-1)[:, None] * cf
        e_alb = (La.reshape(-1)[:, None] * wf).sum(axis=0)
        e_ir = Lir * wf.sum(axis=0)
        return e_alb, e_ir


# ------------------------------------------------------- CubeSpace hardware
@dataclass
class WheelSpec:
    """Reaction wheel data (CubeSpace datasheets)."""
    model: str
    h_rated: float     # Nms at 6000 rpm
    torque: float      # N m nominal
    max_rpm: float
    p_avg2000: float   # W
    p_peak: float      # W
    mass: float        # kg

    @property
    def js(self):
        """Rotor inertia from rated momentum at 6000 rpm."""
        return self.h_rated / (6000 * 2 * PI / 60)


def wheel_spec(m: str) -> WheelSpec:
    """WheelSpec for a CubeSpace wheel model name."""
    t = {"CW0017": (1.77e-3, 0.23e-3, 10000, 0.180, 0.85, 0.060),
         "CW0057": (5.7e-3, 2.0e-3, 10000, 0.336, 2.7, 0.115),
         "CW0162": (16.2e-3, 7.0e-3, 10000, 0.336, 7.2, 0.144),
         "CW0500": (50e-3, 10e-3, 10000, 0.800, 15.0, 0.322)}
    if m not in t:
        raise ValueError(f"unknown wheel model '{m}' ({', '.join(t)})")
    return WheelSpec(m, *t[m])


@dataclass
class TorquerSpec:
    """Magnetorquer data (CubeSpace datasheets)."""
    model: str
    m_max: float
    ohm: float


def torquer_spec(m: str) -> TorquerSpec:
    """TorquerSpec for a CubeSpace torquer model name."""
    t = {"CR0002": (0.2, 51.0), "CR0003": (0.3, 45.0), "CR0004": (0.4, 39.5), "CR0006": (0.6, 45.0),
         "CR0010": (1.0, 37.5)}
    if m not in t:
        raise ValueError(f"unknown torquer model '{m}' ({', '.join(t)})")
    return TorquerSpec(m, *t[m])

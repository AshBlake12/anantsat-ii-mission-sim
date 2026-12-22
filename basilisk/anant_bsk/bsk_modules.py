"""Basilisk Python modules (sysModel.SysModel) for AnantSAT-II.

Truth side
  Environment      Sun + Earth-rotation SPICE-format messages, IGRF-14 field,
                   aerodynamic + SRP + residual-dipole disturbances (plate model
                   of the real geometry, stowed or deployed) -> extForceTorque
  FineSunSensor    CubeSense-class sun vector: FOV, eclipse, noise

Flight software
  Mekf             multiplicative EKF: gyro-propagated attitude + gyro bias,
                   magnetometer (vs on-board IGRF), sun sensor, optional star
                   tracker. Outputs NavAttMsg used by guidance and control.
  OrbitKeeper      on-board orbit: GNSS fix, or J2 propagation of the last fix
  Guidance         the pointing laws as an AttRefMsg with feed-forward rate
  GuidMux          selects sunSafePoint (Sun + gyro) or MEKF tracking guidance
  SunSelect        fine sun sensor when valid, else the coarse-sensor estimate
  GyroNav          gyro minus the last known bias, for Sun acquisition
  RateLimiter      caps the total commanded body rate (mrpSteering caps each axis)
  BDot             EPS-MCU B-dot detumbling from magnetometer readings
  CaptureMonitor   true-rate record and the s08 banding / blur metrics of a capture
  WheelSpeedHold   wheel speed hold that keeps the body rate during a capture
  ActuatorGate     power/phase gating of wheel and torquer commands, RL hooks

Units are SI (m, s, rad, T) on every Basilisk message.
"""
from __future__ import annotations

import math

import numpy as np
from Basilisk.architecture import messaging, sysModel
from Basilisk.utilities import RigidBodyKinematics as rbk

from . import astro as A
from .igrf import Igrf
from .models import align_constrain, secondary_axis

KM = 1000.0


def _vec(x):
    return np.array(x, dtype=float).reshape(-1)


def mrp_to_dcm_BN(sigma):
    """DCM [BN] from MRP sigma_BN."""
    return np.asarray(rbk.MRP2C(np.asarray(sigma, float).reshape(3)))


def dcm_to_mrp(C):
    """MRP of a DCM."""
    s = np.asarray(rbk.C2MRP(np.asarray(C, float))).reshape(3)
    if np.dot(s, s) > 1.0:
        s = -s / np.dot(s, s)
    return s


def skew(v):
    """Cross-product matrix of v."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ===================================================================== truth
class Environment(sysModel.SysModel):
    """Sun / Earth state, geomagnetic field and non-gravitational disturbances."""

    def __init__(self, P, rng):
        super().__init__()
        self.P = P
        self.rng = rng
        self.jd0 = P.jd0
        dec_year = 2000.0 + (P.jd0 - 2451545.0) / 365.25
        self.igrf = Igrf(dec_year)
        self.deployed = not P.fp["launch"]
        self.com = P.mp_dep.com if self.deployed else P.mp_stow.com
        self.scStateInMsg = messaging.SCStatesMsgReader()
        self.sunSpiceOutMsg = messaging.SpicePlanetStateMsg()
        self.earthSpiceOutMsg = messaging.SpicePlanetStateMsg()
        self.magOutMsg = messaging.MagneticFieldMsg()
        self.torqueOutMsg = messaging.CmdTorqueBodyMsg()
        self.forceOutMsg = messaging.CmdForceBodyMsg()
        self.srp_cr = P.bsk["srp_cr"]
        self.use_srp = P.bsk["srp"]
        # latest values for the executive / logging
        self.b_N = np.zeros(3)
        self.tau = dict(gg=0.0, aero=np.zeros(3), srp=np.zeros(3), res=np.zeros(3))
        self.sunfrac = 1.0

    def set_deployed(self, deployed: bool):
        self.deployed = deployed
        self.com = self.P.mp_dep.com if deployed else self.P.mp_stow.com

    # -- helpers
    def jd(self, t_nanos):
        return self.jd0 + t_nanos * 1e-9 / 86400.0

    def _write_planets(self, t_nanos):
        jd = self.jd(t_nanos)
        r_sun = A.sun_position_eci(jd) * KM
        th = float(A.gmst(jd))
        sp = messaging.SpicePlanetStateMsgPayload()
        sp.PositionVector = r_sun.tolist()
        sp.VelocityVector = [0.0, 0.0, 0.0]
        sp.J20002Pfix = np.eye(3).tolist()
        sp.PlanetName = "sun"
        self.sunSpiceOutMsg.write(sp, t_nanos, self.moduleID)
        ep = messaging.SpicePlanetStateMsgPayload()
        ep.PositionVector = [0.0, 0.0, 0.0]
        ep.VelocityVector = [0.0, 0.0, 0.0]
        ep.J20002Pfix = A.dcm_pn(th).tolist()
        ep.J20002Pfix_dot = A.dcm_pn_dot(th).tolist()
        ep.computeOrient = 1
        ep.PlanetName = "earth"
        self.earthSpiceOutMsg.write(ep, t_nanos, self.moduleID)
        return r_sun, th

    def Reset(self, CurrentSimNanos):
        self._write_planets(CurrentSimNanos)
        mp = messaging.MagneticFieldMsgPayload()
        self.magOutMsg.write(mp, CurrentSimNanos, self.moduleID)
        self.torqueOutMsg.write(messaging.CmdTorqueBodyMsgPayload(), CurrentSimNanos, self.moduleID)
        self.forceOutMsg.write(messaging.CmdForceBodyMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        r_sun, th = self._write_planets(CurrentSimNanos)
        st = self.scStateInMsg()
        r = _vec(st.r_BN_N)
        v = _vec(st.v_BN_N)
        if not np.any(r):
            return
        C_BN = mrp_to_dcm_BN(st.sigma_BN)
        # geomagnetic field (truth: IGRF-14, degree 13)
        b_ecef = self.igrf.field_ecef(A.eci_to_ecef(r / KM, th))
        self.b_N = A.ecef_to_eci(b_ecef, th)
        mp = messaging.MagneticFieldMsgPayload()
        mp.magField_N = self.b_N.tolist()
        self.magOutMsg.write(mp, CurrentSimNanos, self.moduleID)
        # residual dipole torque  m_res x B
        b_B = C_BN @ self.b_N
        tau_res = np.cross(self.P.adcs["m_res"], b_B)
        # aerodynamics (plate model, rotating atmosphere)
        geo = self.P.geo if self.deployed else self.P.geo_stow
        tau_aero = np.zeros(3)
        f_aero = np.zeros(3)
        h_km = np.linalg.norm(r) / KM - A.R_EARTH
        rho = float(A.atmos_density(h_km)) * self.P.density_scale if self.P.drag else 0.0
        vrel_B = C_BN @ (v - np.cross([0.0, 0.0, A.OMEGA_EARTH], r))
        vn = np.linalg.norm(vrel_B)
        if rho > 0 and vn > 0:
            vh = vrel_B / vn
            for k, p in enumerate(geo.plates):
                c = float(np.dot(p.n, vh))
                if k < 6 and c <= 0:
                    continue
                f = -0.5 * rho * self.P.cd * p.area * abs(c) * vn * vn * vh
                f_aero += f
                tau_aero += np.cross(p.c - self.com, f)
        # solar radiation pressure (plate model; Cr-style absorption/specular split)
        tau_srp = np.zeros(3)
        f_srp = np.zeros(3)
        d_sun = r_sun - r
        self.sunfrac = float(A.sunlight_fraction((r / KM)[None], (r_sun / KM)[None])[0])
        if self.use_srp and self.sunfrac > 0:
            s_B = C_BN @ (d_sun / np.linalg.norm(d_sun))
            pr = A.SOLAR_CONST_1AU / A.C_LIGHT * (A.AU_KM * KM / np.linalg.norm(d_sun)) ** 2 * self.sunfrac
            rho_s = max(0.0, min(1.0, self.srp_cr - 1.0))  # specular share from Cr = 1 + rho_s
            for k, p in enumerate(geo.plates):
                c = float(np.dot(p.n, s_B))
                if k < 6 and c <= 0:
                    continue
                n = p.n if c > 0 else -p.n
                ca = abs(c)
                f = -pr * p.area * ca * ((1 - rho_s) * s_B + 2 * rho_s * ca * n)
                f_srp += f
                tau_srp += np.cross(p.c - self.com, f)
        self.tau.update(aero=tau_aero, srp=tau_srp, res=tau_res)
        tp = messaging.CmdTorqueBodyMsgPayload()
        tp.torqueRequestBody = (tau_aero + tau_srp + tau_res).tolist()
        self.torqueOutMsg.write(tp, CurrentSimNanos, self.moduleID)
        fp = messaging.CmdForceBodyMsgPayload()
        fp.forceRequestBody = (f_aero + f_srp).tolist()
        self.forceOutMsg.write(fp, CurrentSimNanos, self.moduleID)


class FineSunSensor(sysModel.SysModel):
    """CubeSense-class sun sensor: body unit vector with noise inside the FOV.
    Output NavAttMsg.vehSunPntBdy (zero vector = no valid measurement)."""

    def __init__(self, P, rng):
        super().__init__()
        self.rng = rng
        self.axis = P.bsk["sun_axis"]
        self.half_fov = 0.5 * P.bsk["sun_fov_deg"] * A.DEG
        self.sigma = P.bsk["sun_noise_deg"] * A.DEG
        self.scStateInMsg = messaging.SCStatesMsgReader()
        self.sunInMsg = messaging.SpicePlanetStateMsgReader()
        self.eclipseInMsg = messaging.EclipseMsgReader()
        self.sunOutMsg = messaging.NavAttMsg()
        self.valid = False
        self.enabled = True

    def Reset(self, CurrentSimNanos):
        self.sunOutMsg.write(messaging.NavAttMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        st = self.scStateInMsg()
        r = _vec(st.r_BN_N)
        s_N = _vec(self.sunInMsg().PositionVector) - r
        s_B = mrp_to_dcm_BN(st.sigma_BN) @ (s_N / np.linalg.norm(s_N))
        lit = self.eclipseInMsg().shadowFactor > 0.5
        ok = self.enabled and lit and A.angle_between(s_B, self.axis) <= self.half_fov
        out = messaging.NavAttMsgPayload()
        out.timeTag = CurrentSimNanos * 1e-9
        if ok:
            # small-angle noise about two axes perpendicular to the sun vector
            e1 = A.any_perp(s_B)
            e2 = np.cross(s_B, e1)
            n = self.rng.normal(0, self.sigma, 2)
            m = A.unit(s_B + n[0] * e1 + n[1] * e2)
            out.vehSunPntBdy = m.tolist()
        self.valid = bool(ok)
        self.sunOutMsg.write(out, CurrentSimNanos, self.moduleID)


# ========================================================== flight software
class Mekf(sysModel.SysModel):
    """Multiplicative EKF (Markley & Crassidis, ch. 6): x = [dtheta, dbias].

    Measurements: magnetometer vs on-board IGRF (degree igrf_onboard_degree),
    sun sensor vs on-board solar ephemeris, optional star tracker.
    If P.bsk['estimator'] == 'truth', it forwards the true attitude instead
    (useful to separate control errors from knowledge errors in training).
    """

    def __init__(self, P, dt):
        super().__init__()
        self.P = P
        self.dt = dt
        self.mode_truth = P.bsk["estimator"] == "truth"
        dec_year = 2000.0 + (P.jd0 - 2451545.0) / 365.25
        self.igrf = Igrf(dec_year, nmax=P.bsk["igrf_onboard_degree"])
        self.imuInMsg = messaging.IMUSensorMsgReader()
        self.tamInMsg = messaging.TAMSensorBodyMsgReader()
        self.sunInMsg = messaging.NavAttMsgReader()
        self.stInMsg = messaging.STSensorMsgReader()
        self.navTransInMsg = messaging.NavTransMsgReader()
        self.truthInMsg = messaging.SCStatesMsgReader()
        self.attOutMsg = messaging.NavAttMsg()
        self.use_st = P.adcs["use_str"]
        arw = P.bsk["gyro_arw_deg_rt_h"] * A.DEG / 60.0             # rad/sqrt(s)
        brw = P.bsk["gyro_bias_walk_deg_h_rt_h"] * A.DEG / 3600.0 / 60.0  # rad/s/sqrt(s)
        k = P.bsk["mekf_q_gyro_scale"]
        self.sv2, self.su2 = (k * arw) ** 2, (k * max(brw, 1e-9)) ** 2
        self.r_mag = (P.bsk["mag_noise_nt"] * 1e-9) ** 2 + (0.5 * P.bsk["mag_bias_nt"] * 1e-9) ** 2
        self.r_sun = (2.0 * P.bsk["sun_noise_deg"] * A.DEG) ** 2
        self.r_st = (P.bsk["str_noise_arcsec"] / 3600.0 * A.DEG) ** 2
        # QUEST weights a_i ~ 1/sigma_i^2, normalised (sun sensor, magnetometer)
        sig_b = math.sqrt(self.r_mag) / 30e-6
        ws, wb = 1.0 / self.r_sun, 1.0 / sig_b ** 2
        self.w_quest = (ws / (ws + wb), wb / (ws + wb))
        self.initialised = False
        self.active = False       # set by the executive once the OBC runs ADCS
        self.C_BN = np.eye(3)
        self.bias = np.zeros(3)
        self.Pcov = np.diag([(10 * A.DEG) ** 2] * 3 + [(0.02 * A.DEG) ** 2] * 3)
        self.omega = np.zeros(3)
        self.rate_lpf_s = 0.0
        self.err_deg = float("nan")
        self.n_updates = dict(mag=0, sun=0, st=0)

    def Reset(self, CurrentSimNanos):
        self.attOutMsg.write(messaging.NavAttMsgPayload(), CurrentSimNanos, self.moduleID)

    def _refs(self, t_nanos):
        tr = self.navTransInMsg()
        r = _vec(tr.r_BN_N)
        jd = self.P.jd0 + t_nanos * 1e-9 / 86400.0
        th = float(A.gmst(jd))
        b_N = A.ecef_to_eci(self.igrf.field_ecef(A.eci_to_ecef(r / KM, th)), th)
        s_N = A.sun_position_eci(jd) * KM - r
        return b_N, s_N / np.linalg.norm(s_N)

    def _triad(self, b_B, b_N, s_B, s_N):
        return align_constrain(s_B, s_N, b_B, b_N).T  # [NB].T = [BN] (sun primary)

    def _quest(self, b_B, b_N, s_B, s_N):
        """PDR s08 closed-form QUEST for two observations (sun, field); returns [BN]."""
        return quest2(A.unit(s_B), A.unit(s_N), A.unit(b_B), A.unit(b_N), self.w_quest)

    def restart(self):
        """ADCS power cycle: the filter starts over from QUEST."""
        self.initialised = False
        self.bias = np.zeros(3)
        self.err_deg = float("nan")

    def _update(self, z_B, ref_N, R):
        """Vector measurement update; z_B, ref_N unit vectors."""
        h = self.C_BN @ ref_N
        H = np.zeros((3, 6))
        H[:, :3] = skew(h)
        S = H @ self.Pcov @ H.T + R * np.eye(3)
        K = self.Pcov @ H.T @ np.linalg.inv(S)
        dx = K @ (z_B - h)
        self.Pcov = (np.eye(6) - K @ H) @ self.Pcov
        self._apply(dx)

    def _apply(self, dx):
        dth = dx[:3]
        self.C_BN = (np.eye(3) - skew(dth)) @ self.C_BN
        u, _, vt = np.linalg.svd(self.C_BN)
        self.C_BN = u @ vt
        self.bias += dx[3:]

    def UpdateState(self, CurrentSimNanos):
        truth = self.truthInMsg()
        C_true = mrp_to_dcm_BN(truth.sigma_BN)
        out = messaging.NavAttMsgPayload()
        out.timeTag = CurrentSimNanos * 1e-9
        gyro = _vec(self.imuInMsg().AngVelPlatform)
        if self.mode_truth:
            self.initialised = self.active
            self.C_BN = C_true
            self.bias = np.zeros(3)
            out.sigma_BN = list(truth.sigma_BN)
            out.omega_BN_B = list(truth.omega_BN_B)
            self.err_deg = 0.0
            self.attOutMsg.write(out, CurrentSimNanos, self.moduleID)
            return
        b_meas = _vec(self.tamInMsg().tam_B)
        s_meas = _vec(self.sunInMsg().vehSunPntBdy)
        s_ok = np.linalg.norm(s_meas) > 0.5
        b_ok = np.linalg.norm(b_meas) > 1e-7
        if self.active:
            b_N, s_N = self._refs(CurrentSimNanos)
            if not self.initialised:
                if s_ok and b_ok:
                    self.C_BN = self._quest(b_meas, b_N, s_meas, s_N)
                    self.bias = np.zeros(3)
                    sb = max(0.01 * A.DEG, 2.0 * self.P.bsk["gyro_bias_deg_h"] * A.DEG / 3600.0)
                    self.Pcov = np.diag([(3 * A.DEG) ** 2] * 3 + [sb ** 2] * 3)
                    self.initialised = True
            else:
                # --- propagate with gyro minus bias over dt
                w = gyro - self.bias
                ang = np.linalg.norm(w) * self.dt
                if ang > 1e-12:
                    k = w / np.linalg.norm(w)
                    Kx = skew(k)
                    Phi_a = np.eye(3) - math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx
                else:
                    Phi_a = np.eye(3)
                self.C_BN = Phi_a @ self.C_BN
                F = np.zeros((6, 6))
                F[:3, :3] = -skew(w)
                F[:3, 3:] = -np.eye(3)
                Phi = np.eye(6) + F * self.dt
                Q = np.zeros((6, 6))
                Q[:3, :3] = (self.sv2 * self.dt + self.su2 * self.dt ** 3 / 3) * np.eye(3)
                Q[:3, 3:] = Q[3:, :3] = -(self.su2 * self.dt ** 2 / 2) * np.eye(3)
                Q[3:, 3:] = self.su2 * self.dt * np.eye(3)
                self.Pcov = Phi @ self.Pcov @ Phi.T + Q
                # --- measurement updates
                if b_ok:
                    self._update(b_meas / np.linalg.norm(b_meas), A.unit(b_N),
                                 self.r_mag / max(np.dot(b_N, b_N), 1e-18))
                    self.n_updates["mag"] += 1
                if s_ok:
                    self._update(s_meas, s_N, self.r_sun)
                    self.n_updates["sun"] += 1
                if self.use_st:
                    st = self.stInMsg()
                    if st.timeTag > 0:
                        q = _vec(st.qInrtl2Case)  # [b0 b1 b2 b3], case == body
                        C_st = np.asarray(rbk.EP2C(q))
                        dC = C_st @ self.C_BN.T
                        dth = 0.5 * np.array([dC[1, 2] - dC[2, 1], dC[2, 0] - dC[0, 2], dC[0, 1] - dC[1, 0]])
                        H = np.zeros((3, 6))
                        H[:, :3] = np.eye(3)
                        S = H @ self.Pcov @ H.T + self.r_st * np.eye(3)
                        K = self.Pcov @ H.T @ np.linalg.inv(S)
                        self.Pcov = (np.eye(6) - K @ H) @ self.Pcov
                        self._apply(K @ dth)
                        self.n_updates["st"] += 1
                self.Pcov = 0.5 * (self.Pcov + self.Pcov.T)
        if self.initialised:
            w_raw = gyro - self.bias
            if self.rate_lpf_s > 0:   # fine-pointing rate filter (set by the ADCS in NADIR fine settle)
                a = self.dt / (self.rate_lpf_s + self.dt)
                self.omega = self.omega + a * (w_raw - self.omega)
            else:
                self.omega = w_raw
            out.sigma_BN = dcm_to_mrp(self.C_BN).tolist()
            out.omega_BN_B = self.omega.tolist()
            dC = self.C_BN @ C_true.T
            self.err_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dC) - 1) / 2))))
        else:
            out.sigma_BN = list(truth.sigma_BN)  # unused while not initialised (control is gated off)
            out.omega_BN_B = gyro.tolist()
            self.err_deg = float("nan")
        self.attOutMsg.write(out, CurrentSimNanos, self.moduleID)


def quest2(b1, r1, b2, r2, w):
    """QUEST with two observations, the closed form of PDR s08 (Shuster):
    lambda_max, alpha, gamma, chi -> q_opt = [gamma, chi]/norm, scalar first.
    b_i body vectors, r_i reference (inertial) vectors, w = (a1, a2). Returns [BN] = A(q)."""
    a1, a2 = w
    B = a1 * np.outer(b1, r1) + a2 * np.outer(b2, r2)
    S = B + B.T
    s = np.trace(B)
    z = np.array([B[1, 2] - B[2, 1], B[2, 0] - B[0, 2], B[0, 1] - B[1, 0]])
    lam = math.sqrt(max(0.0, a1 ** 2 + a2 ** 2 + 2 * a1 * a2 * (
        np.dot(b1, b2) * np.dot(r1, r2) + np.linalg.norm(np.cross(b1, b2)) * np.linalg.norm(np.cross(r1, r2)))))
    adjS = np.linalg.det(S) * np.linalg.inv(S) if abs(np.linalg.det(S)) > 1e-12 else _adj(S)
    alpha = lam ** 2 - s ** 2 + np.trace(adjS)
    gamma = alpha * (lam + s) - np.linalg.det(S)
    chi = (alpha * np.eye(3) + (lam - s) * S + S @ S) @ z
    n = math.sqrt(gamma ** 2 + float(chi @ chi))
    if n < 1e-9:   # 180 deg case: fall back to TRIAD
        return align_constrain(b1, r1, b2, r2).T
    q0, qv = gamma / n, chi / n
    return (q0 ** 2 - qv @ qv) * np.eye(3) + 2 * np.outer(qv, qv) - 2 * q0 * skew(qv)


def _adj(M):
    C = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            m = np.delete(np.delete(M, i, 0), j, 1)
            C[i, j] = (-1) ** (i + j) * np.linalg.det(m)
    return C.T


class Guidance(sysModel.SysModel):
    """Reference attitude from the pointing laws (docs/governing_equations.md, section 7)."""

    SUN, IMAGING, DOWNLINK, SAFE, NADIR_IDLE, DETUMBLE, TUMBLE = range(7)

    def __init__(self, P):
        super().__init__()
        self.P = P
        self.navTransInMsg = messaging.NavTransMsgReader()
        self.attRefOutMsg = messaging.AttRefMsg()
        self.mode = self.SUN
        self.roll = 0.0
        self.gs = 0               # downlink station index (P.stations)
        self.C_RN = np.eye(3)
        self.yaw_steering = P.bsk["yaw_steering"]

    def law(self, mode, t, r, v, roll=0.0, gs=None):
        """DCM [NR] (reference -> inertial) for the mode at time t (s from epoch); r, v in km, km/s."""
        P = self.P
        jd = P.jd0 + t / 86400.0
        nadir = -A.unit(r)
        if mode in (self.IMAGING, self.NADIR_IDLE):
            hh = A.unit(np.cross(r, v))
            look = math.cos(roll) * nadir + math.sin(roll) * hh
            # PDR s08: the ground must move along the detector's along-track axis -> yaw steering
            # aligns that axis with the ground-relative velocity (Earth rotation removed)
            track = v - np.cross([0.0, 0.0, A.OMEGA_EARTH], r) if self.yaw_steering else np.cross(hh, -nadir)
            return align_constrain(P.ax_img, look, secondary_axis(P.ax_img, P.ax_track), track)
        sun_hat = A.unit(A.sun_position_eci(jd))
        if mode == self.DOWNLINK:
            th = float(A.gmst(jd))
            st = P.stations[self.gs if gs is None else gs]
            g = A.ecef_to_eci(st["ecef"], th)
            # secondary: along-track axis toward the velocity. A Sun secondary spins the body about the
            # patch axis near zenith (3+ deg/s); the patch beam is symmetric, so yaw is free.
            return align_constrain(P.ax_ant, g - r, secondary_axis(P.ax_ant, P.ax_track), v)
        return align_constrain(P.ax_sun, sun_hat, secondary_axis(P.ax_sun, np.array([1.0, 0, 0])), nadir)

    def Reset(self, CurrentSimNanos):
        self.attRefOutMsg.write(messaging.AttRefMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        tr = self.navTransInMsg()
        r = _vec(tr.r_BN_N) / KM
        v = _vec(tr.v_BN_N) / KM
        if not np.any(r):
            return
        t = CurrentSimNanos * 1e-9
        h = 1.0
        NR0 = self.law(self.mode, t, r, v, self.roll)
        NR1 = self.law(self.mode, t + h, r + v * h, v, self.roll)
        # omega_RN in N: from d/dt [NR] = [omega_RN~] [NR]
        dC = NR1 @ NR0.T
        w_N = 0.5 * np.array([dC[2, 1] - dC[1, 2], dC[0, 2] - dC[2, 0], dC[1, 0] - dC[0, 1]]) / h
        self.C_RN = NR0.T
        ref = messaging.AttRefMsgPayload()
        ref.sigma_RN = dcm_to_mrp(self.C_RN).tolist()
        ref.omega_RN_N = w_N.tolist()
        ref.domega_RN_N = [0.0, 0.0, 0.0]
        self.attRefOutMsg.write(ref, CurrentSimNanos, self.moduleID)


class BDot(sysModel.SysModel):
    """B-dot detumbling on the EPS MCU: m = -(k/|B|^2) dB/dt, per-axis saturation."""

    def __init__(self, P, k_bdot):
        super().__init__()
        self.k = k_bdot
        self.lim = np.array([t.m_max * P.adcs["mtq_duty_max"] for t in P.tq])
        self.tamInMsg = messaging.TAMSensorBodyMsgReader()
        self.dipoleOutMsg = messaging.MTBCmdMsg()
        self.b_prev = None
        self.t_prev = None
        self.m = np.zeros(3)
        self.a1 = P.bsk["bdot_lpf_a1"]   # PDR s08: B_hat_k = a1 B_hat_k-1 + (1 - a1) B_k
        self.b_filt = None

    def Reset(self, CurrentSimNanos):
        self.dipoleOutMsg.write(messaging.MTBCmdMsgPayload(), CurrentSimNanos, self.moduleID)

    def restart(self):
        """Forget the field history (after a reset or power cycle)."""
        self.b_prev = self.t_prev = self.b_filt = None
        self.m = np.zeros(3)

    def UpdateState(self, CurrentSimNanos):
        raw = _vec(self.tamInMsg().tam_B)
        t = CurrentSimNanos * 1e-9
        if not np.any(raw):
            return
        self.b_filt = raw if self.b_filt is None else self.a1 * self.b_filt + (1.0 - self.a1) * raw
        b = self.b_filt
        if self.b_prev is not None and t > self.t_prev and np.dot(b, b) > 0:
            bdot = (b - self.b_prev) / (t - self.t_prev)
            m = -self.k / np.dot(b, b) * bdot
            s = 1.0
            for i in range(3):
                if abs(m[i]) > self.lim[i]:
                    s = min(s, self.lim[i] / abs(m[i]))
            self.m = m * s
        self.b_prev, self.t_prev = b, t
        out = messaging.MTBCmdMsgPayload()
        out.mtbDipoleCmds = self.m.tolist()
        self.dipoleOutMsg.write(out, CurrentSimNanos, self.moduleID)


class GyroNav(sysModel.SysModel):
    """Rate-only navigation for SUN_ACQUIRE / SAFE_SUN: gyro minus the last bias the
    MEKF knew (zero after an ADCS reset). Output NavAttMsg.omega_BN_B."""

    def __init__(self):
        super().__init__()
        self.imuInMsg = messaging.IMUSensorMsgReader()
        self.navOutMsg = messaging.NavAttMsg()
        self.bias = np.zeros(3)

    def Reset(self, CurrentSimNanos):
        self.navOutMsg.write(messaging.NavAttMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        out = messaging.NavAttMsgPayload()
        out.timeTag = CurrentSimNanos * 1e-9
        out.omega_BN_B = (_vec(self.imuInMsg().AngVelPlatform) - self.bias).tolist()
        self.navOutMsg.write(out, CurrentSimNanos, self.moduleID)


class SunSelect(sysModel.SysModel):
    """Sun heading for sunSafePoint: the fine sun sensor when valid and allowed, else the
    coarse-sun-sensor weighted least squares (cssWlsEst). SAFE_SUN uses the CSS only."""

    def __init__(self):
        super().__init__()
        self.fssInMsg = messaging.NavAttMsgReader()
        self.cssInMsg = messaging.NavAttMsgReader()
        self.sunOutMsg = messaging.NavAttMsg()
        self.css_only = False
        self.source = "none"

    def Reset(self, CurrentSimNanos):
        self.sunOutMsg.write(messaging.NavAttMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        f = _vec(self.fssInMsg().vehSunPntBdy)
        c = _vec(self.cssInMsg().vehSunPntBdy)
        out = messaging.NavAttMsgPayload()
        out.timeTag = CurrentSimNanos * 1e-9
        if not self.css_only and np.linalg.norm(f) > 0.5:
            out.vehSunPntBdy, self.source = f.tolist(), "fss"
        elif np.linalg.norm(c) > 0.1:
            out.vehSunPntBdy, self.source = A.unit(c).tolist(), "css"
        else:
            self.source = "none"
        self.sunOutMsg.write(out, CurrentSimNanos, self.moduleID)


class GuidMux(sysModel.SysModel):
    """Selects the attitude-guidance message the controller follows:
    0 = sunSafePoint (sun heading + gyro), 1 = MEKF + pointing law (attTrackingError)."""

    SUN_SAFE, TRACK = 0, 1

    def __init__(self):
        super().__init__()
        self.inMsgs = [messaging.AttGuidMsgReader(), messaging.AttGuidMsgReader()]
        self.guidOutMsg = messaging.AttGuidMsg()
        self.sel = self.SUN_SAFE
        self.err = 0.0      # principal-angle error of the selected guidance [rad]
        self.rate_err = 0.0  # |omega_BR| [rad/s]

    def Reset(self, CurrentSimNanos):
        self.guidOutMsg.write(messaging.AttGuidMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        g = self.inMsgs[self.sel]()
        sig = _vec(g.sigma_BR)
        self.err = 4.0 * math.atan(float(np.linalg.norm(sig)))
        self.rate_err = float(np.linalg.norm(_vec(g.omega_BR_B)))
        self.guidOutMsg.write(g, CurrentSimNanos, self.moduleID)


class OrbitKeeper(sysModel.SysModel):
    """On-board orbit knowledge (PDR s07 fault table, "No GNSS fix": propagate the orbit from
    the last fix). With a fresh fix the GNSS solution passes through. Without one, the last fix
    is propagated with a J2 two-body model (RK4); the truth has J2..J6 and drag, so the
    propagated position drifts from the truth as it would on board."""

    def __init__(self, step_s):
        super().__init__()
        self.navInMsg = messaging.NavTransMsgReader()
        self.truthInMsg = messaging.SCStatesMsgReader()
        self.navOutMsg = messaging.NavTransMsg()
        self.fix_ok = True
        self.step = step_s
        self.r = self.v = None     # propagated state [km, km/s]
        self.t_fix = 0.0           # time of the last fix [s]
        self.err_km = 0.0          # |propagated - true| position [km]

    @staticmethod
    def _acc(r):
        rn = float(np.linalg.norm(r))
        k = 1.5 * A.J_ZONAL[2] * (A.R_EARTH / rn) ** 2
        z2 = (r[2] / rn) ** 2
        return -A.MU_EARTH / rn ** 3 * r * (1.0 + k * (np.array([1.0, 1.0, 3.0]) - 5.0 * z2))

    def _rk4(self, r, v, h):
        a1 = self._acc(r)
        r2, v2 = r + 0.5 * h * v, v + 0.5 * h * a1
        a2 = self._acc(r2)
        r3, v3 = r + 0.5 * h * v2, v + 0.5 * h * a2
        a3 = self._acc(r3)
        r4, v4 = r + h * v3, v + h * a3
        a4 = self._acc(r4)
        return (r + h / 6.0 * (v + 2 * v2 + 2 * v3 + v4),
                v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4))

    def Reset(self, CurrentSimNanos):
        self.navOutMsg.write(messaging.NavTransMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        t = CurrentSimNanos * 1e-9
        g = self.navInMsg()
        out = messaging.NavTransMsgPayload()
        out.timeTag = t
        if self.fix_ok or self.r is None:
            self.r, self.v = _vec(g.r_BN_N) / KM, _vec(g.v_BN_N) / KM
            self.t_fix = t
            out.r_BN_N, out.v_BN_N = list(g.r_BN_N), list(g.v_BN_N)
        else:
            self.r, self.v = self._rk4(self.r, self.v, self.step)
            out.r_BN_N, out.v_BN_N = (self.r * KM).tolist(), (self.v * KM).tolist()
        self.err_km = float(np.linalg.norm(_vec(out.r_BN_N) / KM - _vec(self.truthInMsg().r_BN_N) / KM))
        self.navOutMsg.write(out, CurrentSimNanos, self.moduleID)


class RateLimiter(sysModel.SysModel):
    """Limits the magnitude of the total commanded body rate during slews.

    mrpSteering saturates omega_BR per axis (an arctan on each MRP component), so a slew that
    needs all three axes can command up to sqrt(3) * omega_max, and the reference rate
    omega_RN (ground-station tracking) comes on top of that. The wheel momentum budget is
    set by |omega_BN|, so the steering command omega_B*R is scaled down until
    |omega_B*R + omega_RN| <= w_max (its rate derivative is scaled by the same factor)."""

    def __init__(self, w_max):
        super().__init__()
        self.rateInMsg = messaging.RateCmdMsgReader()
        self.guidInMsg = messaging.AttGuidMsgReader()
        self.rateOutMsg = messaging.RateCmdMsg()
        self.w_max = w_max
        self.scale = 1.0

    def Reset(self, CurrentSimNanos):
        self.rateOutMsg.write(messaging.RateCmdMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        r = self.rateInMsg()
        a = _vec(r.omega_BastR_B)
        b = _vec(self.guidInMsg().omega_RN_B)
        s = 1.0
        if float(np.linalg.norm(a + b)) > self.w_max:
            # largest s in [0, 1] with |s a + b| <= w_max
            aa, ab, bb = float(a @ a), float(a @ b), float(b @ b) - self.w_max ** 2
            disc = ab * ab - aa * bb
            s = 0.0 if (aa <= 0.0 or disc < 0.0 or bb > 0.0) else min(1.0, max(0.0, (-ab + math.sqrt(disc)) / aa))
        self.scale = s
        out = messaging.RateCmdMsgPayload()
        out.omega_BastR_B = (s * a).tolist()
        out.omegap_BastR_B = (s * _vec(r.omegap_BastR_B)).tolist()
        self.rateOutMsg.write(out, CurrentSimNanos, self.moduleID)


class CaptureMonitor(sysModel.SysModel):
    """Imaging stability (PDR s08 pointing requirements), sampled at the dynamics rate while a
    capture runs: true pointing error and the change of body rate since capture start, over the
    capture (blur, <= 0.095 deg/s) and within any band window (colour banding, <= 0.005 deg/s)."""

    def __init__(self, band_window_s):
        super().__init__()
        self.scStateInMsg = messaging.SCStatesMsgReader()
        self.armed = False
        self.band_w = band_window_s
        self.samples = []   # (t, omega_B)

    def Reset(self, CurrentSimNanos):
        pass

    def arm(self):
        """Start recording the true body rate (capture start)."""
        self.armed, self.samples = True, []

    def disarm(self):
        """Stop recording and return the stability metrics of the capture."""
        self.armed = False
        sm = self.samples
        if len(sm) < 2:
            return None
        t = np.array([x[0] for x in sm])
        w = np.array([x[1] for x in sm])
        dw_cap = float(np.max(np.linalg.norm(w - w[0], axis=1)))
        dw_band = 0.0
        j = 0
        for i in range(len(t)):          # max |w(t2)-w(t1)| with t2 - t1 <= band window
            while t[i] - t[j] > self.band_w:
                j += 1
            seg = w[j:i + 1]
            dw_band = max(dw_band, float(np.max(np.linalg.norm(seg - w[i], axis=1))))
        return dict(mon_t0=float(t[0]), mon_t1=float(t[-1]), dw_capture=dw_cap, dw_band=dw_band,
                    w_mean=float(np.mean(np.linalg.norm(w, axis=1))))

    def UpdateState(self, CurrentSimNanos):
        if self.armed:
            self.samples.append((CurrentSimNanos * 1e-9, _vec(self.scStateInMsg().omega_BN_B).copy()))


class WheelSpeedHold:
    """Wheels in speed-control mode for the capture (PDR s08: constant rate, no angular
    acceleration). At the latch it estimates, without the noisy gyro in the loop:
      * the external torque, from the trend of the total momentum H_B = I w_est + G h_w over the
        last hist_s of closed-loop pointing (tachometers are precise): tau = dH_B/dt + w x H_B;
    During the hold the motor torques make G hdot_w = -w x (I w + G h_w) + tau_est, so the body
    keeps its rate (a ramp to remove a known rate error, capped below the banding limit, is kept
    for future use: dw_left). Friction is removed by the
    wheel's own speed loop (modelled with the simulator's friction parameters)."""

    def __init__(self, Gs, I, js, f_coulomb, c_viscous, speed_reader, guid_reader, nav_reader, n_rw,
                 dt, band_limit, band_window, hist_s=30.0, band_frac=0.6):
        self.G = np.asarray(Gs)
        self.Gp = np.linalg.pinv(self.G)
        self.I = np.asarray(I)
        self.js, self.fc, self.cv = js, f_coulomb, c_viscous
        self.speed, self.guid, self.nav = speed_reader, guid_reader, nav_reader
        self.n = n_rw
        self.dt = dt
        self.nh = max(4, int(hist_s / dt))
        self.a_cap = band_frac * band_limit / band_window
        self.hist = []              # (t, H_B, w_est, w_ref)
        self.w_ref = np.zeros(3)
        self.tau = np.zeros(3)
        self.dw_left = np.zeros(3)
        self.compensate = True

    def sample(self, t):
        """Called every FSW cycle while the loop is closed near the target."""
        Om = _vec(self.speed().wheelSpeeds)[: self.n]
        w = _vec(self.nav().omega_BN_B)
        H = self.I @ w + self.G @ (self.js * Om)
        g = self.guid()
        self.hist.append((t, H, w, _vec(g.omega_RN_B)))
        if len(self.hist) > self.nh:
            self.hist.pop(0)

    def clear(self):
        """Drop the momentum history."""
        self.hist = []

    def latch(self):
        """Latch the reference rate and the external-torque estimate at capture start."""
        g = self.guid()
        self.w_ref = _vec(g.omega_RN_B)
        self.tau = np.zeros(3)
        self.dw_left = np.zeros(3)
        if self.compensate and len(self.hist) >= 8:
            t = np.array([x[0] for x in self.hist])
            H = np.array([x[1] for x in self.hist])
            W = np.array([x[2] for x in self.hist])
            tc = t - t.mean()
            slope = (tc[:, None] * (H - H.mean(0))).sum(0) / (tc ** 2).sum()
            Hm = H.mean(0)
            wm = W.mean(0)
            self.tau = slope + np.cross(wm, Hm)
            # no rate-error ramp: in closed loop the mean estimated rate error is the gyro-bias
            # estimate error, not a true rate error (the attitude loop keeps the true mean at w_ref)
        self.w_now = self.w_ref - self.dw_left

    def torque(self):
        """Wheel motor torques that hold the latched body rate."""
        Om = _vec(self.speed().wheelSpeeds)[: self.n]
        hw = self.G @ (self.js * Om)
        # ramp the residual rate error out at a capped acceleration
        a = np.zeros(3)
        n = np.linalg.norm(self.dw_left)
        if n > 1e-9:
            step = min(n, self.a_cap * self.dt)
            a = self.dw_left / n * step / self.dt
            self.dw_left = self.dw_left - a * self.dt
        w = self.w_ref - self.dw_left
        hdot_b = -np.cross(w, self.I @ w + hw) + self.tau - self.I @ a   # wheels absorb tau, give I a
        u = self.Gp @ hdot_b
        u = u + self.fc * np.sign(Om) + self.cv * Om
        return u


class ActuatorGate(sysModel.SysModel):
    """Selects what reaches the actuators: off / B-dot / wheels + MTB dumping."""

    OFF, BDOT, MISSION, WHEELS, HOLD, FREEZE = range(6)   # MISSION = wheels + magnetic unloading
    NAME = ["OFF", "BDOT", "WHEELS+MTQ", "WHEELS", "HOLD", "TORQUE-HOLD"]

    def __init__(self, n_rw):
        super().__init__()
        self.n_rw = n_rw
        self.rwCmdInMsg = messaging.ArrayMotorTorqueMsgReader()      # wheels + MTQ feedforward
        self.rwCmdNoFfInMsg = messaging.ArrayMotorTorqueMsgReader()  # wheels alone
        self.bdotInMsg = messaging.MTBCmdMsgReader()
        self.dumpInMsg = messaging.MTBCmdMsgReader()
        self.rwCmdOutMsg = messaging.ArrayMotorTorqueMsg()
        self.mtbCmdOutMsg = messaging.MTBCmdMsg()
        self.state = self.OFF
        self.u = np.zeros(n_rw)
        self.m = np.zeros(3)
        self.override_u = None   # RL / manual hook: wheel torques [N m]
        self.override_m = None   # RL / manual hook: dipoles [A m^2]
        self.rw_ok = np.ones(n_rw)   # 0 = wheel unpowered (fault injection)
        self.mtq_ok = True
        self.hist = []            # recent wheel commands (closed loop) for the capture torque hold
        self.hist_n = 20
        self.u_frozen = np.zeros(n_rw)
        self.speed_model = None
        self.sample_hold = False   # FSW: collect history for the capture hold (fine pointing)
        self.hold_model = "mean"   # mean = frozen mean of the fine-pointing torques | speed = wheel speed model

    def freeze(self):
        """Capture hold (PDR: constant rate, no angular acceleration during the capture).
        With a speed model (wheels in speed-control mode) each wheel follows the momentum the rigid
        body needs to keep the reference rate, friction removed by the wheel's own loop; otherwise
        the torques are frozen at their recent mean. Either way no gyro noise enters."""
        self.u_frozen = np.mean(self.hist, axis=0) if self.hist else np.zeros(self.n_rw)
        if self.speed_model is not None and self.hold_model == "speed":
            self.speed_model.latch()
        self.state = self.FREEZE

    def Reset(self, CurrentSimNanos):
        self.rwCmdOutMsg.write(messaging.ArrayMotorTorqueMsgPayload(), CurrentSimNanos, self.moduleID)
        self.mtbCmdOutMsg.write(messaging.MTBCmdMsgPayload(), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        u = np.zeros(self.n_rw)
        m = np.zeros(3)
        if self.state == self.BDOT:
            m = _vec(self.bdotInMsg().mtbDipoleCmds)[:3]
        elif self.state == self.MISSION:
            u = _vec(self.rwCmdInMsg().motorTorque)[: self.n_rw]
            m = _vec(self.dumpInMsg().mtbDipoleCmds)[:3]
        elif self.state == self.WHEELS:
            u = _vec(self.rwCmdNoFfInMsg().motorTorque)[: self.n_rw]
        elif self.state == self.FREEZE:
            u = self.speed_model.torque() if (self.speed_model is not None and self.hold_model == "speed") \
                else self.u_frozen.copy()
        if self.speed_model is not None and self.sample_hold and self.state in (self.WHEELS, self.MISSION):
            self.speed_model.sample(CurrentSimNanos * 1e-9)
        elif self.speed_model is not None and self.state not in (self.FREEZE,):
            self.speed_model.clear()
        if self.state in (self.WHEELS, self.MISSION) and self.sample_hold:
            self.hist.append(u.copy())       # closed-loop commands in fine pointing
            if len(self.hist) > self.hist_n:
                self.hist.pop(0)
        elif self.state != self.FREEZE:
            self.hist = []
        if self.override_u is not None:
            u = np.asarray(self.override_u, float)
        if self.override_m is not None:
            m = np.asarray(self.override_m, float)
        u = u * self.rw_ok
        if not self.mtq_ok:
            m = np.zeros(3)
        self.u, self.m = u, m
        a = messaging.ArrayMotorTorqueMsgPayload()
        a.motorTorque = u.tolist()
        self.rwCmdOutMsg.write(a, CurrentSimNanos, self.moduleID)
        b = messaging.MTBCmdMsgPayload()
        b.mtbDipoleCmds = m.tolist()
        self.mtbCmdOutMsg.write(b, CurrentSimNanos, self.moduleID)

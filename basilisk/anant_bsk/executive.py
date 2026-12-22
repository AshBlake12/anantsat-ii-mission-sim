"""Mission executive. Runs at simulation.dt_s inside Basilisk: steps the flight
software (flightsw.py), then runs the power, thermal, payload, link and data models
on the true attitude from the Basilisk dynamics, and logs the timeline.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from Basilisk.architecture import messaging, sysModel

from . import astro as A
from . import flightsw as FS
from .bsk_modules import ActuatorGate, GuidMux, mrp_to_dcm_BN, _vec
from .flightsw import F_OFF, FlightSoftware
from .planner import ACTIVE, DONE, DOWNLINK, IMAGING, PENDING, SKIPPED

PH_INHIBIT, PH_DETUMBLE, PH_MISSION = range(3)
SUN, IMG, DL, SAFE, NADIR_IDLE, DETUMBLE, TUMBLE = range(7)
MODE_NAME = ["SUN-POINT", "IMAGING", "DOWNLINK", "SAFE", "NADIR-IDLE", "DETUMBLE", "TUMBLING"]
RAIL_NAME = ["5V_PAY   (imager)", "5V_TTC   (S-band PA)", "3V3_OBC  (Zynq SOM, GNSS)", "3V3_ADCS (gyro, sun sensors)",
             "Vsys_RW  (wheels)", "3V3_AON  (EPS MCU, beacon, mag)", "5V_AON   (magnetorquer drivers)",
             "Vsys     (heater, burn wires)"]


def dcm_angle(C1, C2):
    return math.acos(max(-1.0, min(1.0, (np.trace(C1 @ C2.T) - 1.0) / 2.0)))


class Table:
    """Column store for timeline.csv: named columns with their print precision."""
    def __init__(self):
        self.cols = []  # [name, decimals, list]
        self._idx = {}

    def add(self, name, dec):
        self._idx[name] = len(self.cols)
        self.cols.append([name, dec, []])

    def push(self, name, v):
        self.cols[self._idx[name]][2].append(float(v))


class Executive(sysModel.SysModel):
    """Per-step mission model inside Basilisk: runs the flight software, then the power,
    thermal, payload, link and data models on the true attitude, and logs the timeline."""
    def __init__(self, P, plan, h):
        """h: dict of handles (sc, env, fss, mekf, guid, gate, bdot, rwEff, imu, mag, vc_msg, n_rw, mtb_cfg)."""
        super().__init__()
        self.P, self.plan, self.h = P, plan, h
        self.scStateInMsg = messaging.SCStatesMsgReader()
        self.eclipseInMsg = messaging.EclipseMsgReader()
        self.rwInMsgs = [messaging.RWConfigLogMsgReader() for _ in range(h["n_rw"])]
        self.rwSpeedInMsg = messaging.RWSpeedMsgReader()
        self.attGuidInMsg = messaging.AttGuidMsgReader()
        self.ggInMsg = messaging.GravityGradientMsgReader()
        self.imuInMsg = messaging.IMUSensorMsgReader()
        self.p_solar_prev = 0.0
        launch = P.fp["launch"]
        self.launch = launch
        self.phase = PH_INHIBIT if launch else PH_MISSION
        self.deployed = not launch
        self.t_mission = -1.0 if launch else 0.0
        self.t_det_start = self.t_det_end = -1.0
        self.t_below = 0.0
        self.wheels_on_t = None
        self.in_safe = False
        self.next_task = 0
        self.tasks = plan.tasks
        self.events = []
        self.orbits = []
        self.cur_orbit = self._new_orbit(0.0)
        self.prev_state = ""
        self.prev_ecl = None
        self.prev_vis = None
        self.prev_task_active = -1
        self.bat = P.bat
        self.ps = P.ps
        self.panel_th = [type(P.pth)(**P.pth.__dict__) for _ in range(4)]
        self.alb_cache = None
        self.k = 0
        self.tb = Table()
        self._cols()
        self.acc = dict(e_pa=0, e_bcn=0, mtq_e=0, e_adcs=0, e_obc=0, e_ttc=0, e_eps=0, e_img=0, e_htr=0, e_avail=0,
                        e_gen=0, e_load=0, e_curt=0, e_unmet=0, e_alb=0, t_eclipse=0, t_img=0, t_dl=0, t_slew=0,
                        down_total=0, imaged_total=0, ro_total=0, t_ro=0, t_sun_fov=0, sun_fov_max=0, e_wheels=0)
        self.soc_min, self.soc_max = 1.0, 0.0
        self.sun_fov_run, self.sun_fov_flag, self.sun_img_min = 0.0, False, math.pi
        self.rail_e = [0.0] * 8
        self.rail_pk = [0.0] * 8
        self.hw_max = 0.0
        self.wheel_sat_flag = False
        self.perr_hist = []        # (t, perr, mode) while in mission
        self.est_hist = []
        self.prev_r = None
        h["deploy"] = self._deploy
        h["kick"] = self._kick
        h["bat"], h["ps"] = P.bat, P.ps
        self.fsw = FlightSoftware(P, plan, h, self.ev)

    # --------------------------------------------------------------- setup
    def _cols(self):
        tb = self.tb
        for n, d in [("t", 0), ("x", 1), ("y", 1), ("z", 1), ("qw", 5), ("qx", 5), ("qy", 5), ("qz", 5), ("sx", 5),
                     ("sy", 5), ("sz", 5), ("gmst", 6), ("lat", 3), ("lon", 3), ("alt", 2), ("mode", 0), ("slew", 0),
                     ("perr", 2), ("sunfrac", 3), ("beta", 2), ("p_solar", 2), ("p_load", 2), ("p_net", 2),
                     ("p_curtail", 2), ("p_albedo", 2), ("soc", 4), ("battery_wh", 2)]:
            tb.add(n, d)
        for f in range(len(self.P.geo.faces)):
            tb.add(f"face_p_{f}", 2)
            tb.add(f"face_inc_{f}", 1)
            tb.add(f"face_lit_{f}", 2)
        for p in range(4):
            tb.add(f"panel_temp_{p}", 1)
        for n, d in [("sun_el_nadir", 1), ("gs_el", 2), ("gs_az", 1), ("gs_range", 0), ("link_rate", 2),
                     ("link_margin", 1), ("cn0", 1), ("stored_gb", 4), ("downlinked_gb", 4), ("imaged_gb", 4),
                     ("imager", 0), ("task", 0), ("camera_gb", 4), ("obc_gb", 4), ("sun_imager_angle", 1),
                     ("sun_axis_angle", 1), ("antenna_gs_angle", 1), ("imager_nadir_angle", 1), ("load_obc", 2),
                     ("load_eps", 2), ("load_ttc", 2), ("load_adcs", 3), ("load_imager", 2), ("load_heater", 2),
                     ("phase", 0), ("wx", 3), ("wy", 3), ("wz", 3), ("wmag", 3), ("mtq_x", 4), ("mtq_y", 4),
                     ("mtq_z", 4), ("mtq_w", 3), ("hw_x", 4), ("hw_y", 4), ("hw_z", 4), ("rpm_x", 0), ("rpm_y", 0),
                     ("rpm_z", 0), ("wheel_w", 3), ("bmag", 2), ("tau_gg", 3), ("tau_aero", 3),
                     # Basilisk-only ADCS columns
                     ("est_err", 3), ("bias_x", 2), ("bias_y", 2), ("bias_z", 2), ("sun_valid", 0),
                     ("u_rw_x", 6), ("u_rw_y", 6), ("u_rw_z", 6), ("tau_srp", 4), ("tau_res", 3),
                     ("w_ref_err", 4), ("ctrl", 0), ("rpm_s", 0), ("u_rw_s", 6),
                     # flight software (PDR s07 / s08)
                     ("sat_mode", 0), ("obc_state", 0), ("adcs_fn", 0), ("adcs_status", 0), ("eps_mode", 0),
                     ("inputs", 0), ("est_guid_err", 3), ("guid_src", 0), ("hw_max_frac", 3), ("gs_id", 0)]:
            tb.add(n, d)

    @staticmethod
    def _new_orbit(t0):
        return dict(n=0, t0=t0, t1=0, eclipse_s=0, sunlit_s=0, e_avail_wh=0, e_gen_wh=0, e_load_wh=0, e_curt_wh=0,
                    p_sunlit_sum=0, soc_min=1, soc_max=0, beta_deg=0, imaging_s=0, downlink_s=0)

    def ev(self, t, kind, detail):
        """Log an event (time [s], kind, text) to events.csv and the console."""
        self.events.append((t, kind, detail))

    def Reset(self, CurrentSimNanos):
        pass

    # ---------------------------------------------------------- deployment
    def _deploy(self, t):
        P, h = self.P, self.h
        sc = h["sc"]
        st = self.scStateInMsg()
        w = _vec(st.omega_BN_B)
        I_old = P.mp_stow.inertia
        H = I_old @ w
        sc.hub.IHubPntBc_B = P.mp_dep.inertia.tolist()
        sc.hub.r_BcB_B = P.mp_dep.com.reshape(3, 1).tolist()
        om = sc.dynManager.getStateObject(sc.hub.nameOfHubOmega)
        om.setState(np.linalg.solve(P.mp_dep.inertia, H).reshape(3, 1).tolist())
        h["env"].set_deployed(True)
        self.deployed = True
        nf = P.n_failed
        self.ev(t, "DEPLOY", f"solar panels released; {nf} panel(s) failed to deploy (stay stowed)" if nf
                else "solar panels deployed (inhibit timer expired)")

    def _kick(self, dw):
        """Fault injection: add a body-rate step (e.g. a collision or a stuck thruster-like event)."""
        sc = self.h["sc"]
        om = sc.dynManager.getStateObject(sc.hub.nameOfHubOmega)
        w = np.array(om.getState()).flatten()
        om.setState((w + dw).reshape(3, 1).tolist())

    # ---------------------------------------------------------- main step
    def _station_view(self, r, gm):
        """Elevation, azimuth, range to every station; returns the best one and the list."""
        P = self.P
        r_ecef = A.eci_to_ecef(r, gm)
        looks = [tuple(float(x) for x in A.look_angles(g["lat"], g["lon"], g["ecef"], r_ecef)) for g in P.stations]
        best = int(np.argmax([lk[1] for lk in looks]))
        return looks, best, r_ecef

    def UpdateState(self, CurrentSimNanos):
        P, h, plan = self.P, self.h, self.plan
        dt = P.dt
        k = self.k
        self.k += 1
        t = CurrentSimNanos * 1e-9
        if k > plan.N:
            return
        st = self.scStateInMsg()
        r = _vec(st.r_BN_N) / 1e3
        v = _vec(st.v_BN_N) / 1e3
        C_BN = mrp_to_dcm_BN(st.sigma_BN)
        C_NB = C_BN.T
        w_B = _vec(st.omega_BN_B)
        jd = P.jd0 + t / 86400.0
        gm = float(A.gmst(jd))
        r_sun = A.sun_position_eci(jd)
        sun_hat = A.unit(r_sun)
        sunfrac = float(A.sunlight_fraction(r[None], r_sun[None])[0])
        flux = A.SOLAR_CONST_1AU / (np.linalg.norm(r_sun - r) / A.AU_KM) ** 2
        eclipse = sunfrac < 0.5
        looks, best, r_ecef = self._station_view(r, gm)
        lat, lon, alt = (float(x) for x in A.ecef_to_geodetic(r_ecef))
        _, _, u_up = A.enu_basis(lat, lon)
        sub_sun_el = math.asin(max(-1.0, min(1.0, float(np.dot(A.eci_to_ecef(sun_hat, gm), u_up)))))
        fsw = self.fsw
        gate, mekf, mux = h["gate"], h["mekf"], h["mux"]

        # ---- what the units measure (inputs to the flight software)
        gyro = _vec(self.imuInMsg().AngVelPlatform)
        jw = P.wheel.h_rated / (6000 * 2 * math.pi / 60)
        Omega = _vec(self.rwSpeedInMsg().wheelSpeeds)[: h["n_rw"]]
        h_wheel = jw * Omega
        gs_i = best
        vis = looks[gs_i][1] >= P.gs_mask
        sun_cam = float(A.angle_between(C_NB @ P.ax_img, sun_hat))
        # true pointing error against what the ADCS is trying to do
        perr = self._true_error(fsw, t, r, v, C_NB, sun_hat)
        sense = SimpleNamespace(
            soc=self.bat.soc(), sunlit=not eclipse and self.p_solar_prev > 0.3, gyro=gyro, gyro_eps=gyro,
            gs_visible=vis, gs_vis_idx=gs_i, hw_frac=float(np.max(np.abs(h_wheel))) / P.wheel.h_rated,
            sun_visible=bool(h["fss"].valid) or h["sunsel"].source == "css", guid_err=mux.err,
            sun_cam_deg=math.degrees(sun_cam), perr_deg=math.degrees(perr))
        fsw.step(t, dt, sense)
        self.deployed = fsw.deployed

        # ---- mode / phase codes for the viewer's orbit and attitude tabs
        sm = fsw.sat_mode()
        fn = fsw.adcs_fn if fsw.adcs_power else F_OFF
        bdot_on = gate.state == ActuatorGate.BDOT
        if sm in (FS.S1, FS.S2):
            mode, self.phase = TUMBLE, PH_INHIBIT
        elif sm == FS.S3:
            mode, self.phase = DETUMBLE, PH_DETUMBLE
        else:
            self.phase = PH_MISSION
            mode = {FS.S6: IMG, FS.S7: DL, FS.S8: SAFE, FS.SURVIVAL: SAFE}.get(sm, SUN)
            if bdot_on or fn in (FS.RATE_DAMP, FS.STANDBY, F_OFF):
                mode = DETUMBLE if bdot_on or fn == FS.RATE_DAMP else mode
        tasks = self.tasks
        active = fsw.cur_task
        in_window = active >= 0 and tasks[active].k0 <= k <= tasks[active].k1
        pointing_fn = fn in (FS.SUN_ACQUIRE, FS.SUN_POINT, FS.NADIR, FS.GS_TRACK, FS.DUMP, FS.SAFE_SUN) \
            and gate.state in (ActuatorGate.WHEELS, ActuatorGate.MISSION, ActuatorGate.FREEZE)
        leop = not pointing_fn
        pointed = (not leop) and perr <= P.tol
        slewing = (not leop) and not pointed
        wheels_active = fsw.adcs_power and gate.state in (ActuatorGate.WHEELS, ActuatorGate.MISSION, ActuatorGate.FREEZE,
                                                           ActuatorGate.HOLD)
        rf_allowed = fsw.beacon_on
        self.in_safe = sm in (FS.S8, FS.SURVIVAL)
        geo = P.geo if self.deployed else P.geo_stow
        NF = len(geo.faces)

        # ---- solar array (true attitude)
        sun_b = C_BN @ sun_hat
        G = flux * sunfrac
        nrm_eci = np.array([C_NB @ f.n for f in geo.faces])
        if P.use_albedo:
            ac = self.alb_cache
            if (ac is None or (t - ac[0]) >= P.albedo_update_s or dcm_angle(C_NB, ac[1]) > 3 * A.DEG
                    or len(ac[2]) != NF):
                ealb, eir = P.erad.irradiance(r, sun_hat, flux, nrm_eci)
                self.alb_cache = (t, C_NB.copy(), ealb, eir)
            ealb, eir = self.alb_cache[2], self.alb_cache[3]
        else:
            ealb, eir = np.zeros(NF), np.zeros(NF)
        cell = P.cell
        p_raw = p_alb_raw = 0.0
        fpw, finc, flit = np.zeros(NF), np.zeros(NF), np.zeros(NF)
        panel_elec = [0.0] * 4
        q_sol = [[0.0, 0.0] for _ in range(4)]
        q_ir = [[0.0, 0.0] for _ in range(4)]
        for f, cf in enumerate(geo.faces):
            c = float(np.dot(cf.n, sun_b))
            finc[f] = math.degrees(math.acos(max(-1.0, min(1.0, c))))
            flit[f] = geo.lit_fraction(cf, sun_b) if G > 0 else 0.0
            e_dir = G * max(0.0, c) * flit[f]
            t_c = self.panel_th[cf.panel].t_k - 273.15 if cf.panel >= 0 else P.body_temp_c
            eta = cell.efficiency(t_c) * cell.derate * cell.degradation
            p_dir = cf.cell_area * eta * e_dir * cell.iam(c)
            p_alb = cf.cell_area * eta * ealb[f] * cell.iam_diffuse
            fpw[f] = (p_dir + p_alb) * P.mppt_eff
            p_raw += p_dir + p_alb
            p_alb_raw += p_alb
            if cf.panel >= 0:
                back = "back" in cf.name
                panel_elec[cf.panel] += p_dir + p_alb
                q_sol[cf.panel][back] = e_dir + ealb[f]
                q_ir[cf.panel][back] = eir[f]
        if P.gc.cells_back <= 0:
            for p in range(4):
                pl = geo.plates[6 + p]
                nb = -pl.n
                c = float(np.dot(nb, sun_b))
                if P.use_albedo:
                    a1, i1 = P.erad.irradiance(r, sun_hat, flux, (C_NB @ nb)[None])
                else:
                    a1, i1 = [0.0], [0.0]
                q_sol[p][1] = G * max(0.0, c) + a1[0]
                q_ir[p][1] = i1[0]
        p_solar = p_raw * P.mppt_eff
        self.p_solar_prev = p_solar

        # ---- payload state (decided by the OBC state processes)
        ps, L, pay = self.ps, P.loads, P.pay
        fp = P.fp
        img_collect = fsw.cam == FS.CAM_CAPTURE and ps.cam_bits < ps.cam_cap
        imager_state = fsw.cam

        # ---- link (station of the current pass, else the highest one)
        if active >= 0 and tasks[active].type == DOWNLINK:
            gs_i = max(0, tasks[active].target)
        gs_az, gs_el, gs_rng = looks[gs_i]
        gs_eci = A.ecef_to_eci(P.stations[gs_i]["ecef"], gm)
        rate, margin, cn0 = 0.0, -99.0, -99.0
        ant_ang = float(A.angle_between(C_NB @ P.ax_ant, gs_eci - r))
        if gs_el >= P.gs_mask:
            cn0 = P.link.cn0(gs_rng, ant_ang)
            if ant_ang <= P.link.max_off_boresight_deg * A.DEG:
                rate, margin = P.link.select_rate(cn0)
        radio_on = fsw.radio_on
        transmitting = radio_on and rate > 0 and (ps.obc_bits > 0 or fsw.hk_bits_left > 0)

        # ---- ADCS loads from the actual actuator states
        wheel = P.wheel
        u = np.array([self.rwInMsgs[i]().u_current for i in range(h["n_rw"])])
        p_wheels = 0.0
        if fsw.adcs_power:
            p_wheels = sum(wheel.p_avg2000 + (wheel.p_peak - wheel.p_avg2000) * min(1.0, abs(x) / wheel.torque)
                           for x in u)
        m_cmd = gate.m
        p_mtq = sum(abs(m_cmd[i]) / P.tq[i].m_max * P.adcs["tq_v"] ** 2 / P.tq[i].ohm for i in range(3))
        ad, bk = P.adcs, P.bsk
        obc_on = fsw.obc_power
        l_adcs = ad["p_mag"] + p_mtq if (bdot_on or fsw.eps_mode >= FS.EPS_S3) else 0.0   # EPS BNO055 + rods
        if fsw.adcs_power:
            l_adcs += ad["p_cpu"] + ad["p_gyro"] + ad["p_fss"] * (not fsw.fss_failed) + bk["css_w"] + p_wheels + (
                ad["p_str"] if ad["use_str"] else 0)
        l_obc = 0.0
        if obc_on:
            l_obc = L["som_base_w"] + bk["gnss_w"] + (L["obc_accelerator_extra_w"] if imager_state == 2 else 0)
            if radio_on:
                l_obc += L["ad9364_tx_w"] + (L["ad9364_rx_w"] if L["ttc_fdd"] else 0)
        l_pa = P.link.tx_power_w / L["pa_efficiency"] if radio_on else 0.0
        l_bcn = L["beacon_w"] if rf_allowed else 0.0
        l_eps = L["eps_mcu_w"] + L["eps_board_w"] + L["other_w"]
        for (b0, b1, item) in fsw.burn:
            if b0 <= t < b1:
                l_eps += fp["p_pdeploy" if "panel" in item else "p_sdeploy" if "S-band" in item else "p_adeploy"]
        l_ttc = l_pa + l_bcn
        # imager ICD 055320 Table 4-13: idle (CE only), sensor enabled (FEE on, waiting), imaging, read-out
        l_img = {2: L["imager_imaging_w"], 1: L["imager_idle_w"], 3: L["imager_readout_w"]}.get(imager_state, 0.0)
        if imager_state == 1 and fsw.sensor_on():
            l_img = L["imager_sensor_on_w"]
        l_htr = L["eclipse_heater_w"] if eclipse else 0.0
        p_load = l_obc + l_eps + l_ttc + l_adcs + l_img + l_htr
        r_adcs = (ad["p_cpu"] + ad["p_gyro"] + ad["p_fss"] * (not fsw.fss_failed) + bk["css_w"]
                  + (ad["p_str"] if ad["use_str"] else 0)) if fsw.adcs_power else 0.0
        mtq_live = not (self.phase == PH_INHIBIT)
        r_aon = L["eps_mcu_w"] + L["eps_board_w"] + L["other_w"] + l_bcn + (ad["p_mag"] if mtq_live else 0)
        r_aon5 = p_mtq if mtq_live else 0.0
        rail_p = [l_img, l_pa, l_obc, r_adcs, p_wheels, r_aon, r_aon5,
                  p_load - (l_img + l_pa + l_obc + r_adcs + p_wheels + r_aon + r_aon5)]
        # sensors draw power -> switch the sun sensors off when the ADCS rail is off
        h["fss"].enabled = fsw.adcs_power and not fsw.fss_failed

        # ---- Sun in the imager FOV
        sun_img = float(A.angle_between(C_NB @ P.ax_img, sun_hat))
        sun_in_fov = (not eclipse) and sun_img < pay["sun_excl"]

        # ---- data
        img_bits = dl_bits = 0.0
        if img_collect:
            vrel = v - np.cross([0, 0, A.OMEGA_EARTH], r)
            up = A.unit(r)
            v_ground = np.linalg.norm(vrel - np.dot(vrel, up) * up) * A.R_EARTH / np.linalg.norm(r) * 1000.0
            gsd = pay["gsd_ref"] * alt / pay["gsd_alt"] * pay["binning"]
            raw_bps = (pay["px"] / pay["binning"]) * pay["bands"] * pay["bits"] * v_ground / gsd
            # PDR v2 s07/s09: the camera flash keeps the raw scene; compression happens at read-out
            img_bits = min(raw_bps * dt, ps.cam_cap - ps.cam_bits)
        hk_bits = 0.0
        if transmitting:
            cap = rate * 1e6 * dt
            hk_bits = min(cap, fsw.hk_bits_left)
            fsw.hk_bits_left -= hk_bits
            dl_bits = min(cap - hk_bits, ps.obc_bits)
        if img_collect:
            fsw.note_capture(math.degrees(perr), mekf.err_deg if not math.isnan(mekf.err_deg) else 0.0)

        # ---- record
        net = p_solar - p_load
        soc_now = self.bat.soc()
        e_wh_now = self.bat.energy_wh
        curt, unmet = self.bat.step(net, dt) if k < plan.N else (0.0, 0.0)
        hwi = h_wheel                     # momentum of each wheel about its spin axis
        hw = h["Gs"] @ hwi                # total wheel momentum in the body frame
        rpm = Omega * 60 / (2 * math.pi)
        if wheels_active:
            hmax = float(np.max(np.abs(hwi)))
            self.hw_max = max(self.hw_max, hmax)
            sat = hmax > wheel.h_rated if not self.wheel_sat_flag else hmax > 0.95 * wheel.h_rated
            if sat and not self.wheel_sat_flag:
                iw = int(np.argmax(np.abs(hwi)))
                self.ev(t, "WHEEL", f"wheel {iw} momentum {hmax * 1e3:.2f} mNms above the {wheel.model} rating "
                                    f"({wheel.h_rated * 1e3:.2f} mNms, {rpm[iw]:.0f} rpm)")
            self.wheel_sat_flag = sat
        out_every = max(1, int(round(P.out_every_s / dt)))
        if k % out_every == 0:
            q = _dcm_to_quat(C_NB)  # body -> ECI, (w, x, y, z)
            tb = self.tb
            vals = dict(t=t, x=r[0], y=r[1], z=r[2], qw=q[0], qx=q[1], qy=q[2], qz=q[3], sx=sun_hat[0],
                        sy=sun_hat[1], sz=sun_hat[2], gmst=gm, lat=math.degrees(lat), lon=math.degrees(lon), alt=alt,
                        mode=mode, slew=int(slewing), perr=math.degrees(perr), sunfrac=sunfrac)
            hh = A.unit(np.cross(r, v))
            vals["beta"] = math.degrees(math.asin(max(-1, min(1, float(np.dot(sun_hat, hh))))))
            vals.update(p_solar=p_solar, p_load=p_load, p_net=net, p_curtail=curt, p_albedo=p_alb_raw * P.mppt_eff,
                        soc=soc_now, battery_wh=e_wh_now)
            for n_, val in vals.items():
                tb.push(n_, val)
            for f in range(NF):
                tb.push(f"face_p_{f}", fpw[f])
                tb.push(f"face_inc_{f}", finc[f])
                tb.push(f"face_lit_{f}", flit[f])
            for p in range(4):
                tb.push(f"panel_temp_{p}", self.panel_th[p].t_k - 273.15)
            env = h["env"]
            gg = _vec(self.ggInMsg().gravityGradientTorque_B) if h.get("gg") else np.zeros(3)
            b_B = C_BN @ env.b_N
            vals = dict(sun_el_nadir=math.degrees(sub_sun_el), gs_el=math.degrees(gs_el), gs_az=math.degrees(gs_az),
                        gs_range=gs_rng, link_rate=rate if transmitting else 0.0,
                        link_margin=margin if gs_el >= P.gs_mask else -99, cn0=cn0,
                        stored_gb=(ps.cam_bits + ps.obc_bits) / 8e9, downlinked_gb=self.acc["down_total"] / 8e9,
                        imaged_gb=self.acc["imaged_total"] / 8e9, imager=imager_state, task=active,
                        camera_gb=ps.cam_bits / 8e9, obc_gb=ps.obc_bits / 8e9, sun_imager_angle=math.degrees(sun_img),
                        sun_axis_angle=math.degrees(float(A.angle_between(C_NB @ P.ax_sun, sun_hat))),
                        antenna_gs_angle=math.degrees(ant_ang),
                        imager_nadir_angle=math.degrees(float(A.angle_between(C_NB @ P.ax_img, -r))),
                        load_obc=l_obc, load_eps=l_eps, load_ttc=l_ttc, load_adcs=l_adcs, load_imager=l_img,
                        load_heater=l_htr, phase=self.phase, wx=math.degrees(w_B[0]), wy=math.degrees(w_B[1]),
                        wz=math.degrees(w_B[2]), wmag=math.degrees(np.linalg.norm(w_B)), mtq_x=m_cmd[0],
                        mtq_y=m_cmd[1], mtq_z=m_cmd[2], mtq_w=p_mtq, hw_x=hw[0] * 1e3, hw_y=hw[1] * 1e3,
                        hw_z=hw[2] * 1e3, rpm_x=rpm[0], rpm_y=rpm[1], rpm_z=rpm[2],
                        rpm_s=rpm[3] if len(rpm) > 3 else 0.0, wheel_w=p_wheels,
                        bmag=np.linalg.norm(env.b_N) * 1e6, tau_gg=np.linalg.norm(gg) * 1e6,
                        tau_aero=np.linalg.norm(env.tau["aero"]) * 1e6,
                        est_err=mekf.err_deg, bias_x=mekf.bias[0] * 180 / math.pi * 3600,
                        bias_y=mekf.bias[1] * 180 / math.pi * 3600, bias_z=mekf.bias[2] * 180 / math.pi * 3600,
                        sun_valid=int(h["fss"].valid), u_rw_x=u[0] * 1e3, u_rw_y=u[1] * 1e3, u_rw_z=u[2] * 1e3,
                        u_rw_s=u[3] * 1e3 if len(u) > 3 else 0.0,
                        tau_srp=np.linalg.norm(env.tau["srp"]) * 1e6, tau_res=np.linalg.norm(env.tau["res"]) * 1e6,
                        w_ref_err=math.degrees(np.linalg.norm(_vec(self.attGuidInMsg().omega_BR_B))),
                        ctrl=gate.state, sat_mode=sm, obc_state=fsw.parent.state if fsw.obc_power else FS.OBC_OFF,
                        adcs_fn=fn, adcs_status=fsw.adcs_status, eps_mode=fsw.eps_mode, inputs=fsw.parent.inputs,
                        est_guid_err=math.degrees(mux.err), guid_src=mux.sel, hw_max_frac=float(np.max(np.abs(hwi)))
                        / wheel.h_rated, gs_id=gs_i)
            _ = b_B
            for n_, val in vals.items():
                tb.push(n_, val)
        if not leop:
            self.perr_hist.append((t, perr, mode, pointed, in_window))

        # ---- events
        if self.prev_ecl is None:
            self.prev_ecl, self.prev_vis = eclipse, looks[best][1] >= P.gs_mask
        if eclipse != self.prev_ecl:
            self.ev(t, "ECLIPSE" if eclipse else "SUN", "eclipse entry" if eclipse else "eclipse exit")
            self.prev_ecl = eclipse
        vis = looks[best][1] >= P.gs_mask
        if vis != self.prev_vis:
            self.ev(t, "AOS" if vis else "LOS", ("AOS " if vis else "LOS ") + P.stations[best]["name"])
            self.prev_vis = vis
        ta = active if img_collect else -1
        if ta != self.prev_task_active:
            if ta >= 0:
                self.ev(t, "IMG", "imaging start: " + P.targets[tasks[ta].target].name)
            elif self.prev_task_active >= 0:
                self.ev(t, "IMG", "imaging stop: " + P.targets[tasks[self.prev_task_active].target].name)
            self.prev_task_active = ta

        if k == plan.N:
            self._finish()
            return

        # ---- integrate the slow models over [t, t+dt]
        for p in range(4):
            pl = P.geo.plates[6 + p]
            self.panel_th[p].step(pl.area, q_sol[p][0], q_ir[p][0], q_sol[p][1], q_ir[p][1], panel_elec[p], dt)
        ps.cam_bits = min(ps.cam_bits + img_bits, ps.cam_cap)
        ps.obc_bits = max(0.0, ps.obc_bits - dl_bits)
        a = self.acc
        if imager_state == 3:
            a["ro_total"] += ps.readout(dt)
            a["t_ro"] += dt
        for i in range(8):
            self.rail_e[i] += rail_p[i] * dt / 3600.0
            self.rail_pk[i] = max(self.rail_pk[i], rail_p[i])
        if sun_in_fov:
            a["t_sun_fov"] += dt
            self.sun_fov_run += dt
            a["sun_fov_max"] = max(a["sun_fov_max"], self.sun_fov_run)
            if self.sun_fov_run > pay["sun_fov_max_s"] and not self.sun_fov_flag:
                self.ev(t, "IMG-SUN", f"Sun inside the imager exclusion cone for more than "
                                      f"{int(pay['sun_fov_max_s'] / 60)} min (imager ICD limit)")
                self.sun_fov_flag = True
        else:
            self.sun_fov_run, self.sun_fov_flag = 0.0, False
        if img_collect:
            self.sun_img_min = min(self.sun_img_min, sun_img)
        a["imaged_total"] += img_bits
        a["down_total"] += dl_bits
        if active >= 0:
            tasks[active].bits += img_bits if tasks[active].type == IMAGING else dl_bits
            if img_collect or transmitting:
                tasks[active].active_s += dt
        hr = dt / 3600.0
        a["e_avail"] += p_solar * hr
        a["e_gen"] += (p_solar - curt) * hr
        a["e_load"] += p_load * hr
        a["e_adcs"] += l_adcs * hr
        a["e_obc"] += l_obc * hr
        a["e_ttc"] += l_ttc * hr
        a["e_eps"] += l_eps * hr
        a["e_img"] += l_img * hr
        a["e_htr"] += l_htr * hr
        a["mtq_e"] += p_mtq * hr
        a["e_pa"] += l_pa * hr
        a["e_bcn"] += l_bcn * hr
        a["e_curt"] += curt * hr
        a["e_unmet"] += unmet * hr
        a["e_alb"] += p_alb_raw * P.mppt_eff * hr
        a["e_wheels"] += p_wheels * hr
        self.soc_min = min(self.soc_min, soc_now)
        self.soc_max = max(self.soc_max, soc_now)
        if eclipse:
            a["t_eclipse"] += dt
        if img_collect:
            a["t_img"] += dt
        if transmitting:
            a["t_dl"] += dt
        if slewing:
            a["t_slew"] += dt
        co = self.cur_orbit
        co["e_avail_wh"] += p_solar * hr
        co["e_gen_wh"] += (p_solar - curt) * hr
        co["e_load_wh"] += p_load * hr
        co["e_curt_wh"] += curt * hr
        co["eclipse_s" if eclipse else "sunlit_s"] += dt
        if not eclipse:
            co["p_sunlit_sum"] += p_solar * dt
        co["soc_min"] = min(co["soc_min"], soc_now)
        co["soc_max"] = max(co["soc_max"], soc_now)
        if img_collect:
            co["imaging_s"] += dt
        if transmitting:
            co["downlink_s"] += dt
        # ascending node (z goes - to +) using the planned next position
        if self.prev_r is not None and self.prev_r[2] < 0 <= r[2]:
            co["t1"] = t
            co["beta_deg"] = math.degrees(math.asin(float(np.dot(sun_hat, A.unit(np.cross(r, v))))))
            co["n"] = len(self.orbits) + 1
            self.orbits.append(co)
            self.cur_orbit = self._new_orbit(t)
        self.prev_r = r

    def _true_error(self, fsw, t, r, v, C_NB, sun_hat):
        """True angle between the body attitude and the target of the running ADCS function."""
        h, P = self.h, self.P
        if not fsw.adcs_power or h["gate"].state not in (ActuatorGate.WHEELS, ActuatorGate.MISSION, ActuatorGate.FREEZE):
            return 0.0
        if h["mux"].sel == GuidMux.SUN_SAFE:
            return float(A.angle_between(C_NB @ P.ax_sun, sun_hat))
        g = h["guid"]
        return dcm_angle(C_NB, g.law(g.mode, t, r, v, g.roll))

    def _finish(self):
        for tk in self.tasks:
            if tk.status == ACTIVE:
                tk.status = DONE
            if tk.status == PENDING:
                tk.status, tk.reason = SKIPPED, "beyond simulation end"
            if tk.status == DONE and tk.active_s == 0:
                tk.status = SKIPPED
                tk.reason = ("preempted by higher-priority task" if tk.preempted else
                             "slew did not finish inside the window" if tk.type == IMAGING else "no data on board")


def _dcm_to_quat(C):
    """DCM (body -> ECI) to quaternion (w, x, y, z), w >= 0."""
    tr = np.trace(C)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (C[2, 1] - C[1, 2]) / s, (C[0, 2] - C[2, 0]) / s, (C[1, 0] - C[0, 1]) / s]
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        s = math.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2]) * 2
        q = [(C[2, 1] - C[1, 2]) / s, 0.25 * s, (C[0, 1] + C[1, 0]) / s, (C[0, 2] + C[2, 0]) / s]
    elif C[1, 1] > C[2, 2]:
        s = math.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2]) * 2
        q = [(C[0, 2] - C[2, 0]) / s, (C[0, 1] + C[1, 0]) / s, 0.25 * s, (C[1, 2] + C[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1]) * 2
        q = [(C[1, 0] - C[0, 1]) / s, (C[0, 2] + C[2, 0]) / s, (C[1, 2] + C[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q

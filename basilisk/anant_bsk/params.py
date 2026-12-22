"""Mission parameters from config/sim.cfg: orbit, geometry, power, payload, link and
flight plan, plus the [basilisk] section (dynamics, sensors, controller) and the [fsw]
section (flight-software thresholds).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import astro as A
from .geometry import (Geometry, GeometryConfig, MassItem, mass_properties_items,
                       mass_properties_simple)
from .ini import Ini, parse_list
from .models import (Battery, EarthRadiation, LinkModel, PanelThermal, PayloadStore,
                     SolarCellModel, WheelSpec, torquer_spec, wheel_spec)

DEG = A.DEG


@dataclass
class Target:
    """Imaging target: name, centre latitude and longitude, radius."""
    name: str
    lat: float      # rad
    lon: float      # rad
    radius_km: float


@dataclass
class Params:
    """All parameters of a run, read from sim.cfg (with [S] / [A] provenance in the config)."""
    ini: Ini
    # simulation
    jd0: float = 0.0
    duration_s: float = 0.0
    dt: float = 2.0
    out_every_s: float = 10.0
    # orbit
    el: dict = field(default_factory=dict)
    alt0: float = 500.0
    ltan: float = 10.5
    jmax: int = 6
    drag: bool = True
    cd: float = 2.2
    density_scale: float = 1.0
    drag_area_m2: float = 0.1
    # geometry / mass
    gc: GeometryConfig = None
    geo: Geometry = None
    geo_stow: Geometry = None
    n_failed: int = 0
    panel_kg: float = 0.12
    mp_dep: object = None
    mp_stow: object = None
    # power / thermal
    cell: SolarCellModel = None
    mppt_eff: float = 0.93
    erad: EarthRadiation = None
    use_albedo: bool = True
    albedo_update_s: float = 10.0
    pth: PanelThermal = None
    body_temp_c: float = 20.0
    bat: Battery = None
    soc: dict = field(default_factory=dict)
    loads: dict = field(default_factory=dict)
    # ADCS hardware
    wheel: WheelSpec = None
    tq: list = field(default_factory=list)
    adcs: dict = field(default_factory=dict)
    # flight plan
    fp: dict = field(default_factory=dict)
    # attitude
    ax_sun: np.ndarray = None
    ax_img: np.ndarray = None
    ax_ant: np.ndarray = None
    ax_track: np.ndarray = None
    w_max: float = 0.0
    a_max: float = 0.0
    settle_s: float = 20.0
    tol: float = 2.0 * DEG
    eclipse_nadir: bool = False
    idle_nadir: bool = False
    # payload / link
    pay: dict = field(default_factory=dict)
    ps: PayloadStore = None
    link: LinkModel = None
    gs_mask: float = 10 * DEG
    prio_imaging: bool = True
    gs: dict = field(default_factory=dict)
    targets: list = field(default_factory=list)
    # Basilisk-only settings
    bsk: dict = field(default_factory=dict)
    warnings: str = ""


def band_window(ini, P):
    """Time for one ground line to cross from the first to the last enabled band.

    The bands are strips of sensor rows (imager ICD 055320 Table 4-2). A ground line moves one row per
    line period, and the line period is GSD over ground-track speed (UM 055303 s4.2), so

        window = row span * GSD(h) / v_ground(h),   v_ground = sqrt(mu / r) * R_E / r

    `fsw.band_window_s = auto` (default) uses this; a number overrides it.
    """
    if ini.has("fsw.band_window_s") and ini.str("fsw.band_window_s", "auto").split("#")[0].strip() != "auto":
        return ini.num("fsw.band_window_s", 7.12)
    rows = ini.num("payload.band_row_span", 1676)
    h = P.alt0
    r = A.R_EARTH + h
    gsd = ini.num("payload.gsd_m", 30) * h / ini.num("payload.gsd_ref_altitude_km", 500)
    v_ground = math.sqrt(A.MU_EARTH / r) * A.R_EARTH / r * 1e3       # m/s (km units in astro)
    return rows * gsd / v_ground


def load_params(path_or_ini) -> Params:
    """Read the configuration file (or a parsed Ini) into Params."""
    ini = path_or_ini if isinstance(path_or_ini, Ini) else Ini.load(path_or_ini)
    P = Params(ini=ini)
    y, mo, d, h, mi, s = A.parse_iso(ini.str("simulation.start_utc", "2027-03-21T00:00:00"))
    P.jd0 = A.julian_date(y, mo, d, h, mi, s)
    P.duration_s = ini.num("simulation.duration_hours", 24) * 3600.0
    P.dt = ini.num("simulation.dt_s", 2.0)
    P.out_every_s = ini.num("simulation.output_every_s", 10.0)
    ini.num("simulation.orbit_substep_s", 1.0)  # unused: Basilisk integrates with RK4 at dyn_step_s

    # ---- orbit
    P.alt0 = ini.num("orbit.altitude_km", 500)
    ecc = ini.num("orbit.eccentricity", 0.0)
    a = A.R_EARTH + P.alt0
    sso = ini.flag("orbit.sun_synchronous", True)
    inc = A.sso_inclination(a, ecc) if sso else ini.num("orbit.inclination_deg", 97.4) * DEG
    P.ltan = ini.num("orbit.ltan_hours", 10.5)
    raan = ini.num("orbit.raan_deg", 0) * DEG if ini.has("orbit.raan_deg") else A.raan_for_ltan(P.jd0, P.ltan)
    ini.used.add("orbit.raan_deg")
    argp = ini.num("orbit.arg_perigee_deg", 0) * DEG
    nu = ini.num("orbit.arg_latitude_deg", 0) * DEG - argp
    P.el = dict(a=a, e=ecc, i=inc, raan=raan, argp=argp, nu=nu, sso=sso)
    P.jmax = int(min(6, max(1, ini.num("orbit.zonal_degree", 6))))
    P.drag = ini.flag("orbit.drag", True)
    P.cd = ini.num("orbit.drag_cd", 2.2)
    mass_cfg = ini.num("orbit.mass_kg", 4.0)
    P.density_scale = ini.num("orbit.density_scale", 1.0)

    # ---- geometry
    gc = GeometryConfig()
    gc.body_w = ini.num("geometry.body_width_m", gc.body_w)
    gc.body_l = ini.num("geometry.body_length_m", gc.body_l)
    gc.panel_w = ini.num("geometry.panel_width_m", gc.panel_w)
    gc.panel_l = ini.num("geometry.panel_length_m", gc.panel_l)
    gc.hinge_end = -1 if ini.str("geometry.hinge_end", "+Z") == "-Z" else +1
    ang = ini.list("geometry.panel_angles_deg", [135, 135, 135, 135])
    if len(ang) == 1:
        ang = ang * 4
    if len(ang) != 4:
        raise ValueError("geometry.panel_angles_deg needs 1 or 4 values")
    gc.angles_deg = list(ang)
    bc = ini.list("geometry.body_cells", [0] * 6)
    if len(bc) != 6:
        raise ValueError("geometry.body_cells needs 6 values (+X,-X,+Y,-Y,+Z,-Z)")
    gc.body_cells = bc
    fp = ini.list("geometry.failed_panels", [0, 0, 0, 0])
    if len(fp) != 4:
        raise ValueError("geometry.failed_panels needs 4 values (+X,+Y,-X,-Y), 1 = never deploys")
    P_failed = [int(x != 0) for x in fp]
    for k in range(4):
        if fp[k] != 0:
            gc.angles_deg[k] = 0.0
            P.n_failed += 1
    P.failed_panels = P_failed
    gc.cells_front = ini.num("geometry.cells_front", gc.cells_front)
    gc.cells_back = ini.num("geometry.cells_back", gc.cells_back)
    gc.cell_area_cm2 = ini.num("geometry.cell_area_cm2", gc.cell_area_cm2)
    gc.samples_u = int(ini.num("geometry.shadow_samples_u", gc.samples_u))
    gc.samples_v = int(ini.num("geometry.shadow_samples_v", gc.samples_v))
    P.gc = gc
    P.geo = Geometry(gc)
    gcs = GeometryConfig(**{**gc.__dict__, "angles_deg": [0.0] * 4})
    P.geo_stow = Geometry(gcs)

    # ---- mass budget
    P.panel_kg = ini.num("thermal.panel_mass_kg", 0.12)
    items = []
    for name, val in ini.sections.get("mass_budget", []):
        v = parse_list(val)
        if len(v) < 7:
            raise ValueError(f"mass_budget '{name}' needs mass, cx, cy, cz, sx, sy, sz [, shell]")
        items.append(MassItem(name, v[0], np.array(v[1:4]), np.array(v[4:7]), len(v) > 7 and v[7] != 0))
    com_off = ini.list("adcs.com_offset_m", [0.0, 0.0, 0.0])
    if items:
        P.mp_dep = mass_properties_items(P.geo, items, P.panel_kg)
        P.mp_stow = mass_properties_items(P.geo_stow, items, P.panel_kg)
    else:
        P.mp_dep = mass_properties_simple(P.geo, mass_cfg, P.panel_kg, com_off)
        P.mp_stow = mass_properties_simple(P.geo_stow, mass_cfg, P.panel_kg, com_off)
    tot = sum(p.area * (1.0 if k < 6 else 2.0) for k, p in enumerate(P.geo.plates))
    P.drag_area_m2 = ini.num("orbit.drag_area_m2", tot / 4.0)

    # ---- solar / thermal / battery
    c = SolarCellModel()
    for k in ("eff_ref:cell_efficiency", "t_ref_c:ref_temp_c", "temp_coeff:temp_coeff_per_k", "iam_ar:iam_ar",
              "iam_diffuse:iam_diffuse", "derate:derate", "degradation:degradation"):
        attr, key = k.split(":")
        setattr(c, attr, ini.num("solar." + key, getattr(c, attr)))
    P.cell = c
    P.mppt_eff = ini.num("solar.mppt_efficiency", 0.93)
    P.erad = EarthRadiation(ini.num("solar.earth_albedo", 0.30), ini.num("solar.earth_ir_wm2", 237.0),
                            int(ini.num("solar.earth_grid_rings", 48)), int(ini.num("solar.earth_grid_sectors", 96)))
    P.use_albedo = ini.flag("solar.include_albedo", True)
    P.albedo_update_s = ini.num("solar.albedo_update_s", 10.0)
    th = PanelThermal()
    for k in ("mass_kg:panel_mass_kg", "cp:panel_cp", "alpha_front:alpha_front", "eps_front:eps_front",
              "alpha_back:alpha_back", "eps_back:eps_back"):
        attr, key = k.split(":")
        setattr(th, attr, ini.num("thermal." + key, getattr(th, attr)))
    th.t_k = ini.num("thermal.initial_temp_c", 20) + 273.15
    P.pth = th
    P.body_temp_c = ini.num("thermal.body_temp_c", 20)
    b = Battery()
    b.capacity_wh = ini.num("battery.capacity_wh", 40)
    b.energy_wh = b.capacity_wh * ini.num("battery.initial_soc", 0.8)
    b.charge_eff = ini.num("battery.charge_eff", 0.95)
    b.discharge_eff = ini.num("battery.discharge_eff", 0.95)
    b.max_charge_w = ini.num("battery.max_charge_w", 20)
    b.max_discharge_w = ini.num("battery.max_discharge_w", 40)
    P.bat = b
    P.soc = dict(min_img=ini.num("battery.min_soc_imaging", 0.50), min_dl=ini.num("battery.min_soc_downlink", 0.35),
                 safe=ini.num("battery.safe_soc", 0.25), safe_exit=ini.num("battery.safe_exit_soc", 0.40))

    # ---- loads
    L = {}
    for key, dflt in [("eps_mcu_w", 0.03), ("eps_board_w", 0.15), ("beacon_tx_w", 0.40), ("beacon_rx_w", 0.034),
                      ("beacon_period_s", 30), ("beacon_airtime_s", 0.5), ("beacon_rx_duty", 0.2),
                      ("som_base_w", 3.6), ("obc_accelerator_extra_w", 1.0), ("ad9364_rx_w", 0.36),
                      ("ad9364_tx_w", 0.64), ("pa_efficiency", 0.31), ("other_w", 0.1),
                      ("imager_imaging_w", 7.75), ("imager_idle_w", 4.50), ("imager_readout_w", 4.50),
                      ("imager_sensor_on_w", 7.25),
                      ("imager_warmup_s", 60), ("eclipse_heater_w", 0.5)]:
        L[key] = ini.num("loads." + key, dflt)
    L["ttc_fdd"] = ini.flag("loads.ttc_fdd", False)
    L["beacon_w"] = L["beacon_tx_w"] * L["beacon_airtime_s"] / L["beacon_period_s"] + L["beacon_rx_w"] * L["beacon_rx_duty"]
    P.loads = L

    # ---- ADCS hardware
    P.wheel = wheel_spec(ini.str("adcs.wheel_model", "CW0057"))
    P.tq = [torquer_spec(ini.str("adcs.torquer_x", "CR0002")), torquer_spec(ini.str("adcs.torquer_y", "CR0003")),
            torquer_spec(ini.str("adcs.torquer_z", "CR0003"))]
    P.adcs = dict(
        tq_v=ini.num("adcs.torquer_voltage", 5.0), mtq_duty_max=ini.num("adcs.mtq_max_duty", 0.8),
        p_cpu=ini.num("adcs.computer_w", 0.0), p_gyro=ini.num("adcs.gyro_w", 0.05),
        p_mag=ini.num("adcs.magnetometer_w", 0.03), p_fss=ini.num("adcs.sun_sensor_w", 0.10),
        use_str=ini.flag("adcs.star_tracker", False), p_str=ini.num("adcs.star_tracker_w", 0.192),
        m_res=np.array(ini.list("adcs.residual_dipole_am2", [0.005, 0.005, 0.01])),
        k_dump=ini.num("adcs.dump_gain", 0.002), dyn_sub=ini.num("adcs.dyn_substep_s", 0.1))

    # ---- flight plan
    launch = ini.str("flightplan.start", "mission") == "launch"
    t_deploy = ini.num("flightplan.deploy_inhibit_s", 1800)
    P.fp = dict(
        launch=launch, t_deploy=t_deploy, t_rf=ini.num("flightplan.rf_inhibit_s", 2700),
        t_adcs=t_deploy + ini.num("flightplan.adcs_start_delay_s", 60),
        p_pdeploy=ini.num("flightplan.panel_deploy_w", 2.0), s_pdeploy=ini.num("flightplan.panel_deploy_s", 10),
        p_mdeploy=ini.num("flightplan.mag_deploy_w", 0.0), s_mdeploy=ini.num("flightplan.mag_deploy_s", 0),
        p_adeploy=ini.num("flightplan.antenna_deploy_w", 2.0), s_adeploy=ini.num("flightplan.antenna_deploy_s", 10),
        p_sdeploy=ini.num("flightplan.sband_deploy_w", 5.0), s_sdeploy=ini.num("flightplan.sband_deploy_s", 0),
        obc_in_leop=ini.flag("flightplan.obc_on_during_detumble", False),
        obc_boot_s=ini.num("flightplan.obc_boot_s", 60), release_seed=int(ini.num("flightplan.release_seed", 1)),
        w0=np.array(ini.list("flightplan.initial_omega_deg_s", [2, -2, 2])) * DEG,
        det_exit=ini.num("flightplan.detumble_exit_deg_s", 0.5) * DEG,
        det_hold=ini.num("flightplan.detumble_hold_s", 300), bdot_T=ini.num("flightplan.bdot_period_s", 1.0),
        commissioning_s=ini.num("flightplan.commissioning_hours", 0) * 3600)

    # ---- attitude
    P.ax_sun = A.parse_axis(ini.str("attitude.sun_axis", "+Z"))
    P.ax_img = A.parse_axis(ini.str("attitude.imager_axis", "-Z"))
    P.ax_ant = A.parse_axis(ini.str("attitude.antenna_axis", "-Z"))
    P.ax_track = A.parse_axis(ini.str("attitude.imager_along_track_axis", "+Y"))
    Imax = float(np.max(np.diag(P.mp_dep.inertia)))
    rate_auto = ini.str("attitude.max_rate_deg_s", "auto") == "auto"
    acc_auto = ini.str("attitude.max_accel_deg_s2", "auto") == "auto"
    P.w_max = 0.8 * P.wheel.h_rated / Imax if rate_auto else ini.num("attitude.max_rate_deg_s", 1.0) * DEG
    P.a_max = 0.8 * P.wheel.torque / Imax if acc_auto else ini.num("attitude.max_accel_deg_s2", 0.1) * DEG
    P.settle_s = ini.num("attitude.settle_s", 20)
    P.tol = ini.num("attitude.pointing_tolerance_deg", 2.0) * DEG
    P.eclipse_nadir = ini.str("attitude.eclipse_mode", "sun") == "nadir"
    P.idle_nadir = ini.str("attitude.idle_mode", "sun") == "nadir"

    # ---- payload
    pay = dict(px=ini.num("payload.pixels", 4096), bands=ini.num("payload.bands", 32),
               bits=ini.num("payload.bits", 12), gsd_ref=ini.num("payload.gsd_m", 30),
               gsd_alt=ini.num("payload.gsd_ref_altitude_km", 500), swath_ref=ini.num("payload.swath_km", 120),
               binning=ini.num("payload.spatial_binning", 1), cr=ini.num("payload.compression_ratio", 1.8),
               storage_bits=ini.num("payload.storage_gb", 128) * 8e9,
               min_sun_el=ini.num("payload.min_sun_elevation_deg", 20) * DEG,
               min_img_s=ini.num("payload.min_window_s", 4),
               max_roll=ini.num("payload.max_off_nadir_deg", 30) * DEG,
               scene_km=ini.num("payload.scene_length_km", 100),
               stored0=ini.num("payload.initial_storage_gb", 0) * 8e9,
               continuous=ini.str("payload.imaging_mode", "targets") == "continuous")
    pay["half_fov"] = math.atan(pay["swath_ref"] / 2 / pay["gsd_alt"])
    ps = PayloadStore()
    ps.cam_cap = pay["storage_bits"]
    ps.obc_cap = ini.num("payload.obc_storage_gb", 32) * 8e9
    ps.obc_bits = min(pay["stored0"], ps.obc_cap)
    ps.readout_bps = ini.num("payload.readout_mbps", 100) * 1e6
    ps.select = min(1.0, max(0.01, ini.num("payload.readout_select_fraction", 1.0)))
    ps.cr = max(1.0, pay["cr"])
    ps.encoder_bps = ini.num("payload.compressor_msps", 9.1) * 1e6 * pay["bits"]
    pay["sun_excl"] = ini.num("payload.sun_exclusion_deg", 11) * DEG
    pay["sun_fov_max_s"] = ini.num("payload.max_sun_in_fov_s", 900)
    pay["v_bus"] = ini.num("battery.nominal_v", 7.4)
    P.pay, P.ps = pay, ps

    # ---- link
    lk = LinkModel()
    for attr, key in [("freq_hz", "freq_ghz"), ("tx_power_w", "tx_power_w"), ("ant_gain_dbi", "antenna_gain_dbi"),
                      ("ant_hpbw_deg", "antenna_hpbw_deg"), ("tx_losses_db", "tx_losses_db"),
                      ("gs_g_over_t", "gs_g_over_t_dbk"), ("path_losses_db", "path_losses_db"),
                      ("req_ebn0_db", "required_ebn0_db"), ("impl_loss_db", "implementation_loss_db"),
                      ("margin_db", "required_margin_db")]:
        v = ini.num("link." + key, getattr(lk, attr) / (1e9 if attr == "freq_hz" else 1))
        setattr(lk, attr, v * (1e9 if attr == "freq_hz" else 1))
    lk.rates_mbps = ini.list("link.rates_mbps", lk.rates_mbps)
    lk.set_coding(ini.str("link.coding", "turbo_1_2"))
    if ini.has("link.required_ebn0_db"):
        lk.req_ebn0_db = ini.num("link.required_ebn0_db", lk.req_ebn0_db)
    lk.max_symbol_rate = ini.num("link.max_symbol_rate_msps", 5.0) * 1e6
    lk.frame_efficiency = ini.num("link.frame_efficiency", 0.97)
    P.link = lk
    P.gs_mask = ini.num("link.min_elevation_deg", 10) * DEG
    P.prio_imaging = ini.str("link.priority", "imaging") == "imaging"
    P.gs = dict(name=ini.str("ground_station.name", "Ground station"),
                lat=ini.num("ground_station.lat_deg", 28.3639) * DEG,
                lon=ini.num("ground_station.lon_deg", 75.5870) * DEG,
                alt=ini.num("ground_station.alt_m", 300) / 1000.0)
    P.gs["ecef"] = A.geodetic_to_ecef(P.gs["lat"], P.gs["lon"], P.gs["alt"])
    # Downlink stations: [ground_stations] holds any number of "name = lat, lon, alt_m" lines.
    # Without it the single [ground_station] block is used (default: 1 station).
    P.stations = []
    for name, val in ini.sections.get("ground_stations", []):
        v = parse_list(val)
        if len(v) != 3:
            raise ValueError(f"ground station '{name}' needs lat_deg, lon_deg, alt_m")
        g = dict(name=name, lat=v[0] * DEG, lon=v[1] * DEG, alt=v[2] / 1000.0)
        g["ecef"] = A.geodetic_to_ecef(g["lat"], g["lon"], g["alt"])
        P.stations.append(g)
    if not P.stations:
        P.stations = [P.gs]
    P.gs = P.stations[0]
    for name, val in ini.sections.get("targets", []):
        v = parse_list(val)
        if len(v) != 3:
            raise ValueError(f"target '{name}' needs lat, lon, radius_km")
        P.targets.append(Target(name, v[0] * DEG, v[1] * DEG, v[2]))
    if pay["continuous"]:
        P.targets.append(Target("Continuous nadir strip", 0, 0, 0))

    # ---- Basilisk-only ADCS realism ([basilisk] section; all [A] unless noted)
    g = lambda k, d: ini.num("basilisk." + k, d)  # noqa: E731
    P.bsk = dict(
        dyn_step_s=g("dyn_step_s", 0.1), fsw_step_s=g("fsw_step_s", 0.5), env_step_s=g("env_step_s", 1.0),
        estimator=ini.str("basilisk.estimator", "mekf"), seed=int(g("seed", 1)),
        igrf_onboard_degree=int(g("igrf_onboard_degree", 10)),
        gyro_arw_deg_rt_h=g("gyro_arw_deg_rt_h", 0.84), gyro_bias_deg_h=g("gyro_bias_deg_h", 360.0),
        gyro_bias_walk_deg_h_rt_h=g("gyro_bias_walk_deg_h_rt_h", 5.0),
        mag_noise_nt=g("mag_noise_nt", 600.0), mag_bias_nt=g("mag_bias_nt", 300.0),
        sun_noise_deg=g("sun_sensor_noise_deg", 0.2), sun_fov_deg=g("sun_sensor_fov_deg", 166.0),
        sun_axis=A.parse_axis(ini.str("basilisk.sun_sensor_axis", "+Z")),
        str_noise_arcsec=g("star_tracker_noise_arcsec", 20.0),
        str_exclusion_deg=g("star_tracker_sun_exclusion_deg", 45.0),
        str_axis=A.parse_axis(ini.str("basilisk.star_tracker_axis", "+X")),
        steer_k1=g("steer_k1", 0.2), steer_k3=g("steer_k3", 0.3), servo_p_scale=g("servo_p_scale", 6.0),
        servo_ki=g("servo_ki", 0.05),
        rw_coulomb_nm=g("rw_friction_coulomb_nm", 5e-6), rw_viscous_nms=g("rw_friction_viscous_nms", 2e-9),
        rw_static_nm=g("rw_friction_static_nm", 0.0),
        rw_jitter=ini.flag("basilisk.rw_jitter", False), rw_us_kgm=g("rw_static_imbalance_kgm", 1e-7),
        rw_ud_kgm2=g("rw_dynamic_imbalance_kgm2", 1e-9),
        srp=ini.flag("basilisk.srp", True), srp_cr=g("srp_cr", 1.3),
        mekf_q_gyro_scale=g("mekf_process_noise_scale", 3.0),
        # PDR s08 hardware
        wheel_count=int(g("wheel_count", 4)), wheel_layout=ini.str("basilisk.wheel_layout", "3+skew"),
        null_space_gain=g("rw_null_space_gain", 3e-8),
        css_noise=g("css_noise_frac", 0.01), css_fov_deg=g("css_fov_deg", 80.0),
        css_faces=ini.list("basilisk.css_faces_enabled", [1, 1, 1, 1, 1, 1]),
        gnss_w=g("gnss_w", 0.25), css_w=g("css_w", 0.02),
        bdot_lpf_a1=g("bdot_lpf_a1", 0.6),
        yaw_steering=ini.flag("basilisk.yaw_steering", True),
        rw_wheel_rate_limit=g("rw_momentum_use", 0.8),
        integrator_window_deg=g("servo_integral_window_deg", 3.0),
    )

    # ---- flight software (PDR s07 modes / faults, s08 ADCS functions); [fsw] section
    f = lambda k, d: ini.num("fsw." + k, d)  # noqa: E731
    P.fsw = dict(
        survival_soc=f("survival_soc", 0.15),               # [A] TBD in the PDR ("level TBD")
        spin_limit=f("spin_limit_deg_s", 2.0) * DEG,         # [A] "spin above limit, any mode"
        spin_persist_s=f("spin_persist_s", 20.0),
        spin_fast_factor=f("spin_fast_factor", 2.0),          # [A] rate above this x limit: short confirmation
        spin_fast_persist_s=f("spin_fast_persist_s", 2.0),    # [A]
        adcs_cmd_timeout_s=f("adcs_cmd_timeout_s", 10.0),    # [A] ADCS -> STANDBY without commands
        adcs_boot_s=f("adcs_boot_s", 5.0),
        heartbeat_timeout_s=f("heartbeat_timeout_s", 1.5 * P.fp["obc_boot_s"]),  # [S] boot time + 50 %
        heartbeat_retries=int(f("heartbeat_retries", 3)),    # [A] "after N cycles (TBD)"
        obc_shed_timeout_s=f("obc_shed_timeout_s", 30.0),    # [A] OBC shed after ack or timeout
        deploy_retries=int(f("deploy_retries", 3)),          # [A] "number of tries TBD"
        deploy_retry_s=f("deploy_retry_s", 600.0),
        converge_deg=f("converged_deg", 1.0) * DEG,          # [S] imaging pointing 1 deg by design
        converge_rate=f("converged_rate_deg_s", 0.05) * DEG,
        converge_hold_s=f("converged_hold_s", 10.0),
        acquire_timeout_s=f("acquire_timeout_s", 1800.0),
        rate_damp_timeout_s=f("rate_damp_timeout_s", 3600),     # [A] RATE_DAMP may need ~1 h with saturated wheels
        gnss_max_age_s=f("gnss_max_age_s", 6 * 3600.0),      # [A] imaging on a propagated orbit up to this age
        dump_start=f("dump_start_frac", 0.6), dump_stop=f("dump_stop_frac", 0.2),
        dump_gain_boost=f("dump_gain_boost", 4.0),
        gnss_fresh_s=f("gnss_fresh_s", 300.0),
        capture_control=ini.str("fsw.capture_control", "hold"),  # hold | closed
        fine_enter_deg=f("fine_enter_deg", 2.0) * DEG,       # [A] NADIR fine pointing inside this error
        fine_k1=f("fine_k1", 0.2),                             # [A] steering gain in fine pointing (outer loop)
        fine_servo_ki=f("fine_servo_ki", 0.006),               # [A] integral gain in fine pointing (Ki/P ~ 0.1 rad/s)
        fine_servo_p_scale=f("fine_servo_p_scale", 1.5),       # [A] rate-servo gain scale (inner loop, nominal 6)
        fine_rate_lpf_s=f("fine_rate_lpf_s", 1.0),             # [A] rate low-pass in fine pointing
        hold_model=ini.str("fsw.hold_model", "speed"),       # [A] mean | speed (see WheelSpeedHold)
        hold_compensation=ini.flag("fsw.hold_compensation", False),   # [A] torque + rate-error estimate at latch
        fine_settle_s=f("fine_settle_s", 30.0),                # [A] time at fine gains before a capture  # hold | closed  (wheel torques during capture)
        capture_max_s=f("capture_max_s", 30.0),             # [S] ~30 s hold for a 100 km strip
        camera_startup_s=f("camera_startup_s", 1.3),         # [S] 1.0-1.3 s
        capture_timeout_margin_s=f("capture_timeout_margin_s", 5.0),  # [S] worst case + 5 s
        band_window_s=band_window(ini, P),                  # [S] ICD rows x line period (see band_window)
        sensor_enable_lead_s=f("sensor_enable_lead_s", 0.0),   # [A] ENABLE SENSOR this long before the window
        dw_band_limit=f("band_rate_change_deg_s", 0.005) * DEG,   # [S] colour banding
        dw_blur_limit=f("blur_rate_change_deg_s", 0.095) * DEG,   # [S] blur
        hk_downlink_mb=f("hk_downlink_mb", 2.0),
        chain_gap_s=f("chain_gap_s", 120.0),               # [A] next site this close -> stay in S6 at nadir            # [A] housekeeping first in every pass
        commissioning_go="next_pass",
        ground_reaction_passes=int(f("ground_reaction_passes", 0)),
    )
    # fault injection: [faults]  label = t_hours, kind [, arg [, duration_s]]
    P.faults = []
    for name, val in ini.sections.get("faults", []):
        parts = [x.strip() for x in val.split("#")[0].split(",")]
        if len(parts) < 2:
            raise ValueError(f"fault '{name}' needs t_hours, kind")
        P.faults.append(dict(label=name, t=float(parts[0]) * 3600.0, kind=parts[1],
                             arg=float(parts[2]) if len(parts) > 2 and parts[2] else 0.0,
                             dur=float(parts[3]) if len(parts) > 3 and parts[3] else 0.0))
    # scheduled telecommands: [ground_commands]  label = t_hours, SAFE | GO   (sent at the next pass)
    P.ground_cmds = []
    for name, val in ini.sections.get("ground_commands", []):
        parts = [x.strip() for x in val.split("#")[0].split(",")]
        P.ground_cmds.append(dict(label=name, t=float(parts[0]) * 3600.0, cmd=parts[1].upper()))
    P.warnings = ""
    return P


IGNORED_SECTIONS = {"targets", "mass_budget", "ground_stations", "faults", "ground_commands"}


def finish_warnings(P: Params) -> str:
    """Warnings about configuration keys that were set but not used."""
    return P.ini.warn_unused(IGNORED_SECTIONS)

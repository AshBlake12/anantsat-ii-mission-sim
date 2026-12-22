"""Task planning.

The trajectory comes from a Basilisk orbit-only prediction run (J2..J6 +
cannonball drag), i.e. what the ground segment would predict and uplink.
The truth run then executes the plan with full dynamics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from Basilisk.simulation import (dragDynamicEffector, exponentialAtmosphere,
                                 spacecraft)
from Basilisk.utilities import SimulationBaseClass, macros

from . import astro as A
from .gravity import add_zonal_earth

IMAGING, DOWNLINK = 1, 2
PENDING, ACTIVE, DONE, SKIPPED = range(4)
STATUS_NAME = ["pending", "done", "done", "skipped"]


@dataclass
class Task:
    """One imaging window or ground pass, in time steps [k0, k1], and what became of it."""
    type: int
    k0: int
    k1: int
    target: int = -1          # imaging: target index; downlink: station index
    status: int = PENDING
    reason: str = ""
    bits: float = 0.0
    max_el: float = -math.pi / 2
    roll: float = 0.0
    slew_start_k: int = -1
    active_s: float = 0.0
    preempted: bool = False


def predict_orbit(P, r0_km, v0_km):
    """Basilisk translational prediction at P.dt (returns r, v in km, km/s)."""
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("pred")
    proc.addTask(sim.CreateNewTask("predTask", macros.sec2nano(P.dt)))
    sc = spacecraft.Spacecraft()
    sc.ModelTag = "pred"
    sc.hub.mHub = P.mp_dep.mass
    sc.hub.IHubPntBc_B = np.eye(3).tolist()
    grav = add_zonal_earth(sc, P.jmax)
    sc.hub.r_CN_NInit = (r0_km * 1e3).tolist()
    sc.hub.v_CN_NInit = (v0_km * 1e3).tolist()
    sim.AddModelToTask("predTask", sc)
    if P.drag:
        atm = exponentialAtmosphere.ExponentialAtmosphere()
        atm.ModelTag = "atm"
        atm.planetRadius = A.R_EARTH * 1e3
        atm.baseDensity = 6.967e-13 * P.density_scale * math.exp(500.0 / 63.822)
        atm.scaleHeight = 63.822e3
        atm.addSpacecraftToModel(sc.scStateOutMsg)
        sim.AddModelToTask("predTask", atm)
        drag = dragDynamicEffector.DragDynamicEffector()
        drag.ModelTag = "drag"
        drag.coreParams.projectedArea = P.drag_area_m2
        drag.coreParams.dragCoeff = P.cd
        drag.coreParams.comOffset = [0.0, 0.0, 0.0]
        drag.atmoDensInMsg.subscribeTo(atm.envOutMsgs[0])
        sc.addDynamicEffector(drag)
        sim.AddModelToTask("predTask", drag)
    N = int(math.ceil(P.duration_s / P.dt))
    rec = sc.scStateOutMsg.recorder()
    sim.AddModelToTask("predTask", rec)
    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(N * P.dt))
    sim.ExecuteSimulation()
    r = np.array(rec.r_BN_N)[: N + 1] / 1e3
    v = np.array(rec.v_BN_N)[: N + 1] / 1e3
    _ = grav
    return r, v


@dataclass
class Plan:
    """Predicted trajectory and geometry on the simulation time grid, and the task list."""
    N: int
    r: np.ndarray
    v: np.ndarray
    gmst: np.ndarray
    sun_hat: np.ndarray
    sunfrac: np.ndarray
    gs_el: np.ndarray
    tgt_in: np.ndarray
    tgt_roll: np.ndarray
    tgt_along: np.ndarray
    sub_sun_el: np.ndarray
    tasks: list = field(default_factory=list)


def plan_tasks(P, r, v) -> Plan:
    """Find imaging windows and ground passes on the predicted orbit (r, v) and build the task list."""
    N = len(r) - 1
    dt = P.dt
    t = np.arange(N + 1) * dt
    jd = P.jd0 + t / 86400.0
    gm = A.gmst(jd)
    rs = A.sun_position_eci(jd)
    sun_hat = A.unit(rs)
    sunfrac = A.sunlight_fraction(r, rs)
    r_ecef = A.eci_to_ecef(r, gm)
    lat, lon, alt = A.ecef_to_geodetic(r_ecef)
    # elevation at every downlink station; a pass is labelled with the highest station
    el_all = np.array([A.look_angles(g["lat"], g["lon"], g["ecef"], r_ecef)[1] for g in P.stations])
    gs_idx = np.argmax(el_all, axis=0)
    gs_el = el_all[gs_idx, np.arange(len(r))]
    e, n, u = A.enu_basis(lat, lon)
    sun_ecef = A.eci_to_ecef(sun_hat, gm)
    sub_sun_el = np.arcsin(np.clip(np.sum(sun_ecef * u, axis=-1), -1, 1))
    pay = P.pay
    tgt_in = np.full(N + 1, -1, dtype=int)
    tgt_roll = np.zeros(N + 1)
    tgt_along = np.full(N + 1, 1e9)
    targets = P.targets
    if pay["continuous"]:
        ok = (sunfrac > 0.99) & (sub_sun_el >= pay["min_sun_el"])
        tgt_in[ok] = len(targets) - 1
        tgt_along[ok] = 0.0
    else:
        lit = sunfrac > 0.99
        rn = np.linalg.norm(r, axis=-1)
        rh = r / rn[:, None]
        hh = A.unit(np.cross(r, v))
        wh = np.cross(hh, rh)
        best = np.full(N + 1, 1e9)
        for ti, tg in enumerate(targets):
            tec = A.geodetic_to_ecef(tg.lat, tg.lon, 0.0)
            th = A.unit(A.ecef_to_eci(np.broadcast_to(tec, (N + 1, 3)), gm))
            along = np.arctan2(np.sum(th * wh, -1), np.sum(th * rh, -1)) * A.R_EARTH
            lam_c = np.arcsin(np.clip(np.sum(th * hh, -1), -1, 1))
            lam_e = np.maximum(0.0, np.abs(lam_c) - tg.radius_km / A.R_EARTH)
            look = np.copysign(np.arctan2(np.sin(lam_e), rn / A.R_EARTH - np.cos(lam_e)), lam_c)
            rr = np.abs(look) - pay["half_fov"]
            roll = np.where(rr <= 0, 0.0, np.copysign(rr, look))
            _, _, ut = A.enu_basis(tg.lat, tg.lon)
            sun_el_t = np.arcsin(np.clip(sun_ecef @ ut, -1, 1))
            ok = (lit & (np.abs(along) <= pay["scene_km"] / 2) & (np.abs(roll) <= pay["max_roll"] + 1e-9)
                  & (sun_el_t >= pay["min_sun_el"]))
            score = np.abs(roll) + 1e-6 * tg.radius_km
            better = ok & (score < best)
            best[better] = score[better]
            tgt_in[better] = ti
            tgt_roll[better] = roll[better]
            tgt_along[better] = along[better]
    plan = Plan(N, r, v, gm, sun_hat, sunfrac, gs_el, tgt_in, tgt_roll, tgt_along, sub_sun_el)
    plan.gs_idx = gs_idx

    def windows(pred, typ, label):
        out = []
        k = 0
        while k <= N:
            if not pred[k]:
                k += 1
                continue
            a, lab = k, label[k]
            while k <= N and pred[k] and label[k] == lab:
                k += 1
            out.append(Task(typ, a, k - 1, int(lab)))
        return out

    img = [tk for tk in windows(tgt_in >= 0, IMAGING, tgt_in) if (tk.k1 - tk.k0 + 1) * dt >= pay["min_img_s"]]
    dl = windows(gs_el >= P.gs_mask, DOWNLINK, gs_idx)

    def clip(low, high):
        out = []
        for tk in low:
            pieces = [tk]
            for h in high:
                nxt = []
                for p in pieces:
                    if h.k1 < p.k0 or h.k0 > p.k1:
                        nxt.append(p)
                        continue
                    if p.k0 < h.k0:
                        nxt.append(Task(p.type, p.k0, h.k0 - 1, p.target))
                    if p.k1 > h.k1:
                        nxt.append(Task(p.type, h.k1 + 1, p.k1, p.target))
                pieces = nxt
            out += [p for p in pieces if (p.k1 - p.k0 + 1) * dt >= 10]
        return out

    if P.prio_imaging:
        dl = clip(dl, img)
    else:
        img = clip(img, dl)
    tasks = sorted(img + dl, key=lambda tk: tk.k0)
    for tk in tasks:
        if tk.type == DOWNLINK:
            tk.max_el = float(np.max(gs_el[tk.k0: tk.k1 + 1]))
        else:
            seg = np.abs(tgt_along[tk.k0: tk.k1 + 1])
            tk.roll = float(tgt_roll[tk.k0 + int(np.argmin(seg))])
    plan.tasks = tasks
    return plan

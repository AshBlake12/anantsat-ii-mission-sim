"""Writes a run: timeline.csv, events.csv, orbits.csv, tasks.csv, the
flight-software products (fsw_transitions.csv, fsw_state_table.csv, captures.csv)
and the viewer data file (sim_data_bsk.js, with meta.fsw for the Flight software tab).
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from . import astro as A
from . import flightsw as FS
from .planner import IMAGING, STATUS_NAME

MODE_NAME = ["SUN-POINT", "IMAGING", "DOWNLINK", "SAFE", "NADIR-IDLE", "DETUMBLE", "TUMBLING"]


def _fmt(v, d):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "null"
    if d == 0:
        return str(int(round(v)))
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _label(P, tk):
    return P.targets[tk.target].name if tk.type == IMAGING else P.stations[max(0, tk.target)]["name"]


def write_csvs(sim, out_dir):
    """Write timeline, events, orbits, tasks, FSW transitions, state table and captures to out_dir."""
    P, ex = sim.P, sim.ex
    os.makedirs(out_dir, exist_ok=True)
    iso = lambda t: A.jd_to_iso(P.jd0 + t / 86400.0)  # noqa: E731
    cols = ex.tb.cols
    with open(os.path.join(out_dir, "timeline.csv"), "w") as f:
        f.write(",".join(c[0] for c in cols) + "\n")
        for r in range(len(cols[0][2])):
            f.write(",".join(_fmt(c[2][r], c[1]).replace("null", "nan") for c in cols) + "\n")
    with open(os.path.join(out_dir, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "utc", "kind", "detail"])
        for t, k, d in ex.events:
            w.writerow([f"{t:.0f}", iso(t), k, d])
    with open(os.path.join(out_dir, "orbits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["orbit", "start_utc", "duration_s", "beta_deg", "eclipse_s", "sunlit_avg_w", "orbit_avg_gen_w",
                    "orbit_avg_load_w", "curtailed_wh", "soc_min", "soc_max", "imaging_s", "downlink_s"])
        for o in ex.orbits:
            dur = o["t1"] - o["t0"]
            w.writerow([o["n"], iso(o["t0"]), f"{dur:.0f}", f"{o['beta_deg']:.2f}", f"{o['eclipse_s']:.0f}",
                        f"{o['p_sunlit_sum'] / o['sunlit_s'] if o['sunlit_s'] > 0 else 0:.3f}",
                        f"{o['e_gen_wh'] * 3600 / dur:.3f}", f"{o['e_load_wh'] * 3600 / dur:.3f}",
                        f"{o['e_curt_wh']:.3f}", f"{o['soc_min']:.4f}", f"{o['soc_max']:.4f}",
                        f"{o['imaging_s']:.0f}", f"{o['downlink_s']:.0f}"])
    with open(os.path.join(out_dir, "tasks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "label", "start_utc", "end_utc", "window_s", "status", "reason", "active_s", "gbytes",
                    "max_el_deg", "roll_deg"])
        for tk in ex.tasks:
            w.writerow(["imaging" if tk.type == IMAGING else "downlink", _label(P, tk), iso(tk.k0 * P.dt),
                        iso(tk.k1 * P.dt), f"{(tk.k1 - tk.k0 + 1) * P.dt:.0f}", STATUS_NAME[tk.status], tk.reason,
                        f"{tk.active_s:.0f}", f"{tk.bits / 8e9:.4f}", f"{math.degrees(tk.max_el):.1f}",
                        f"{math.degrees(tk.roll):.2f}"])
    fsw = ex.fsw
    with open(os.path.join(out_dir, "fsw_transitions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "utc", "from", "to", "row", "why", "inputs_hex"] + [n for _, n, _, _ in FS.BITS])
        for t, a, b, i, why, m in fsw.parent.transitions:
            w.writerow([f"{t:.0f}", iso(t), FS.OBC_NAME[a], FS.OBC_NAME[b], i, why, f"0x{m:06X}"]
                       + [int(m >> bit & 1) for bit, _, _, _ in FS.BITS])
    with open(os.path.join(out_dir, "fsw_state_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "state", "care_hex", "expect_hex", "condition", "next", "why", "times_taken"])
        hits = _row_hits(fsw)
        for i, row in enumerate(fsw.table):
            w.writerow([i, FS.OBC_NAME[row.state], f"0x{row.care:06X}", f"0x{row.expect:06X}", row.text(),
                        FS.OBC_NAME[row.next], row.why, hits.get(i, 0)])
    with open(os.path.join(out_dir, "captures.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "start_utc", "duration_s", "result", "true_err_max_deg", "true_err_mean_deg",
                    "knowledge_err_max_deg", "dw_band_mdeg_s", "dw_capture_mdeg_s", "band_ok", "blur_ok", "pointing_ok"])
        for c in fsw.captures:
            w.writerow([c["target"], iso(c["t0"]), f"{c['t1'] - c['t0']:.0f}", c["result"],
                        f"{c['perr_max_deg']:.3f}", f"{c['perr_mean_deg']:.3f}", f"{c['est_err_max_deg']:.3f}",
                        f"{math.degrees(c.get('dw_band', float('nan'))) * 1e3:.3f}",
                        f"{math.degrees(c.get('dw_capture', float('nan'))) * 1e3:.3f}",
                        c.get("band_ok", ""), c.get("blur_ok", ""), c.get("pointing_ok", "")])


def _row_hits(fsw):
    hits = {}
    for tr in fsw.parent.transitions:
        hits[tr[3]] = hits.get(tr[3], 0) + 1
    return hits


def summary(sim):
    """Text summary of the run for the console."""
    P, ex = sim.P, sim.ex
    cols = {c[0]: np.array(c[2], float) for c in ex.tb.cols}
    T = P.dt * sim.plan.N
    sim_h = T / 3600.0
    a = ex.acc
    est = cols["est_err"][~np.isnan(cols["est_err"])]
    mission = (cols["sat_mode"] >= FS.S4) & (cols["sat_mode"] <= FS.S7)
    s = dict(orbits=len(ex.orbits), eclipse_frac=a["t_eclipse"] / T, avg_avail_w=a["e_avail"] / sim_h,
             avg_gen_w=a["e_gen"] / sim_h, avg_load_w=a["e_load"] / sim_h, curtailed_wh=a["e_curt"],
             unmet_wh=a["e_unmet"], albedo_wh=a["e_alb"], soc_min=ex.soc_min, imaging_s=a["t_img"],
             downlink_s=a["t_dl"], imaged_gb=a["imaged_total"] / 8e9, downlinked_gb=a["down_total"] / 8e9,
             slew_s=a["t_slew"], e_obc_w=a["e_obc"] / sim_h, e_adcs_w=a["e_adcs"] / sim_h,
             e_mtq_w=a["mtq_e"] / sim_h, e_ttc_w=a["e_ttc"] / sim_h, e_pa_w=a["e_pa"] / sim_h,
             e_bcn_w=a["e_bcn"] / sim_h, mass_kg=P.mp_dep.mass, e_img_w=a["e_img"] / sim_h,
             e_eps_w=a["e_eps"] / sim_h, e_htr_w=a["e_htr"] / sim_h,
             t_det_start=ex.fsw.det_t0 if ex.fsw.det_t0 is not None else -1,
             t_det_end=ex.fsw.detumbled_t if ex.fsw.detumbled_t is not None else -1,
             hw_max_mnms=ex.hw_max * 1e3, readout_s=a["t_ro"], readout_gb=a["ro_total"] / 8e9,
             discarded_gb=P.ps.discarded / 8e9 if hasattr(P.ps, "discarded") else 0.0,
             sun_fov_s=a["t_sun_fov"], sun_fov_max_s=a["sun_fov_max"],
             est_err_median_deg=float(np.median(est)) if len(est) else float("nan"),
             est_err_p95_deg=float(np.percentile(est, 95)) if len(est) else float("nan"),
             transitions=len(ex.fsw.parent.transitions), wall_s=getattr(sim, "wall_s", 0.0),
             mission_frac=float(np.mean(mission)) if len(mission) else 0.0)
    return s


def fsw_meta(sim):
    """Everything the flight-plan viewer needs, small enough to embed."""
    P, ex = sim.P, sim.ex
    fsw = ex.fsw
    hits = _row_hits(fsw)
    return dict(
        bits=[dict(bit=b, name=n, owner=o, desc=d) for b, n, o, d in FS.BITS],
        readers=[dict(name=r.name, scope=r.names) for r in fsw.readers],
        table=[dict(row=i, state=FS.OBC_NAME[r.state], cond=r.text(), next=FS.OBC_NAME[r.next], why=r.why,
                    care=r.care, expect=r.expect, hits=hits.get(i, 0)) for i, r in enumerate(fsw.table)],
        transitions=[[round(t), FS.OBC_NAME[a], FS.OBC_NAME[b], i, why, m]
                     for t, a, b, i, why, m in fsw.parent.transitions],
        sat_modes={str(k): v for k, v in FS.SAT_MODE_NAME.items()},
        obc_states=FS.OBC_NAME, eps_modes=FS.EPS_NAME,
        adcs_fns={str(k): v for k, v in FS.FN_NAME.items()}, adcs_status=FS.ST_NAME,
        captures=[{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in c.items()}
                  for c in fsw.captures],
        uplinks=[list(u) for u in fsw.uplinks],
        faults=[dict(label=f["label"], t=f["t"], kind=f["kind"], arg=f["arg"], dur=f["dur"]) for f in P.faults],
        stations=[dict(name=g["name"], lat=math.degrees(g["lat"]), lon=math.degrees(g["lon"])) for g in P.stations],
        limits=dict(band_mdeg_s=math.degrees(P.fsw["dw_band_limit"]) * 1e3,
                    blur_mdeg_s=math.degrees(P.fsw["dw_blur_limit"]) * 1e3,
                    pointing_deg=math.degrees(P.fsw["converge_deg"]), band_window_s=P.fsw["band_window_s"],
                    soc=P.soc, survival_soc=P.fsw["survival_soc"],
                    spin_limit_deg_s=math.degrees(P.fsw["spin_limit"])),
        hardware=dict(wheels=P.bsk["wheel_count"], layout=P.bsk["wheel_layout"], Gs=sim.Gs.tolist(),
                      wheel_model=P.wheel.model, h_rated_mnms=P.wheel.h_rated * 1e3,
                      gyro_arw=P.bsk["gyro_arw_deg_rt_h"], gyro_bias_deg_h=P.bsk["gyro_bias_deg_h"],
                      mag_noise_nt=P.bsk["mag_noise_nt"], estimator=P.bsk["estimator"],
                      w_max_deg_s=math.degrees(P.w_max), a_max_deg_s2=math.degrees(P.a_max),
                      k_bdot=sim.k_bdot, inertia=P.mp_dep.inertia.tolist()),
        engine="basilisk",
    )


def viewer_json(sim):
    """The run as the JSON object the viewer loads."""
    P, ex = sim.P, sim.ex
    el0 = P.el
    period = 2 * math.pi * math.sqrt(el0["a"] ** 3 / A.MU_EARTH)
    cols = ex.tb.cols
    p_solar = np.array(next(c[2] for c in cols if c[0] == "p_solar"))
    geo, gs = P.geo, P.stations[0]
    v = lambda x: [float(y) for y in x]  # noqa: E731
    meta = dict(
        epoch_utc=A.jd_to_iso(P.jd0), jd0=P.jd0, dt_out=P.out_every_s, duration_s=P.dt * sim.plan.N,
        period_s=period, altitude_km=P.alt0, inclination_deg=math.degrees(el0["i"]),
        raan_deg=math.degrees(el0["raan"]), ltan_h=P.ltan, battery_wh=P.bat.capacity_wh,
        storage_gb=P.pay["storage_bits"] / 8e9, obc_storage_gb=P.ps.obc_cap / 8e9,
        peak_power_w=float(np.max(p_solar)) if len(p_solar) else 0.0, gs_mask_deg=math.degrees(P.gs_mask),
        tol_deg=math.degrees(P.tol), swath_km=P.pay["swath_ref"], launch=P.fp["launch"],
        t_deploy=P.fp["t_deploy"], t_rf=P.fp["t_rf"], t_adcs=P.fp["t_adcs"],
        det_exit_deg_s=math.degrees(P.fp["det_exit"]),
        wheel=dict(model=P.wheel.model, h_rated_mnms=P.wheel.h_rated * 1e3),
        inertia=[float(x) for x in P.mp_dep.inertia.flatten()],
        stowed_plates=[dict(c=v(p.c), u=v(p.u), v=v(p.v), n=v(p.n)) for p in P.geo_stow.plates[6:]],
        max_roll_deg=math.degrees(P.pay["max_roll"]), config=P.ini.raw if hasattr(P.ini, "raw") else "",
        wall_s=getattr(sim, "wall_s", 0.0),
        axes=dict(sun=v(P.ax_sun), imager=v(P.ax_img), antenna=v(P.ax_ant)), modes=MODE_NAME,
        gs=dict(name=gs["name"], lat=math.degrees(gs["lat"]), lon=math.degrees(gs["lon"])),
        targets=[dict(name=t.name, lat=math.degrees(t.lat), lon=math.degrees(t.lon), r=t.radius_km)
                 for t in P.targets],
        plates=[dict(c=v(p.c), u=v(p.u), v=v(p.v), n=v(p.n), hu=float(p.hu), hv=float(p.hv), panel=i >= 6)
                for i, p in enumerate(geo.plates)],
        faces=[dict(name=f.name, plate=f.plate_id, panel=f.panel, n=v(f.n), cell_area=float(f.cell_area))
               for f in geo.faces],
        panel_angles=[float(a) for a in P.gc.angles_deg],
        tasks=[dict(type="imaging" if tk.type == IMAGING else "downlink", label=_label(P, tk), t0=tk.k0 * P.dt,
                    t1=tk.k1 * P.dt, status=STATUS_NAME[tk.status], reason=tk.reason, gb=tk.bits / 8e9,
                    max_el=math.degrees(tk.max_el), roll=math.degrees(tk.roll)) for tk in ex.tasks],
        events=[[round(t), k, d] for t, k, d in ex.events],
        summary=summary(sim),
        fsw=fsw_meta(sim),
    )
    parts = ['{\n"meta": ' + json.dumps(meta, separators=(",", ":"), allow_nan=True, default=_json_default)
             .replace("NaN", "null") + ',\n"cols": {\n']
    for j, (name, dec, vals) in enumerate(cols):
        parts.append(json.dumps(name) + ":[" + ",".join(_fmt(x, dec) for x in vals) + "]"
                     + (",\n" if j + 1 < len(cols) else "\n"))
    parts.append("}}\n")
    return "".join(parts)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def write_viewer(sim, path, console=""):
    """Write the viewer data file (sim_data_bsk.js) to path."""
    js = viewer_json(sim)
    with open(path, "w") as f:
        f.write("window.SIM = " + js + ";\n")
        f.write("window.SIM.meta.console = " + json.dumps(console) + ";\n")

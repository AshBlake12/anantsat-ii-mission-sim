#!/usr/bin/env python3
"""AnantSAT-II mission simulation on Basilisk.

    python basilisk/run.py                       # config/sim.cfg, 48 h, writes output_bsk/ + viewer/sim_data_bsk.js
    python basilisk/run.py --hours 8 --start launch
    python basilisk/run.py --set "fsw.spin_limit_deg_s=1.5" --set "basilisk.estimator=truth"
    python basilisk/run.py --fault "OBC hang=6,obc_hang,0" --fault "wheel 2 dead=10,rw_off,2"

Outputs:
    timeline.csv events.csv orbits.csv tasks.csv
    fsw_transitions.csv fsw_state_table.csv captures.csv
    viewer/sim_data_bsk.js for viewer/index.html (the Flight software tab shows the OBC state machine)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from anant_bsk.ini import Ini  # noqa: E402
from anant_bsk.output import summary, write_csvs, write_viewer  # noqa: E402
from anant_bsk.params import finish_warnings, load_params  # noqa: E402
from anant_bsk.planner import DONE, IMAGING  # noqa: E402
from anant_bsk.scenario import AnantSim  # noqa: E402


def build_text(path, args):
    txt = open(path).read()
    extra = []
    if args.hours is not None:
        extra.append(("simulation", "duration_hours", str(args.hours)))
    if args.start:
        extra.append(("flightplan", "start", args.start))
    for s in args.set or []:
        k, v = s.split("=", 1)
        sec, key = k.strip().split(".", 1)
        extra.append((sec, key, v.strip()))
    for f in args.fault or []:
        lab, v = f.split("=", 1)
        extra.append(("faults", lab.strip(), v.strip()))
    for c in args.command or []:
        lab, v = c.split("=", 1)
        extra.append(("ground_commands", lab.strip(), v.strip()))
    # later entries override earlier ones; list sections append
    for sec, key, val in extra:
        txt += f"\n[{sec}]\n{key} = {val}\n"
    return txt


def console_report(sim):
    P, ex = sim.P, sim.ex
    fsw = ex.fsw
    s = summary(sim)
    L = []
    a = L.append
    a("=== AnantSAT-II on Basilisk =====================================================")
    a(f"Epoch {P.ini.str('simulation.start_utc', '')}  span {P.dt * sim.plan.N / 3600:.1f} h  "
      f"wall {s['wall_s']:.0f} s   start = {'launch (LEOP)' if P.fp['launch'] else 'mission'}")
    a(f"Hardware  {P.bsk['wheel_count']} x {P.wheel.model} ({P.bsk['wheel_layout']}), rods "
      f"{', '.join(t.model for t in P.tq)}, BNO055-class IMU/mag, CubeSense Sun + 6 CSS, estimator "
      f"{P.bsk['estimator']}")
    a(f"          mass {P.mp_dep.mass:.3f} kg, I_dep diag {', '.join(f'{x:.5f}' for x in P.mp_dep.inertia.diagonal())}"
      f" kg m^2, slew limits {math.degrees(P.w_max):.2f} deg/s, {math.degrees(P.a_max):.3f} deg/s^2")
    if P.fp["launch"]:
        a(f"LEOP      B-dot start {s['t_det_start'] / 60:.1f} min, detumbled at "
          f"{s['t_det_end'] / 60:.1f} min" if s["t_det_end"] > 0 else "LEOP      detumble not finished")
    a(f"Power     gen {s['avg_gen_w']:.2f} W avg, load {s['avg_load_w']:.2f} W avg, SoC min {s['soc_min'] * 100:.1f} %"
      f", unmet {s['unmet_wh']:.2f} Wh")
    a(f"ADCS      knowledge error median {s['est_err_median_deg']:.2f} deg, 95 % {s['est_err_p95_deg']:.2f} deg; "
      f"peak wheel momentum {s['hw_max_mnms']:.3f} mNms ({s['hw_max_mnms'] / (P.wheel.h_rated * 1e3) * 100:.0f} % "
      f"of rating)")
    a(f"Payload   imaged {s['imaged_gb']:.3f} GB raw in {s['imaging_s']:.0f} s "
      f"({s['imaged_gb'] / P.ps.cr:.3f} GB at {P.ps.cr:.2f}:1); read out and compressed {s['readout_gb']:.3f} GB "
      f"in {s['readout_s']:.0f} s; downlinked {s['downlinked_gb']:.3f} GB in {s['downlink_s']:.0f} s")
    a(f"OBC       {len(fsw.parent.transitions)} state transitions, {fsw.parent.signals} reader signals")
    a("Tasks")
    for tk in ex.tasks:
        lab = P.targets[tk.target].name if tk.type == IMAGING else P.stations[max(0, tk.target)]["name"]
        a(f"  {'IMG' if tk.type == IMAGING else 'DL '} {A_iso(P, tk.k0 * P.dt)}  {lab:<28s} "
          f"{'done' if tk.status == DONE else 'skipped':<8s} {tk.active_s:5.0f} s {tk.bits / 8e9:7.3f} GB  {tk.reason}")
    if fsw.captures:
        a("Captures (PDR s08 limits: pointing <= 1 deg, dw(band) <= 5 mdeg/s, dw(capture) <= 95 mdeg/s)")
        for c in fsw.captures:
            a(f"  {c['target']:<28s} {c['result']:<9s} true err max {c['perr_max_deg']:.2f} deg  dw(band) "
              f"{math.degrees(c.get('dw_band', float('nan'))) * 1e3:6.2f}  dw(capture) "
              f"{math.degrees(c.get('dw_capture', float('nan'))) * 1e3:6.1f} mdeg/s   "
              f"{'OK' if c.get('band_ok') and c.get('blur_ok') and c.get('pointing_ok') else 'OUT OF SPEC'}")
    return "\n".join(L) + "\n"


def A_iso(P, t):
    from anant_bsk import astro as A
    return A.jd_to_iso(P.jd0 + t / 86400.0)[:19]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(ROOT, "config", "sim.cfg"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output_bsk"))
    ap.add_argument("--viewer", default=os.path.join(ROOT, "viewer", "sim_data_bsk.js"),
                    help="viewer data file to write ('' to skip)")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--start", choices=["mission", "launch"])
    ap.add_argument("--set", action="append", help="override: section.key=value")
    ap.add_argument("--fault", action="append", help="inject: 'label=t_hours,kind[,arg[,duration_s]]'")
    ap.add_argument("--command", action="append", help="telecommand: 'label=t_hours,SAFE|GO'")
    ap.add_argument("--chunk-h", type=float, default=1.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    txt = build_text(args.config, args)
    t0 = time.time()
    P = load_params(Ini(txt, args.config))
    warn = finish_warnings(P)
    if warn and not args.quiet:
        print(warn, end="")
    sim = AnantSim(P, verbose=not args.quiet).run(chunk_h=args.chunk_h)
    con = console_report(sim)
    print(con, end="")
    write_csvs(sim, args.out)
    if args.viewer:
        write_viewer(sim, args.viewer, warn + con)
    print(f"wrote {args.out}/ (timeline, events, orbits, tasks, fsw_transitions, fsw_state_table, captures)"
          + (f" and {args.viewer}" if args.viewer else "") + f"  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()

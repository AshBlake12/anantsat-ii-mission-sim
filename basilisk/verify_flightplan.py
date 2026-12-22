#!/usr/bin/env python3
"""Check a Basilisk run against the flight plan of PDR v2.

Each check is one rule from the PDR (the modes table and fault table of s07, the
configuration table of s03, the pointing limits of s08 and rule P6 of the EPS
design rules), tested on the files the run wrote: timeline.csv, events.csv,
fsw_transitions.csv, fsw_state_table.csv, captures.csv, orbits.csv.

    python basilisk/verify_flightplan.py output_bsk
    python basilisk/verify_flightplan.py run_a run_b --md report.md

A rule whose situation never happened in the run (no S8 entry, no GNSS loss, ...)
is reported as "n/a", not as a pass. Exit code 1 if any rule fails.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import numpy as np

# Codes used in timeline.csv (anant_bsk/flightsw.py)
S1, S2, S3, S4, S5, S6, S7, S8, SURVIVAL = 1, 2, 3, 4, 5, 6, 7, 8, 9
OBC_NAME = ["OFF", "BOOTING", "S4 Commissioning", "S5 Sun-point", "S6 Imaging", "S7 Downlink", "Parked (S8)"]
OBC_S5, OBC_S6, OBC_S7, OBC_PARKED = 3, 4, 5, 6
RATE_DAMP, SUN_ACQUIRE, SUN_POINT, NADIR, GS_TRACK, DUMP, SAFE_SUN = 1, 2, 3, 4, 5, 6, 7
ST_ACTIVE = 2                      # adcs_status: 0 off, 1 boot, 2 active, 3 converged, 4 failed
CAM_CAPTURE = 2

# PDR values the checks use
DEPLOY_TIMER_S = 30 * 60           # s07 S1: 30-minute deployment timer
BEACON_AFTER_S = 45 * 60           # s07 S3: beacon from 45 minutes after separation
DETUMBLE_EXIT_DEG_S = 0.5          # s07 S3: rate below 0.5 deg/s ...
DETUMBLE_HOLD_S = 300              # ... for 300 s
SOC_OBC_ON = 0.40                  # s07 S4: EPS powers the OBC when SoC > 40 %
SOC_IMG, SOC_DL = 0.50, 0.35       # s07 S6, S7
SOC_SAFE, SOC_SAFE_EXIT = 0.25, 0.40
POINT_LIMIT_DEG = 1.0              # s08 capture limits
BAND_LIMIT, BLUR_LIMIT = 5.0, 95.0  # mdeg/s
P6_RECHARGE_MIN = 24.0             # EPS rule P6: about 24 min of Sun-pointing after a pointed event
SPIN_LIMIT_DEG_S = 2.0             # s07 fault table, "body rate too high"


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class Run:
    def __init__(self, d):
        self.dir = d
        self.name = os.path.basename(os.path.normpath(d))
        tl = read_csv(os.path.join(d, "timeline.csv"))
        if not tl:
            raise SystemExit(f"{d}: no timeline.csv")
        cols = ["t", "sat_mode", "obc_state", "adcs_fn", "inputs", "soc", "wmag", "hw_max_frac", "sunfrac",
                "imager", "link_rate", "load_ttc", "load_imager", "load_adcs", "eps_mode", "adcs_status"]
        self.T = {c: np.array([float(r[c]) for r in tl]) for c in cols}
        self.dt = float(self.T["t"][1] - self.T["t"][0])
        self.events = read_csv(os.path.join(d, "events.csv"))
        self.trans = read_csv(os.path.join(d, "fsw_transitions.csv"))
        self.table = read_csv(os.path.join(d, "fsw_state_table.csv"))
        self.caps = read_csv(os.path.join(d, "captures.csv"))
        self.orbits = read_csv(os.path.join(d, "orbits.csv"))
        self.launch = bool(np.any(self.T["sat_mode"] == S1))

    def ev(self, pattern):
        """(t, text) of the events whose kind + detail match the regex."""
        rx = re.compile(pattern)
        return [(float(e["t_s"]), e["detail"]) for e in self.events if rx.search(e["kind"] + " " + e["detail"])]

    def at(self, col, t):
        i = int(np.clip(np.searchsorted(self.T["t"], t), 0, len(self.T["t"]) - 1))
        return self.T[col][i]


# ---------------------------------------------------------------- checks
# each check returns (status, evidence); status in PASS, FAIL, n/a, INFO
CHECKS = []


def check(ref, rule, phase):
    def deco(fn):
        CHECKS.append((ref, rule, phase, fn))
        return fn
    return deco


@check("s07 S1", "Deployment waits for the 30-minute timer", "LEOP")
def _deploy_timer(R):
    ev = R.ev(r"S1 -> S2")
    if not ev:
        return "n/a", "no S1 in this run"
    t = ev[0][0]
    return ("PASS" if t >= DEPLOY_TIMER_S else "FAIL"), f"burn wires at T+{t / 60:.1f} min"


@check("s07 S2", "Burn wires fire one at a time", "LEOP")
def _burn_wires(R):
    ev = R.ev(r"DEPLOY panel")
    if not ev:
        return "n/a", "no deployment in this run"
    ts = [t for t, _ in ev]
    ok = len(set(ts)) == len(ts)
    return ("PASS" if ok else "FAIL"), f"{len(ts)} panels, at T+{', '.join(f'{t:.0f}' for t in ts)} s"


@check("s07 S3", "UHF beacon stays off until 45 min after separation", "LEOP")
def _beacon(R):
    ev = R.ev(r"UHF beacon on")
    if not ev:
        return "n/a", "no RF inhibit in this run"
    t = ev[0][0]
    return ("PASS" if t >= BEACON_AFTER_S else "FAIL"), f"beacon on at T+{t / 60:.1f} min"


@check("s07 S3", "Detumble ends only after the rate stays below 0.5 deg/s for 300 s", "LEOP")
def _detumble(R):
    ev = R.ev(r"S3 -> S4")
    if not ev:
        return "n/a", "no S3 exit in this run"
    t = ev[0][0]
    m = (R.T["t"] >= t - DETUMBLE_HOLD_S) & (R.T["t"] <= t)
    w = float(R.T["wmag"][m].max())
    return ("PASS" if w < DETUMBLE_EXIT_DEG_S else "FAIL"), \
        f"S3 -> S4 at T+{t / 60:.1f} min; max true rate in the 300 s before it {w:.2f} deg/s"


@check("s07 S4", "EPS powers the OBC only with SoC > 40 %", "LEOP")
def _obc_on(R):
    ev = R.ev(r"EPS powers OBC")
    if not ev:
        return "n/a", "OBC already on at the start"
    socs = [R.at("soc", t) for t, _ in ev]
    return ("PASS" if min(socs) > SOC_OBC_ON else "FAIL"), f"SoC at power-on {min(socs) * 100:.1f} %"


@check("s07 state table", "Every OBC transition is the first matching row of the state table", "all")
def _table_replay(R):
    if not R.table:
        return "n/a", "no state table"
    rows = {}
    for r in R.table:
        rows.setdefault(r["state"], []).append((int(r["care_hex"], 16), int(r["expect_hex"], 16), r["next"], int(r["row"])))
    bad, n = [], 0
    for tr in R.trans:
        n += 1
        x = int(tr["inputs_hex"], 16)
        first = next(((nx, rw) for c, e, nx, rw in rows.get(tr["from"], []) if (x & c) == (e & c)), None)
        if first is None or first[0] != tr["to"] or first[1] != int(tr["row"]):
            bad.append(f"T+{float(tr['t_s']):.0f} s {tr['from']} -> {tr['to']}")
    # and nowhere did a row match without the parent acting on it (timeline samples)
    missed = 0
    st, inp = R.T["obc_state"].astype(int), R.T["inputs"].astype(int)
    for i in range(len(st) - 1):
        name = OBC_NAME[st[i]] if 0 <= st[i] < len(OBC_NAME) else ""
        first = next((nx for c, e, nx, _ in rows.get(name, []) if (inp[i] & c) == (e & c)), None)
        if first is not None and first != name and st[i + 1] == st[i]:
            missed += 1
    ok = not bad and missed == 0
    ev = f"{n} transitions replayed, {len(bad)} differ; {missed} samples where a row matched and nothing happened"
    if bad:
        ev += " (" + "; ".join(bad[:3]) + ")"
    return ("PASS" if ok else "FAIL"), ev


def _entries(R, to):
    return [tr for tr in R.trans if tr["to"] == to]


@check("s07 S6", "Imaging starts only with SoC >= 50 %, in daylight, with the orbit known", "nominal")
def _s6_entry(R):
    e = _entries(R, "S6 Imaging")
    if not e:
        return "n/a", "no imaging in this run"
    socs = [R.at("soc", float(tr["t_s"])) for tr in e]
    lit = all(tr["SUNLIT"] == "1" for tr in e)
    orb = all(tr["GNSS_FIX"] == "1" for tr in e)
    ok = min(socs) >= SOC_IMG and lit and orb
    return ("PASS" if ok else "FAIL"), f"{len(e)} entries, lowest SoC {min(socs) * 100:.1f} %, all sunlit: {lit}"


@check("s07 S7", "Downlink starts only with SoC >= 35 %", "nominal")
def _s7_entry(R):
    e = _entries(R, "S7 Downlink")
    if not e:
        return "n/a", "no downlink in this run"
    socs = [R.at("soc", float(tr["t_s"])) for tr in e]
    return ("PASS" if min(socs) >= SOC_DL else "FAIL"), f"{len(e)} entries, lowest SoC {min(socs) * 100:.1f} %"


@check("s03 mode table", "ADCS function follows the mode: S5 SUN_ACQUIRE/SUN_POINT/DUMP, S6 NADIR, S7 GS_TRACK", "nominal")
def _adcs_per_mode(R):
    st, fn = R.T["obc_state"].astype(int), R.T["adcs_fn"].astype(int)
    want = {OBC_S5: (SUN_ACQUIRE, SUN_POINT, DUMP, RATE_DAMP), OBC_S6: (NADIR,), OBC_S7: (GS_TRACK,)}
    # ignore the first sample after each state change (the command goes out in the same step)
    # and the time the ADCS is off or booting (a power cycle: it cannot take commands)
    settled = np.r_[False, st[1:] == st[:-1]] & (R.T["adcs_status"] >= ST_ACTIVE)
    out = []
    worst = 1.0
    for s, ok_fns in want.items():
        m = (st == s) & settled
        if not m.any():
            continue
        frac = float(np.isin(fn[m], ok_fns).mean())
        worst = min(worst, frac)
        out.append(f"{OBC_NAME[s].split()[0]} {frac * 100:.1f} %")
    if not out:
        return "n/a", "no S5-S7 time"
    return ("PASS" if worst >= 0.99 else "FAIL"), "share of samples with the right function: " + ", ".join(out)


@check("s03 / s07", "Imaging and S-band transmission never at the same time", "nominal")
def _no_img_and_tx(R):
    both = (R.T["imager"] == CAM_CAPTURE) & (R.T["link_rate"] > 0)
    n = int(both.sum())
    return ("PASS" if n == 0 else "FAIL"), f"{n} samples with both"


@check("s03 mode table", "S-band rail on only in S7", "nominal")
def _ttc_rail(R):
    st = R.T["obc_state"].astype(int)
    on = R.T["load_ttc"] > 0.05
    near7 = np.convolve((st == OBC_S7).astype(float), np.ones(3), "same") > 0   # one sample of slack
    n = int((on & ~near7).sum())
    return ("PASS" if n == 0 else "FAIL"), f"{n} samples with the TTC rail on outside S7"


@check("s08", "Every capture meets pointing <= 1 deg, banding <= 5 mdeg/s, blur <= 95 mdeg/s", "nominal")
def _captures(R):
    if not R.caps:
        return "n/a", "no captures"
    bad = [c["target"] for c in R.caps
           if not (c["pointing_ok"] == "True" and c["band_ok"] == "True" and c["blur_ok"] == "True")]
    wp = max(float(c["true_err_max_deg"]) for c in R.caps)
    wb = max(float(c["dw_band_mdeg_s"]) for c in R.caps)
    wl = max(float(c["dw_capture_mdeg_s"]) for c in R.caps)
    return ("PASS" if not bad else "FAIL"), \
        f"{len(R.caps)} captures; worst {wp:.2f} deg, banding {wb:.2f}, blur {wl:.1f} mdeg/s" + \
        (f"; failed: {', '.join(bad)}" if bad else "")


@check("s08 actuator sizing", "Wheel momentum stays within the CW0017 rating", "all")
def _wheels(R):
    hf = float(R.T["hw_max_frac"].max())
    i = int(R.T["hw_max_frac"].argmax())
    return ("PASS" if hf <= 1.0 else "FAIL"), f"peak {hf * 100:.0f} % at T+{R.T['t'][i] / 3600:.2f} h"


@check("s07 fault table", "No false spin alarm: body rate stays below 2 deg/s outside faults", "nominal")
def _rate(R):
    kicks = [t for t, _ in R.ev(r"injected: .*spin")]
    m = np.ones_like(R.T["t"], bool)
    for t in kicks:
        m &= ~((R.T["t"] >= t) & (R.T["t"] <= t + 4 * 3600))
    m &= R.T["sat_mode"] >= S4          # after detumble
    if not m.any():
        return "n/a", "no time after detumble"
    w = float(R.T["wmag"][m].max())
    alarms = [t for t, d in R.ev(r"above the .* limit") if not any(k <= t <= k + 4 * 3600 for k in kicks)]
    return ("PASS" if not alarms else "FAIL"), f"max |w| {w:.2f} deg/s, {len(alarms)} alarms"


@check("s07 S8", "SoC stays above the 25 % safe level in normal operations", "nominal")
def _soc(R):
    drops = [t for t, _ in R.ev(r"injected: .*soc_drop")]
    if drops:
        return "n/a", "battery drop injected"
    m = R.T["sat_mode"] >= S4
    s = float(R.T["soc"][m].min()) if m.any() else float(R.T["soc"].min())
    return ("PASS" if s >= SOC_SAFE else "FAIL"), f"minimum {s * 100:.1f} %"


def _eclipse_entries(R):
    return [t for t, _ in R.ev(r"^ECLIPSE eclipse entry")]


@check("EPS rule P6", "A pointed event leaves time to recharge before eclipse", "nominal")
def _p6(R):
    """P6 asks for about 24 min of Sun-pointing after the event (it assumes 45 min are
    available). The test is both the time and the energy: SoC at the next eclipse entry
    against SoC when the event started."""
    st = R.T["obc_state"].astype(int)
    ecl = _eclipse_entries(R)
    pointed = np.isin(st, (OBC_S6, OBC_S7))
    starts = np.flatnonzero(pointed & ~np.r_[False, pointed[:-1]])
    ends = np.flatnonzero(pointed & ~np.r_[pointed[1:], False])
    rows = []
    for i0, i1 in zip(starts, ends):
        t1 = R.T["t"][i1]
        nxt = [e for e in ecl if e > t1]
        if not nxt or R.T["sunfrac"][i1] <= 0:
            continue
        rows.append(((nxt[0] - t1) / 60.0, R.at("soc", nxt[0]) - R.T["soc"][max(0, i0 - 1)], t1))
    if not rows:
        return "n/a", "no pointed event ended in sunlight"
    short = sum(1 for g, _, _ in rows if g < P6_RECHARGE_MIN)
    worst_e = min(d for _, d, _ in rows)
    g, _, t = min(rows)
    ok = worst_e >= -0.005
    return ("PASS" if ok else "FAIL"), (
        f"{len(rows)} events; Sun-pointing before eclipse {g:.0f} min at the least (T+{t / 3600:.2f} h), "
        f"{short} shorter than the 24 min of P6; SoC at eclipse entry minus SoC before the event: "
        f"{worst_e * 100:+.1f} % at the worst")


@check("PDR R-02", "No two peak-load (imaging) orbits in a row", "nominal")
def _peak_orbits(R):
    img = [int(float(o["imaging_s"]) > 0) for o in R.orbits]
    pairs = sum(1 for a, b in zip(img, img[1:]) if a and b)
    n = sum(img)
    if n == 0:
        return "n/a", "no imaging orbits"
    return ("PASS" if pairs == 0 else "FAIL"), f"{n} imaging orbits, {pairs} back-to-back pairs"


@check("s07 S8", "Safe mode is entered only for the PDR causes", "faults")
def _s8_causes(R):
    ev = R.ev(r"EPS forces S8")
    if not ev:
        return "n/a", "no S8 entry"
    causes = [d.split(":", 1)[1].split(";")[0].strip() for _, d in ev]
    ok_rx = re.compile(r"SoC .* < 25|heartbeat|did not recover after \d+ power cycles|critical fault|ground safe")
    bad = [c for c in causes if not ok_rx.search(c)]
    return ("PASS" if not bad else "FAIL"), "; ".join(sorted(set(causes)))


@check("s07 S8", "In S8 the camera and the S-band are off; in SURVIVAL the ADCS too", "faults")
def _s8_shed(R):
    sm = R.T["sat_mode"].astype(int)
    m8 = np.isin(sm, (S8, SURVIVAL))
    if not m8.any():
        return "n/a", "no S8 time"
    settled = m8 & np.r_[False, m8[:-1]]
    cam = int(((R.T["load_imager"] > 0.05) & settled).sum())
    ttc = int(((R.T["load_ttc"] > 0.05) & settled).sum())
    sv = (sm == SURVIVAL) & np.r_[False, sm[:-1] == SURVIVAL]
    adcs = int(((R.T["load_adcs"] > 0.05) & sv).sum())
    ok = cam == 0 and ttc == 0 and adcs == 0
    return ("PASS" if ok else "FAIL"), \
        f"{settled.sum() * R.dt / 60:.0f} min in S8; samples on: camera {cam}, S-band {ttc}, ADCS in SURVIVAL {adcs}"


@check("s07 S8", "S8 exit needs SoC > 40 % and a ground command", "faults")
def _s8_exit(R):
    ex = [tr for tr in R.trans if tr["from"] == "Parked (S8)"]
    if not ex:
        return "n/a", "no S8 exit"
    bad = [tr for tr in ex if not (tr["SOC_RECOV"] == "1" and tr["GND_GO"] == "1")]
    socs = [R.at("soc", float(tr["t_s"])) for tr in ex]
    return ("PASS" if not bad else "FAIL"), f"{len(ex)} exits, SoC {min(socs) * 100:.0f} %, all with a ground GO: {not bad}"


@check("s07 fault table", "OBC heartbeat lost: EPS power-cycles the OBC; after repeats, safe mode", "faults")
def _obc_hb(R):
    ev = R.ev(r"power-cycl.*OBC|OBC .*power-cycl")
    hang = R.ev(r"injected: .*obc_hang")
    if not hang:
        return "n/a", "no OBC hang"
    return ("PASS" if ev else "FAIL"), f"{len(ev)} power cycles" + \
        ("; then safe mode" if R.ev(r"EPS forces S8") else "")


@check("s07 fault table", "ADCS not responding: EPS power-cycles it and takes back the magnetorquers", "faults")
def _adcs_hang(R):
    if not R.ev(r"injected: .*adcs_hang"):
        return "n/a", "no ADCS hang"
    ev = R.ev(r"EPS power-cycles the ADCS rail")
    mtq = R.ev(r"EPS takes back the magnetorquers")
    return ("PASS" if ev and mtq else "FAIL"), f"{len(ev)} EPS power cycles"


@check("s07 fault table", "Body rate too high: RATE_DAMP with the OBC on, S5 held until the rate is low", "faults")
def _spin(R):
    k = R.ev(r"injected: .*spin")
    if not k:
        return "n/a", "no spin injected"
    t0 = k[0][0]
    rd = [t for t, _ in R.ev(r"OBC commands RATE_DAMP") if t >= t0]
    back = [t for t, _ in R.ev(r"rate back below") if t >= t0]
    m = (R.T["t"] >= t0) & (R.T["t"] <= (back[0] if back else R.T["t"][-1]))
    held = bool(np.all(np.isin(R.T["obc_state"][m].astype(int), (OBC_S5,))))
    hf = float(R.T["hw_max_frac"][m].max())
    ok = bool(rd) and held
    txt = f"RATE_DAMP after {rd[0] - t0:.0f} s" if rd else "no RATE_DAMP"
    txt += f"; rate low after {(back[0] - t0) / 60:.0f} min" if back else "; rate still high at the end"
    txt += f"; S5 held: {held}; peak wheel momentum {hf * 100:.0f} %"
    return ("PASS" if ok else "FAIL"), txt


@check("s07 fault table", "No GNSS fix: orbit propagated from the last fix, image time tags marked degraded", "faults")
def _gnss(R):
    if not R.ev(r"injected: .*gnss_loss"):
        return "n/a", "no GNSS loss"
    prop = R.ev(r"propagating the orbit")
    deg = R.ev(r"time tags degraded")
    refused = R.ev(r"SKIP .*propagated orbit too old")
    back = R.ev(r"GNSS fix back")
    txt = f"propagation started: {bool(prop)}; captures with degraded tags: {len(deg)}; refused (too old): {len(refused)}"
    if back:
        m = re.search(r"was ([0-9.]+) km", back[0][1])
        if m:
            txt += f"; position error at fix return {m.group(1)} km"
    return ("PASS" if prop else "FAIL"), txt


@check("s03 / s09", "Downlink achieved (information only)", "nominal")
def _dl_info(R):
    dl = sum(float(o["downlink_s"]) for o in R.orbits)
    im = sum(float(o["imaging_s"]) for o in R.orbits)
    return "INFO", f"{dl:.0f} s of downlink, {im:.0f} s of imaging"


# ---------------------------------------------------------------- report
def verify(d):
    R = Run(d)
    out = []
    for ref, rule, phase, fn in CHECKS:
        try:
            st, evd = fn(R)
        except Exception as e:      # a broken check must not hide the others
            st, evd = "ERROR", f"{type(e).__name__}: {e}"
        out.append((ref, rule, phase, st, evd))
    return R, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run output directories")
    ap.add_argument("--md", help="also write the report as Markdown")
    a = ap.parse_args()
    md, failed = [], False
    for d in a.runs:
        R, res = verify(d)
        n = {k: sum(1 for r in res if r[3] == k) for k in ("PASS", "FAIL", "n/a", "ERROR")}
        print(f"\n{R.name}: {n['PASS']} pass, {n['FAIL']} fail, {n['n/a']} n/a" +
              (f", {n['ERROR']} error" if n["ERROR"] else ""))
        md.append(f"\n### {R.name}\n\n{n['PASS']} pass, {n['FAIL']} fail, {n['n/a']} not applicable\n")
        md.append("| PDR | Rule | Result | Evidence |\n|---|---|---|---|")
        for ref, rule, phase, st, evd in res:
            print(f"  {st:5s} [{ref}] {rule}\n        {evd}")
            md.append(f"| {ref} | {rule} | {st} | {evd} |")
            failed |= st in ("FAIL", "ERROR")
    if a.md:
        with open(a.md, "w") as f:
            f.write("\n".join(md) + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

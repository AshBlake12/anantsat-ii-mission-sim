"""AnantSAT-II flight software, as the PDR v2 lays it out.

Three computers decide or act:

* EPS microcontroller (SAMD21), "decided by the EPS": S1 Separation, S2 Deploy,
  S3 Detumble, S8 Safe (SAFE-SUN / SURVIVAL). It grants rails, watches the OBC
  heartbeat, sheds load and is the only unit that can force safe mode.
  PDR s07 Table "Modes of operation", Table "Faults and responses"; EPS s5.

* OBC (Zynq-7020, Linux), "decided by the OBC": S4 Commissioning, S5 Sun-point,
  S6 Imaging, S7 Downlink, and Parked while the EPS holds S8. The flight plan is a
  stratos actor model (PDR s07.1): readers own input bits and signal changes as
  (care | change) halves, the parent holds the 24-bit input mask and a static
  state table of (care, expect, next) rows and takes the first matching row of
  the current state; exactly one state process runs.

* ADCS computer (STM32H753): runs one function at a time on command (PDR s08
  Table "ADCS functions"): STANDBY, RATE_DAMP, SUN_ACQUIRE, SUN_POINT, NADIR,
  GS_TRACK, DUMP, SAFE_SUN. Reports active / converged / failed. If commands
  stop for longer than a set time it returns to STANDBY with zero wheel torque
  and the EPS takes back the magnetorquers.

The bit names below are not in the PDR (only their owners are: EPS link 6-10, 16;
ADCS link 4, 5, 13; Schedule 11, 12, 18; Payload 14; Ground 15, 19; Health 17),
so they are tagged [A]. The table is generated once from the config (priority
rule) and printed row by row in the report, so it can be reviewed like the
flight source.
"""
from __future__ import annotations

import math

import numpy as np

from . import astro as A
from .bsk_modules import ActuatorGate, Guidance, GuidMux
from .planner import ACTIVE, DONE, DOWNLINK, IMAGING, PENDING, SKIPPED

# ----------------------------------------------------------------- modes
OFF, S1, S2, S3, S4, S5, S6, S7, S8 = range(9)
SURVIVAL = 9
SAT_MODE_NAME = {OFF: "OFF", S1: "S1 Separation", S2: "S2 Deploy", S3: "S3 Detumble", S4: "S4 Commissioning",
                 S5: "S5 Sun-point", S6: "S6 Imaging", S7: "S7 Downlink", S8: "S8 Safe (SAFE-SUN)",
                 SURVIVAL: "S8 Safe (SURVIVAL)"}
# EPS modes
EPS_S1, EPS_S2, EPS_S3, EPS_OBC, EPS_SAFE_SUN, EPS_SURVIVAL = range(6)
EPS_NAME = ["S1 SEPARATION", "S2 DEPLOY", "S3 DETUMBLE", "OBC IN CHARGE", "S8 SAFE-SUN", "S8 SURVIVAL"]
# OBC states (stratos state processes)
OBC_OFF, OBC_BOOT, OBC_S4, OBC_S5, OBC_S6, OBC_S7, OBC_PARKED = range(7)
OBC_NAME = ["OFF", "BOOTING", "S4 Commissioning", "S5 Sun-point", "S6 Imaging", "S7 Downlink", "Parked (S8)"]
# ADCS functions
F_OFF, STANDBY, RATE_DAMP, SUN_ACQUIRE, SUN_POINT, NADIR, GS_TRACK, DUMP, SAFE_SUN = range(-1, 8)
FN_NAME = {F_OFF: "OFF", STANDBY: "STANDBY", RATE_DAMP: "RATE_DAMP", SUN_ACQUIRE: "SUN_ACQUIRE",
           SUN_POINT: "SUN_POINT", NADIR: "NADIR", GS_TRACK: "GS_TRACK", DUMP: "DUMP", SAFE_SUN: "SAFE_SUN"}
ST_OFF, ST_BOOT, ST_ACTIVE, ST_CONVERGED, ST_FAILED, ST_TIMEOUT = range(6)
ST_NAME = ["off", "boot", "active", "converged", "failed", "timeout"]
# camera states (same codes as the timeline 'imager' column)
CAM_OFF, CAM_WARM, CAM_CAPTURE, CAM_READOUT = range(4)

# ------------------------------------------------------------ input bits
#  bit, name, owner, meaning                                     ([A] names, [S] owners)
BITS = [
    (4, "RATE_HIGH", "ADCS link", "body rate above the spin limit (persisting)"),
    (5, "SUN_ACQ", "ADCS link", "Sun acquired: SUN_ACQUIRE / SUN_POINT converged once"),
    (6, "SOC_IMG", "EPS link", "SoC >= imaging floor (50 %)"),
    (7, "SOC_DL", "EPS link", "SoC >= downlink floor (35 %)"),
    (8, "SOC_RECOV", "EPS link", "SoC > safe-exit level (40 %)"),
    (9, "SOC_LOW", "EPS link", "SoC < safe level (25 %)"),
    (10, "SUNLIT", "EPS link", "array in sunlight"),
    (11, "IMG_DUE", "Schedule", "imaging window due (slew lead reached)"),
    (12, "PASS_DUE", "Schedule", "ground pass due (slew lead reached)"),
    (13, "ON_TARGET", "ADCS link", "commanded function converged"),
    (14, "CAPTURE_END", "Payload", "camera reports capture finished / aborted / timed out"),
    (15, "GND_GO", "Ground", "ground released operations (payload release / safe exit)"),
    (16, "EPS_SAFE", "EPS link", "EPS holds S8"),
    (17, "FAULT", "Health", "critical fault flag (EPS and payload links)"),
    (18, "GNSS_FIX", "Schedule", "orbit known: GNSS fix, or propagated from one within the age limit"),
    (19, "GND_SAFE", "Ground", "ground safe-mode command"),
]
BIT = {n: b for b, n, _, _ in BITS}


def mask(*names):
    """Bit mask of the named input bits."""
    m = 0
    for n in names:
        m |= 1 << BIT[n]
    return m


class Row:
    """One row of the OBC state table: in `state`, when the cared bits match, go to `next`."""
    __slots__ = ("state", "care", "expect", "next", "why")

    def __init__(self, state, ones=(), zeros=(), nxt=None, why=""):
        self.state = state
        self.care = mask(*ones) | mask(*zeros)
        self.expect = mask(*ones)
        self.next = nxt
        self.why = why

    def match(self, inputs):
        """PDR s07: (inputs & care) == (expect & care)."""
        return (inputs & self.care) == (self.expect & self.care)

    def text(self):
        """The row's condition in readable form, for fsw_state_table.csv."""
        ones = [n for b, n, _, _ in BITS if self.expect >> b & 1]
        zeros = [n for b, n, _, _ in BITS if (self.care >> b & 1) and not (self.expect >> b & 1)]
        cond = " & ".join(ones + ["!" + z for z in zeros]) or "(always)"
        return cond


def build_state_table(prio_imaging=True):
    """Static state table: rows per state, evaluated in order, first match wins."""
    T = []
    for s in (OBC_S4, OBC_S5, OBC_S6, OBC_S7):
        T.append(Row(s, ["EPS_SAFE"], [], OBC_PARKED, "EPS forces safe mode"))
        T.append(Row(s, ["GND_SAFE"], [], OBC_PARKED, "ground safe-mode command"))
        T.append(Row(s, ["FAULT"], [], OBC_PARKED, "critical fault"))
    img_entry = Row(OBC_S5, ["IMG_DUE", "SOC_IMG", "GNSS_FIX", "SUNLIT", "GND_GO"], ["RATE_HIGH"], OBC_S6,
                    "target window, SoC >= 50 %, orbit known, daylight")
    dl_entry = Row(OBC_S5, ["PASS_DUE", "SOC_DL", "GND_GO"], ["RATE_HIGH"], OBC_S7, "pass, SoC >= 35 %")
    T += [
        Row(OBC_S4, ["SUN_ACQ", "GND_GO"], ["RATE_HIGH"], OBC_S5, "Sun acquired and ground releases payload"),
        Row(OBC_S5, ["RATE_HIGH"], [], OBC_S5, "spin above limit: hold S5, ADCS RATE_DAMP"),
    ]
    T += [img_entry, dl_entry] if prio_imaging else [dl_entry, img_entry]
    T += [
        Row(OBC_S6, ["CAPTURE_END"], [], OBC_S5, "capture finished / aborted / timed out"),
        Row(OBC_S6, [], ["IMG_DUE"], OBC_S5, "window ends"),
        Row(OBC_S6, ["RATE_HIGH"], [], OBC_S5, "spin above limit"),
        Row(OBC_S7, [], ["PASS_DUE"], OBC_S5, "pass ends"),
        Row(OBC_S7, ["RATE_HIGH"], [], OBC_S5, "spin above limit"),
    ]
    if prio_imaging:
        T.append(Row(OBC_S7, ["IMG_DUE", "SOC_IMG", "GNSS_FIX", "SUNLIT"], [], OBC_S6,
                     "imaging has priority over downlink"))
    T.append(Row(OBC_PARKED, ["SOC_RECOV", "GND_GO"], ["EPS_SAFE", "GND_SAFE", "FAULT"], OBC_S5,
                 "SoC > 40 % and ground command"))
    return T


class Reader:
    """A stratos reader: owns a scope of up to 16 input bits and signals changes."""

    def __init__(self, name, scope):
        self.name = name
        self.scope = [BIT[n] for n in scope]
        self.names = list(scope)
        self.last = {}

    def signal(self, values):
        """values: {bit name: bool}. Returns (care16, change16) for the bits that changed."""
        care = change = 0
        for j, n in enumerate(self.names):
            if n not in values:
                continue
            v = bool(values[n])
            if self.last.get(n) != v:
                care |= 1 << j
                change |= int(v) << j
                self.last[n] = v
        return care, change


class Parent:
    """stratos parent: input bitmask, reader table, state table, one running state."""

    def __init__(self, table, readers):
        self.table = table
        self.readers = {r.name: r for r in readers}
        self.inputs = 0
        self.state = OBC_OFF
        self.transitions = []   # (t, from, to, row index, why, mask)
        self.signals = 0

    def on_signal(self, reader, care, change):
        """A reader signals a change: update only the bits in that reader's scope
        (care half selects the scope entries, change half gives their values)."""
        if not care:
            return
        self.signals += 1
        for j, bit in enumerate(reader.scope):
            if care >> j & 1:
                if change >> j & 1:
                    self.inputs |= 1 << bit
                else:
                    self.inputs &= ~(1 << bit)

    def evaluate(self, t):
        """Take the first matching row of the current state. Returns True if the state changed."""
        for i, row in enumerate(self.table):
            if row.state != self.state or not row.match(self.inputs):
                continue
            if row.next != self.state:   # self-transition leaves both processes as they are
                self.transitions.append((t, self.state, row.next, i, row.why, self.inputs))
                self.state = row.next
                return True
            return False
        return False


# ======================================================================
class FlightSoftware:
    """Runs inside the Basilisk executive at simulation.dt_s.

    h: handles (gate, mekf, guid, mux, sunsel, gyronav, bdot, servo, mm, capmon, rw_avail)
    """

    def __init__(self, P, plan, h, ev):
        self.P, self.plan, self.h, self.ev = P, plan, h, ev
        fp, F = P.fp, P.fsw
        self.F = F
        self.launch = fp["launch"]
        # ---- EPS
        self.eps_mode = EPS_S1 if self.launch else EPS_OBC
        self.deployed = not self.launch
        self.burn = []                 # (t_start, t_end, item)
        self.burn_i = -1
        self.deploy_tries = 0
        self.next_deploy_retry = None
        self.det_t0 = None
        self.det_below = 0.0
        self.detumbled_t = None
        self.obc_power = not self.launch
        self.obc_boot_end = 0.0 if not self.launch else None
        self.obc_cycles = 0
        self.obc_hb_t = 0.0
        self.safe_t = None
        self.shed_deadline = None
        self.beacon_on = not self.launch
        self.eps_bdot = False
        self.beacon_flags = set()
        # ---- ADCS
        self.adcs_power = not self.launch
        self.adcs_boot_end = 0.0
        self.adcs_hung = False
        self.adcs_fn = SUN_POINT if not self.launch else F_OFF
        self.adcs_status = ST_ACTIVE if not self.launch else ST_OFF
        self.adcs_cmd_t = 0.0
        self.adcs_commander = "OBC"
        self.adcs_conv_t = 0.0
        self.adcs_fn_t = 0.0
        self.adcs_conv_logged = False
        self.adcs_target = None
        self.adcs_cycles = 0
        self.rate_high_t = 0.0
        self.rate_high = False
        self.rate_low_t = 0.0
        self.sun_acq = not self.launch
        # ---- OBC (stratos)
        self.readers = [
            Reader("EPS link", ["SOC_IMG", "SOC_DL", "SOC_RECOV", "SOC_LOW", "SUNLIT", "EPS_SAFE"]),
            Reader("ADCS link", ["RATE_HIGH", "SUN_ACQ", "ON_TARGET"]),
            Reader("Schedule", ["IMG_DUE", "PASS_DUE", "GNSS_FIX"]),
            Reader("Payload", ["CAPTURE_END"]),
            Reader("Ground", ["GND_GO", "GND_SAFE"]),
            Reader("Health", ["FAULT"]),
        ]
        self.table = build_state_table(P.prio_imaging)
        self.parent = Parent(self.table, self.readers)
        self.obc_hung = False
        self.obc_hang_cycles_left = 0
        if not self.launch:
            self.parent.state = OBC_S5
        self.state_t = 0.0
        self.released = not self.launch     # payload released by the ground (commissioning done)
        self.s4_t = None
        # ---- schedule / payload
        self.tasks = plan.tasks
        self.next_task = 0
        self.img_task = -1
        self.pass_task = -1
        self.cur_task = -1
        self.cam = CAM_OFF
        self.cam_on_t = None
        self.sensor_t = None      # time of ENABLE SENSOR (FEE on), None while the sensor is off
        self.cap_t0 = None
        self.cap_end = False
        self.cap_result = ""
        self.captures = []
        self.radio_on = False
        self.hk_bits_left = 0.0
        self.dump_active = False
        self.block_reason = {}
        # ---- ground
        self.gnd_go = not self.launch
        self.gnd_safe = False
        self.gnd_queue = [dict(c) for c in P.ground_cmds]
        self.prev_vis = False
        self.passes_seen = 0
        self.uplinks = []
        # ---- faults
        self.faults = [dict(f, done=False, active=False) for f in P.faults]
        self.gnss_ok_until = 0.0
        self.gnss_lost = False
        self.fss_failed = False
        self.critical = False
        self.timeline = []   # (t, sat_mode, obc_state, adcs_fn, adcs_status, eps_mode, inputs)

    # ----------------------------------------------------------- helpers
    @property
    def obc_alive(self):
        """OBC powered, booted and not hung."""
        return self.obc_power and not self.obc_hung and self.obc_boot_end is not None and self.t >= self.obc_boot_end

    @property
    def adcs_alive(self):
        """ADCS powered, booted and answering."""
        return self.adcs_power and not self.adcs_hung and self.t >= self.adcs_boot_end

    def sat_mode(self):
        """Satellite mode S1..S8 (or SURVIVAL) for the timeline, from the EPS and OBC states."""
        e = self.eps_mode
        if e == EPS_S1:
            return S1
        if e == EPS_S2:
            return S2
        if e == EPS_S3:
            return S3
        if e == EPS_SAFE_SUN:
            return S8
        if e == EPS_SURVIVAL:
            return SURVIVAL
        st = self.parent.state
        return {OBC_S4: S4, OBC_S5: S5, OBC_S6: S6, OBC_S7: S7, OBC_PARKED: S8}.get(st, S4 if not self.released else S5)

    def adcs_command(self, fn, target=None, commander="OBC"):
        """Command an ADCS function (logged only when it changes)."""
        if not self.adcs_alive:
            return
        self.adcs_cmd_t = self.t
        self.adcs_commander = commander
        if fn != self.adcs_fn or target != self.adcs_target:
            if fn != self.adcs_fn:
                self.ev(self.t, "ADCS", f"{commander} commands {FN_NAME[fn]}"
                        + (f" ({target})" if isinstance(target, str) else ""))
                self.adcs_fn_t = self.t
                self.adcs_conv_t = 0.0
                self.adcs_conv_logged = False
                if self.h["servo"] is not None:
                    self.h["servo"].z = [0.0, 0.0, 0.0]
                self.adcs_status = ST_ACTIVE
            self.adcs_fn, self.adcs_target = fn, target

    # ======================================================== main step
    def step(self, t, dt, s):
        """s: sensed world (see Executive._sense)."""
        self.t = t
        self._faults(t, s)
        self._ground(t, s)
        self._eps(t, dt, s)
        self._obc(t, dt, s)
        self._adcs(t, dt, s)
        self.timeline.append((t, self.sat_mode(), self.parent.state if self.obc_power else OBC_OFF,
                              self.adcs_fn if self.adcs_power else F_OFF, self.adcs_status, self.eps_mode,
                              self.parent.inputs))

    # ================================================== fault injection
    def _faults(self, t, s):
        h = self.h
        for f in self.faults:
            if f["done"] or t < f["t"]:
                continue
            k = f["kind"]
            if not f["active"]:
                f["active"] = True
                self.ev(t, "FAULT", f"injected: {f['label']} ({k}" + (f", {f['arg']:g}" if f["arg"] else "") + ")")
                if k == "obc_hang":
                    self.obc_hung = True
                    self.obc_hang_cycles_left = int(f["arg"])  # power cycles that do not clear it
                elif k == "adcs_hang":
                    self.adcs_hung = True
                elif k == "rw_off":
                    i = int(f["arg"])
                    h["gate"].rw_ok[i] = 0.0
                    h["rw_avail"](i, False)
                elif k == "gnss_loss":
                    self.gnss_lost = True
                    h["orb"].fix_ok = False
                    self.ev(t, "OBC", "no GNSS fix: propagating the orbit from the last fix (J2)")
                elif k == "fss_fail":
                    self.fss_failed = True
                    h["fss"].enabled = False
                elif k == "mtq_fail":
                    h["gate"].mtq_ok = False
                elif k == "spin":
                    h["kick"](np.array([1.0, -1.0, 1.0]) / math.sqrt(3) * f["arg"] * A.DEG)
                elif k == "soc_drop":
                    h["bat"].energy_wh = max(0.0, h["bat"].energy_wh - f["arg"] * h["bat"].capacity_wh)
                else:
                    self.ev(t, "FAULT", f"unknown fault kind '{k}' ignored")
                if f["dur"] <= 0 and k not in ("obc_hang", "adcs_hang"):
                    f["done"] = True
            elif f["dur"] > 0 and t >= f["t"] + f["dur"]:
                f["done"] = True
                self.ev(t, "FAULT", f"cleared: {f['label']}")
                if k == "rw_off":
                    i = int(f["arg"])
                    h["gate"].rw_ok[i] = 1.0
                    h["rw_avail"](i, True)
                elif k == "gnss_loss":
                    self.gnss_lost = False
                    h["orb"].fix_ok = True
                    self.ev(t, "OBC", f"GNSS fix back; propagated position was {h['orb'].err_km:.2f} km off")
                elif k == "fss_fail":
                    self.fss_failed = False
                elif k == "mtq_fail":
                    h["gate"].mtq_ok = True
        self.critical = int(np.sum(h["gate"].rw_ok)) < 3 or (self.adcs_cycles > self.F["heartbeat_retries"])

    # ========================================================== ground
    def _ground(self, t, s):
        vis = s.gs_visible
        if vis and not self.prev_vis:
            self.passes_seen += 1
        self.prev_vis = vis
        if not vis:
            return
        # automatic operator actions, at a pass
        if self.launch and not self.released and self.s4_t is not None and self.sun_acq and \
                t >= self.s4_t + self.P.fp["commissioning_s"] and not any(c["cmd"] == "GO" for c in self.gnd_queue):
            self.gnd_queue.append(dict(label="payload release (commissioning done)", t=t, cmd="GO"))
        if self.eps_mode in (EPS_SAFE_SUN, EPS_SURVIVAL) and s.soc > self.P.soc["safe_exit"] and not self.gnd_safe \
                and not self.critical and not any(c["cmd"] == "GO" for c in self.gnd_queue):
            self.gnd_queue.append(dict(label="safe-mode exit", t=t, cmd="GO"))
        keep = []
        for c in self.gnd_queue:
            if c["t"] > t:
                keep.append(c)
                continue
            st = self.P.stations[s.gs_vis_idx]["name"]
            if c["cmd"] == "GO":
                self.gnd_go, self.gnd_safe = True, False
                if self.launch and not self.released:
                    self.released = True
            elif c["cmd"] == "SAFE":
                self.gnd_safe, self.gnd_go = True, False
            self.uplinks.append((t, c["cmd"], c["label"], st))
            self.ev(t, "UPLINK", f"{st}: telecommand {c['cmd']} ({c['label']})")
        self.gnd_queue = keep

    # ============================================================= EPS
    def _eps(self, t, dt, s):
        P, F, fp = self.P, self.F, self.P.fp
        m = self.eps_mode
        if self.launch and not self.beacon_on and t >= fp["t_rf"]:
            self.beacon_on = True
            self.ev(t, "TTC", "RF inhibit expired (45 min): UHF beacon on")
        # --- S1 Separation: 30-minute deployment timer
        if m == EPS_S1:
            if t >= fp["t_deploy"]:
                self.eps_mode = EPS_S2
                items = [(f"panel {n}", fp["s_pdeploy"]) for n in ("+X", "+Y", "-X", "-Y")]
                items.append(("UHF antenna", fp["s_adeploy"]))
                if fp["s_sdeploy"] > 0:
                    items.append(("S-band patch", fp["s_sdeploy"]))
                t0 = t
                self.burn = []
                for it, dur in items:
                    self.burn.append((t0, t0 + dur, it))
                    t0 = self.burn[-1][1]
                self.burn_i = 0
                self.deploy_tries = 1
                self.ev(t, "EPS", "S1 -> S2: deployment timer expired, firing burn wires one at a time")
            return
        # --- S2 Deploy
        if m == EPS_S2:
            while self.burn_i < len(self.burn) and t >= self.burn[self.burn_i][1]:
                it = self.burn[self.burn_i][2]
                ok = True
                if it.startswith("panel"):
                    idx = ["+X", "+Y", "-X", "-Y"].index(it.split()[1])
                    ok = not P.failed_panels[idx]
                self.ev(t, "DEPLOY", f"{it}: {'open' if ok else 'still stowed (switch closed)'}")
                self.burn_i += 1
            if self.burn_i >= len(self.burn):
                self.h["deploy"](t)
                self.deployed = True
                if P.n_failed:
                    self.next_deploy_retry = t + F["deploy_retry_s"]
                self.eps_mode = EPS_S3
                self.det_t0 = None
                self.ev(t, "EPS", "S2 -> S3: deployments done, B-dot starts after "
                                  f"{fp['t_adcs'] - fp['t_deploy']:.0f} s from separation +30 min")
            return
        # burn-wire retries for stowed panels, when power allows
        if self.next_deploy_retry is not None and t >= self.next_deploy_retry:
            if self.deploy_tries < F["deploy_retries"] and s.soc > P.soc["min_dl"]:
                self.deploy_tries += 1
                self.ev(t, "DEPLOY", f"retry {self.deploy_tries}/{F['deploy_retries']}: re-firing "
                                     f"{P.n_failed} stowed panel burn wire(s); still stowed")
                self.next_deploy_retry = t + F["deploy_retry_s"]
            else:
                self.next_deploy_retry = None
                if P.n_failed:
                    self.beacon_flags.add("deploy incomplete")
        # --- S3 Detumble (EPS MCU B-dot, OBC and ADCS off)
        w_eps = float(np.linalg.norm(s.gyro_eps))
        if m == EPS_S3:
            if t >= fp["t_adcs"] - 1e-9 or not self.launch:
                if self.det_t0 is None:
                    self.det_t0 = t
                    self.ev(t, "EPS", f"S3: EPS MCU B-dot on (EPS BNO055 magnetometer, three rods), "
                                      f"|w| = {math.degrees(w_eps):.2f} deg/s")
                if self.detumbled_t is None:
                    self.eps_bdot = True
                    self.det_below = self.det_below + dt if w_eps < fp["det_exit"] else 0.0
                    if self.det_below >= fp["det_hold"]:
                        self.detumbled_t = t
                        self.eps_bdot = False
                        self.ev(t, "EPS", f"S3: rate below {math.degrees(fp['det_exit']):.1f} deg/s for "
                                          f"{fp['det_hold']:.0f} s -> detumbled in {(t - self.det_t0) / 60:.1f} min")
                if self.detumbled_t is not None:
                    if s.soc > P.soc["safe_exit"]:
                        self._power_obc(t, "S3 -> S4: SoC > 40 %, EPS powers OBC, ADCS, wheels, GNSS")
                        self.eps_mode = EPS_OBC
                    elif w_eps > F["spin_limit"]:
                        self.detumbled_t = None
                        self.det_below = 0.0
            return
        # --- OBC in charge: heartbeat, low battery, shedding
        if m == EPS_OBC:
            if self.obc_power and self.obc_boot_end is not None and t >= self.obc_boot_end:
                if not self.obc_hung:
                    self.obc_hb_t = t
                elif t - self.obc_hb_t > F["heartbeat_timeout_s"]:
                    self.obc_cycles += 1
                    self.ev(t, "EPS", f"OBC heartbeat lost for {t - self.obc_hb_t:.0f} s -> power-cycle "
                                      f"#{self.obc_cycles}")
                    if self.obc_hang_cycles_left > 0:
                        self.obc_hang_cycles_left -= 1
                    else:
                        self.obc_hung = False
                        for f in self.faults:
                            if f["kind"] == "obc_hang" and f["active"]:
                                f["done"] = True
                    if self.obc_cycles > F["heartbeat_retries"]:
                        self.beacon_flags.add("OBC heartbeat")
                        self._enter_safe(t, f"OBC did not recover after {F['heartbeat_retries']} power cycles")
                        return
                    self._power_obc(t, None)
            if s.soc < P.soc["safe"]:
                self._enter_safe(t, f"SoC {s.soc * 100:.1f} % < {P.soc['safe'] * 100:.0f} %")
                return
            if self.gnd_safe:
                self._enter_safe(t, "ground safe-mode command")
                return
            if self.critical:
                self._enter_safe(t, "critical fault")
                return
            # the ADCS stops responding -> the EPS power-cycles it and takes back the torquers
            self._adcs_watch(t, s)
            # with the OBC off (not alive) the EPS damps the spin itself
            self.eps_bdot = (not self.obc_alive or not self.adcs_alive) and w_eps > F["spin_limit"]
            return
        # --- S8
        if m in (EPS_SAFE_SUN, EPS_SURVIVAL):
            if self.shed_deadline is not None and self.obc_power:
                if self.parent.state == OBC_PARKED or t >= self.shed_deadline or not self.obc_alive:
                    self.obc_power = False
                    self.parent.state = OBC_OFF
                    self.shed_deadline = None
                    self.ev(t, "EPS", "OBC shed (acknowledged safe mode)" if self.obc_alive else "OBC shed (timeout)")
            if m == EPS_SAFE_SUN:
                self._adcs_watch(t, s)
                if s.soc < F["survival_soc"] or (self.adcs_cycles > F["heartbeat_retries"]):
                    self.eps_mode = EPS_SURVIVAL
                    self.adcs_power = False
                    self.adcs_fn, self.adcs_status = F_OFF, ST_OFF
                    self.ev(t, "SAFE", f"SAFE-SUN -> SURVIVAL (SoC {s.soc * 100:.1f} %): ADCS and wheels shed, "
                                       "only the always-on domain")
                    return
                if self.adcs_alive:
                    self.adcs_command(SAFE_SUN, None, "EPS")
                self.eps_bdot = not self.adcs_alive and w_eps > F["spin_limit"]
            else:
                self.eps_bdot = w_eps > F["spin_limit"] or (self.eps_bdot and w_eps > fp["det_exit"])
                if s.soc > F["survival_soc"] + 0.05 and self.adcs_cycles <= F["heartbeat_retries"]:
                    self.eps_mode = EPS_SAFE_SUN
                    self._power_adcs(t)
                    self.ev(t, "SAFE", "SURVIVAL -> SAFE-SUN: ADCS and wheels back on")
            if (s.soc > P.soc["safe_exit"] and self.gnd_go and not self.gnd_safe and not self.critical
                    and self.eps_mode == EPS_SAFE_SUN):
                self.eps_mode = EPS_OBC
                self.obc_cycles = 0
                self._power_obc(t, f"S8 exit: SoC {s.soc * 100:.0f} % > 40 % and ground command -> OBC on")

    def _enter_safe(self, t, why):
        self.eps_mode = EPS_SAFE_SUN
        self.safe_t = t
        self.gnd_go = False
        self.shed_deadline = t + self.F["obc_shed_timeout_s"]
        self.cam = CAM_OFF
        self.radio_on = False
        self._end_task(t, abort="safe mode")
        self.ev(t, "SAFE", f"EPS forces S8 SAFE-SUN: {why}; camera and S-band shed, OBC after ack")
        if not self.adcs_power:
            self._power_adcs(t)

    def _power_obc(self, t, why):
        self.obc_power = True
        self.obc_boot_end = t + self.P.fp["obc_boot_s"]
        self.obc_hb_t = self.obc_boot_end
        self.parent.state = OBC_BOOT
        if why:
            self.ev(t, "EPS", why)
        if not self.adcs_power:
            self._power_adcs(t)

    def _power_adcs(self, t):
        self.adcs_power = True
        self.adcs_hung = False
        self.adcs_boot_end = t + self.F["adcs_boot_s"]
        self.adcs_fn, self.adcs_status = STANDBY, ST_BOOT
        self.adcs_cmd_t = self.adcs_boot_end
        self.h["mekf"].restart()
        self.h["mekf"].active = True
        self.sun_acq = False

    def _adcs_watch(self, t, s):
        """Unit not responding -> power-cycle its rail (by the OBC or the EPS)."""
        if self.adcs_power and self.adcs_hung and t >= self.adcs_boot_end + self.F["adcs_cmd_timeout_s"]:
            self.adcs_cycles += 1
            who = "OBC" if self.obc_alive else "EPS"   # detects it; the EPS owns the rail (PDR s07 fault table)
            self.ev(t, "FDIR", f"ADCS not responding ({who} detects) -> EPS power-cycles the ADCS rail (#{self.adcs_cycles}); "
                               "EPS takes back the magnetorquers meanwhile")
            for f in self.faults:
                if f["kind"] == "adcs_hang" and f["active"] and not f["done"]:
                    if f["arg"] <= 0 or self.adcs_cycles >= f["arg"]:
                        f["done"] = True
            still = any(f["kind"] == "adcs_hang" and f["active"] and not f["done"] for f in self.faults)
            self._power_adcs(t)
            self.adcs_hung = still

    # ============================================================= OBC
    def _obc(self, t, dt, s):
        P = self.P
        par = self.parent
        if not self.obc_power:
            par.state = OBC_OFF
            return
        if t < (self.obc_boot_end or 0.0):
            par.state = OBC_BOOT
            return
        if self.obc_hung:
            return     # no heartbeat, no ADCS commands, no state changes
        if par.state in (OBC_BOOT, OBC_OFF):
            par.inputs = 0
            for r in self.readers:
                r.last = {}
            par.state = OBC_S5 if self.released else OBC_S4
            if par.state == OBC_S4 and self.s4_t is None:
                self.s4_t = t
            self.ev(t, "OBC", f"TACOS booted -> stratos parent starts in {OBC_NAME[par.state]}")
            self.state_t = t
        self._schedule(t, s)
        soc = s.soc
        vals = {
            "EPS link": dict(SOC_IMG=soc >= P.soc["min_img"], SOC_DL=soc >= P.soc["min_dl"],
                             SOC_RECOV=soc > P.soc["safe_exit"], SOC_LOW=soc < P.soc["safe"], SUNLIT=s.sunlit,
                             EPS_SAFE=self.eps_mode in (EPS_SAFE_SUN, EPS_SURVIVAL)),
            "ADCS link": dict(RATE_HIGH=self.rate_high, SUN_ACQ=self.sun_acq,
                              ON_TARGET=self.adcs_status == ST_CONVERGED),
            "Schedule": dict(IMG_DUE=self.img_task >= 0, PASS_DUE=self.pass_task >= 0, GNSS_FIX=self._orbit_known(t)),
            "Payload": dict(CAPTURE_END=self.cap_end),
            "Ground": dict(GND_GO=self.gnd_go, GND_SAFE=self.gnd_safe),
            "Health": dict(FAULT=self.critical),
        }
        for r in self.readers:
            care, change = r.signal(vals[r.name])
            par.on_signal(r, care, change)
        old = par.state
        par.evaluate(t)
        if par.state != old:
            self._on_exit(t, old)
            self.state_t = t
            self._on_entry(t, par.state)
            self.ev(t, "MODE", f"{OBC_NAME[old]} -> {OBC_NAME[par.state]}: {par.transitions[-1][4]}")
        # ---- run the one state process
        st = par.state
        if st == OBC_S4:
            self._proc_sunpoint(t, s, commissioning=True)
        elif st == OBC_S5:
            self._proc_sunpoint(t, s)
        elif st == OBC_S6:
            self._proc_imaging(t, dt, s)
        elif st == OBC_S7:
            self._proc_downlink(t, s)
        elif st == OBC_PARKED:
            pass   # parked: the EPS runs S8

    # ---- schedule reader: which task is due (lead from the on-board estimate)
    def _schedule(self, t, s):
        P, plan, dt = self.P, self.plan, self.P.dt
        k = int(round(t / dt))
        tasks = self.tasks
        while self.next_task < len(tasks) and tasks[self.next_task].k1 < k:
            tk = tasks[self.next_task]
            if tk.status == PENDING:
                tk.status = SKIPPED
                tk.reason = self.block_reason.get(self.next_task, tk.reason or "not reached")
                lbl = self._task_label(tk)
                self.ev(t, "SKIP", f"{lbl} skipped ({tk.reason})")
            self.next_task += 1
        self.img_task = self.pass_task = -1
        guid = self.h["guid"]
        mekf = self.h["mekf"]
        C_est = mekf.C_BN if mekf.initialised else None
        for j in range(self.next_task, len(tasks)):
            tk = tasks[j]
            if tk.k0 > k + int(600 / dt):
                break
            if tk.status in (SKIPPED, DONE):
                continue
            if tk.status == ACTIVE:
                if tk.type == IMAGING:
                    self.img_task = j
                else:
                    self.pass_task = j
                continue
            if k > tk.k1:
                continue
            lead = 0.0
            late = tk.type == IMAGING and k + int(600 / dt) >= tk.k0   # check feasibility near the window
            if k < tk.k0 or late:
                if C_est is not None:
                    NR = guid.law(Guidance.IMAGING if tk.type == IMAGING else Guidance.DOWNLINK, tk.k0 * dt,
                                  plan.r[tk.k0], plan.v[tk.k0], tk.roll, gs=tk.target if tk.type == DOWNLINK else None)
                    c = (np.trace(C_est.T @ NR.T) - 1.0) / 2.0  # angle between [NB] and [NR]
                    theta = math.acos(max(-1.0, min(1.0, c)))
                else:
                    theta = math.pi
                lead = self._slew_time(theta, tk.type == IMAGING)
                if tk.type == IMAGING:
                    lead = max(lead, P.loads["imager_warmup_s"])
            if tk.type == IMAGING:
                # Too late to reach the strip: the slew, convergence and fine settle would not leave
                # the minimum capture length before the window closes (for example when the payload is
                # released at the same pass). Do not enter S6 and give up the pass for nothing.
                avail = (tk.k1 - k) * dt - P.pay["min_img_s"]
                if lead > 1.25 * avail + 10.0:   # clearly out of reach (the lead estimate is conservative)
                    why = self._why_blocked(t, tk, s)
                    self.block_reason[j] = why if why != "not reached" else \
                        f"too late to slew: needs {lead:.0f} s, {max(0.0, avail):.0f} s usable"
                    continue
                lead = lead if k < tk.k0 else 0.0
            if (tk.k0 - k) * dt <= lead:
                if tk.type == IMAGING and self.img_task < 0:
                    self.img_task = j
                if tk.type == DOWNLINK and self.pass_task < 0:
                    self.pass_task = j
                self.block_reason[j] = self._why_blocked(t, tk, s)

    def _slew_time(self, theta, imaging):
        """Closed-loop slew estimate for mrpSteering: rate-limited part at w_max, then the
        exponential tail (time constant 4/K1 for small MRP errors) down to the tolerance,
        plus the convergence hold and a margin."""
        P, F = self.P, self.F
        k1 = P.bsk["steer_k1"]
        th_s = 4.0 * P.w_max / k1                 # error below which the rate is no longer saturated
        tol = F["converge_deg"] if imaging else P.tol
        t_sat = max(0.0, theta - th_s) / P.w_max + P.w_max / P.a_max
        t_tail = 4.0 / k1 * math.log(max(1.0, min(theta, th_s) / tol))
        return t_sat + t_tail + F["converge_hold_s"] + F_LEAD_MARGIN + (F["fine_settle_s"] if imaging else 0.0)

    def _orbit_known(self, t):
        """PDR s07 "No GNSS fix": the OBC propagates the orbit from the last fix, so the orbit
        counts as known until the propagation is older than gnss_max_age_s."""
        return not self.gnss_lost or t - self.h["orb"].t_fix <= self.F["gnss_max_age_s"]

    def _why_blocked(self, t, tk, s):
        P = self.P
        if not self.released:
            return "commissioning (payload not released)"
        if self.eps_mode in (EPS_SAFE_SUN, EPS_SURVIVAL):
            return "safe mode"
        if not self.obc_alive:
            return "OBC off / rebooting"
        if self.rate_high:
            return "rate damping"
        if tk.type == IMAGING:
            if s.soc < P.soc["min_img"]:
                return f"battery {s.soc * 100:.0f}% < {P.soc['min_img'] * 100:.0f}%"
            if not self._orbit_known(t):
                return f"no GNSS fix for {(t - self.h['orb'].t_fix) / 3600:.1f} h (propagated orbit too old)"
            if self.parent.state == OBC_S7:
                return "busy: downlink pass"
            if self.h["ps"].cam_bits >= self.h["ps"].cam_cap:
                return "storage full"
        else:
            if s.soc < P.soc["min_dl"]:
                return f"battery {s.soc * 100:.0f}% < {P.soc['min_dl'] * 100:.0f}%"
            if self.parent.state == OBC_S6:
                return "preempted by imaging"
        return "not reached"

    def _task_label(self, tk):
        if tk.type == IMAGING:
            return "imaging " + self.P.targets[tk.target].name
        return "downlink pass " + self.P.stations[max(0, tk.target)]["name"]

    # ---- state entry / exit actions
    def _on_entry(self, t, st):
        if st == OBC_S6:
            j = self.img_task
            self.cur_task = j
            tk = self.tasks[j]
            tk.status = ACTIVE
            tk.slew_start_k = int(round(t / self.P.dt))
            self.cap_end, self.cap_t0, self.cap_result = False, None, ""
            self.ev(t, "TASK", f"{self._task_label(tk)}: EPS grants 5V_PAY, ADCS to NADIR "
                               f"(roll {math.degrees(tk.roll):.1f} deg)")
            if self.gnss_lost:
                o = self.h["orb"]
                self.ev(t, "OBC", f"image time tags degraded: orbit propagated for {(t - o.t_fix) / 60:.0f} min "
                                  f"since the last fix (position {o.err_km:.2f} km off the truth)")
        elif st == OBC_S7:
            j = self.pass_task
            self.cur_task = j
            tk = self.tasks[j]
            tk.status = ACTIVE
            tk.slew_start_k = int(round(t / self.P.dt))
            self.hk_bits_left = self.F["hk_downlink_mb"] * 8e6
            self.ev(t, "TASK", f"{self._task_label(tk)}: EPS grants the S-band rail, ADCS to GS_TRACK")
        elif st == OBC_PARKED:
            self.ev(t, "OBC", "parked: acknowledges S8 to the EPS")

    def _on_exit(self, t, st):
        if st in (OBC_S6, OBC_S7):
            self._end_task(t)

    def _end_task(self, t, abort=None):
        j = self.cur_task
        if j < 0:
            return
        tk = self.tasks[j]
        if tk.type == IMAGING:
            if self.cam == CAM_CAPTURE or self.cap_t0 is not None:
                self._capture_stop(t, abort or "window ends")
            elif tk.active_s <= 0:
                tk.reason = abort or "slew did not finish inside the window"
            self.cam = CAM_OFF
            self.cam_on_t = None
        else:
            self.radio_on = False
            if tk.active_s <= 0 and not tk.reason:
                tk.reason = abort or "no link"
        tk.status = DONE if tk.active_s > 0 else SKIPPED
        if tk.status == SKIPPED:
            self.ev(t, "SKIP", f"{self._task_label(tk)} skipped ({tk.reason})")
        self.cur_task = -1
        self.cap_end = False

    # ---- state processes
    def _proc_sunpoint(self, t, s, commissioning=False):
        P, F = self.P, self.F
        self.cam = CAM_OFF
        self.radio_on = False
        if self.rate_high:
            self.adcs_command(RATE_DAMP)
            return
        mekf = self.h["mekf"]
        if not mekf.initialised:
            self.adcs_command(SUN_ACQUIRE)
            return
        hf = s.hw_frac
        if self.dump_active and hf < F["dump_stop"]:
            self.dump_active = False
        elif not self.dump_active and hf > F["dump_start"]:
            self.dump_active = True
            self.ev(t, "ADCS", f"wheel momentum {hf * 100:.0f} % of rating -> DUMP")
        self.adcs_command(DUMP if self.dump_active else SUN_POINT)
        # S5 housekeeping: camera readout when the battery allows
        ps = self.h["ps"]
        if (not commissioning and ps.cam_bits > 0 and ps.obc_bits < ps.obc_cap and s.soc >= P.soc["min_dl"]):
            self.cam = CAM_READOUT

    def _proc_imaging(self, t, dt, s):
        P, F = self.P, self.F
        tk = self.tasks[self.cur_task]
        self.adcs_command(NADIR, P.targets[tk.target].name)
        t0w, t1w = tk.k0 * P.dt, tk.k1 * P.dt
        if self.cap_end:
            self._chain_next(t)
            return
        # camera rail on T - warm-up (imager ICD: 5V_PAY on T-60 s, poll start-up status)
        if self.cam == CAM_OFF and t >= t0w - P.loads["imager_warmup_s"]:
            self.cam = CAM_WARM
            self.cam_on_t = t
            self.sensor_t = None
        # ENABLE SENSOR when the window opens (UM 055303 s4.9.1.6): the FEE draws power from here on
        if self.cam == CAM_WARM and self.sensor_t is None and t >= t0w - F["sensor_enable_lead_s"]:
            self.sensor_t = t
        if self.cam == CAM_WARM and t0w <= t <= t1w:
            ready = t >= self.cam_on_t + max(F["camera_startup_s"], 0.0)
            on_target = self.adcs_status == ST_CONVERGED or getattr(self, "hot_chain", False)
            if t1w - t < P.pay["min_img_s"]:
                pass   # not enough of the strip left for a useful capture
            elif ready and on_target and s.sun_cam_deg >= math.degrees(P.pay["sun_excl"]):
                self.cam = CAM_CAPTURE
                self.cap_t0 = t
                self.cap_len = min(F["capture_max_s"], t1w - t)
                self.h["capmon"].arm()
                if F["capture_control"] == "hold":
                    if getattr(self, "hot_chain", False) and self.h["gate"].state == ActuatorGate.FREEZE:
                        pass        # keep the hold of the previous strip (same rate)
                    else:
                        self.h["gate"].freeze()
                self.hot_chain = False
                self.ev(t, "IMG", f"capture start: {P.targets[tk.target].name} "
                                  f"(pointing est. {math.degrees(s.guid_err):.2f} deg, true {s.perr_deg:.2f} deg)")
        if self.cam == CAM_CAPTURE:
            if t >= self.cap_t0 + self.cap_len - 1e-9:
                self._capture_stop(t, "finished")
                self._chain_next(t)
                if getattr(self, "hot_chain", False):
                    self._proc_imaging(t, dt, s)
            elif t > self.cap_t0 + F["capture_max_s"] + F["capture_timeout_margin_s"]:
                self._capture_stop(t, "timeout")
        elif t > t1w and self.cam != CAM_CAPTURE:
            tk.reason = "slew did not finish inside the window" if self.adcs_status != ST_CONVERGED else "window ends"
            self.cap_end = True
            self.cap_result = "aborted"
        if self.cap_end:
            self._chain_next(t)

    def _chain_next(self, t):
        """Back-to-back sites: stay in S6 (nadir) and take the next imaging task if it is due."""
        nxt = -1
        for j in range(self.next_task, len(self.tasks)):
            tk = self.tasks[j]
            if j == self.cur_task or tk.type != IMAGING or tk.status != PENDING:
                continue
            if tk.k0 * self.P.dt - t <= self.F["chain_gap_s"] and tk.k1 * self.P.dt >= t:
                nxt = j
            break
        if nxt < 0:
            return
        prev_roll = self.tasks[self.cur_task].roll
        was_capturing = self.cap_result == "finished"
        self._end_task(t)
        self.img_task = nxt
        self._on_entry(t, OBC_S6)
        # same nadir attitude and the camera just finished: keep the hold, start the next strip at once
        self.hot_chain = was_capturing and abs(self.tasks[nxt].roll - prev_roll) < 0.2 * A.DEG
        if self.hot_chain:
            self.cam = CAM_WARM
            self.cam_on_t = t - 1e3
            self.sensor_t = t          # sensor stays enabled between back-to-back strips

    def _chain_pass(self, t, tk):
        """The planner splits a pass around imaging slots. If the OBC stayed in S7 (imaging was not
        taken), continue with the next downlink task for the same station in this pass."""
        dt = self.P.dt
        for j in range(self.next_task, len(self.tasks)):
            nx = self.tasks[j]
            if j == self.cur_task or nx.type == IMAGING or nx.status != PENDING:
                continue
            if nx.target == tk.target and nx.k0 * dt - t <= 300.0 and nx.k1 * dt >= t:
                hk = self.hk_bits_left
                self._end_task(t)
                self.cur_task = j
                nx.status = ACTIVE
                nx.slew_start_k = int(round(t / dt))
                self.hk_bits_left = hk
                self.ev(t, "TASK", f"{self._task_label(nx)}: pass continues (already tracking)")
            return

    def _capture_stop(self, t, result):
        tk = self.tasks[self.cur_task]
        stats = self.h["capmon"].disarm() or {}
        F = self.F
        rec = dict(task=self.cur_task, target=self.P.targets[tk.target].name, t0=self.cap_t0, t1=t, result=result,
                   bits=tk.bits, perr_max_deg=getattr(self, "_cap_perr_max", float("nan")),
                   perr_mean_deg=float(np.mean(self._cap_perr)) if getattr(self, "_cap_perr", None) else float("nan"),
                   est_err_max_deg=getattr(self, "_cap_est_max", float("nan")),
                   sensor_on_s=t - self.sensor_t if self.sensor_t is not None else float("nan"), **stats)
        if stats:
            rec["band_ok"] = stats["dw_band"] <= F["dw_band_limit"]
            rec["blur_ok"] = stats["dw_capture"] <= F["dw_blur_limit"]
        rec["pointing_ok"] = rec["perr_max_deg"] <= math.degrees(F["converge_deg"]) * 1.15
        self.captures.append(rec)
        dwb = stats.get("dw_band", float("nan"))
        dwc = stats.get("dw_capture", float("nan"))
        self.ev(t, "IMG", f"capture {result}: {rec['target']}, {t - self.cap_t0:.0f} s, max true error "
                          f"{rec['perr_max_deg']:.2f} deg, dw(band) {math.degrees(dwb) * 1e3:.2f} mdeg/s "
                          f"[<= 5], dw(capture) {math.degrees(dwc) * 1e3:.1f} mdeg/s [<= 95]; "
                          f"DISABLE SENSOR after {rec['sensor_on_s']:.0f} s enabled")
        self.cam = CAM_OFF
        self.sensor_t = None
        self.cap_t0 = None
        self.cap_end = True
        self.cap_result = result
        self._cap_perr, self._cap_perr_max, self._cap_est_max = [], float("nan"), float("nan")

    def sensor_on(self):
        """True while the camera FEE is powered (ENABLE SENSOR .. DISABLE SENSOR), capture included."""
        return self.cam == CAM_CAPTURE or (self.cam == CAM_WARM and self.sensor_t is not None)

    def note_capture(self, perr_deg, est_deg):
        """Called by the executive each step while capturing (true and estimated errors)."""
        if not hasattr(self, "_cap_perr") or self._cap_perr is None:
            self._cap_perr = []
        self._cap_perr.append(perr_deg)
        self._cap_perr_max = max(self._cap_perr)
        self._cap_est_max = est_deg if math.isnan(getattr(self, "_cap_est_max", float("nan"))) else max(
            self._cap_est_max, est_deg)

    def _proc_downlink(self, t, s):
        tk = self.tasks[self.cur_task]
        if t > tk.k1 * self.P.dt:
            self._chain_pass(t, tk)
            tk = self.tasks[self.cur_task]
        self.cam = CAM_OFF
        self.adcs_command(GS_TRACK, self.P.stations[max(0, tk.target)]["name"])
        self.radio_on = tk.k0 * self.P.dt <= t <= tk.k1 * self.P.dt

    # ============================================================ ADCS
    def _adcs(self, t, dt, s):
        P, F, h = self.P, self.F, self.h
        gate, mux, guid, sunsel, mekf, mm = h["gate"], h["mux"], h["guid"], h["sunsel"], h["mekf"], h["mm"]
        # rate monitor (ADCS gyro)
        w = float(np.linalg.norm(s.gyro))
        if w > F["spin_limit"]:
            self.rate_high_t += dt
            self.rate_low_t = 0.0
        else:
            self.rate_high_t = 0.0
            self.rate_low_t += dt
        # A clear tumble (well above the limit, which no planned slew reaches) trips after a short
        # confirmation, before the pointing loop can load the wheels with the spin; a marginal
        # exceedance needs the full persistence time.
        persist = F["spin_fast_persist_s"] if w > F["spin_fast_factor"] * F["spin_limit"] else F["spin_persist_s"]
        if not self.rate_high and self.rate_high_t >= persist and self.adcs_alive:
            self.rate_high = True
            self.ev(t, "ADCS", f"body rate {math.degrees(w):.2f} deg/s above the "
                               f"{math.degrees(F['spin_limit']):.1f} deg/s limit")
        elif self.rate_high and w < P.fp["det_exit"] and self.rate_low_t >= 60.0:
            self.rate_high = False
            self.ev(t, "ADCS", f"rate back below {math.degrees(P.fp['det_exit']):.1f} deg/s")
        # ---- actuator authority
        if self.eps_bdot:
            if gate.state != ActuatorGate.BDOT:
                h["bdot"].restart()
            gate.state = ActuatorGate.BDOT
            if not self.adcs_alive:
                return
        if not self.adcs_power:
            if not self.eps_bdot:
                gate.state = ActuatorGate.OFF
            self.adcs_status = ST_OFF
            return
        if t < self.adcs_boot_end:
            self.adcs_status = ST_BOOT
            if not self.eps_bdot:
                gate.state = ActuatorGate.OFF
            return
        if self.adcs_hung:
            if not self.eps_bdot:
                gate.state = ActuatorGate.HOLD   # frozen: no new torque commands
            return
        # command watchdog
        if self.adcs_fn not in (STANDBY, F_OFF) and t - self.adcs_cmd_t > F["adcs_cmd_timeout_s"]:
            self.ev(t, "ADCS", f"no command from {self.adcs_commander} for {t - self.adcs_cmd_t:.0f} s -> STANDBY "
                               "(zero wheel torque), EPS takes back the magnetorquers")
            self.adcs_fn, self.adcs_status = STANDBY, ST_TIMEOUT
            self.adcs_fn_t = t
        fn = self.adcs_fn
        if self.eps_bdot:
            return
        # ---- configure the Basilisk chain for the function
        kp = P.adcs["k_dump"]
        sunsel.css_only = fn == SAFE_SUN or self.fss_failed
        mekf.active = True
        need_att = fn in (SUN_POINT, NADIR, GS_TRACK, DUMP)
        if fn in (STANDBY, F_OFF):
            gate.state = ActuatorGate.HOLD
        elif fn == RATE_DAMP:
            if gate.state != ActuatorGate.BDOT:
                h["bdot"].restart()
            gate.state = ActuatorGate.BDOT
        elif fn in (SUN_ACQUIRE, SAFE_SUN) or (need_att and not mekf.initialised):
            mux.sel = GuidMux.SUN_SAFE
            gate.state = ActuatorGate.WHEELS
        else:
            mux.sel = GuidMux.TRACK
            guid.mode = {SUN_POINT: Guidance.SUN, DUMP: Guidance.SUN, NADIR: Guidance.IMAGING,
                         GS_TRACK: Guidance.DOWNLINK}[fn]
            if fn == NADIR and self.cur_task >= 0:
                guid.roll = self.tasks[self.cur_task].roll
            else:
                guid.roll = 0.0
            if fn == GS_TRACK and self.cur_task >= 0:
                guid.gs = max(0, self.tasks[self.cur_task].target)
            # PDR: NADIR and GS_TRACK use the wheels only; SUN_POINT unloads; DUMP unloads harder
            if fn == NADIR and (self.cam == CAM_CAPTURE or getattr(self, "hot_chain", False)) \
                    and F["capture_control"] == "hold":
                gate.state = ActuatorGate.FREEZE    # torque hold for the capture (set at capture start)
            else:
                gate.state = ActuatorGate.MISSION if fn in (SUN_POINT, DUMP) else ActuatorGate.WHEELS
            if fn == DUMP:
                kp *= F["dump_gain_boost"]
        mm.Kp = kp
        h["gyronav"].bias = mekf.bias.copy() if mekf.initialised else np.zeros(3)
        # fine pointing for imaging (NADIR near the target): low gains + low-passed rate, so the
        # BNO055 gyro noise does not shake the body before the capture hold latches the rate
        servo, steer = h["servo"], h["steer"]
        fine = fn == NADIR and mux.sel == GuidMux.TRACK and mux.err < F["fine_enter_deg"]
        if fine != getattr(self, "fine", False):
            self.fine = fine
            self.fine_t = t
            k1 = F["fine_k1"] if fine else P.bsk["steer_k1"]
            ps = F["fine_servo_p_scale"] if fine else P.bsk["servo_p_scale"]
            steer.K1 = k1
            servo.P = ps * k1 * float(np.max(np.diag(P.mp_dep.inertia)))
            mekf.rate_lpf_s = F["fine_rate_lpf_s"] if fine else 0.0
        h["gate"].sample_hold = getattr(self, "fine", False)
        # integral anti-windup: integrate only near the target
        if mux.err > P.bsk["integrator_window_deg"] * A.DEG:
            servo.Ki = -1.0
            servo.z = [0.0, 0.0, 0.0]
        else:
            servo.Ki = F["fine_servo_ki"] if getattr(self, "fine", False) else P.bsk["servo_ki"]
        # ---- status
        if fn in (STANDBY, F_OFF):
            return
        if fn == RATE_DAMP:
            conv = w < P.fp["det_exit"]
            tol_ok = conv
        elif fn in (SUN_ACQUIRE, SAFE_SUN) or (need_att and not mekf.initialised):
            tol_ok = s.sun_visible and mux.err < 5.0 * A.DEG and mux.rate_err < 0.1 * A.DEG
        else:
            tol = F["converge_deg"] if fn == NADIR else P.tol
            # estimated rate error, low-passed: the raw value carries the gyro noise (~0.015 deg/s at 2 Hz)
            self.rate_err_f = 0.7 * getattr(self, "rate_err_f", mux.rate_err) + 0.3 * mux.rate_err
            tol_ok = mux.err < tol and self.rate_err_f < (F["converge_rate"] if fn == NADIR else 0.1 * A.DEG)
            if fn == NADIR:   # capture only after the fine-settle time at low gains
                tol_ok = tol_ok and getattr(self, "fine", False) and t - self.fine_t >= F["fine_settle_s"]
        self.adcs_conv_t = self.adcs_conv_t + dt if tol_ok else 0.0
        # Sun-referenced functions cannot acquire in eclipse (up to ~35 min at this LTAN, longer than
        # the acquisition timeout): the timeout only counts sunlit time.
        if tol_ok or (fn in (SUN_ACQUIRE, SUN_POINT, SAFE_SUN) and not s.sunlit):
            self.adcs_last_ok = t
        if self.adcs_conv_t >= F["converge_hold_s"]:
            if self.adcs_status != ST_CONVERGED:
                self.adcs_status = ST_CONVERGED
                if fn in (NADIR, GS_TRACK) and not self.adcs_conv_logged:
                    self.adcs_conv_logged = True
                    self.ev(t, "ADCS", f"{FN_NAME[fn]} converged after {t - self.adcs_fn_t:.0f} s "
                                       f"(estimated error {math.degrees(mux.err):.2f} deg, true {s.perr_deg:.2f} deg)")
                if fn in (SUN_ACQUIRE, SUN_POINT, SAFE_SUN) and not self.sun_acq:
                    self.sun_acq = True
                    self.ev(t, "ADCS", f"{FN_NAME[fn]} converged: +Z on the Sun "
                                       f"({sunsel.source.upper()} + gyro{' + MEKF' if mekf.initialised else ''})")
        elif self.adcs_status == ST_CONVERGED and not tol_ok:
            self.adcs_status = ST_ACTIVE
        elif (self.adcs_status == ST_ACTIVE and t - max(self.adcs_fn_t, getattr(self, "adcs_last_ok", 0.0))
              > (tmo := F["rate_damp_timeout_s"] if fn == RATE_DAMP else F["acquire_timeout_s"])):
            self.adcs_status = ST_FAILED
            self.ev(t, "ADCS", f"{FN_NAME[fn]} failed: not on target for {tmo:.0f} s")


F_LEAD_MARGIN = 30.0   # [A] s added to the kinematic slew estimate (closed-loop tail)

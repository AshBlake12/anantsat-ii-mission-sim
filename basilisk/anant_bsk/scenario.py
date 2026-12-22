"""Builds and runs the AnantSAT-II Basilisk simulation from config/sim.cfg.

Processes (higher priority runs first at a shared time step):
  exec  (dt_s)        Executive: phases, tasks, power, payload, link, data
  env   (env_step_s)  Sun/Earth states, IGRF-14, eclipse, disturbance plates
  fsw   (fsw_step_s)  sensors -> orbit keeper -> MEKF -> guidance -> MRP steering ->
                      total-rate limiter -> rate servo -> momentum dumping ->
                      RW/MTB commands -> actuator gate
  bdot  (bdot_period) EPS-MCU B-dot
  dyn   (dyn_step_s)  spacecraft hub, 4 x CW0017 wheels (3 + skew), 3 MTQ rods,
                      gravity gradient, extForceTorque (aero+SRP+residual)
"""
from __future__ import annotations

import math
import time

import numpy as np
from Basilisk.architecture import messaging
from Basilisk.fswAlgorithms import (attTrackingError, cssWlsEst, dipoleMapping, mtbFeedforward,
                                    mtbMomentumManagementSimple, rateServoFullNonlinear, rwNullSpace,
                                    rwMotorTorque, mrpSteering, sunSafePoint, tamComm, torque2Dipole)
from Basilisk.simulation import (GravityGradientEffector, MtbEffector, coarseSunSensor, eclipse, extForceTorque,
                                 imuSensor, magnetometer, reactionWheelStateEffector, simpleNav,
                                 spacecraft, starTracker)
from Basilisk.utilities import SimulationBaseClass, macros, simIncludeRW

from . import astro as A
from .bsk_modules import (ActuatorGate, BDot, CaptureMonitor, Environment, FineSunSensor, Guidance, GuidMux,
                          GyroNav, Mekf, OrbitKeeper, RateLimiter, SunSelect, WheelSpeedHold, align_constrain,
                          dcm_to_mrp, secondary_axis)
from . import flightsw as FS
from .executive import Executive
from .gravity import add_zonal_earth
from .planner import plan_tasks, predict_orbit


class AnantSim:
    """Builds the Basilisk simulation (dynamics, environment, sensors, flight software
    modules and the executive) from Params, and runs it."""
    def __init__(self, P, verbose=True):
        self.P = P
        self.verbose = verbose
        self.rng = np.random.default_rng(P.bsk["seed"])
        self.wall0 = time.time()
        el = P.el
        self.r0, self.v0 = A.elements_to_state(el["a"], el["e"], el["i"], el["raan"], el["argp"], el["nu"])
        t0 = time.time()
        r_pred, v_pred = predict_orbit(P, self.r0, self.v0)
        self.plan = plan_tasks(P, r_pred, v_pred)
        if verbose:
            print(f"[plan] Basilisk orbit prediction + task plan: {len(self.plan.tasks)} windows "
                  f"({time.time() - t0:.1f} s)")
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self):
        P, b = self.P, self.P.bsk
        sim = SimulationBaseClass.SimBaseClass()
        self.sim = sim
        bdot_T = P.fp["bdot_T"]
        for name, prio, step in [("exec", 500, P.dt), ("env", 400, b["env_step_s"]), ("bdot", 350, bdot_T),
                                 ("fsw", 300, b["fsw_step_s"]), ("dyn", 100, b["dyn_step_s"])]:
            proc = sim.CreateNewProcess(name + "Proc", prio)
            proc.addTask(sim.CreateNewTask(name + "Task", macros.sec2nano(step)))
        launch = P.fp["launch"]
        mp = P.mp_stow if launch else P.mp_dep

        # ------------------------------------------------------- spacecraft
        sc = spacecraft.Spacecraft()
        sc.ModelTag = "AnantSAT-II"
        sc.hub.mHub = mp.mass
        sc.hub.r_BcB_B = mp.com.reshape(3, 1).tolist()
        sc.hub.IHubPntBc_B = mp.inertia.tolist()
        self.grav = add_zonal_earth(sc, P.jmax)
        sc.hub.r_CN_NInit = (self.r0 * 1e3).tolist()
        sc.hub.v_CN_NInit = (self.v0 * 1e3).tolist()
        C0 = self._initial_attitude(launch)
        sc.hub.sigma_BNInit = dcm_to_mrp(C0).reshape(3, 1).tolist()
        w0 = P.fp["w0"] if launch else np.zeros(3)
        sc.hub.omega_BN_BInit = np.asarray(w0).reshape(3, 1).tolist()
        sim.AddModelToTask("dynTask", sc, 200)
        self.sc = sc

        # ----------------------------------------------- reaction wheels
        wh = P.wheel
        rwF = simIncludeRW.rwFactory()
        self.Gs = wheel_axes(b["wheel_count"], b["wheel_layout"])
        for ax in self.Gs.T:
            rwF.create("custom", ax.tolist(), Omega=0.0, Omega_max=float(wh.max_rpm), u_max=float(wh.torque), Js=float(wh.js),
                       useRWfriction=b["rw_coulomb_nm"] > 0 or b["rw_viscous_nms"] > 0,
                       fCoulomb=float(b["rw_coulomb_nm"]), fStatic=float(b["rw_static_nm"]), betaStatic=-1.0,
                       cViscous=float(b["rw_viscous_nms"]),
                       RWModel=messaging.JitterSimple if b["rw_jitter"] else messaging.BalancedWheels,
                       U_s=float(b["rw_us_kgm"]), U_d=float(b["rw_ud_kgm2"]))
        rwEff = reactionWheelStateEffector.ReactionWheelStateEffector()
        rwEff.ModelTag = "CW0017"
        rwF.addToSpacecraft("RW", rwEff, sc)
        sim.AddModelToTask("dynTask", rwEff, 190)
        self.rwEff, self.rwF = rwEff, rwF
        n_rw = rwF.getNumOfDevices()
        self.rwParamMsg = rwF.getConfigMessage()

        # --------------------------------------------- environment (truth)
        env = Environment(P, self.rng)
        env.ModelTag = "environment"
        env.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        sim.AddModelToTask("envTask", env, 100)
        self.env = env
        self.grav[1].planetBodyInMsg.subscribeTo(env.earthSpiceOutMsg)
        ecl = eclipse.Eclipse()
        ecl.ModelTag = "eclipse"
        ecl.addSpacecraftToModel(sc.scStateOutMsg)
        ecl.addPlanetToModel(env.earthSpiceOutMsg)
        ecl.sunInMsg.subscribeTo(env.sunSpiceOutMsg)
        sim.AddModelToTask("envTask", ecl, 90)
        self.ecl = ecl

        # ----------------------------------------------- disturbances
        gg = GravityGradientEffector.GravityGradientEffector()
        gg.ModelTag = "gravityGradient"
        gg.addPlanetName(self.grav[1].planetName)
        sc.addDynamicEffector(gg)
        sim.AddModelToTask("dynTask", gg, 180)
        self.gg = gg
        ext = extForceTorque.ExtForceTorque()
        ext.ModelTag = "aeroSrpResidual"
        ext.cmdTorqueInMsg.subscribeTo(env.torqueOutMsg)
        ext.cmdForceBodyInMsg.subscribeTo(env.forceOutMsg)
        sc.addDynamicEffector(ext)
        sim.AddModelToTask("dynTask", ext, 179)

        # ------------------------------------------------ magnetorquers
        mtbCfg = messaging.MTBArrayConfigMsgPayload()
        mtbCfg.numMTB = 3
        mtbCfg.GtMatrix_B = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        mtbCfg.maxMtbDipoles = [t.m_max * P.adcs["mtq_duty_max"] for t in P.tq]
        self.mtbCfgMsg = messaging.MTBArrayConfigMsg().write(mtbCfg)
        mtb = MtbEffector.MtbEffector()
        mtb.ModelTag = "MTQ"
        mtb.magInMsg.subscribeTo(env.magOutMsg)
        mtb.mtbParamsInMsg.subscribeTo(self.mtbCfgMsg)
        sc.addDynamicEffector(mtb)
        sim.AddModelToTask("dynTask", mtb, 178)
        self.mtb = mtb

        # ---------------------------------------------------- sensors
        nav = simpleNav.SimpleNav()     # GNSS-grade position/velocity for the on-board refs
        nav.ModelTag = "gnss"
        nav.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        PM = np.zeros((18, 18))
        PM[0:3, 0:3] = np.eye(3) * 10.0     # 10 m
        PM[3:6, 3:6] = np.eye(3) * 0.05     # 5 cm/s
        nav.PMatrix = PM.tolist()
        nav.walkBounds = [30.0] * 3 + [0.2] * 3 + [0.0] * 12
        nav.RNGSeed = b["seed"] + 11
        sim.AddModelToTask("fswTask", nav, 200)
        self.nav = nav
        orb = OrbitKeeper(b["fsw_step_s"])   # fix pass-through, or propagation of the last fix
        orb.ModelTag = "orbitKeeper"
        orb.navInMsg.subscribeTo(nav.transOutMsg)
        orb.truthInMsg.subscribeTo(sc.scStateOutMsg)
        sim.AddModelToTask("fswTask", orb, 199)
        self.orb = orb

        imu = imuSensor.ImuSensor()
        imu.ModelTag = "imu"
        imu.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        dtf = b["fsw_step_s"]
        arw = b["gyro_arw_deg_rt_h"] * A.DEG / 60.0 / math.sqrt(dtf)
        imu.setAMatrixGyro(np.zeros((3, 3)).tolist())
        imu.PMatrixGyro = (np.eye(3) * arw).tolist()
        imu.setErrorBoundsGyro([1.0] * 3)
        bias0 = self.rng.choice([-1, 1], 3) * b["gyro_bias_deg_h"] * A.DEG / 3600.0
        imu.senRotBias = bias0.tolist()
        imu.setAMatrixAccel(np.zeros((3, 3)).tolist())
        imu.PMatrixAccel = (np.eye(3) * 1e-4).tolist()
        imu.setErrorBoundsAccel([1.0] * 3)
        imu.RNGSeed = b["seed"] + 21
        sim.AddModelToTask("fswTask", imu, 199)
        self.imu, self.gyro_bias = imu, bias0

        mag = magnetometer.Magnetometer()
        mag.ModelTag = "magnetometer"
        mag.stateInMsg.subscribeTo(sc.scStateOutMsg)
        mag.magInMsg.subscribeTo(env.magOutMsg)
        mag.senNoiseStd = [b["mag_noise_nt"] * 1e-9] * 3
        mag.setAMatrix(np.zeros((3, 3)).tolist())
        mag.walkBounds = [1e-3] * 3
        mag.senBias = (self.rng.normal(0, b["mag_bias_nt"] * 1e-9, 3)).tolist()
        mag.scaleFactor = 1.0
        mag.maxOutput = 1e-3
        mag.minOutput = -1e-3
        mag.setBodyToSensorDCM(0.0, 0.0, 0.0)
        mag.RNGSeed = b["seed"] + 31
        sim.AddModelToTask("fswTask", mag, 198)
        tam = tamComm.tamComm()
        tam.ModelTag = "tamComm"
        tam.dcm_BS = np.eye(3).flatten().tolist()
        tam.tamInMsg.subscribeTo(mag.tamDataOutMsg)
        sim.AddModelToTask("fswTask", tam, 197)
        self.mag, self.tam = mag, tam

        fss = FineSunSensor(P, self.rng)
        fss.ModelTag = "cubesenseSun"
        fss.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        fss.sunInMsg.subscribeTo(env.sunSpiceOutMsg)
        fss.eclipseInMsg.subscribeTo(ecl.eclipseOutMsgs[0])
        sim.AddModelToTask("fswTask", fss, 196)
        self.fss = fss

        # coarse sun sensors, one per face (PDB-C154SM + OPA320 + ADS1115), on the ADCS rail
        faces = [np.array(x, float) for x in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
        cssList = []
        cssCfg = messaging.CSSConfigMsgPayload()
        units = []
        for i, nh in enumerate(faces):
            if not b["css_faces"][i]:
                continue
            c = coarseSunSensor.CoarseSunSensor()
            c.ModelTag = f"css{i}"
            c.fov = float(b["css_fov_deg"] * A.DEG)
            c.scaleFactor = 1.0
            c.maxOutput = 2.0
            c.minOutput = 0.0
            c.senNoiseStd = float(b["css_noise"])
            c.nHat_B = nh.tolist()
            c.RNGSeed = b["seed"] + 50 + i
            c.sunInMsg.subscribeTo(env.sunSpiceOutMsg)
            c.stateInMsg.subscribeTo(sc.scStateOutMsg)
            c.sunEclipseInMsg.subscribeTo(ecl.eclipseOutMsgs[0])
            cssList.append(c)
            u_ = messaging.CSSUnitConfigMsgPayload()
            u_.CBias = 1.0
            u_.nHat_B = nh.tolist()
            units.append(u_)
        cssArr = coarseSunSensor.CSSConstellation()
        cssArr.ModelTag = "cssArray"
        cssArr.sensorList = coarseSunSensor.CSSVector(cssList)
        sim.AddModelToTask("fswTask", cssArr, 194)
        cssCfg.nCSS = len(units)
        cssCfg.cssVals = units
        self.cssCfgMsg = messaging.CSSConfigMsg().write(cssCfg)
        wls = cssWlsEst.cssWlsEst()
        wls.ModelTag = "cssWlsEst"
        wls.cssDataInMsg.subscribeTo(cssArr.constellationOutMsg)
        wls.cssConfigInMsg.subscribeTo(self.cssCfgMsg)
        wls.sensorUseThresh = 0.15
        sim.AddModelToTask("fswTask", wls, 193)
        self.css, self.wls, self.css_units = cssArr, wls, cssList

        st = starTracker.StarTracker()
        st.ModelTag = "starTracker"
        st.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        sig = b["str_noise_arcsec"] / 3600.0 * A.DEG
        st.PMatrix = (np.eye(3) * sig / 4.0).tolist()   # MRP noise ~ angle/4
        st.setAMatrix(np.zeros((3, 3)).tolist())
        st.walkBounds = [1.0] * 3
        st.dcm_CB = np.eye(3).tolist()
        st.RNGSeed = b["seed"] + 41
        if P.adcs["use_str"]:
            sim.AddModelToTask("fswTask", st, 195)
        self.st = st

        # -------------------------------------------------- estimator
        mekf = Mekf(P, dtf)
        mekf.ModelTag = "mekf"
        mekf.imuInMsg.subscribeTo(imu.sensorOutMsg)
        mekf.tamInMsg.subscribeTo(tam.tamOutMsg)
        mekf.sunInMsg.subscribeTo(fss.sunOutMsg)
        mekf.stInMsg.subscribeTo(st.sensorOutMsg)
        mekf.navTransInMsg.subscribeTo(orb.navOutMsg)
        mekf.truthInMsg.subscribeTo(sc.scStateOutMsg)
        sim.AddModelToTask("fswTask", mekf, 150)
        self.mekf = mekf

        # ---------------------------------------------------- guidance
        guid = Guidance(P)
        guid.ModelTag = "guidance"
        guid.navTransInMsg.subscribeTo(orb.navOutMsg)
        sim.AddModelToTask("fswTask", guid, 140)
        self.guid = guid
        trk = attTrackingError.attTrackingError()
        trk.ModelTag = "attTrackingError"
        trk.attRefInMsg.subscribeTo(guid.attRefOutMsg)
        trk.attNavInMsg.subscribeTo(mekf.attOutMsg)
        sim.AddModelToTask("fswTask", trk, 135)
        self.trk = trk
        # SUN_ACQUIRE / SAFE_SUN: sun heading (fine or coarse) + gyro, no estimator needed
        sunsel = SunSelect()
        sunsel.ModelTag = "sunSelect"
        sunsel.fssInMsg.subscribeTo(fss.sunOutMsg)
        sunsel.cssInMsg.subscribeTo(wls.navStateOutMsg)
        sim.AddModelToTask("fswTask", sunsel, 139)
        gnav = GyroNav()
        gnav.ModelTag = "gyroNav"
        gnav.imuInMsg.subscribeTo(imu.sensorOutMsg)
        sim.AddModelToTask("fswTask", gnav, 138)
        ssp = sunSafePoint.sunSafePoint()
        ssp.ModelTag = "sunSafePoint"
        ssp.sHatBdyCmd = P.ax_sun.tolist()
        ssp.minUnitMag = 0.1
        ssp.smallAngle = 0.01 * A.DEG
        ssp.sunAxisSpinRate = 0.0
        ssp.omega_RN_B = [0.0, 0.0, 0.0]
        ssp.sunDirectionInMsg.subscribeTo(sunsel.sunOutMsg)
        ssp.imuInMsg.subscribeTo(gnav.navOutMsg)
        sim.AddModelToTask("fswTask", ssp, 137)
        mux = GuidMux()
        mux.ModelTag = "guidMux"
        mux.inMsgs[GuidMux.SUN_SAFE].subscribeTo(ssp.attGuidanceOutMsg)
        mux.inMsgs[GuidMux.TRACK].subscribeTo(trk.attGuidOutMsg)
        mux.sel = GuidMux.TRACK if not launch else GuidMux.SUN_SAFE
        sim.AddModelToTask("fswTask", mux, 133)
        self.sunsel, self.gnav, self.ssp, self.mux = sunsel, gnav, ssp, mux

        # ----------------------------------------------------- control
        vc = messaging.VehicleConfigMsgPayload()
        vc.ISCPntB_B = P.mp_dep.inertia.flatten().tolist()
        self.vcMsg = messaging.VehicleConfigMsg().write(vc)
        steer = mrpSteering.mrpSteering()
        steer.ModelTag = "mrpSteering"
        steer.K1 = b["steer_k1"]
        steer.K3 = b["steer_k3"]
        steer.omega_max = P.w_max
        steer.ignoreOuterLoopFeedforward = False
        steer.guidInMsg.subscribeTo(mux.guidOutMsg)
        sim.AddModelToTask("fswTask", steer, 130)
        rlim = RateLimiter(P.w_max)          # |omega_BN| <= w_max (mrpSteering limits per axis)
        rlim.ModelTag = "rateLimiter"
        rlim.rateInMsg.subscribeTo(steer.rateCmdOutMsg)
        rlim.guidInMsg.subscribeTo(mux.guidOutMsg)
        sim.AddModelToTask("fswTask", rlim, 128)
        servo = rateServoFullNonlinear.rateServoFullNonlinear()
        servo.ModelTag = "rateServo"
        Imax = float(np.max(np.diag(P.mp_dep.inertia)))
        servo.P = b["servo_p_scale"] * b["steer_k1"] * Imax
        servo.Ki = b["servo_ki"]
        servo.integralLimit = 2.0 * wh.torque
        servo.knownTorquePntB_B = [0.0, 0.0, 0.0]
        servo.guidInMsg.subscribeTo(mux.guidOutMsg)
        servo.vehConfigInMsg.subscribeTo(self.vcMsg)
        servo.rwParamsInMsg.subscribeTo(self.rwParamMsg)
        servo.rwSpeedsInMsg.subscribeTo(rwEff.rwSpeedOutMsg)
        servo.rateSteeringInMsg.subscribeTo(rlim.rateOutMsg)
        sim.AddModelToTask("fswTask", servo, 125)
        self.steer, self.servo, self.rlim = steer, servo, rlim

        # momentum management with the torquers (Basilisk chain)
        mm = mtbMomentumManagementSimple.mtbMomentumManagementSimple()
        mm.ModelTag = "mtbMomentumManagement"
        mm.Kp = P.adcs["k_dump"]
        mm.rwParamsInMsg.subscribeTo(self.rwParamMsg)
        mm.rwSpeedsInMsg.subscribeTo(rwEff.rwSpeedOutMsg)
        sim.AddModelToTask("fswTask", mm, 120)
        t2d = torque2Dipole.torque2Dipole()
        t2d.ModelTag = "torque2Dipole"
        t2d.tamSensorBodyInMsg.subscribeTo(tam.tamOutMsg)
        t2d.tauRequestInMsg.subscribeTo(mm.tauMtbRequestOutMsg)
        sim.AddModelToTask("fswTask", t2d, 119)
        dmap = dipoleMapping.dipoleMapping()
        dmap.ModelTag = "dipoleMapping"
        dmap.steeringMatrix = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        dmap.dipoleRequestBodyInMsg.subscribeTo(t2d.dipoleRequestOutMsg)
        dmap.mtbArrayConfigParamsInMsg.subscribeTo(self.mtbCfgMsg)
        sim.AddModelToTask("fswTask", dmap, 118)
        mff = mtbFeedforward.mtbFeedforward()
        mff.ModelTag = "mtbFeedforward"
        mff.vehControlInMsg.subscribeTo(servo.cmdTorqueOutMsg)
        mff.dipoleRequestMtbInMsg.subscribeTo(dmap.dipoleRequestMtbOutMsg)
        mff.tamSensorBodyInMsg.subscribeTo(tam.tamOutMsg)
        mff.mtbArrayConfigParamsInMsg.subscribeTo(self.mtbCfgMsg)
        sim.AddModelToTask("fswTask", mff, 117)
        self.rwAvail = messaging.RWAvailabilityMsgPayload()
        self.rwAvail.wheelAvailability = [messaging.AVAILABLE] * n_rw
        self.rwAvailMsg = messaging.RWAvailabilityMsg().write(self.rwAvail)
        rwMap = rwMotorTorque.rwMotorTorque()
        rwMap.ModelTag = "rwMotorTorque"
        rwMap.controlAxes_B = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        rwMap.vehControlInMsg.subscribeTo(mff.vehControlOutMsg)
        rwMap.rwParamsInMsg.subscribeTo(self.rwParamMsg)
        rwMap.rwAvailInMsg.subscribeTo(self.rwAvailMsg)
        sim.AddModelToTask("fswTask", rwMap, 110)
        rwMap0 = rwMotorTorque.rwMotorTorque()      # wheels only (NADIR, GS_TRACK, SUN_ACQUIRE, SAFE_SUN)
        rwMap0.ModelTag = "rwMotorTorqueWheelsOnly"
        rwMap0.controlAxes_B = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        rwMap0.vehControlInMsg.subscribeTo(servo.cmdTorqueOutMsg)
        rwMap0.rwParamsInMsg.subscribeTo(self.rwParamMsg)
        rwMap0.rwAvailInMsg.subscribeTo(self.rwAvailMsg)
        sim.AddModelToTask("fswTask", rwMap0, 109)
        servo.rwAvailInMsg.subscribeTo(self.rwAvailMsg)
        # null-space wheel-speed management (4 wheels): drives the wheels' common mode to zero
        cst = messaging.RWConstellationMsgPayload()
        cst.numRW = n_rw
        els = []
        for i in range(n_rw):
            e_ = messaging.RWConfigElementMsgPayload()
            e_.gsHat_B = self.Gs[:, i].tolist()
            e_.Js = float(wh.js)
            e_.uMax = float(wh.torque)
            els.append(e_)
        cst.reactionWheels = els
        self.rwCstMsg = messaging.RWConstellationMsg().write(cst)
        nulls = []
        for nm, src in (("nullSpace", rwMap), ("nullSpaceWheelsOnly", rwMap0)):
            ns = rwNullSpace.rwNullSpace()
            ns.ModelTag = nm
            ns.OmegaGain = float(b["null_space_gain"]) if n_rw > 3 else 0.0
            ns.rwMotorTorqueInMsg.subscribeTo(src.rwMotorTorqueOutMsg)
            ns.rwSpeedsInMsg.subscribeTo(rwEff.rwSpeedOutMsg)
            ns.rwConfigInMsg.subscribeTo(self.rwCstMsg)
            sim.AddModelToTask("fswTask", ns, 105)
            nulls.append(ns)
        self.nulls = nulls
        self.mm, self.dmap, self.mff, self.rwMap = mm, dmap, mff, rwMap

        # B-dot (EPS MCU)
        n_orb = math.sqrt(A.MU_EARTH / np.linalg.norm(self.r0) ** 3)
        hn = A.unit(np.cross(self.r0, self.v0))
        dip = A.ecef_to_eci(env.igrf.dipole_axis_ecef(), float(A.gmst(P.jd0)))
        xi = float(A.angle_between(hn, dip))
        jmin = float(np.min(np.diag(P.mp_dep.inertia)))
        self.k_bdot = 2 * n_orb * (1 + abs(math.sin(xi))) * jmin
        bdot = BDot(P, self.k_bdot)
        bdot.ModelTag = "bdot"
        bdot.tamInMsg.subscribeTo(tam.tamOutMsg)
        sim.AddModelToTask("bdotTask", bdot, 100)
        self.bdot = bdot

        gate = ActuatorGate(n_rw)
        gate.ModelTag = "actuatorGate"
        gate.rwCmdInMsg.subscribeTo(nulls[0].rwMotorTorqueOutMsg)
        gate.rwCmdNoFfInMsg.subscribeTo(nulls[1].rwMotorTorqueOutMsg)
        spd = messaging.RWSpeedMsgReader()
        spd.subscribeTo(rwEff.rwSpeedOutMsg)
        gref = messaging.AttGuidMsgReader()
        gref.subscribeTo(mux.guidOutMsg)
        navr = messaging.NavAttMsgReader()
        navr.subscribeTo(mekf.attOutMsg)
        gate.speed_model = WheelSpeedHold(self.Gs, P.mp_dep.inertia, float(wh.js), float(b["rw_coulomb_nm"]),
                                          float(b["rw_viscous_nms"]), spd, gref, navr, n_rw, b["fsw_step_s"],
                                          P.fsw["dw_band_limit"], P.fsw["band_window_s"],
                                          hist_s=P.fsw["fine_settle_s"])
        gate.speed_model.compensate = P.fsw["hold_compensation"]
        gate.hold_model = P.fsw["hold_model"]
        gate.hist_n = max(4, int(P.fsw["fine_settle_s"] / b["fsw_step_s"]))
        self._hold_readers = (spd, gref, navr)
        gate.bdotInMsg.subscribeTo(bdot.dipoleOutMsg)
        gate.dumpInMsg.subscribeTo(dmap.dipoleRequestMtbOutMsg)
        gate.state = ActuatorGate.OFF if launch else ActuatorGate.MISSION
        sim.AddModelToTask("fswTask", gate, 50)
        rwEff.rwMotorCmdInMsg.subscribeTo(gate.rwCmdOutMsg)
        mtb.mtbCmdInMsg.subscribeTo(gate.mtbCmdOutMsg)
        self.gate = gate

        capmon = CaptureMonitor(P.fsw["band_window_s"])
        capmon.ModelTag = "captureMonitor"
        capmon.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        sim.AddModelToTask("dynTask", capmon, 10)
        self.capmon = capmon

        # ---------------------------------------------------- executive
        handles = dict(sc=sc, env=env, orb=orb, fss=fss, mekf=mekf, guid=guid, gate=gate, bdot=bdot, rwEff=rwEff, imu=imu,
                       mag=mag, n_rw=n_rw, gg=True, mux=mux, sunsel=sunsel, gyronav=gnav, servo=servo, steer=self.steer, mm=mm,
                       capmon=capmon, Gs=self.Gs, rw_avail=self._set_rw_avail)
        ex = Executive(P, self.plan, handles)
        ex.ModelTag = "executive"
        ex.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        ex.eclipseInMsg.subscribeTo(ecl.eclipseOutMsgs[0])
        for i in range(n_rw):
            ex.rwInMsgs[i].subscribeTo(rwEff.rwOutMsgs[i])
        ex.rwSpeedInMsg.subscribeTo(rwEff.rwSpeedOutMsg)
        ex.attGuidInMsg.subscribeTo(mux.guidOutMsg)
        ex.imuInMsg.subscribeTo(imu.sensorOutMsg)
        ex.ggInMsg.subscribeTo(gg.gravityGradientOutMsg)
        sim.AddModelToTask("execTask", ex, 100)
        self.ex = ex

    def _set_rw_avail(self, i, ok):
        av = list(self.rwAvail.wheelAvailability)
        av[i] = messaging.AVAILABLE if ok else messaging.UNAVAILABLE
        self.rwAvail.wheelAvailability = av
        self.rwAvailMsg.write(self.rwAvail)

    def _initial_attitude(self, launch):
        P = self.P
        jd = P.jd0
        sun_hat = A.unit(A.sun_position_eci(jd))
        nadir = -A.unit(self.r0)
        NB = align_constrain(P.ax_sun, sun_hat, secondary_axis(P.ax_sun, np.array([1.0, 0, 0])), nadir)
        if launch:
            # reproducible pseudo-random release attitude (flightplan.release_seed)
            seed = np.random.default_rng(P.fp["release_seed"])
            ax = A.unit(seed.uniform(-1, 1, 3))
            ang = seed.uniform(0, 2 * math.pi)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
            NB = R @ NB
        return NB.T  # [BN]

    # -------------------------------------------------------------------- run
    def run(self, progress=True, chunk_h=2.0):
        """Run to the end of the plan in chunks of chunk_h hours, printing progress."""
        P = self.P
        self.sim.InitializeSimulation()
        N = self.plan.N
        T = N * P.dt
        t = 0.0
        step = chunk_h * 3600.0
        while t < T - 1e-9:
            t = min(T, t + step)
            self.sim.ConfigureStopTime(macros.sec2nano(t))
            self.sim.ExecuteSimulation()
            # gyro bias instability: random walk on the IMU bias, updated per chunk
            b = P.bsk["gyro_bias_walk_deg_h_rt_h"] * A.DEG / 3600.0 / 60.0
            if b > 0:
                self.gyro_bias = self.gyro_bias + self.rng.normal(0, b * math.sqrt(step), 3)
                self.imu.senRotBias = self.gyro_bias.tolist()
            if progress and self.verbose:
                ex = self.ex
                print(f"[run] {t / 3600:6.2f} h / {T / 3600:.1f} h   {FS.SAT_MODE_NAME[ex.fsw.sat_mode()]:<20s} "
                      f"SoC={ex.bat.soc() * 100:5.1f}%  est_err={self.mekf.err_deg:6.3f} deg  "
                      f"wall {time.time() - self.wall0:6.1f} s", flush=True)
        self.wall_s = time.time() - self.wall0
        return self


def wheel_axes(n, layout):
    """Spin axes [3 x n] in the body frame. PDR s08: four CW0017 wheels; layout [A]."""
    if n == 3 or layout == "orthogonal":
        return np.eye(3)[:, :n]
    if layout == "3+skew":
        G = np.zeros((3, 4))
        G[:, :3] = np.eye(3)
        G[:, 3] = np.ones(3) / math.sqrt(3)
        return G
    if layout == "pyramid":   # four wheels at 54.74 deg from +Z, 90 deg apart in azimuth
        b = math.atan(math.sqrt(2))
        return np.array([[math.sin(b) * math.cos(a), math.sin(b) * math.sin(a), math.cos(b)]
                         for a in np.radians([45, 135, 225, 315])]).T
    raise ValueError(f"unknown wheel_layout '{layout}'")

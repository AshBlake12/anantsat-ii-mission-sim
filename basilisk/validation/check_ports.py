"""Compare the Python ports against values printed by ref_values.cpp."""
import subprocess, sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anant_bsk import astro as A
from anant_bsk.igrf import Igrf
from anant_bsk.geometry import Geometry, GeometryConfig
from anant_bsk.models import EarthRadiation, align_constrain

exe = sys.argv[1]
ref = {}
lines = subprocess.run([exe], capture_output=True, text=True, check=True).stdout.splitlines()
for ln in lines:
    k, *v = ln.split()
    ref.setdefault(k, []).append(v)
worst = {}
def chk(name, py, cpp, tol):
    py, cpp = np.atleast_1d(np.asarray(py, float)), np.atleast_1d(np.asarray(cpp, float))
    err = float(np.max(np.abs(py - cpp) / np.maximum(1e-30, np.maximum(np.abs(cpp), 1e-12 if tol < 1e-6 else 1.0))))
    ok = err <= tol
    print(f"{'OK  ' if ok else 'FAIL'} {name:14s} rel/abs err {err:.2e}")
    worst[name] = ok
jd = A.julian_date(2027, 3, 21, 4, 30, 12.5)
chk("jd", jd, ref["jd"][0], 1e-12)
chk("gmst", A.gmst(jd), ref["gmst"][0], 1e-11)
s = A.sun_position_eci(jd)
chk("sun", s, ref["sun"][0], 1e-12)
b = Igrf(2027.22).field_ecef([6000.0, 2500.0, 2200.0])
chk("igrf", b, ref["igrf"][0], 1e-12)
chk("sunfrac", A.sunlight_fraction(np.array([-6878.0, 100.0, 50.0]), s), ref["sunfrac"][0], 1e-12)
g = Geometry(GeometryConfig())
for key, sb in (("lit", A.unit(np.array([0.3, -0.2, 0.9]))), ("lit2", A.unit(np.array([0.9, 0.1, -0.2])))):
    py = [g.lit_fraction(f, sb) for f in g.faces]
    cpp = [float(v[-1]) for v in ref[key]]
    chk(key, py, cpp, 1e-12)
er = EarthRadiation(n_lambda=32, n_phi=64)
nrm = A.unit(np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0.5, 0.5, -0.7]], float))
ea, ei = er.irradiance(np.array([6878.0, 0, 0]), A.unit(np.array([0.8, 0.6, 0])), 1361.0, nrm)
cpp = np.array(ref["erad"], float)
chk("albedo", ea, cpp[:, 0], 1e-9)
chk("earth_ir", ei, cpp[:, 1], 1e-9)
chk("rho", A.atmos_density(487.3), ref["rho"][0], 1e-9)
chk("sso_inc", A.sso_inclination(6878.1363, 0.0), ref["sso"][0], 1e-12)
chk("raan_ltan", A.raan_for_ltan(jd, 10.5), ref["raan"][0], 1e-12)
R = align_constrain([0, 0, -1], [0.2, -0.5, 0.8], [0, 1, 0], [1, 0.3, 0])
q = np.array(ref["quat"][0], float)  # w x y z, body->ECI
w, x, y, z = q
Rq = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
               [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
chk("align_constr", R, Rq, 1e-10)
sys.exit(0 if all(worst.values()) else 1)

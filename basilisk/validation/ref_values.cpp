// Prints reference values from the C++ engine's headers so the Python/Basilisk
// ports can be checked to round-off. Build: g++-11 -std=c++17 -O2 -I../../src ref_values.cpp
#include <cstdio>
#include "adcs.hpp"
#include "astro.hpp"
#include "earth_radiation.hpp"
#include "geometry.hpp"
#include "igrf.hpp"
#include "models.hpp"
#include "orbit.hpp"
using namespace cs;
int main() {
    double jd = julian_date(2027, 3, 21, 4, 30, 12.5);
    std::printf("jd %.10f\ngmst %.12f\n", jd, gmst(jd));
    Vec3 s = sun_position_eci(jd);
    std::printf("sun %.6f %.6f %.6f\n", s.x, s.y, s.z);
    Igrf ig(2027.22);
    Vec3 r{6000.0, 2500.0, 2200.0};
    Vec3 b = ig.field_ecef(r);
    std::printf("igrf %.15e %.15e %.15e\n", b.x, b.y, b.z);
    Vec3 rs{-6878.0, 100.0, 50.0};
    std::printf("sunfrac %.12f\n", sunlight_fraction(rs, s));
    Vec3 rp{-6800.0, 300.0, 1000.0};
    std::printf("sunfrac_pen %.12f\n", sunlight_fraction(Vec3{-2000, 6578.5, 0} , Vec3{-AU_KM, 0, 0}));
    GeometryConfig gc; Geometry g(gc);
    Vec3 sb = unit(Vec3{0.3, -0.2, 0.9});
    for (auto& f : g.faces) std::printf("lit %s %.12f\n", f.name.c_str(), g.lit_fraction(f, sb));
    Vec3 sb2 = unit(Vec3{0.9, 0.1, -0.2});
    for (auto& f : g.faces) std::printf("lit2 %s %.12f\n", f.name.c_str(), g.lit_fraction(f, sb2));
    EarthRadiation er; er.n_lambda = 32; er.n_phi = 64; er.init();
    std::vector<Vec3> nrm{{1,0,0},{-1,0,0},{0,0,1},{0.5,0.5,-0.7}};
    for (auto& n : nrm) n = unit(n);
    std::vector<double> ea, ei;
    er.irradiance(Vec3{6878, 0, 0}, unit(Vec3{0.8, 0.6, 0}), 1361, nrm, ea, ei);
    for (size_t i = 0; i < nrm.size(); ++i) std::printf("erad %.10f %.10f\n", ea[i], ei[i]);
    Vec3 gacc = gravity_accel(Vec3{5000, 3000, 3500}, 6);
    std::printf("grav %.15e %.15e %.15e\n", gacc.x, gacc.y, gacc.z);
    std::printf("rho %.10e\n", atmos_density(487.3));
    std::printf("sso %.12f\nraan %.12f\n", sso_inclination(6878.1363, 0.0), raan_for_ltan(jd, 10.5));
    Quat q = align_constrain({0,0,-1}, {0.2,-0.5,0.8}, {0,1,0}, {1,0.3,0});
    std::printf("quat %.12f %.12f %.12f %.12f\n", q.w, q.x, q.y, q.z);
    return 0;
}

# Governing equations of the Basilisk engine

This document lists the equations the Basilisk engine (`basilisk/anant_bsk/`) solves, from
the orbit to the flight software. Each section gives the equation in mathematical notation and
the lines of code that implement it. Where Basilisk itself solves the equation, the code shown
is the configuration that sets it up, and the equation is the one in the Basilisk documentation
for that module.

Symbols are defined where they first appear. Vectors are bold. A left superscript names the
frame a vector is written in: $\mathcal{N}$ inertial (GCRF/J2000), $\mathcal{B}$ body,
$\mathcal{R}$ reference (the attitude the guidance asks for). $[\tilde{\mathbf a}]$ is the
cross-product matrix of $\mathbf a$, so $[\tilde{\mathbf a}]\mathbf b = \mathbf a\times\mathbf b$.

Body axes, as in PDR v2 s03: $+Z$ along the long axis toward the panel hinges, $-Z$ out of the
camera aperture, $X$ and $Y$ across the faces.

Contents

1. Orbit
2. Environment
3. Disturbance torques
4. Attitude dynamics and kinematics
5. Sensors
6. Attitude determination
7. Guidance (pointing laws)
8. Attitude control
9. Magnetic control: B-dot and momentum unloading
10. Image capture: wheel speed hold and stability metrics
11. Power
12. S-band link
13. Flight software decisions
14. Limits of the models

---

## 1. Orbit

### 1.1 Translational motion

$$
\ddot{\mathbf r} = \nabla U(\mathbf r) + \frac{1}{m}\left(\mathbf F_\text{drag} + \mathbf F_\text{SRP}\right)
$$

$\mathbf r$: position of the spacecraft from the Earth's centre, $m$: spacecraft mass,
$U$: Earth gravity potential. Basilisk integrates this (RK4) together with the attitude.

### 1.2 Gravity: zonal harmonics J2 to J6

$$
U(r,\phi) = \frac{\mu}{r}\left[1 - \sum_{n=2}^{6} J_n \left(\frac{R_\oplus}{r}\right)^n P_n(\sin\phi)\right]
$$

$\mu$: Earth gravitational parameter, $R_\oplus$: equatorial radius, $\phi$: geocentric latitude,
$P_n$: Legendre polynomials, $J_n$: EGM-96 zonal coefficients. Basilisk's spherical-harmonic
model takes fully normalised coefficients, $\bar C_{n0} = -J_n/\sqrt{2n+1}$:

```python
# gravity.py
for n in range(2, n_max + 1):
    c[n][0] = -J_ZONAL[n] / math.sqrt(2 * n + 1)   # fully normalised C_n0
```

### 1.3 Atmospheric drag (flat-plate model)

For each plate $k$ with outward normal $\hat{\mathbf n}_k$, area $A_k$ and centre $\mathbf c_k$:

$$
\mathbf v_\text{rel} = \mathbf v - \boldsymbol\omega_\oplus\times\mathbf r, \qquad
\mathbf F_k = -\tfrac12\,\rho(h)\,C_D\,A_k\,\lvert\hat{\mathbf n}_k\cdot\hat{\mathbf v}_\text{rel}\rvert\,v_\text{rel}^2\,\hat{\mathbf v}_\text{rel}
$$

Body faces count only when they face the flow ($\hat{\mathbf n}_k\cdot\hat{\mathbf v}_\text{rel}>0$); the
deployed panels count on both sides. The density is a piecewise exponential:

$$
\rho(h) = \rho_i \exp\!\left(-\frac{h-h_i}{H_i}\right), \qquad h_i \le h < h_{i+1}
$$

```python
# bsk_modules.py, Environment.UpdateState
vrel_B = C_BN @ (v - np.cross([0.0, 0.0, A.OMEGA_EARTH], r))
...
f = -0.5 * rho * self.P.cd * p.area * abs(c) * vn * vn * vh
f_aero += f
tau_aero += np.cross(p.c - self.com, f)
```

### 1.4 Solar radiation pressure (flat-plate model)

$$
p = \frac{\Phi_\odot}{c}\left(\frac{1\,\text{AU}}{\lvert\mathbf d_\odot\rvert}\right)^2\nu, \qquad
\mathbf F_k = -p\,A_k\cos\theta_k\left[(1-\rho_s)\,\hat{\mathbf s} + 2\rho_s\cos\theta_k\,\hat{\mathbf n}_k\right]
$$

$\Phi_\odot$: solar constant at 1 AU, $c$: speed of light, $\mathbf d_\odot$: spacecraft-to-Sun vector,
$\nu$: sunlit fraction (§2.3), $\hat{\mathbf s}$: Sun direction, $\cos\theta_k = \lvert\hat{\mathbf n}_k\cdot\hat{\mathbf s}\rvert$,
$\rho_s = C_r - 1$: specular share.

```python
pr = A.SOLAR_CONST_1AU / A.C_LIGHT * (A.AU_KM * KM / np.linalg.norm(d_sun)) ** 2 * self.sunfrac
rho_s = max(0.0, min(1.0, self.srp_cr - 1.0))  # specular share from Cr = 1 + rho_s
...
f = -pr * p.area * ca * ((1 - rho_s) * s_B + 2 * rho_s * ca * n)
```

### 1.5 On-board orbit propagation (no GNSS fix)

PDR s07, fault table: without a GNSS fix the OBC propagates the orbit from the last fix. The
on-board model keeps only J2:

$$
\ddot{\mathbf r} = -\frac{\mu}{r^3}\mathbf r \odot \left[\mathbf 1 + \tfrac32 J_2\left(\frac{R_\oplus}{r}\right)^2
\left(\begin{bmatrix}1\\1\\3\end{bmatrix} - 5\frac{z^2}{r^2}\right)\right]
$$

($\odot$: element-wise product), integrated with RK4 at the flight-software step. The truth has
J2 to J6 and drag, so the difference between the two is the position error a real propagator
would build up.

```python
# bsk_modules.py, OrbitKeeper
k = 1.5 * A.J_ZONAL[2] * (A.R_EARTH / rn) ** 2
z2 = (r[2] / rn) ** 2
return -A.MU_EARTH / rn ** 3 * r * (1.0 + k * (np.array([1.0, 1.0, 3.0]) - 5.0 * z2))
```

---

## 2. Environment

### 2.1 Geomagnetic field

$$
\mathbf B = -\nabla V, \qquad
V = R_\oplus\sum_{n=1}^{N}\left(\frac{R_\oplus}{r}\right)^{n+1}\sum_{m=0}^{n}
\left(g_n^m\cos m\lambda + h_n^m\sin m\lambda\right)P_n^m(\cos\vartheta)
$$

IGRF-14 with $N = 13$ for the truth, and a lower degree in the on-board model the MEKF uses
(`basilisk.igrf_onboard_degree`). $\lambda$: longitude, $\vartheta$: colatitude, $P_n^m$:
Schmidt semi-normalised associated Legendre functions. The field is computed in the Earth-fixed
frame and rotated to inertial with the Greenwich sidereal angle.

```python
b_ecef = self.igrf.field_ecef(A.eci_to_ecef(r / KM, th))
self.b_N = A.ecef_to_eci(b_ecef, th)
```

### 2.2 Sun position

A low-precision solar ephemeris (Vallado, algorithm 29) as a function of Julian date gives $\mathbf r_\odot$; the Sun direction from the spacecraft is
$\hat{\mathbf s} = (\mathbf r_\odot - \mathbf r)/\lvert\mathbf r_\odot - \mathbf r\rvert$.

### 2.3 Eclipse: conical penumbra

With $a = \arcsin(R_\odot/d)$ the apparent Sun radius, $b = \arcsin(R_\oplus/r)$ the apparent Earth
radius and $c$ the angle between them, the sunlit fraction is

$$
\nu = \begin{cases}
1 & c \ge a+b \\
0 & c < b-a \\
1 - \dfrac{A_\text{overlap}}{\pi a^2} & \text{otherwise}
\end{cases}
$$

```python
# astro.py, sunlight_fraction (Montenbruck & Gill 3.4.2)
full = c >= a + b
umbra = c < b - a
...
x = (cc * cc + aa * aa - bb * bb) / (2 * cc)
y = np.sqrt(np.maximum(0.0, aa * aa - x * x))
A = (aa * aa * np.arccos(np.clip(x / aa, -1, 1)) + bb * bb * np.arccos(np.clip((cc - x) / bb, -1, 1)) - cc * y)
```

---

## 3. Disturbance torques

### 3.1 Gravity gradient (Basilisk `GravityGradientEffector`)

$$
\mathbf L_{gg} = \frac{3\mu}{r^5}\;{}^{\mathcal B}\mathbf r\times[I]\,{}^{\mathcal B}\mathbf r
$$

$[I]$: inertia about the centre of mass (deployed or stowed).

### 3.2 Aerodynamic and radiation torques

Each plate force of §1.3 and §1.4 acts at the plate centre:

$$
\mathbf L = \sum_k (\mathbf c_k - \mathbf c_\text{cm})\times\mathbf F_k
$$

### 3.3 Residual magnetic dipole

$$
\mathbf L_\text{res} = \mathbf m_\text{res}\times{}^{\mathcal B}\mathbf B
$$

```python
b_B = C_BN @ self.b_N
tau_res = np.cross(self.P.adcs["m_res"], b_B)
```

The sum of 3.2 and 3.3 enters Basilisk as an external torque (`extForceTorque`). Basilisk adds
the gravity-gradient torque itself.

---

## 4. Attitude dynamics and kinematics

### 4.1 Rigid body with reaction wheels

Basilisk's `spacecraft` hub with `reactionWheelStateEffector` (balanced wheels) solves

$$
[I]\dot{\boldsymbol\omega} = -\boldsymbol\omega\times\left([I]\boldsymbol\omega + [G_s]\mathbf h_s\right) - [G_s]\mathbf u_s + \mathbf L,
\qquad
h_{s,i} = J_s\left(\hat{\mathbf g}_{s,i}^{\mathsf T}\boldsymbol\omega + \Omega_i\right),
\qquad
J_s\dot\Omega_i = u_{s,i} - J_s\hat{\mathbf g}_{s,i}^{\mathsf T}\dot{\boldsymbol\omega} - \tau_{f,i}
$$

$\boldsymbol\omega$: body rate relative to inertial, $[G_s]$: wheel spin axes as columns,
$\Omega_i$: wheel speed relative to the body, $J_s$: rotor inertia, $u_{s,i}$: motor torque,
$\mathbf L$: sum of external torques, $\tau_{f,i}$: Coulomb plus viscous friction. The rotor inertia
comes from the rated momentum at 6000 rpm:

$$
J_s = \frac{h_\text{rated}}{6000\cdot 2\pi/60}
$$

```python
# models.py, WheelSpec
return self.h_rated / (6000 * 2 * PI / 60)
```

Wheel layout, PDR s08: three wheels on the body axes and one skewed along $(1,1,1)/\sqrt3$:

$$
[G_s] = \begin{bmatrix} 1&0&0&1/\sqrt3\\ 0&1&0&1/\sqrt3\\ 0&0&1&1/\sqrt3\end{bmatrix}
$$

```python
# scenario.py, wheel_axes
G[:, :3] = np.eye(3)
G[:, 3] = np.ones(3) / math.sqrt(3)
```

### 4.2 Kinematics: modified Rodrigues parameters

$$
\dot{\boldsymbol\sigma} = \tfrac14\left[(1-\sigma^2)[I_3] + 2[\tilde{\boldsymbol\sigma}] + 2\boldsymbol\sigma\boldsymbol\sigma^{\mathsf T}\right]\boldsymbol\omega
$$

with the switch to the shadow set $\boldsymbol\sigma \to -\boldsymbol\sigma/\sigma^2$ when $\sigma > 1$.

---

## 5. Sensors

### 5.1 Gyroscope (BNO055, Basilisk `imuSensor`)

$$
\tilde{\boldsymbol\omega} = \boldsymbol\omega + \boldsymbol\beta + \boldsymbol\eta_v, \qquad
\dot{\boldsymbol\beta} = \boldsymbol\eta_u
$$

$\boldsymbol\beta$: bias, $\boldsymbol\eta_v$: angle random walk (white rate noise of standard deviation
$\sigma_v/\sqrt{\Delta t}$), $\boldsymbol\eta_u$: bias random walk. The initial bias has the size set in
the configuration with a random sign on each axis.

```python
arw = b["gyro_arw_deg_rt_h"] * A.DEG / 60.0 / math.sqrt(dtf)
imu.PMatrixGyro = (np.eye(3) * arw).tolist()
bias0 = self.rng.choice([-1, 1], 3) * b["gyro_bias_deg_h"] * A.DEG / 3600.0
```

### 5.2 Magnetometer

$$
\tilde{\mathbf B}_B = [BN]\,\mathbf B_N + \mathbf b_m + \boldsymbol\eta_m
$$

Constant bias $\mathbf b_m$ (drawn once) and white noise $\boldsymbol\eta_m$.

### 5.3 Fine Sun sensor (CubeSense Sun, 166° field of view on $+Z$)

Valid when the spacecraft is sunlit and the Sun is within the half-cone of the sensor axis:

$$
\nu > 0.5 \;\wedge\; \angle(\hat{\mathbf s}_B, \hat{\mathbf z}) \le 83^\circ, \qquad
\tilde{\mathbf s}_B = \frac{\hat{\mathbf s}_B + n_1\hat{\mathbf e}_1 + n_2\hat{\mathbf e}_2}{\lvert\cdot\rvert},\quad n_{1,2}\sim\mathcal N(0,\sigma_s^2)
$$

$\hat{\mathbf e}_1,\hat{\mathbf e}_2$: two axes normal to the Sun vector.

```python
ok = self.enabled and lit and A.angle_between(s_B, self.axis) <= self.half_fov
e1 = A.any_perp(s_B)
e2 = np.cross(s_B, e1)
n = self.rng.normal(0, self.sigma, 2)
m = A.unit(s_B + n[0] * e1 + n[1] * e2)
```

### 5.4 Coarse Sun sensors (one per face) and the weighted least-squares Sun vector

Each sensor $i$ with normal $\hat{\mathbf n}_i$ gives a cosine response inside its field of view:

$$
y_i = \nu\,\hat{\mathbf n}_i\cdot\hat{\mathbf s}_B + \eta_i \quad\text{if } \hat{\mathbf n}_i\cdot\hat{\mathbf s}_B \ge \cos(\text{FOV}),\quad 0 \text{ otherwise}
$$

Basilisk's `cssWlsEst` solves, over the sensors above the use threshold,

$$
\hat{\mathbf s}_B = \left([H]^{\mathsf T}[W][H]\right)^{-1}[H]^{\mathsf T}[W]\,\mathbf y, \qquad [H] = \begin{bmatrix}\hat{\mathbf n}_1^{\mathsf T}\\ \vdots\end{bmatrix}
$$

With one sensor lit the solution is that sensor's normal, so near $+Z$ (Sun within about
10° of the axis, where only the $+Z$ sensor sees it) the estimate cannot tell which way the Sun is
offset. This sets the about 13° SAFE_SUN pointing seen in the fault runs.

### 5.5 GNSS

Position and velocity from Basilisk `simpleNav`: truth plus a bounded random walk (10 m, 5 cm/s).

---

## 6. Attitude determination

### 6.1 Initialisation: QUEST with two observations (PDR s08)

The Sun vector and the field give body vectors $\mathbf b_1,\mathbf b_2$ and reference vectors
$\mathbf r_1,\mathbf r_2$, weighted $a_1,a_2$ by their inverse variances. With

$$
[B] = \sum a_i\,\mathbf b_i\mathbf r_i^{\mathsf T},\quad [S] = [B]+[B]^{\mathsf T},\quad s = \operatorname{tr}[B],\quad
\mathbf z = \sum a_i\,\mathbf b_i\times\mathbf r_i
$$

the largest eigenvalue has the closed form

$$
\lambda_\text{max} = \sqrt{a_1^2 + a_2^2 + 2a_1a_2\left[(\mathbf b_1\cdot\mathbf b_2)(\mathbf r_1\cdot\mathbf r_2) + \lvert\mathbf b_1\times\mathbf b_2\rvert\,\lvert\mathbf r_1\times\mathbf r_2\rvert\right]}
$$

and

$$
\alpha = \lambda^2 - s^2 + \operatorname{tr}(\operatorname{adj}[S]),\quad
\gamma = \alpha(\lambda + s) - \det[S],\quad
\boldsymbol\chi = \left(\alpha[I_3] + (\lambda - s)[S] + [S]^2\right)\mathbf z,\quad
\bar{\mathbf q} = \frac{1}{\sqrt{\gamma^2 + \lvert\boldsymbol\chi\rvert^2}}\begin{bmatrix}\gamma\\ \boldsymbol\chi\end{bmatrix}
$$

```python
# bsk_modules.py, quest2
lam = math.sqrt(max(0.0, a1 ** 2 + a2 ** 2 + 2 * a1 * a2 * (
    np.dot(b1, b2) * np.dot(r1, r2) + np.linalg.norm(np.cross(b1, b2)) * np.linalg.norm(np.cross(r1, r2)))))
alpha = lam ** 2 - s ** 2 + np.trace(adjS)
gamma = alpha * (lam + s) - np.linalg.det(S)
chi = (alpha * np.eye(3) + (lam - s) * S + S @ S) @ z
```

### 6.2 Multiplicative extended Kalman filter

State: attitude $[BN]$ and gyro bias $\hat{\boldsymbol\beta}$. Error state:
$\delta\mathbf x = [\delta\boldsymbol\theta;\ \delta\boldsymbol\beta]$ (Markley & Crassidis, ch. 6).

Propagation with $\hat{\boldsymbol\omega} = \tilde{\boldsymbol\omega} - \hat{\boldsymbol\beta}$ and
$\theta = \lvert\hat{\boldsymbol\omega}\rvert\Delta t$, $\hat{\mathbf k} = \hat{\boldsymbol\omega}/\lvert\hat{\boldsymbol\omega}\rvert$:

$$
[BN]_{k+1} = \left([I_3] - \sin\theta\,[\tilde{\hat{\mathbf k}}] + (1-\cos\theta)[\tilde{\hat{\mathbf k}}]^2\right)[BN]_k
$$

$$
[F] = \begin{bmatrix} -[\tilde{\hat{\boldsymbol\omega}}] & -[I_3] \\ 0 & 0\end{bmatrix},\quad
[\Phi] \approx [I_6] + [F]\Delta t,\quad
[Q] = \begin{bmatrix}(\sigma_v^2\Delta t + \tfrac13\sigma_u^2\Delta t^3)[I_3] & -\tfrac12\sigma_u^2\Delta t^2[I_3]\\
-\tfrac12\sigma_u^2\Delta t^2[I_3] & \sigma_u^2\Delta t[I_3]\end{bmatrix}
$$

$$
[P]_{k+1} = [\Phi][P]_k[\Phi]^{\mathsf T} + [Q]
$$

```python
F[:3, :3] = -skew(w)
F[:3, 3:] = -np.eye(3)
Phi = np.eye(6) + F * self.dt
Q[:3, :3] = (self.sv2 * self.dt + self.su2 * self.dt ** 3 / 3) * np.eye(3)
Q[:3, 3:] = Q[3:, :3] = -(self.su2 * self.dt ** 2 / 2) * np.eye(3)
Q[3:, 3:] = self.su2 * self.dt * np.eye(3)
self.Pcov = Phi @ self.Pcov @ Phi.T + Q
```

Vector measurement update (field and Sun, each a unit vector $\mathbf z_B$ with reference $\mathbf r_N$):

$$
\mathbf h = [BN]\mathbf r_N,\quad [H] = \begin{bmatrix}[\tilde{\mathbf h}] & 0\end{bmatrix},\quad
[K] = [P][H]^{\mathsf T}\left([H][P][H]^{\mathsf T} + R\,[I_3]\right)^{-1},\quad
\delta\mathbf x = [K](\mathbf z_B - \mathbf h)
$$

$$
[P] \leftarrow ([I_6] - [K][H])[P],\qquad
[BN] \leftarrow ([I_3] - [\widetilde{\delta\boldsymbol\theta}])[BN] \text{ (then re-orthonormalised)},\qquad
\hat{\boldsymbol\beta} \leftarrow \hat{\boldsymbol\beta} + \delta\boldsymbol\beta
$$

The magnetometer variance is divided by $\lvert\mathbf B\rvert^2$ to give it in unit-vector terms.

```python
h = self.C_BN @ ref_N
H[:, :3] = skew(h)
S = H @ self.Pcov @ H.T + R * np.eye(3)
K = self.Pcov @ H.T @ np.linalg.inv(S)
dx = K @ (z_B - h)
self.Pcov = (np.eye(6) - K @ H) @ self.Pcov
...
self.C_BN = (np.eye(3) - skew(dth)) @ self.C_BN
u, _, vt = np.linalg.svd(self.C_BN)
self.C_BN = u @ vt
```

### 6.3 Rate output and the fine-pointing low-pass

$$
\hat{\boldsymbol\omega}_{k+1} = \hat{\boldsymbol\omega}_k + \frac{\Delta t}{\tau_f + \Delta t}\left(\tilde{\boldsymbol\omega} - \hat{\boldsymbol\beta} - \hat{\boldsymbol\omega}_k\right)
$$

$\tau_f$: filter time constant, non-zero only in NADIR fine settle (§8.4).

---

## 7. Guidance (pointing laws)

### 7.1 Two-axis alignment

Every pointing law puts a primary body axis $\mathbf b_1$ on a target direction $\mathbf t_1$ and
turns a secondary body axis $\mathbf b_2$ as close as it can to a second direction $\mathbf t_2$:

$$
\hat{\mathbf x}_b = \frac{\mathbf b_1\times\mathbf b_2}{\lvert\cdot\rvert},\quad
\hat{\mathbf x}_t = \frac{\mathbf t_1\times\mathbf t_2}{\lvert\cdot\rvert},\quad
[NR] = \begin{bmatrix}\hat{\mathbf t}_1 & \hat{\mathbf x}_t & \hat{\mathbf t}_1\times\hat{\mathbf x}_t\end{bmatrix}
\begin{bmatrix}\hat{\mathbf b}_1 & \hat{\mathbf x}_b & \hat{\mathbf b}_1\times\hat{\mathbf x}_b\end{bmatrix}^{\mathsf T}
$$

```python
# models.py, align_constrain
bx, tx = unit(np.cross(b1, b2)), unit(np.cross(t1, t2))
B = np.column_stack([b1, bx, np.cross(b1, bx)])
T = np.column_stack([t1, tx, np.cross(t1, tx)])
return T @ B.T
```

| Mode | Primary: body axis → target | Secondary: body axis → direction |
|---|---|---|
| SUN_POINT, SAFE_SUN | $+Z$ → Sun | $+X$ → nadir |
| NADIR (imaging) | $-Z$ → $\cos\phi\,(-\hat{\mathbf r}) + \sin\phi\,\hat{\mathbf h}$ | along-track axis ($+Y$) → ground-relative velocity $\mathbf v - \boldsymbol\omega_\oplus\times\mathbf r$ (yaw steering) |
| GS_TRACK | antenna axis → $\mathbf r_\text{GS} - \mathbf r$ | along-track axis → $\mathbf v$ |

$\phi$: cross-track roll for an off-nadir strip, $\hat{\mathbf h}$: orbit normal, $\mathbf r_\text{GS}$:
ground station rotated from Earth-fixed to inertial.

```python
# bsk_modules.py, Guidance.law
look = math.cos(roll) * nadir + math.sin(roll) * hh
track = v - np.cross([0.0, 0.0, A.OMEGA_EARTH], r) if self.yaw_steering else np.cross(hh, -nadir)
return align_constrain(P.ax_img, look, secondary_axis(P.ax_img, P.ax_track), track)
...
return align_constrain(P.ax_ant, g - r, secondary_axis(P.ax_ant, P.ax_track), v)
```

### 7.2 Reference rate

By a one-second finite difference of the reference attitude:

$$
[\Delta C] = [NR](t+h)\,[NR](t)^{\mathsf T},\qquad
{}^{\mathcal N}\boldsymbol\omega_{RN} = \frac{1}{2h}\begin{bmatrix}\Delta C_{32}-\Delta C_{23}\\ \Delta C_{13}-\Delta C_{31}\\ \Delta C_{21}-\Delta C_{12}\end{bmatrix}
$$

```python
dC = NR1 @ NR0.T
w_N = 0.5 * np.array([dC[2, 1] - dC[1, 2], dC[0, 2] - dC[2, 0], dC[1, 0] - dC[0, 1]]) / h
```

### 7.3 Tracking error

Basilisk `attTrackingError`: $\boldsymbol\sigma_{BR} = \boldsymbol\sigma_{BN}\ominus\boldsymbol\sigma_{RN}$ and
$\boldsymbol\omega_{BR} = \boldsymbol\omega_{BN} - [BN]\,{}^{\mathcal N}\boldsymbol\omega_{RN}$. In SUN_ACQUIRE
and SAFE_SUN, Basilisk `sunSafePoint` builds the error from the Sun vector and the gyro only. The
error angle used for convergence is $\Phi = 4\arctan\lvert\boldsymbol\sigma_{BR}\rvert$.

---

## 8. Attitude control

### 8.1 Rate and acceleration limits

$$
\omega_\text{max} = 0.8\,\frac{h_\text{rated}}{I_\text{max}},\qquad
\dot\omega_\text{max} = 0.8\,\frac{u_\text{max}}{I_\text{max}}
$$

$I_\text{max}$: largest principal inertia. For four CW0017 wheels this gives 1.52 °/s.

```python
P.w_max = 0.8 * P.wheel.h_rated / Imax if rate_auto else ...
P.a_max = 0.8 * P.wheel.torque / Imax if acc_auto else ...
```

### 8.2 Outer loop: MRP steering (Basilisk `mrpSteering`)

$$
\omega_{B^*R,i} = -\frac{2\omega_\text{max}}{\pi}\arctan\!\left(\frac{\pi}{2\omega_\text{max}}\left(K_1\sigma_i + K_3\sigma_i^3\right)\right),\quad i = 1,2,3
$$

### 8.3 Total rate limit

The arctan in 8.2 limits each axis separately, so a slew about a diagonal axis can reach
$\sqrt3\,\omega_\text{max}$, and the reference rate comes on top of that. The engine scales the steering
command by the largest $s\in[0,1]$ with

$$
\lvert s\,\boldsymbol\omega_{B^*R} + \boldsymbol\omega_{RN}\rvert \le \omega_\text{max}
\;\Longleftrightarrow\;
s = \frac{-\mathbf a\cdot\mathbf b + \sqrt{(\mathbf a\cdot\mathbf b)^2 - \lvert\mathbf a\rvert^2\left(\lvert\mathbf b\rvert^2 - \omega_\text{max}^2\right)}}{\lvert\mathbf a\rvert^2},
\quad \mathbf a = \boldsymbol\omega_{B^*R},\ \mathbf b = \boldsymbol\omega_{RN}
$$

```python
# bsk_modules.py, RateLimiter
aa, ab, bb = float(a @ a), float(a @ b), float(b @ b) - self.w_max ** 2
disc = ab * ab - aa * bb
s = 0.0 if (aa <= 0.0 or disc < 0.0 or bb > 0.0) else min(1.0, max(0.0, (-ab + math.sqrt(disc)) / aa))
```

### 8.4 Inner loop: rate servo (Basilisk `rateServoFullNonlinear`)

With $\delta\boldsymbol\omega = \boldsymbol\omega_{BN} - \boldsymbol\omega_{B^*N}$ and
$\mathbf z = \int_0^t\delta\boldsymbol\omega\,dt$ (limited in size):

$$
\mathbf L_r = P\,\delta\boldsymbol\omega + K_i\,\mathbf z - [\tilde{\boldsymbol\omega}_{B^*N}]\left([I]\boldsymbol\omega_{BN} + [G_s]\mathbf h_s\right)
- [I]\left(\boldsymbol\omega'_{B^*R} + \dot{\boldsymbol\omega}_{RN} - \boldsymbol\omega_{BN}\times\boldsymbol\omega_{RN}\right) - \mathbf L_\text{known},
\qquad \mathbf u_\text{body} = -\mathbf L_r
$$

with $P = k_P K_1 I_\text{max}$. In NADIR fine pointing (error below the fine-entry angle) the gains
change: the outer gain drops, the proportional scale and the integral gain change to the
fine-pointing values, and the rate low-pass of §6.3 starts.

```python
servo.P = b["servo_p_scale"] * b["steer_k1"] * Imax
servo.Ki = b["servo_ki"]
servo.integralLimit = 2.0 * wh.torque
```

### 8.5 Wheel torque allocation (Basilisk `rwMotorTorque`, `rwNullSpace`)

$$
\mathbf u_s = [G_s]^{\mathsf T}\left([G_s][G_s]^{\mathsf T}\right)^{-1}\mathbf u_\text{body}
- K_\Omega\left([I_4] - [G_s]^{+}[G_s]\right)\boldsymbol\Omega
$$

The second term drives the null-space (common-mode) wheel speed to zero with the four wheels.

### 8.6 Slew time estimate (OBC scheduler lead time)

$$
\theta_s = \frac{4\,\omega_\text{max}}{K_1},\quad
t_\text{sat} = \frac{\max(0,\theta - \theta_s)}{\omega_\text{max}} + \frac{\omega_\text{max}}{\dot\omega_\text{max}},\quad
t_\text{tail} = \frac{4}{K_1}\ln\frac{\min(\theta,\theta_s)}{\Phi_\text{tol}}
$$

$$
t_\text{lead} = t_\text{sat} + t_\text{tail} + t_\text{hold} + t_\text{margin} + t_\text{fine settle (imaging only)}
$$

$\theta$: slew angle, $\theta_s$: error below which the rate is no longer saturated, $\Phi_\text{tol}$: the
convergence tolerance.

```python
th_s = 4.0 * P.w_max / k1
t_sat = max(0.0, theta - th_s) / P.w_max + P.w_max / P.a_max
t_tail = 4.0 / k1 * math.log(max(1.0, min(theta, th_s) / tol))
return t_sat + t_tail + F["converge_hold_s"] + F_LEAD_MARGIN + (F["fine_settle_s"] if imaging else 0.0)
```

---

## 9. Magnetic control: B-dot and momentum unloading

### 9.1 B-dot (EPS microcontroller, S3 and with the OBC off)

Low-pass on the field, then the dipole opposite to its rate of change, scaled down together so
no rod exceeds its limit:

$$
\hat{\mathbf B}_k = a_1\hat{\mathbf B}_{k-1} + (1-a_1)\tilde{\mathbf B}_k,\qquad
\mathbf m = -\frac{k}{\lvert\hat{\mathbf B}\rvert^2}\,\frac{\hat{\mathbf B}_k - \hat{\mathbf B}_{k-1}}{\Delta t},\qquad
\mathbf m \leftarrow \mathbf m\,\min_i\!\left(1, \frac{m_{\text{max},i}}{\lvert m_i\rvert}\right)
$$

$$
k = 2\,n\,(1 + \sin\xi)\,I_\text{min}
$$

$n$: orbit mean motion, $\xi$: angle between the orbit normal and the geomagnetic dipole axis,
$I_\text{min}$: smallest principal inertia (Avanzini & Giulietti).

```python
self.b_filt = raw if self.b_filt is None else self.a1 * self.b_filt + (1.0 - self.a1) * raw
bdot = (b - self.b_prev) / (t - self.t_prev)
m = -self.k / np.dot(b, b) * bdot
...
self.k_bdot = 2 * n_orb * (1 + abs(math.sin(xi))) * jmin
```

### 9.2 Momentum unloading (S5 SUN_POINT and DUMP)

Basilisk `mtbMomentumManagementSimple`, `torque2Dipole`, `mtbFeedforward`:

$$
\boldsymbol\tau_\text{des} = -K_p\,[G_s]\mathbf h_s,\qquad
\mathbf m = \frac{\mathbf B\times\boldsymbol\tau_\text{des}}{\lvert\mathbf B\rvert^2},\qquad
\mathbf u_\text{body} \leftarrow \mathbf u_\text{body} - \mathbf m\times\mathbf B
$$

The rods can only make torque normal to $\mathbf B$; the wheels take out the torque the rods
apply, so the attitude holds while the wheel momentum falls. DUMP uses a higher gain than
SUN_POINT.

---

## 10. Image capture: wheel speed hold and stability metrics

### 10.1 Wheel speed hold during the capture (PDR s08: constant rate)

Before the latch, over the last stretch of closed-loop fine pointing, the total momentum is

$$
\mathbf H_B = [I]\hat{\boldsymbol\omega} + [G_s]J_s\boldsymbol\Omega
$$

and the external torque is estimated from its least-squares slope:

$$
\hat{\boldsymbol\tau} = \frac{\sum (t_j - \bar t)(\mathbf H_j - \bar{\mathbf H})}{\sum (t_j - \bar t)^2} + \bar{\boldsymbol\omega}\times\bar{\mathbf H}
$$

During the capture the wheel torques keep the body rate at the reference rate
$\boldsymbol\omega_\text{ref}$ (latched) with no gyro in the loop:

$$
[G_s]\dot{\mathbf h}_s = -\boldsymbol\omega_\text{ref}\times\left([I]\boldsymbol\omega_\text{ref} + [G_s]\mathbf h_s\right) + \hat{\boldsymbol\tau},\qquad
\mathbf u_s = [G_s]^{+}[G_s]\dot{\mathbf h}_s + \tau_{c}\operatorname{sgn}\boldsymbol\Omega + c_v\boldsymbol\Omega
$$

```python
# bsk_modules.py, WheelSpeedHold
slope = (tc[:, None] * (H - H.mean(0))).sum(0) / (tc ** 2).sum()
self.tau = slope + np.cross(wm, Hm)
...
hdot_b = -np.cross(w, self.I @ w + hw) + self.tau - self.I @ a
u = self.Gp @ hdot_b
u = u + self.fc * np.sign(Om) + self.cv * Om
```

### 10.2 Capture stability (PDR s08 limits)

With the true body rate $\boldsymbol\omega(t)$ sampled through the capture:

$$
\Delta\omega_\text{band} = \max_{\,0 \le t_2 - t_1 \le T_\text{band}}\lvert\boldsymbol\omega(t_2) - \boldsymbol\omega(t_1)\rvert \le 5\text{ mdeg/s},\qquad
\Delta\omega_\text{capture} = \max_t\lvert\boldsymbol\omega(t) - \boldsymbol\omega(t_0)\rvert \le 95\text{ mdeg/s}
$$

and the true pointing error of the camera boresight stays at or below 1°.

The band window $T_\text{band}$ is the time a ground line takes to move from the first band's rows to
the last band's rows on the sensor (imager ICD 055320 Table 4-2: 1676 rows for the 460–860 nm bands).
The ground moves one row per line period, and the line period is GSD over ground-track speed:

$$
T_\text{band} = N_\text{rows}\,\frac{\text{GSD}(h)}{v_g},\qquad
v_g = \sqrt{\frac{\mu}{R_E + h}}\;\frac{R_E}{R_E + h}
$$

At 500 km: GSD 30 m, $v_g$ = 7.06 km/s, 4.25 ms per row, $T_\text{band}$ = 7.12 s. The PDR's 6.92 s
corresponds to 7.27 km/s, the orbital speed rather than the ground-track speed.

```python
# params.py, band_window
v_ground = math.sqrt(A.MU_EARTH / r) * A.R_EARTH / r * 1e3       # m/s
return rows * gsd / v_ground
```

### 10.3 Camera power states (imager ICD 055320 Table 4-13, with compression)

| State | When | Power |
|---|---|---|
| idle | rail on (T − warm-up) until the window opens | 4.50 W |
| sensor enabled | ENABLE SENSOR at window open, waiting for "on target" | 7.25 W |
| imaging | CAPTURE IMAGE until DISABLE SENSOR | 7.75 W |
| read-out | data to the OBC over LVDS | 4.50 W |

```python
if imager_state == 1 and fsw.sensor_on():
    l_img = L["imager_sensor_on_w"]
```

```python
dw_cap = float(np.max(np.linalg.norm(w - w[0], axis=1)))
for i in range(len(t)):          # max |w(t2)-w(t1)| with t2 - t1 <= band window
    while t[i] - t[j] > self.band_w:
        j += 1
    seg = w[j:i + 1]
    dw_band = max(dw_band, float(np.max(np.linalg.norm(seg - w[i], axis=1))))
```

---

## 11. Power

### 11.1 Solar array

For each cell-carrying face $f$ with normal $\hat{\mathbf n}_f$ and $c_f = \hat{\mathbf n}_f\cdot\hat{\mathbf s}_B$:

$$
\eta(T) = \eta_\text{ref}\left[1 + \beta_T(T - T_\text{ref})\right]\cdot d_\text{derate}\cdot d_\text{degr},
\qquad
\text{IAM}(c) = \frac{1 - e^{-c/a_r}}{1 - e^{-1/a_r}}
$$

$$
P_f = A_{\text{cell},f}\;\eta(T_f)\left[G\,\nu\,\max(0,c_f)\,\ell_f\,\text{IAM}(c_f) + E_{\text{alb},f}\,\text{IAM}_\text{diffuse}\right],\qquad
P_\text{solar} = \eta_\text{MPPT}\sum_f P_f
$$

$G$: solar flux, $\ell_f$: lit fraction of the face (shadowing by the body and the other panels),
$E_{\text{alb},f}$: albedo irradiance on the face from an integration over the visible Earth cap,
$T_f$: panel temperature from §11.3.

```python
eta = cell.efficiency(t_c) * cell.derate * cell.degradation
p_dir = cf.cell_area * eta * e_dir * cell.iam(c)
p_alb = cf.cell_area * eta * ealb[f] * cell.iam_diffuse
...
p_solar = p_raw * P.mppt_eff
```

### 11.2 Battery

With net bus power $P_\text{net} = P_\text{solar} - P_\text{load}$:

$$
\frac{dE}{dt} = \begin{cases}
\eta_c\,\min(P_\text{net}, P_\text{charge,max}) & P_\text{net} \ge 0,\ E < E_\text{cap} \\
-\min(-P_\text{net}, P_\text{discharge,max})/\eta_d & P_\text{net} < 0
\end{cases},\qquad
\text{SoC} = E/E_\text{cap}
$$

Power the battery cannot take is curtailed; power it cannot give is unmet.

```python
p_in = min(net_bus_w, self.max_charge_w)
e_in = min(p_in * self.charge_eff * dt / 3600.0, room)
...
p_out = min(-net_bus_w, self.max_discharge_w)
e_out = min(p_out / self.discharge_eff * dt / 3600.0, self.energy_wh)
```

### 11.3 Panel temperature

$$
m c_p\frac{dT}{dt} = A\left(\alpha_f q_{\odot,f} + \varepsilon_f q_{\text{IR},f} + \alpha_b q_{\odot,b} + \varepsilon_b q_{\text{IR},b}\right) - P_\text{elec}
- A(\varepsilon_f + \varepsilon_b)\,\sigma T^4
$$

front ($f$) and back ($b$) sides, $\sigma$: Stefan–Boltzmann constant.

---

## 12. S-band link

$$
G_\text{tx}(\theta) = \max\!\left(G_0 - 12\left(\frac{\theta}{\theta_{3\text{dB}}}\right)^2,\ G_0 - 25\right)
$$

$\theta$: angle between the antenna boresight and the ground station, $\theta_{3\text{dB}}$: 3 dB beamwidth
(PDR v2 s09 four-patch array: $G_0$ = 5.0 dBi, 17.2°).

$$
\text{EIRP} = 10\log_{10}P_\text{tx} + G_\text{tx}(\theta) - L_\text{tx},\qquad
L_\text{fs} = 20\log_{10}\frac{4\pi d f}{c}
$$

$$
C/N_0 = \text{EIRP} - L_\text{fs} - L_\text{path} + G/T - 10\log_{10}k
$$

The information rate is the highest of the configured rates $R_b$ that leaves the margin:

$$
C/N_0 - 10\log_{10}R_b - (E_b/N_0)_\text{req} - L_\text{impl} \ge M_\text{req},\qquad
R_b \le R_s\cdot\text{bits/symbol}\cdot r_\text{code}\cdot\eta_\text{frame}
$$

```python
# models.py, LinkModel
r = off_rad * RAD / self.ant_hpbw_deg
return max(self.ant_gain_dbi - 12.0 * r * r, self.ant_gain_dbi - 25.0)
...
eirp = 10 * math.log10(self.tx_power_w) + self.tx_gain(off_rad) - self.tx_losses_db
fspl = 20 * math.log10(4 * PI * range_km * 1e3 * self.freq_hz / C_LIGHT)
return eirp - fspl - self.path_losses_db + self.gs_g_over_t - K_BOLTZ_DB
...
m = cn0_dbhz - 10 * math.log10(r * 1e6) - self.req_ebn0_db - self.impl_loss_db
```

---

## 13. Flight software decisions

These are logic, not physics, but they set what the satellite does, so they are written out
the same way.

### 13.1 OBC parent: state table (PDR s07, stratos)

The input mask $x$ is a word of bits, each owned by one reader. Row $j$ of the current state
matches when

$$
(x \wedge c_j) = (e_j \wedge c_j)
$$

$c_j$: care mask, $e_j$: expected bits. The parent takes the first matching row in order.
A reader's signal carries a 16-bit care half and a 16-bit change half over its scope; the parent
writes only the bits in that reader's scope.

```python
# flightsw.py, Row.match
return (inputs & self.care) == (self.expect & self.care)
```

### 13.2 Thresholds that grant rails (PDR s07 modes table)

| Transition | Condition |
|---|---|
| S3 → S4 (EPS powers the OBC) | $\lvert\hat{\boldsymbol\omega}\rvert < 0.5$ °/s for 300 s and SoC $> 40\%$ |
| S4 → S5 | Sun acquired and ground GO |
| S5 → S6 | imaging window due, SoC $\ge 50\%$, orbit known, sunlit, GO, no spin alarm |
| S5 → S7 | pass due, SoC $\ge 35\%$, GO, no spin alarm |
| any → S8 | SoC $< 25\%$, OBC heartbeat lost after the retries, critical fault (fewer than three wheels, or the ADCS still hung after its power-cycle retries), or ground SAFE |
| S8 → S5 | SoC $> 40\%$ and ground GO |

"Orbit known": a GNSS fix, or a propagation (§1.5) younger than the age limit.

### 13.3 Spin alarm

$$
\text{RATE\_HIGH} \leftarrow \text{true when } \lvert\tilde{\boldsymbol\omega}\rvert > \omega_\text{spin}\ \text{for}\ 
\begin{cases} t_\text{fast} & \lvert\tilde{\boldsymbol\omega}\rvert > f\,\omega_\text{spin}\\ t_\text{persist} & \text{otherwise}\end{cases}
$$

$$
\text{RATE\_HIGH} \leftarrow \text{false when } \lvert\tilde{\boldsymbol\omega}\rvert < 0.5\text{ °/s for 60 s}
$$

$\omega_\text{spin}$ = 2 °/s, $t_\text{persist}$ = 20 s, $f$ = 2, $t_\text{fast}$ = 2 s. Planned slews stay
below $\omega_\text{max}$ (§8.3), so only a real tumble reaches the fast threshold.

```python
persist = F["spin_fast_persist_s"] if w > F["spin_fast_factor"] * F["spin_limit"] else F["spin_persist_s"]
if not self.rate_high and self.rate_high_t >= persist and self.adcs_alive:
    self.rate_high = True
```

### 13.4 ADCS convergence and failure

On target when the guidance error and the low-passed rate error stay below their tolerances
for the hold time:

$$
\Phi < \Phi_\text{tol}\ \wedge\ \overline{\delta\omega} < \delta\omega_\text{tol}\quad\text{for } t_\text{hold},\qquad
\overline{\delta\omega}_{k+1} = 0.7\,\overline{\delta\omega}_k + 0.3\,\delta\omega_k
$$

NADIR also waits the fine-settle time after the switch to the fine gains. A function fails when it
is not on target for the acquisition timeout. For Sun-referenced functions the timeout counts
only sunlit time: eclipse (up to 34.6 min) is longer than the 30 min timeout.

```python
self.rate_err_f = 0.7 * getattr(self, "rate_err_f", mux.rate_err) + 0.3 * mux.rate_err
...
if tol_ok or (fn in (SUN_ACQUIRE, SUN_POINT, SAFE_SUN) and not s.sunlit):
    self.adcs_last_ok = t
```

### 13.5 Imaging window feasibility

The OBC starts the slew when the time to the window is less than the lead time of §8.6. It drops
a window it cannot reach:

$$
t_\text{lead} > 1.25\left(t_\text{end} - t - t_\text{min image}\right) + 10\text{ s}
\;\Rightarrow\; \text{skip ("too late to slew")}
$$

```python
avail = (tk.k1 - k) * dt - P.pay["min_img_s"]
if lead > 1.25 * avail + 10.0:   # clearly out of reach (the lead estimate is conservative)
```

---

## 14. Limits of the models

* **CSS:** no Earth albedo input, so the coarse-sensor error near $+Z$ comes only from the
  sensor geometry of §5.4.
* **Atmosphere:** a static exponential table with a scale factor, with no solar-activity or
  diurnal variation. Drag sets how fast the on-board propagation of §1.5 drifts.
* **Wheels:** balanced. Jitter (static and dynamic imbalance) is available in the configuration
  but is off by default.
* **Structure:** rigid, with no panel flexibility and no fuel slosh.
* **Sun ephemeris:** low-precision, about 0.01° in direction, much smaller than any sensor error
  in the model.

// Real-time 3D attitude view of the 3U CubeSat (three.js).
//
// The spacecraft is the team's FreeCAD model (viewer/models/*.glb, made by tools/export_cad.py).
// Its wings and antennas are separate nodes that turn on their hinges. The CAD shape is for display:
// power, drag and inertia come from [geometry] and [mass_budget] in config/sim.cfg.
//
// The spacecraft sits at the origin. Two display frames:
//   LVLH      X = along-track, Y = zenith (Earth below), Z = -orbit normal
//   Inertial  ECI axes (Z up), stars fixed
// Earth is drawn with its true angular size as seen from the satellite, and
// is rotated by GMST so the continents under the spacecraft are correct.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const EARTH_TEX = 'https://cdn.jsdelivr.net/npm/three-globe@2.31.0/example/img/earth-blue-marble.jpg';
const R_E = 6378.1363;
const S = 6;          // display units per metre of spacecraft
const D_EARTH = 900;  // display distance to Earth's centre

// ---- 3x3 helpers (row-major arrays)
const mul = (A, B) => A.map((row, i) => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
const mulv = (A, v) => [A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2], A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2], A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2]];
const unit = v => { const n = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / n, v[1] / n, v[2] / n]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function quatToMat([w, x, y, z]) {
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
function toM4(M, pos = [0, 0, 0], s = 1) {
  return new THREE.Matrix4().set(
    M[0][0] * s, M[0][1] * s, M[0][2] * s, pos[0],
    M[1][0] * s, M[1][1] * s, M[1][2] * s, pos[1],
    M[2][0] * s, M[2][1] * s, M[2][2] * s, pos[2],
    0, 0, 0, 1);
}
const V3 = a => new THREE.Vector3(a[0], a[1], a[2]);
const ECI_TO_THREE = [[1, 0, 0], [0, 0, 1], [0, -1, 0]];
const ECEF_TO_TEX_T = [[1, 0, 0], [0, 0, -1], [0, 1, 0]];  // three sphere local -> ECEF

// CAD configurations. patch: S-band patch centre (m) and boresight in the body frame, deployed.
export const MODELS = {
  E: { name: 'E: four wings, deployable patch', patch: { c: [0, 0.0996, -0.1641], n: [0, 0, -1] } },
  A: { name: 'A: 3U wings, 2U fixed', patch: { c: [0, -0.051, 0.11075], n: [0, -1, 0] } },
  B: { name: 'B: 2U wings, 3U fixed', patch: { c: [0, -0.051, 0.11075], n: [0, -1, 0] } },
  C: { name: 'C: four wings', patch: { c: [0, 0.051, -0.11525], n: [0, 1, 0] } },
  D: { name: 'D: 3U wings only', patch: { c: [0, -0.051, 0.11075], n: [0, -1, 0] } },
};
const SIDES = { '+X': 0, '+Y': 1, '-X': 2, '-Y': 3 };  // order of the panels in the run data
const DEPLOY_S = 10;  // s, burn time per wing, then for the antennas (flightplan.panel_deploy_s, antenna_deploy_s)
const smooth = u => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); };
const HINGE = new THREE.Vector3(0, 1, 0);

function labelSprite(text, color) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 64;
  const g = c.getContext('2d');
  g.font = 'bold 34px monospace';
  g.fillStyle = color; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.shadowColor = '#000'; g.shadowBlur = 6;
  g.fillText(text, 128, 32);
  const m = new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true });
  const s = new THREE.Sprite(m);
  s.scale.set(1.6, 0.4, 1);
  s.renderOrder = 10;
  return s;
}

function glowTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, 'rgba(255,255,240,1)');
  grd.addColorStop(0.15, 'rgba(255,240,180,.9)');
  grd.addColorStop(0.4, 'rgba(255,200,80,.25)');
  grd.addColorStop(1, 'rgba(255,160,0,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

export class AttitudeView {
  constructor(el) {
    this.el = el;
    this.frame = 'lvlh';
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0b0b);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.05, 30000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.minDistance = 1.2;
    this.controls.maxDistance = 400;
    this.resetCamera();

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.12));
    this.sunLight = new THREE.DirectionalLight(0xffffff, 2.6);
    this.scene.add(this.sunLight, this.sunLight.target);
    this.earthShine = new THREE.DirectionalLight(0x88aaff, 0.4);
    this.scene.add(this.earthShine, this.earthShine.target);

    // Stars (fixed in ECI)
    const sg = new THREE.BufferGeometry(), pts = [];
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 2500; i++) {
      const u = rnd() * 2 - 1, th = rnd() * Math.PI * 2, s = Math.sqrt(1 - u * u);
      pts.push(20000 * s * Math.cos(th), 20000 * s * Math.sin(th), 20000 * u);
    }
    sg.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    this.stars = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xffffff, size: 1.6, sizeAttenuation: false }));
    this.stars.matrixAutoUpdate = false;
    this.scene.add(this.stars);

    // Earth
    const tex = new THREE.TextureLoader().setCrossOrigin('anonymous').load(EARTH_TEX);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    this.earth = new THREE.Mesh(new THREE.SphereGeometry(1, 128, 96),
      new THREE.MeshPhongMaterial({ map: tex, color: 0xffffff, shininess: 6, specular: 0x222233 }));
    this.earth.matrixAutoUpdate = false;
    this.scene.add(this.earth);
    this.atmo = new THREE.Mesh(new THREE.SphereGeometry(1.015, 96, 64),
      new THREE.MeshBasicMaterial({ color: 0x4d8cff, transparent: true, opacity: 0.12, side: THREE.BackSide, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.atmo.matrixAutoUpdate = false;
    this.scene.add(this.atmo);

    // Sun disc
    this.sun = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    this.sun.scale.set(2600, 2600, 1);
    this.scene.add(this.sun);

    // Direction arrows (world frame, from the spacecraft)
    const mk = (color, label) => {
      const a = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 3.2, color, 0.35, 0.18);
      a.line.material.linewidth = 2;
      const l = labelSprite(label, '#' + new THREE.Color(color).getHexString());
      this.scene.add(a, l);
      return { a, l };
    };
    this.arrows = {
      sun: mk(0xffd400, 'SUN'),
      nadir: mk(0x00e5ff, 'NADIR'),
      vel: mk(0x33ff66, 'VEL'),
      gs: mk(0xff00ff, 'GS'),
    };

    this.sat = new THREE.Group();
    this.sat.matrixAutoUpdate = false;
    this.scene.add(this.sat);
    this.loader = new GLTFLoader();
    // Faint fill light for the spacecraft only, so that its shaded side stays readable
    this.fill = new THREE.PMREMGenerator(this.renderer).fromScene(new RoomEnvironment()).texture;
    this.cad = {};           // configuration -> promise of the loaded model
    this.modelKey = 'E';
    this.wings = []; this.antennas = []; this.flaps = [];

    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
  }

  resetCamera() {
    this.camera.position.set(-5.5, 3.2, 7.5);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  setFrame(f) { this.frame = f; }

  resize() {
    const w = this.el.clientWidth || 600, h = this.el.clientHeight || 450;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  build(meta) {
    this.meta = meta;
    while (this.sat.children.length) this.sat.remove(this.sat.children[0]);
    const l = 2 * meta.plates[0].hv;  // +X plate: hv along Z (length)
    this.model = new THREE.Group();
    this.model.scale.setScalar(S);
    // Hinges at -Z: turn the CAD (hinges at +Z) half a turn about X
    this.hingeEnd = meta.plates.slice(6).reduce((z, p) => z + (p.c[2] - p.u[2] * p.hu), 0) < 0 ? -1 : 1;
    if (this.hingeEnd < 0) this.model.rotation.x = Math.PI;
    this.sat.add(this.model);
    this.setModel(this.modelKey);

    // Magnetorquer dipole (shown while it is non-zero)
    this.mtqArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0xff66cc, 0.2, 0.1);
    this.mtqArrow.visible = false;
    this.sat.add(this.mtqArrow);

    // Body axes triad
    const ax = (d, c) => new THREE.ArrowHelper(V3(d), new THREE.Vector3(), 0.12 * S, c, 0.03 * S, 0.018 * S);
    this.sat.add(ax([1, 0, 0], 0xff4444), ax([0, 1, 0], 0x44ff44), ax([0, 0, 1], 0x4488ff));

    // Imager field of view and antenna beam
    const cone = (halfDeg, len, color, axis, faceOff) => {
      const r = len * Math.tan(halfDeg * Math.PI / 180);
      const g = new THREE.ConeGeometry(r, len, 48, 1, true);
      g.translate(0, -len / 2, 0);  // apex at origin, opening toward -Y
      const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }));
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), V3(axis));
      m.position.copy(V3(axis).multiplyScalar(faceOff));
      m.visible = false;
      this.sat.add(m);
      return m;
    };
    const halfFov = Math.atan((meta.swath_km || 120) / 2 / (meta.altitude_km || 500)) * 180 / Math.PI;
    this.fovCone = cone(halfFov, 60, 0x00ff66, meta.axes.imager, l / 2 * S);
    const hpbw = [...(meta.config || '').matchAll(/^\s*antenna_hpbw_deg\s*=\s*([\d.]+)/gm)].pop();
    const flapS = [...(meta.config || '').matchAll(/^\s*sband_deploy_s\s*=\s*([\d.]+)/gm)].pop();
    this.flapS = +(flapS?.[1] ?? 0) || DEPLOY_S;
    this.beamCone = cone(hpbw ? hpbw[1] / 2 : 35, 4.5, 0xff00ff, meta.axes.antenna, 0);
    this.placeBeam();
    this.boresight = new THREE.ArrowHelper(V3(meta.axes.imager), V3(meta.axes.imager).multiplyScalar(l / 2 * S), 2.4, 0xff5555, 0.25, 0.12);
    this.sat.add(this.boresight);
  }

  // CAD vector -> body frame (the CAD is turned when the hinges are at -Z)
  toBody(a) { return this.hingeEnd < 0 ? [a[0], -a[1], -a[2]] : a; }

  // True when the CAD patch faces the antenna axis used by the run
  patchMatches() { return dot(this.toBody(MODELS[this.modelKey].patch.n), this.meta.axes.antenna) > 0.99; }

  // The beam starts at the CAD patch when the run uses that face, else at the face of the antenna axis
  placeBeam() {
    const ax = this.meta.axes.antenna, P = this.meta.plates[0];
    const c = this.patchMatches() ? this.toBody(MODELS[this.modelKey].patch.c)
                                  : ax.map((x, i) => x * (i === 2 ? P.hv : P.hu));
    this.beamCone.position.copy(V3(c).multiplyScalar(S));
  }

  // Differences between the CAD drawing and what the run simulated
  notes() {
    if (!this.meta) return [];
    const axis = a => (a.some(x => x < -0.5) ? '\u2212' : '+') + 'XYZ'[a.findIndex(x => Math.abs(x) > 0.5)];
    const out = [];
    if (!this.patchMatches())
      out.push(`This run points ${axis(this.meta.axes.antenna)} at the station; the CAD patch is on ${axis(this.toBody(MODELS[this.modelKey].patch.n))}.`);
    out.push('Power, drag and inertia use the panels in the run configuration, not the CAD.');
    return out;
  }

  async setModel(key) {
    this.modelKey = key;
    if (this.beamCone && this.meta) this.placeBeam();
    if (!this.model) return;
    this.cad[key] ??= this.loader.loadAsync(`models/cubesat_${key}.glb`);
    let gltf;
    try { gltf = await this.cad[key]; }
    catch (e) { delete this.cad[key]; console.error(`CAD model ${key} did not load`, e); return; }
    if (key !== this.modelKey) return;  // another model was picked meanwhile
    this.model.clear();
    this.wings = []; this.antennas = []; this.flaps = [];
    gltf.scene.traverse(o => { if (o.isMesh) { o.material.envMap = this.fill; o.material.envMapIntensity = 0.22; } });
    for (const src of gltf.scene.children) {
      const node = src.clone();
      this.model.add(node);
      const [kind, side] = [src.userData.name || src.name, ''].join(' ').split(/[ _]/);
      if (kind === 'Bus') continue;
      const part = { node, stowed: node.quaternion.clone() };
      if (kind === 'Antenna') { this.antennas.push(part); continue; }
      if (kind === 'Patch') { this.flaps.push(part); continue; }
      // panel index of this side in the run data, and its final angle (0 when the panel failed)
      const s = this.toBody([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]][SIDES[side]]);
      part.panel = Object.values(SIDES).find(k => dot(s, [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]][k]) > 0.5);
      const n = this.meta.plates[6 + part.panel].n;
      part.angle = Math.atan2(this.hingeEnd * n[2], dot(n, s));
      // own materials, so that each wing can glow with its own power
      node.traverse(o => {
        if (!o.isMesh || !['Solar cell', 'Panel PCB'].includes(o.material.name)) return;
        o.material = o.material.clone();
        part[o.material.name === 'Solar cell' ? 'front' : 'back'] = o.material;
      });
      this.wings.push(part);
    }
  }

  // s: interpolated sample from app.js
  update(s) {
    if (!this.meta) return;
    const rh = unit(s.r);
    const vh = unit(s.v);
    const hh = unit(cross(s.r, s.v));
    let W;
    if (this.frame === 'lvlh') {
      const along = unit(cross(hh, rh));
      W = [along, rh, hh.map(x => -x)];
    } else W = ECI_TO_THREE;

    const Rq = quatToMat(s.q);
    this.sat.matrix.copy(toM4(mul(W, Rq)));
    this.sat.matrixWorldNeedsUpdate = true;

    // Earth: true angular size, rotated by GMST
    const rn = Math.hypot(...s.r);
    const Rv = D_EARTH * R_E / rn;
    const ec = mulv(W, rh.map(x => -x * D_EARTH));
    const cg = Math.cos(s.gmst), sgm = Math.sin(s.gmst);
    const Rz = [[cg, -sgm, 0], [sgm, cg, 0], [0, 0, 1]];
    const Me = mul(mul(W, Rz), ECEF_TO_TEX_T);
    this.earth.matrix.copy(toM4(Me, ec, Rv));
    this.atmo.matrix.copy(toM4(Me, ec, Rv));
    this.stars.matrix.copy(toM4(W));

    const sunW = mulv(W, s.sun);
    this.sunLight.position.copy(V3(sunW).multiplyScalar(1000));
    this.sunLight.intensity = 2.6 * s.sunfrac;
    this.sun.position.copy(V3(sunW).multiplyScalar(14000));
    this.sun.visible = s.sunfrac > 0.02;
    const nadW = mulv(W, rh.map(x => -x));
    this.earthShine.position.copy(V3(nadW).multiplyScalar(1000));
    this.earthShine.intensity = 0.1 + 0.5 * Math.max(0, dot(rh, s.sun));

    const place = (o, dir, len, show = true) => {
      o.a.visible = o.l.visible = show;
      if (!show) return;
      const d = V3(dir).normalize();
      o.a.setDirection(d);
      o.a.setLength(len, 0.35, 0.18);
      o.l.position.copy(d.multiplyScalar(len + 0.45));
    };
    place(this.arrows.sun, sunW, 3.4);
    place(this.arrows.nadir, nadW, 3.0);
    place(this.arrows.vel, mulv(W, vh), 2.6);
    place(this.arrows.gs, mulv(W, s.gsDir), 3.0, s.gsEl > 0);

    // Wings, then antennas, turn on their hinges. The Basilisk flight software fires one burn wire at
    // a time (+X, +Y, -X, -Y, UHF antenna, then the S-band patch flap); the C++ engine opens the four wings together.
    const seq = this.meta.fsw ? 1 : 0;
    const td = this.meta.launch ? s.t - this.meta.t_deploy : Infinity;
    const turn = (p, a) => p.node.quaternion.setFromAxisAngle(HINGE, a).premultiply(p.stowed);
    for (const w of this.wings) turn(w, w.angle * smooth(td / DEPLOY_S - seq * w.panel));
    for (const a of this.antennas) turn(a, Math.PI / 2 * smooth(td / DEPLOY_S - (seq ? 4 : 1)));
    for (const f of this.flaps) turn(f, Math.PI / 2 * smooth((td - (seq ? 5 : 2) * DEPLOY_S) / this.flapS));

    // Wing glow proportional to the power of each side
    const faces = this.meta.faces;
    for (const w of this.wings) for (const m of [w.front, w.back]) m?.emissive.setRGB(0, 0, 0);
    for (let f = 0; f < faces.length; f++) {
      const w = this.wings.find(x => x.panel === faces[f].panel);
      const m = w && (faces[f].name.includes('back') ? w.back : w.front);
      if (!m) continue;
      const frac = Math.min(1, (s.faceP[f] || 0) / (s.facePmax || 1));
      m.emissive.setRGB(0.02 * frac, 0.12 * frac, 0.38 * frac);
    }
    this.fovCone.visible = s.imager === 2;
    const mm = s.mtq ? Math.hypot(...s.mtq) : 0;
    this.mtqArrow.visible = mm > 1e-4;
    if (mm > 1e-4) {
      this.mtqArrow.setDirection(V3(s.mtq).normalize());
      this.mtqArrow.setLength(0.6 + 6 * mm, 0.2, 0.1);  // 0.3 A m^2 -> ~2.4 units
    }
    this.beamCone.visible = s.mode === 2 && s.gsEl > 0;
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

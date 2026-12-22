// AnantSAT-II mission simulator front end (dark only).
//
// Performance model: only the open tab renders. Heavy Plotly figures are drawn
// once per run; the moving parts (time cursor, spacecraft on the ground track)
// are cheap overlays, so animation never triggers a Plotly redraw. The 3D views
// are three.js and render at display rate.
//
// Figures follow a pgfplots/TikZ look: boxed axes with inward ticks on all four
// sides, hairline grid, serif labels, a legend under the axis and one y scale
// per figure (quantities with different units get their own figure).
import { AttitudeView, MODELS } from './attitude.js';
import { Sites, readRows } from './sites.js';
import { OrbitView } from './orbit3d.js';

// ------------------------------------------------------------------ palette
// Categorical slots (validated dark steps, fixed order): blue, orange, aqua,
// yellow, magenta, green, violet, red.
const S = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED] = S;
const GREY = '#6f6f6f', DIM = '#3d3d3d';
const INK = '#efefef', INK2 = '#a3a3a3', INK3 = '#6f6f6f', SURFACE = '#161616', PAGE = '#0b0b0b';
// Pointing modes: SUN-POINT, IMAGING, DOWNLINK, SAFE, NADIR-IDLE, DETUMBLE, TUMBLING
const MODE_COLORS = [YELLOW, GREEN, VIOLET, RED, AQUA, MAGENTA, GREY];
const SLEW_COLOR = ORANGE;
const FACE_COLORS = S;
const PANEL_COLORS = [BLUE, ORANGE, AQUA, YELLOW];
const SERIF = 'Computer Modern Serif, Latin Modern Roman, CMU Serif, STIX Two Text, Georgia, serif';
const SANS = 'system-ui, -apple-system, Segoe UI, Roboto, sans-serif';

const PHASE_NAME = ['Separation / inhibit', 'Detumbling (B-dot, MTQ only)', 'Mission'];
const MODE_TEXT = {
  0: '+Z panel side to the Sun (charging)', 1: 'imager on the target strip', 2: 'antenna on the ground station',
  3: 'Sun-pointing, payload off', 4: 'imager to nadir', 5: 'magnetorquers damp the tumble',
  6: 'free tumble, deployables and RF inhibited',
};
const R_E = 6378.1363;
const EARTH_IMG = 'https://cdn.jsdelivr.net/npm/three-globe@2.31.0/example/img/earth-blue-marble.jpg';
const AX = ['+X', '-X', '+Y', '-Y', '+Z', '-Z'];
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const SOLO = params.get('view') || (params.has('attitude') ? 'attitude' : null);
const WIN_ID = Math.random().toString(36).slice(2);
const bc = 'BroadcastChannel' in window ? new BroadcastChannel('cubesat-sim') : null;
const TAB_NAME = { setup: 'Setup', orbit: 'Orbit', ground: 'Ground track', attitude: 'Attitude', plots: 'Figures',
  fsw: 'Flight software', telemetry: 'Telemetry', report: 'Report' };

let D = null, simT = 0, playing = false, speed = 60, serverMode = false;
// Data volume KPI. Basilisk engine: the camera keeps the raw scene and the OBC compresses at
// read-out (PDR v2 s07), so imaged is raw and read-out is compressed. C++ engine: compressed at capture.
function volStat(s, stat) {
  return D.bsk
    ? stat('imaged raw / compressed / downlinked', `${fmt(s.imaged_gb, 2)} / ${fmt(s.readout_gb, 2)} / ${fmt(s.downlinked_gb, 2)} GB`)
    : stat('imaged / downlinked', `${fmt(s.imaged_gb, 3)} / ${fmt(s.downlinked_gb, 3)} GB`);
}

// ================================================================== inputs
const TORQ = ['CR0002', 'CR0003', 'CR0004'];
const ROWS = [
  { name: 'Orbit', fields: [
    ['Altitude, km', 'orbit.altitude_km'], ['Eccentricity', 'orbit.eccentricity'], ['Sun-synchronous', 'orbit.sun_synchronous', 'check'],
    ['Inclination, °', 'orbit.inclination_deg'], ['LTAN, h', 'orbit.ltan_hours'], ['Arg. of latitude, °', 'orbit.arg_latitude_deg'],
    ['Epoch (UTC)', 'simulation.start_utc', 'wide'], ['Duration, h', 'simulation.duration_hours'], ['Step, s', 'simulation.dt_s']] },
  { name: 'Solar array', fields: [
    ['+X panel, °', 'geometry.panel_angles_deg', 0], ['+Y panel, °', 'geometry.panel_angles_deg', 1],
    ['−X panel, °', 'geometry.panel_angles_deg', 2], ['−Y panel, °', 'geometry.panel_angles_deg', 3],
    ['Hinge end', 'geometry.hinge_end', 'sel', ['+Z', '-Z']], ['Cells, front', 'geometry.cells_front'],
    ['Cells, back', 'geometry.cells_back'], ['Cell efficiency', 'solar.cell_efficiency'], ['Albedo', 'solar.include_albedo', 'check']] },
  { name: 'Power', fields: [
    ['Battery, Wh', 'battery.capacity_wh'], ['Initial SoC', 'battery.initial_soc'], ['SOM, W', 'loads.som_base_w'], ['Accelerator, +W', 'loads.obc_accelerator_extra_w'],
    ['EPS MCU, W', 'loads.eps_mcu_w'], ['Imager on, W', 'loads.imager_imaging_w'], ['Imager idle, W', 'loads.imager_idle_w'],
    ['Beacon period, s', 'loads.beacon_period_s'], ['PA efficiency', 'loads.pa_efficiency'], ['Heater, W', 'loads.eclipse_heater_w']] },
  { name: 'Attitude and payload', fields: [
    ['Max rate, °/s', 'attitude.max_rate_deg_s'], ['Max accel., °/s²', 'attitude.max_accel_deg_s2'], ['Idle pointing', 'attitude.idle_mode', 'sel', ['sun', 'nadir']],
    ['Imaging', 'payload.imaging_mode', 'sel', ['targets', 'continuous']], ['Sun axis', 'attitude.sun_axis', 'sel', AX],
    ['Imager axis', 'attitude.imager_axis', 'sel', AX], ['Antenna axis', 'attitude.antenna_axis', 'sel', AX], ['Max roll, °', 'payload.max_off_nadir_deg'],
    ['Compression', 'payload.compression_ratio'], ['Initial data, GB', 'payload.initial_storage_gb']] },
  { name: 'ADCS and LEOP', fields: [
    ['Wheels', 'adcs.wheel_model', 'sel', ['CW0017', 'CW0057', 'CW0162']], ['MTQ x', 'adcs.torquer_x', 'sel', TORQ],
    ['MTQ y', 'adcs.torquer_y', 'sel', TORQ], ['MTQ z', 'adcs.torquer_z', 'sel', TORQ], ['OBC on in LEOP', 'flightplan.obc_on_during_detumble', 'check'],
    ['ω₀ x, °/s', 'flightplan.initial_omega_deg_s', 0], ['ω₀ y, °/s', 'flightplan.initial_omega_deg_s', 1], ['ω₀ z, °/s', 'flightplan.initial_omega_deg_s', 2],
    ['Detumble exit, °/s', 'flightplan.detumble_exit_deg_s'], ['Release seed', 'flightplan.release_seed'], ['Commissioning, h', 'flightplan.commissioning_hours']] },
  { name: 'Link and ground', fields: [
    ['PA RF, W', 'link.tx_power_w'], ['Coding', 'link.coding', 'sel', ['turbo_1_2', 'turbo_1_3', 'ldpc_7_8', 'conv_rs', 'uncoded']],
    ['Symbol rate, Msps', 'link.max_symbol_rate_msps'], ['Antenna gain, dBi', 'link.antenna_gain_dbi'], ['Beam width, °', 'link.antenna_hpbw_deg'],
    ['G/T, dB/K', 'link.gs_g_over_t_dbk'], ['Min. elevation, °', 'link.min_elevation_deg'], ['Rates, Mbps', 'link.rates_mbps', 'wide'],
    ['Patch release, s', 'flightplan.sband_deploy_s'], ['Priority', 'link.priority', 'sel', ['imaging', 'downlink']]] },
];

function iniGet(text, sec, key) {
  let cur = '';
  for (const raw of text.split('\n')) {
    const line = raw.replace(/#.*/, '').trim();
    if (!line) continue;
    if (line[0] === '[') { cur = line.slice(1, line.indexOf(']')).trim(); continue; }
    const eq = line.indexOf('=');
    if (eq > 0 && cur === sec && line.slice(0, eq).trim() === key) return line.slice(eq + 1).trim();
  }
  return null;
}
function iniSet(text, sec, key, val) {
  const lines = text.split('\n');
  let cur = '', secLine = -1, lastInSec = -1;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i].replace(/#.*/, '').trim();
    if (l.startsWith('[')) { cur = l.slice(1, l.indexOf(']')).trim(); if (cur === sec) { secLine = i; lastInSec = i; } continue; }
    if (cur !== sec) continue;
    if (l) lastInSec = i;
    const eq = l.indexOf('=');
    if (eq > 0 && l.slice(0, eq).trim() === key) {
      const h = lines[i].indexOf('#');
      lines[i] = `${key} = ${val}` + (h >= 0 ? '   ' + lines[i].slice(h) : '');
      return lines.join('\n');
    }
  }
  if (secLine < 0) lines.push('', `[${sec}]`, `${key} = ${val}`);
  else lines.splice(lastInSec + 1, 0, `${key} = ${val}`);
  return lines.join('\n');
}

// S-band patch options. mass: the "S-band patch antenna" line of [mass_budget]; cad: model of the Attitude tab.
const PATCH_KEY = 'S-band patch antenna';
const PATCHES = {
  flap: { name: 'Deployable flap, faces −Z like the camera', cad: 'E', axis: '-Z', gain: 6.3, hpbw: 70, deploy: 60, mass: '0.05, 0, 0.0996, -0.163, 0.060, 0.080, 0.005' },
  side: { name: 'Fixed on the +Y side', cad: 'C', axis: '+Y', gain: 6.3, hpbw: 70, deploy: 0, mass: '0.05, 0, 0.050, -0.115, 0.080, 0.005, 0.080' },
  array: { name: 'PDR array on the panel backs, faces −Z', axis: '-Z', gain: 5.0, hpbw: 17.2, deploy: 0, mass: '0.05, 0.025, 0.025, -0.168, 0.05, 0.05, 0.005' },
};
function patchOf(text) {
  const get = (s, k) => iniGet(text, s, k), num = (s, k) => +(get(s, k) ?? 0);
  return Object.keys(PATCHES).find(k => {
    const p = PATCHES[k];
    return get('attitude', 'antenna_axis') === p.axis && num('link', 'antenna_gain_dbi') === p.gain
      && num('link', 'antenna_hpbw_deg') === p.hpbw && (num('flightplan', 'sband_deploy_s') > 0) === (p.deploy > 0);
  }) || 'custom';
}
function setPatch(key) {
  const p = PATCHES[key];
  if (!p) return;
  let t = currentConfig();
  for (const [s, k, v] of [['attitude', 'antenna_axis', p.axis], ['link', 'antenna_gain_dbi', p.gain], ['link', 'antenna_hpbw_deg', p.hpbw],
    ['flightplan', 'sband_deploy_s', p.deploy], ['mass_budget', PATCH_KEY, p.mass]]) t = iniSet(t, s, k, v);
  setConfig(t);
  if (p.cad) showCad(p.cad);
}
function showCad(k) {
  localStorage.setItem('cad-model', k);
  if (views.attitude.v) { $('cad-model').value = k; views.attitude.v.setModel(k); if (D) views.attitude.notes(); }
}

let cfgText = '', cfgDefault = '', sites = null, engines = null;
// The configuration text with every form entry in it, and the form from a configuration text
function currentConfig() { cfgText = configFromInputs($('adv').value || cfgText); $('adv').value = cfgText; return cfgText; }
function setConfig(text) {
  cfgText = text; $('adv').value = text;
  inputsFromConfig(text); sites.load(text); $('patch').value = patchOf(text);
  const start = iniGet(text, 'flightplan', 'start') || 'mission';
  document.querySelectorAll('[data-flight]').forEach(b => b.classList.toggle('on', b.dataset.flight === start));
  schedulePlan();
}
const fieldEls = [];
function buildInputs() {
  const host = $('inputs');
  host.innerHTML = '';
  ROWS.forEach((row, ri) => {
    const g = document.createElement('section');
    g.className = 'group';
    g.innerHTML = `<h3>${row.name}</h3><div class="fields"></div>`;
    const box = g.lastChild;
    row.fields.forEach(([label, key, kind, opts], fi) => {
      const id = `f${ri}_${fi}`;
      const f = document.createElement('span');
      f.className = 'field' + (kind === 'wide' ? ' wide' : '') + (kind === 'check' ? ' check' : '');
      let input;
      if (kind === 'check') input = `<input type="checkbox" id="${id}">`;
      else if (kind === 'sel') input = `<select id="${id}">${opts.map(o => `<option>${o}</option>`).join('')}</select>`;
      else input = `<input type="text" id="${id}" inputmode="decimal">`;
      const [sec, k] = key.split('.');
      f.innerHTML = `<label for="${id}" title="[${sec}] ${k}">${label}</label>${input}`;
      box.appendChild(f);
      fieldEls.push({ id, key, kind, opts });
    });
    host.appendChild(g);
  });
}
function inputsFromConfig(text) {
  for (const fe of fieldEls) {
    const [sec, key] = fe.key.split('.');
    let v = iniGet(text, sec, key);
    const el = $(fe.id);
    if (typeof fe.kind === 'number') v = v == null ? '' : (v.split(',')[fe.kind] || '').trim();
    if (fe.kind === 'check') el.checked = v == null ? false : ['true', '1', 'yes', 'on'].includes(v);
    else if (fe.kind === 'sel' && v != null && !fe.opts.includes(v)) { el.add(new Option(v)); el.value = v; }
    else el.value = v ?? '';
  }
  const sso = fieldEls.find(f => f.key === 'orbit.sun_synchronous');
  const inc = fieldEls.find(f => f.key === 'orbit.inclination_deg');
  $(inc.id).disabled = $(sso.id).checked;
}
function configFromInputs(text) {
  const lists = {};
  for (const fe of fieldEls) {
    const [sec, key] = fe.key.split('.');
    const el = $(fe.id);
    if (typeof fe.kind === 'number') { (lists[fe.key] ||= [])[fe.kind] = el.value.trim(); continue; }
    if (fe.key === 'orbit.inclination_deg' && el.disabled) continue;
    const v = fe.kind === 'check' ? (el.checked ? 'true' : 'false') : el.value.trim();
    if (v !== '') text = iniSet(text, sec, key, v);
  }
  for (const [k, arr] of Object.entries(lists)) {
    const [sec, key] = k.split('.');
    text = iniSet(text, sec, key, arr.join(', '));
  }
  text = sites.write(text);
  // the C++ engine knows one station only: the first one in the list
  const gs = readRows(text, 'ground_stations').find(r => r.on);
  if (gs) for (const [k, v] of [['name', gs.name], ['lat_deg', gs.lat], ['lon_deg', gs.lon], ['alt_m', gs.x]])
    if (iniGet(text, 'ground_station', k) !== v) text = iniSet(text, 'ground_station', k, v);
  return text;
}

// ================================================================== data prep
function geo2ecef(latDeg, lonDeg) {
  const la = latDeg * Math.PI / 180, lo = lonDeg * Math.PI / 180, e2 = 6.69437999014e-3;
  const N = R_E / Math.sqrt(1 - e2 * Math.sin(la) ** 2);
  return [N * Math.cos(la) * Math.cos(lo), N * Math.cos(la) * Math.sin(lo), N * (1 - e2) * Math.sin(la)];
}
const rotZ = (v, g) => [Math.cos(g) * v[0] - Math.sin(g) * v[1], Math.sin(g) * v[0] + Math.cos(g) * v[1], v[2]];

function prep(sim) {
  const c = sim.cols, m = sim.meta, n = c.t.length;
  const d = { sim, c, m, n, dt: m.dt_out, tmax: c.t[n - 1] };
  d.hours = c.t.map(t => t / 3600);
  d.colors = c.mode.map((mo, i) => (c.slew[i] ? SLEW_COLOR : MODE_COLORS[mo] || INK));
  d.v = new Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    d.v[i] = [c.x[b] - c.x[a], c.y[b] - c.y[a], c.z[b] - c.z[a]];
  }
  d.faceKeys = m.faces.map((_, f) => `face_p_${f}`);
  d.facePmax = Math.max(...m.faces.map(f => f.cell_area)) * 1361 * 0.3 || 1;
  d.stations = (m.fsw && m.fsw.stations && m.fsw.stations.length) ? m.fsw.stations : [m.gs];
  d.stEcef = d.stations.map(s => geo2ecef(s.lat, s.lon));
  d.gsEcef = d.stEcef[0];
  d.fsw = m.fsw || null;
  d.bsk = !!(m.fsw && m.fsw.engine === 'basilisk') || 'sat_mode' in c;
  return d;
}
const stIdx = i => (D.c.gs_id ? Math.max(0, Math.min(D.stations.length - 1, D.c.gs_id[i] | 0)) : 0);

function sampleAt(fi) {
  const { c, n } = D;
  fi = Math.max(0, Math.min(n - 1, fi));
  const i0 = Math.floor(fi), i1 = Math.min(n - 1, i0 + 1), f = fi - i0;
  const L = k => c[k][i0] + (c[k][i1] - c[k][i0]) * f;
  let q0 = [c.qw[i0], c.qx[i0], c.qy[i0], c.qz[i0]], q1 = [c.qw[i1], c.qx[i1], c.qy[i1], c.qz[i1]];
  if (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < 0) q1 = q1.map(x => -x);
  let q = q0.map((x, k) => x + (q1[k] - x) * f);
  const qn = Math.hypot(...q); q = q.map(x => x / qn);
  let dg = c.gmst[i1] - c.gmst[i0];
  if (dg < -Math.PI) dg += 2 * Math.PI;
  const gmst = c.gmst[i0] + dg * f;
  const r = [L('x'), L('y'), L('z')];
  const i = f < 0.5 ? i0 : i1;
  const gsEci = rotZ(D.stEcef[stIdx(i)], gmst);
  return {
    i, fi, t: L('t'), r, v: D.v[i], q, gmst, sun: [c.sx[i], c.sy[i], c.sz[i]], sunfrac: L('sunfrac'),
    gsDir: [gsEci[0] - r[0], gsEci[1] - r[1], gsEci[2] - r[2]], gsEl: L('gs_el'), linkRate: c.link_rate[i],
    mode: c.mode[i], imager: c.imager[i], color: D.colors[i],
    faceP: D.faceKeys.map(k => c[k][i]), facePmax: D.facePmax,
    mtq: [c.mtq_x[i], c.mtq_y[i], c.mtq_z[i]],
  };
}

const utc = t => new Date((D.m.jd0 - 2440587.5) * 86400000 + t * 1000).toISOString().slice(0, 19).replace('T', ' ');
const fmt = (x, d = 1) => (x == null || !isFinite(x) ? '—' : Number(x).toFixed(d));
const tplus = t => { const s = Math.max(0, Math.round(t)); return `T+${String(Math.floor(s / 3600)).padStart(2, '0')}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };
const modeName = i => D.m.modes[D.c.mode[i]] || '?';
const modeLabel = i => (D.c.slew[i] ? 'Slewing → ' : '') + modeName(i);
const sw = (c, sq) => `<span class="sw${sq ? ' sq' : ''}" style="--c:${c}"></span>`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
const has = k => !!D && D.c[k] !== undefined;

// ------------------------------------------------------------ geometry util
function groundCircle(latDeg, lonDeg, lam, step = 4) {
  const la = latDeg * Math.PI / 180, lo = lonDeg * Math.PI / 180, pts = [];
  for (let a = 0; a <= 360; a += step) {
    const az = a * Math.PI / 180;
    const la2 = Math.asin(Math.sin(la) * Math.cos(lam) + Math.cos(la) * Math.sin(lam) * Math.cos(az));
    const lo2 = lo + Math.atan2(Math.sin(az) * Math.sin(lam) * Math.cos(la), Math.cos(lam) - Math.sin(la) * Math.sin(la2));
    pts.push([((lo2 * 180 / Math.PI + 540) % 360) - 180, la2 * 180 / Math.PI]);
  }
  return pts;
}
function subsolar(i) {
  const c = D.c, s = rotZ([c.sx[i], c.sy[i], c.sz[i]], -c.gmst[i]);
  return [Math.asin(s[2]) * 180 / Math.PI, Math.atan2(s[1], s[0]) * 180 / Math.PI];
}
// Min/max decimation: keeps spikes (passes, imaging) visible with few points.
function decimate(x, y, maxBuckets = 2500) {
  const n = x.length;
  if (n <= maxBuckets * 2) return [x, y];
  const b = Math.ceil(n / maxBuckets), X = [], Y = [];
  for (let s = 0; s < n; s += b) {
    let lo = s, hi = s;
    const e = Math.min(n, s + b);
    for (let k = s; k < e; k++) { if (y[k] < y[lo]) lo = k; if (y[k] > y[hi]) hi = k; }
    const [a, z] = lo < hi ? [lo, hi] : [hi, lo];
    X.push(x[a], x[z]); Y.push(y[a], y[z]);
  }
  return [X, Y];
}
// Runs of equal value: [[i0, i1, value], ...]
function runs(arr) {
  const out = [];
  let s = 0;
  for (let i = 1; i <= arr.length; i++) if (i === arr.length || arr[i] !== arr[s]) { out.push([s, i - 1, arr[s]]); s = i; }
  return out;
}

// ============================================================ figure theme
// pgfplots look: box axes, inward ticks on all four sides, hairline grid.
function axis(extra = {}) {
  const { title, ...rest } = extra;
  return {
    showline: true, mirror: 'allticks', linecolor: '#8c8c8c', linewidth: 1,
    ticks: 'inside', ticklen: 5, tickwidth: 1, tickcolor: '#8c8c8c',
    minor: { ticks: 'inside', ticklen: 2.5, tickcolor: '#6a6a6a', showgrid: false },
    gridcolor: '#262626', gridwidth: 1, zeroline: false, automargin: true,
    tickfont: { size: 12.5, family: SERIF, color: '#d6d6d6' },
    title: { font: { size: 13.5, family: SERIF, color: '#d6d6d6' }, standoff: 8, ...(title || {}) },
    ...rest,
  };
}
function figLayout(extra = {}) {
  return {
    paper_bgcolor: SURFACE, plot_bgcolor: SURFACE,
    font: { family: SERIF, color: '#d6d6d6', size: 12.5 },
    hoverlabel: { bgcolor: '#232323', bordercolor: '#4a4a4a', font: { family: SANS, color: INK, size: 12 } },
    legend: { orientation: 'h', x: 0, xanchor: 'left', y: -0.2, yanchor: 'top', font: { size: 12, family: SERIF, color: '#d6d6d6' },
      bgcolor: 'rgba(0,0,0,0)' },
    margin: { l: 62, r: 18, t: 18, b: 66 },
    ...extra,
  };
}
const PCFG = { responsive: true, displaylogo: false, displayModeBar: false, doubleClick: 'reset', scrollZoom: false };

// =================================================================== views
const views = {};

// ---- 3D orbit
views.orbit = {
  init() {
    this.v = new OrbitView($('orbitview'));
    ['tg-full', 'tg-sun', 'tg-eq', 'tg-follow'].forEach(id => $(id).onchange = () => this.opts());
  },
  opts() { this.v.setOptions({ full: $('tg-full').checked, sun: $('tg-sun').checked, eq: $('tg-eq').checked, follow: $('tg-follow').checked }); },
  data() { this.v.setData(D); this.opts(); },
  frame(s) {
    this.v.update(s);
    this.v.render();
    if (s.i !== this.lastI) {
      this.lastI = s.i;
      const c = D.c, i = s.i, m = D.m;
      $('orbithud').innerHTML = hudHead(i) +
        hudRow('altitude', `${fmt(c.alt[i], 1)} km`) +
        hudRow('latitude, longitude', `${fmt(c.lat[i], 2)}°, ${fmt(c.lon[i], 2)}°`) +
        hudRow('inclination, LTAN', `${fmt(m.inclination_deg, 2)}°, ${fmt(m.ltan_h, 2)} h`) +
        hudRow('period', `${fmt(m.period_s / 60, 2)} min`) +
        hudRow('β angle', `${fmt(c.beta[i], 1)}°`) +
        hudRow('illumination', c.sunfrac[i] < 0.5 ? 'eclipse' : 'sunlit') +
        (c.gs_el[i] > 0 ? hudRow(esc(D.stations[stIdx(i)].name), `el ${fmt(c.gs_el[i], 1)}°`) : '');
    }
  },
};

// ---- attitude
views.attitude = {
  init() {
    this.v = new AttitudeView($('att'));
    $('frame-btn').onclick = () => {
      const f = this.v.frame === 'lvlh' ? 'eci' : 'lvlh';
      this.v.setFrame(f);
      $('frame-btn').textContent = f === 'lvlh' ? 'Frame: LVLH' : 'Frame: inertial';
    };
    $('cam-btn').onclick = () => this.v.resetCamera();
    const sel = $('cad-model');
    sel.innerHTML = Object.entries(MODELS).map(([k, m]) => `<option value="${k}">${esc(m.name)}</option>`).join('');
    const saved = localStorage.getItem('cad-model');
    if (saved in MODELS) this.v.modelKey = saved;
    sel.value = this.v.modelKey;
    sel.onchange = () => { localStorage.setItem('cad-model', sel.value); this.v.setModel(sel.value); this.notes(); };
  },
  notes() { $('cad-notes').innerHTML = this.v.notes().map(n => `<p>${esc(n)}</p>`).join(''); },
  data() { this.v.build(D.m); this.notes(); },
  frame(s) {
    this.v.update(s);
    this.v.render();
    if (s.i !== this.lastI) { this.lastI = s.i; updateHud(s); }
  },
};
function hudHead(i) { return `<div class="hudmode">${sw(D.colors[i])}${esc(modeLabel(i))}</div>`; }
function hudRow(k, v) { return `<div class="hudrow"><span>${k}</span><b>${v}</b></div>`; }
function fswName(kind, v) {
  const f = D.fsw;
  if (!f) return '—';
  const map = { sat: f.sat_modes, obc: f.obc_states, eps: f.eps_modes, fn: f.adcs_fns, st: f.adcs_status }[kind];
  return (Array.isArray(map) ? map[v] : map[String(v)]) ?? String(v);
}
function updateHud(s) {
  const { c, m } = D, i = s.i;
  const task = c.task[i] >= 0 ? m.tasks[c.task[i]] : null;
  let what = MODE_TEXT[c.mode[i]];
  if (c.mode[i] === 1 && task) what = `imaging ${task.label}, roll ${fmt(task.roll, 1)}°`;
  if (c.mode[i] === 2) what = `downlink to ${D.stations[stIdx(i)].name}`;
  let h = hudHead(i) + `<div class="hudnote">${esc(what)}</div>`;
  if (D.bsk) {
    h += hudRow('satellite mode', esc(fswName('sat', c.sat_mode[i])))
      + hudRow('OBC / ADCS', `${esc(fswName('obc', c.obc_state[i]))} · ${esc(fswName('fn', c.adcs_fn[i]))}`);
  } else if (m.launch) h += hudRow('phase', PHASE_NAME[c.phase[i]]);
  h += hudRow('|ω|', `${fmt(c.wmag[i], 3)} °/s`)
    + hudRow('pointing error', `${fmt(c.perr[i], 2)}°` + (has('est_err') ? ` (knowledge ${fmt(c.est_err[i], 2)}°)` : ''))
    + hudRow('illumination, β', `${c.sunfrac[i] < 0.5 ? 'eclipse' : 'sunlit'}, ${fmt(c.beta[i], 1)}°`)
    + hudRow('solar / load', `${fmt(c.p_solar[i], 1)} / ${fmt(c.p_load[i], 1)} W`)
    + hudRow('battery', `${fmt(c.soc[i] * 100, 0)} %`)
    + (c.gs_el[i] > 0 ? hudRow('station elevation', `${fmt(c.gs_el[i], 1)}°, ${c.link_rate[i] > 0 ? fmt(c.link_rate[i], 1) + ' Mbps' : 'no link'}`) : '');
  $('hud').innerHTML = h;
}

// ---- groundtrack: static Plotly map + canvas overlay for everything that moves
views.ground = {
  init() {
    this.canvas = $('gtover');
    this.ctx = this.canvas.getContext('2d');
    ['tg-gscone', 'tg-term', 'tg-foot', 'tg-names'].forEach(id => $(id).onchange = () => {
      if (id === 'tg-gscone' && this.built) Plotly.restyle('gt', { visible: $(id).checked }, this.coneIdx);
      if (id === 'tg-names' && this.built) Plotly.restyle('gt', { mode: $(id).checked ? 'markers+text' : 'markers' }, [this.tgtIdx]);
      this.lastKey = null;
    });
  },
  data() {
    const { c, m } = D;
    const lon = [], lat = [], col = [];
    for (let i = 0; i < D.n; i += 2) {
      if (i > 1 && Math.abs(c.lon[i] - c.lon[i - 2]) > 180) { lon.push(null); lat.push(null); col.push(PAGE); }
      lon.push(c.lon[i]); lat.push(c.lat[i]); col.push(D.colors[i]);
    }
    const e = m.gs_mask_deg * Math.PI / 180;
    const lamGs = Math.acos(R_E / (R_E + m.altitude_km) * Math.cos(e)) - e;
    const traces = [{ type: 'scattergl', mode: 'markers', x: lon, y: lat, marker: { size: 2.6, color: col, opacity: 0.6 }, hoverinfo: 'skip' }];
    this.coneIdx = [];
    D.stations.forEach(st => {
      const gsc = groundCircle(st.lat, st.lon, lamGs, 3);
      this.coneIdx.push(traces.length);
      traces.push({ type: 'scatter', mode: 'lines', x: gsc.map(p => p[0]), y: gsc.map(p => p[1]), line: { color: VIOLET, width: 1.2, dash: 'dot' }, hoverinfo: 'skip', visible: $('tg-gscone').checked });
    });
    this.tgtIdx = traces.length;
    traces.push({ type: 'scatter', mode: $('tg-names').checked ? 'markers+text' : 'markers', x: m.targets.map(t => t.lon), y: m.targets.map(t => t.lat), text: m.targets.map(t => t.name),
      textposition: 'middle right', textfont: { size: 12, color: INK, family: SERIF }, marker: { symbol: 'diamond-open', size: 9, color: GREEN, line: { width: 1.6 } }, hovertemplate: '%{text}<extra>target</extra>' });
    traces.push({ type: 'scatter', mode: 'markers+text', x: D.stations.map(s => s.lon), y: D.stations.map(s => s.lat), text: D.stations.map(s => s.name), textposition: 'top center',
      textfont: { color: INK, size: 12.5, family: SERIF }, marker: { symbol: 'triangle-up', size: 11, color: VIOLET, line: { color: PAGE, width: 1.5 } }, hovertemplate: '%{text}<extra>ground station</extra>' });
    Plotly.react('gt', traces, figLayout({
      paper_bgcolor: PAGE, plot_bgcolor: PAGE, showlegend: false, margin: { l: 58, r: 16, t: 16, b: 48 },
      xaxis: axis({ range: [-180, 180], dtick: 30, title: { text: 'Longitude, °' }, gridcolor: 'rgba(255,255,255,.10)' }),
      yaxis: axis({ range: [-90, 90], dtick: 30, title: { text: 'Latitude, °' }, gridcolor: 'rgba(255,255,255,.10)' }),
      images: [{ source: EARTH_IMG, xref: 'x', yref: 'y', x: -180, y: 90, sizex: 360, sizey: 180, sizing: 'stretch', layer: 'below', opacity: 0.62 }],
    }), PCFG);
    this.built = true;
    this.lastKey = null;
  },
  frame(s) {
    const gd = $('gt');
    const fl = gd._fullLayout;
    if (!fl || !fl.xaxis) return;
    const xa = fl.xaxis, ya = fl.yaxis;
    const W = gd.clientWidth, H = gd.clientHeight;
    const key = `${s.i}|${xa.range}|${ya.range}|${W}x${H}`;
    if (key === this.lastKey) return;  // nothing moved
    this.lastKey = key;
    const cv = this.canvas, dpr = Math.min(2, devicePixelRatio);
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.width = W + 'px'; cv.style.height = H + 'px';
    }
    const g = this.ctx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    g.save();
    g.beginPath(); g.rect(xa._offset, ya._offset, xa._length, ya._length); g.clip();
    const X = lon => xa._offset + xa.l2p(lon), Y = lat => ya._offset + ya.l2p(lat);
    const poly = (pts, color, width, dash = []) => {
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
      pts.forEach((p, k) => {
        if (k && Math.abs(p[0] - pts[k - 1][0]) > 180) g.moveTo(X(p[0]), Y(p[1]));
        else if (k) g.lineTo(X(p[0]), Y(p[1]));
        else g.moveTo(X(p[0]), Y(p[1]));
      });
      g.stroke(); g.setLineDash([]);
    };
    const { c, m } = D, i = s.i;
    if ($('tg-term').checked) {
      const ss = subsolar(i);
      poly(groundCircle(ss[0], ss[1], Math.PI / 2, 3), YELLOW, 1.2, [6, 4]);
      g.fillStyle = YELLOW; g.strokeStyle = PAGE; g.lineWidth = 2;
      g.beginPath(); g.arc(X(ss[1]), Y(ss[0]), 6, 0, 7); g.fill(); g.stroke();
    }
    const per = Math.round(m.period_s / D.dt);
    g.lineWidth = 2.4; g.lineCap = 'round';
    for (let k = Math.max(1, i - per); k <= i; k++) {
      if (Math.abs(c.lon[k] - c.lon[k - 1]) > 180) continue;
      g.strokeStyle = D.colors[k];
      g.beginPath(); g.moveTo(X(c.lon[k - 1]), Y(c.lat[k - 1])); g.lineTo(X(c.lon[k]), Y(c.lat[k])); g.stroke();
    }
    if ($('tg-foot').checked) poly(groundCircle(c.lat[i], c.lon[i], Math.acos(R_E / (R_E + c.alt[i])), 4), 'rgba(239,239,239,.7)', 1);
    if (c.gs_el[i] > 0) { const st = D.stations[stIdx(i)]; poly([[c.lon[i], c.lat[i]], [st.lon, st.lat]], c.link_rate[i] > 0 ? VIOLET : '#4b4470', 2); }
    g.fillStyle = INK; g.strokeStyle = D.colors[i]; g.lineWidth = 3;
    g.beginPath(); g.arc(X(c.lon[i]), Y(c.lat[i]), 6, 0, 7); g.fill(); g.stroke();
    g.restore();
  },
};

// ---- figures: independent small plots, built lazily, with DOM cursors
// series: [name, column, color, dash, scale]
const PLOTS = [
  { id: 'power', title: 'Power balance', unit: 'W', on: true, s: [['Solar available', 'p_solar', YELLOW], ['Load', 'p_load', BLUE], ['of which albedo', 'p_albedo', AQUA], ['Curtailed', 'p_curtail', ORANGE, 'dash']] },
  { id: 'soc', title: 'Battery state of charge', unit: '%', on: true, s: [['SoC', 'soc', BLUE, null, 100]], range: [0, 102], limits: () => socLimits() },
  { id: 'loads', title: 'Load by subsystem (stacked)', unit: 'W', on: true, stack: [['OBC + TTC SOM', 'load_obc', BLUE], ['ADCS', 'load_adcs', ORANGE], ['PA + beacon', 'load_ttc', AQUA], ['Payload', 'load_imager', YELLOW], ['EPS + housekeeping', 'load_eps', MAGENTA], ['Heater', 'load_heater', GREEN]] },
  { id: 'point', title: 'Pointing geometry', unit: '°', on: true, s: [['Sun to Sun axis', 'sun_axis_angle', YELLOW], ['Station to antenna', 'antenna_gs_angle', VIOLET], ['Nadir to imager', 'imager_nadir_angle', GREEN], ['Sun to imager', 'sun_imager_angle', ORANGE], ['Pointing error', 'perr', INK, 'dot']] },
  { id: 'perr', title: 'Pointing and knowledge error', unit: '°', log: true, on: true, need: 'est_err', s: [['True pointing error', 'perr', BLUE], ['MEKF knowledge error', 'est_err', ORANGE]], limits: () => [{ y: D.fsw?.limits?.pointing_deg ?? 1, label: 'requirement' }] },
  { id: 'rates', title: 'Body rate', unit: '°/s', s: [['ω<sub>x</sub>', 'wx', RED], ['ω<sub>y</sub>', 'wy', GREEN], ['ω<sub>z</sub>', 'wz', BLUE], ['|ω|', 'wmag', INK, 'dot']] },
  { id: 'wref', title: 'Rate tracking error |ω_BR|', unit: '°/s', log: true, need: 'w_ref_err', s: [['|ω<sub>BR</sub>|', 'w_ref_err', BLUE]] },
  { id: 'wheelh', title: 'Wheel momentum (body axes)', unit: 'mNms', s: [['h<sub>x</sub>', 'hw_x', RED], ['h<sub>y</sub>', 'hw_y', GREEN], ['h<sub>z</sub>', 'hw_z', BLUE]], limits: () => { const h = D.m.wheel?.h_rated_mnms; return h ? [{ y: h, label: 'rated' }, { y: -h, label: '' }] : []; } },
  { id: 'rpm', title: 'Wheel speeds', unit: 'rpm', need: 'rpm_s', s: [['wheel x', 'rpm_x', RED], ['wheel y', 'rpm_y', GREEN], ['wheel z', 'rpm_z', BLUE], ['skew wheel', 'rpm_s', VIOLET]] },
  { id: 'urw', title: 'Wheel torque command', unit: 'mNm', need: 'u_rw_s', s: [['x', 'u_rw_x', RED], ['y', 'u_rw_y', GREEN], ['z', 'u_rw_z', BLUE], ['skew', 'u_rw_s', VIOLET]] },
  { id: 'actpow', title: 'Actuator power', unit: 'W', s: [['Magnetorquers', 'mtq_w', MAGENTA], ['Wheels', 'wheel_w', YELLOW]] },
  { id: 'bias', title: 'Estimated gyro bias', unit: '°/h', need: 'bias_x', s: [['b<sub>x</sub>', 'bias_x', RED], ['b<sub>y</sub>', 'bias_y', GREEN], ['b<sub>z</sub>', 'bias_z', BLUE]] },
  { id: 'dist', title: 'Disturbance torques', unit: 'µNm', log: true, need: 'tau_res', s: [['Gravity gradient', 'tau_gg', BLUE], ['Aerodynamic', 'tau_aero', ORANGE], ['Solar pressure', 'tau_srp', AQUA], ['Residual dipole', 'tau_res', MAGENTA]] },
  { id: 'faces', title: 'Solar array power by face', unit: 'W', faces: true },
  { id: 'gsel', title: 'Ground station elevation', unit: '°', s: [['Elevation', 'gs_el', VIOLET]], range: [0, 90], limits: () => [{ y: D.m.gs_mask_deg, label: 'mask' }] },
  { id: 'link', title: 'Downlink rate', unit: 'Mbps', s: [['Link rate', 'link_rate', ORANGE]] },
  { id: 'data', title: 'Data volume', unit: 'GB', s: [['Camera flash', 'camera_gb', AQUA], ['OBC storage', 'obc_gb', BLUE], ['Downlinked', 'downlinked_gb', VIOLET], ['Imaged', 'imaged_gb', GREEN]] },
  { id: 'temps', title: 'Panel temperature', unit: '°C', s: [0, 1, 2, 3].map(p => [['+X', '+Y', '−X', '−Y'][p] + ' panel', `panel_temp_${p}`, PANEL_COLORS[p]]) },
];
const YLAB = { power: 'Power, W', soc: 'State of charge, %', loads: 'Power, W', point: 'Angle, °', perr: 'Error, °', rates: 'Body rate, °/s',
  wref: '|ω<sub>BR</sub>|, °/s', wheelh: 'Momentum, mNms', rpm: 'Speed, rpm', urw: 'Torque, mNm', actpow: 'Power, W', bias: 'Bias, °/h',
  dist: 'Torque, µNm', faces: 'Power, W', gsel: 'Elevation, °', link: 'Rate, Mbps', data: 'Volume, GB', temps: 'Temperature, °C' };
function socLimits() {
  const L = D.fsw?.limits?.soc;
  if (!L) return [];
  return [{ y: L.min_img * 100, label: 'imaging' }, { y: L.min_dl * 100, label: 'downlink' }, { y: L.safe * 100, label: 'safe' }];
}
function plotSeries(p) {
  if (p.faces) return D.m.faces.map((f, k) => [f.name, `face_p_${k}`, FACE_COLORS[k % 8]]);
  return p.s || p.stack || [];
}

// Shared decorations: eclipse shading in the plot, the pointing-mode band on top.
function timeShapes(x, band = true) {
  const c = D.c, shapes = [];
  let a = null;
  for (let i = 0; i <= D.n; i++) {
    const ecl = i < D.n && c.sunfrac[i] < 0.5;
    if (ecl && a == null) a = i;
    if (!ecl && a != null) { shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: x[a], x1: x[i - 1], y0: 0, y1: 1, fillcolor: 'rgba(120,130,190,.09)', line: { width: 0 }, layer: 'below' }); a = null; }
  }
  if (band) for (const [s0, s1, col] of runs(D.colors))
    shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: x[s0], x1: x[s1] + D.dt / 3600, y0: 1.012, y1: 1.04, fillcolor: col, line: { width: 0 } });
  return shapes;
}

let figNo = 0;
views.plots = {
  init() {
    try { this.saved = JSON.parse(localStorage.getItem('anantsat-figs')); } catch (e) { this.saved = null; }
    this.cards = {};
  },
  picker() {
    const avail = PLOTS.filter(p => !p.need || has(p.need));
    $('plotpick').innerHTML = avail.map(p => `<label><input type="checkbox" data-plot="${p.id}" ${(this.saved ? this.saved.includes(p.id) : p.on) ? 'checked' : ''}>${p.title}</label>`).join('');
    $('plotpick').querySelectorAll('input').forEach(cb => cb.onchange = () => {
      this.saved = [...$('plotpick').querySelectorAll('input:checked')].map(x => x.dataset.plot);
      try { localStorage.setItem('anantsat-figs', JSON.stringify(this.saved)); } catch (e) { /* ignore */ }
      this.layout();
    });
  },
  data() { for (const k in this.cards) this.cards[k].built = false; this.picker(); this.layout(); },
  layout() {
    const on = new Set([...$('plotpick').querySelectorAll('input:checked')].map(x => x.dataset.plot));
    figNo = 0;
    for (const p of PLOTS) {
      let card = this.cards[p.id];
      if (on.has(p.id)) {
        if (!card) {
          const el = document.createElement('figure');
          el.className = 'card pcard';
          el.innerHTML = `<figcaption><span class="fn"></span><span class="ft">${esc(p.title)}</span><small>${p.unit}</small>
            <span class="acts"><button data-a="svg" title="Download as SVG (vector)">SVG</button><button data-a="png" title="Download as PNG (3×)">PNG</button><button data-a="csv" title="Download the plotted columns at full resolution">CSV</button></span></figcaption>
            <div class="plotwrap"><div class="pl"></div><div class="cursor"></div></div>`;
          card = this.cards[p.id] = { el, pl: el.querySelector('.pl'), cur: el.querySelector('.cursor'), built: false, def: p };
          el.querySelectorAll('[data-a]').forEach(b => b.onclick = () => exportFigure(card, b.dataset.a));
        }
        card.el.querySelector('.fn').textContent = `Fig. ${++figNo}`;
        card.el.style.display = '';
        $('plotgrid').appendChild(card.el);  // keeps the picker order
        if (!card.built && D) {
          try { this.build(card); } catch (e) { console.error('plot', p.id, e); }
        }
      } else if (card) card.el.style.display = 'none';
    }
    this.lastI = -1;
  },
  build(card) {
    const p = card.def, c = D.c, x = D.hours;
    const tr = [];
    const line = (name, key, color, dash, scale) => {
      if (!c[key]) return;
      let y = scale ? c[key].map(v => v * scale) : c[key];
      if (p.log) y = y.map(v => (v > 0 ? v : null));
      const [X, Y] = decimate(x, y);
      tr.push({ type: 'scattergl', mode: 'lines', x: X, y: Y, name, line: { color, width: 1.6, dash: dash || 'solid' },
        hovertemplate: `${name}: %{y:.4~g} ${p.unit}<extra></extra>` });
    };
    if (p.stack) {
      const acc = new Float64Array(D.n);
      p.stack.forEach(([name, key, color], j) => {
        for (let i = 0; i < D.n; i++) acc[i] += c[key][i];
        const [X, Y] = decimate(x, Array.from(acc), 2000);
        tr.push({ type: 'scatter', mode: 'lines', x: X, y: Y, name, fill: j ? 'tonexty' : 'tozeroy', line: { color: SURFACE, width: 1 },
          fillcolor: color + 'd0', hovertemplate: `up to ${name}: %{y:.2f} W<extra></extra>` });
      });
    } else plotSeries(p).forEach(a => line(...a));
    const shapes = timeShapes(x), annotations = [];
    (p.limits ? p.limits() : []).forEach(L => {
      shapes.push({ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: L.y, y1: L.y, line: { color: INK3, width: 1, dash: 'dash' } });
      if (L.label) annotations.push({ xref: 'paper', x: 0.995, xanchor: 'right', y: p.log ? Math.log10(L.y) : L.y, yanchor: 'bottom', text: L.label, showarrow: false, font: { size: 11.5, color: INK2, family: SERIF } });
    });
    const one = tr.length < 2;
    const layout = figLayout({
      hovermode: 'x unified', showlegend: !one, shapes, annotations, legend: { ...figLayout().legend, traceorder: 'normal' },
      margin: { l: 62, r: 18, t: 18, b: one ? 46 : 70 },
      xaxis: axis({ title: { text: 'Time since epoch, h' }, showspikes: true, spikemode: 'across', spikecolor: '#777', spikethickness: 1, spikedash: 'solid', spikesnap: 'cursor' }),
      yaxis: axis({ title: { text: YLAB[p.id] || p.unit }, ...(p.range ? { range: p.range } : {}), ...(p.log ? { type: 'log', exponentformat: 'power', dtick: 1 } : {}) }),
    });
    Plotly.newPlot(card.pl, tr, layout, PCFG).catch(e => console.error('plot', p.id, e)).then(() => {
      card.pl.on('plotly_click', ev => { if (ev.points && ev.points[0]) seek(ev.points[0].x * 3600); });
      card.built = true;
      this.lastI = -1;
    });
  },
  frame(s) {
    if (s.i === this.lastI) return;
    this.lastI = s.i;
    for (const k in this.cards) {
      const card = this.cards[k];
      if (card.built && card.el.style.display !== 'none') placeCursor(card.pl, card.cur, D.hours[s.i]);
    }
  },
};
function placeCursor(pl, cur, h) {
  const fl = pl._fullLayout;
  if (!fl || !fl.xaxis) return;
  const xa = fl.xaxis, ya = fl.yaxis;
  const px = xa._offset + xa.l2p(h);
  const vis = px >= xa._offset && px <= xa._offset + xa._length;
  cur.style.display = vis ? '' : 'none';
  cur.style.transform = `translateX(${px}px)`;
  cur.style.top = ya._offset + 'px';
  cur.style.height = ya._length + 'px';
}

// ---- flight software: OBC/EPS/ADCS state lanes, reader bits, tables
const LANE_COLORS = {
  sat: { 0: DIM, 1: GREY, 2: ORANGE, 3: MAGENTA, 4: BLUE, 5: YELLOW, 6: GREEN, 7: VIOLET, 8: RED, 9: '#a33b3c' },
  eps: [GREY, ORANGE, MAGENTA, BLUE, RED, '#a33b3c'],
  obc: [DIM, AQUA, BLUE, YELLOW, GREEN, VIOLET, RED],
  fn: { '-1': DIM, 0: GREY, 1: MAGENTA, 2: ORANGE, 3: YELLOW, 4: GREEN, 5: VIOLET, 6: AQUA, 7: RED },
  st: [DIM, GREY, BLUE, GREEN, RED, ORANGE],
  guid: [ORANGE, BLUE],
};
function lum(hex) {
  const v = parseInt(hex.slice(1), 16), r = (v >> 16) / 255, g = ((v >> 8) & 255) / 255, b = (v & 255) / 255;
  const f = u => (u <= 0.03928 ? u / 12.92 : ((u + 0.055) / 1.055) ** 2.4);
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
}
views.fsw = {
  init() {},
  data() {
    const host = $('fswpage');
    this.cards = [];
    if (!D.fsw) {
      host.innerHTML = `<figure class="card"><div class="note">This run comes from the C++ engine, which has no flight-software model.
        Run the Basilisk engine (<span class="mono">python basilisk/run.py</span>) to see the OBC state machine, the EPS and ADCS functions and the capture checks.</div></figure>`;
      return;
    }
    const f = D.fsw, s = D.m.summary;
    const caps = f.captures || [];
    const capOk = caps.filter(k => k.band_ok && k.blur_ok && k.pointing_ok).length;
    const stat = (k, v) => `<div class="stat"><span>${k}</span><b>${v}</b></div>`;
    const acts = '<span class="acts"><button data-a="svg" title="Download as SVG (vector)">SVG</button><button data-a="png" title="Download as PNG (3×)">PNG</button></span>';
    host.innerHTML = `
      <div class="kpis">
        ${stat('OBC transitions', f.transitions.length)}
        ${stat('captures meeting all limits', `${capOk} of ${caps.length}`)}
        ${volStat(s, stat)}
        ${stat('knowledge error, median / 95 %', `${fmt(s.est_err_median_deg, 2)}° / ${fmt(s.est_err_p95_deg, 2)}°`)}
        ${stat('peak wheel momentum', `${fmt(s.hw_max_mnms, 2)} mNms (${fmt(s.hw_max_mnms / (f.hardware?.h_rated_mnms || 1) * 100, 0)} %)`)}
        ${s.t_det_end > 0 ? stat('detumble', `T+${fmt(s.t_det_start / 60, 1)} → T+${fmt(s.t_det_end / 60, 1)} min`) : stat('battery minimum', `${fmt(s.soc_min * 100, 1)} %`)}
      </div>
      <div class="fswgrid">
        <figure class="card span2" data-fig="lanes"><figcaption><span class="fn">Fig. A</span>State timeline<small>satellite mode, EPS, OBC parent, ADCS function and status, guidance source, pointing</small>${acts}</figcaption>
          <div class="lanes"><div class="pl" id="fswlanes"></div><div class="cursor"></div></div></figure>
        <figure class="card span2" data-fig="bits"><figcaption><span class="fn">Fig. B</span>Reader signals seen by the OBC parent<small>one row per bit of the input mask, coloured by the reader that owns it</small>${acts}</figcaption>
          <div class="bits"><div class="pl" id="fswbits"></div><div class="cursor"></div></div></figure>
        <figure class="card span2"><figcaption>Image captures<small>PDR limits: pointing ≤ ${fmt(f.limits.pointing_deg, 2)}°, banding Δω ≤ ${fmt(f.limits.band_mdeg_s, 1)} mdeg/s over ${fmt(f.limits.band_window_s, 2)} s, blur Δω ≤ ${fmt(f.limits.blur_mdeg_s, 0)} mdeg/s</small></figcaption>
          <div class="scroll" id="fswcaps"></div></figure>
        <figure class="card"><figcaption>OBC transitions<small>click a row to jump</small></figcaption><div class="scroll" id="fswtrans"></div></figure>
        <figure class="card"><figcaption>Parent state table<small>first matching row wins; rows used in this run are bright</small></figcaption><div class="scroll" id="fswtable"></div></figure>
        <figure class="card"><figcaption>Readers and the bits they own</figcaption><div class="scroll" id="fswreaders"></div></figure>
        <figure class="card"><figcaption>Injected faults and ground commands</figcaption><div class="scroll" id="fswfaults"></div></figure>
      </div>`;
    host.querySelectorAll('figure[data-fig]').forEach(fig => {
      const pl = fig.querySelector('.pl');
      this.cards.push({ pl, cur: fig.querySelector('.cursor') });
      fig.querySelectorAll('[data-a]').forEach(b => b.onclick = () => exportPlot(pl, `anantsat_fsw_${fig.dataset.fig}`, b.dataset.a));
    });
    this.lanes(); this.bits(); this.tables();
    this.lastI = -1;
  },
  lanes() {
    const c = D.c, x = D.hours, h = D.dt / 3600;
    const lanes = [
      ['Satellite mode', 'sat_mode', 'sat'], ['EPS', 'eps_mode', 'eps'], ['OBC parent', 'obc_state', 'obc'],
      ['ADCS function', 'adcs_fn', 'fn'], ['ADCS status', 'adcs_status', 'st'], ['Guidance source', 'guid_src', 'guid'], ['Pointing', null, 'mode'],
    ].filter(l => !l[1] || c[l[1]]);
    const span = x[D.n - 1] - x[0] || 1;
    const groups = {}, annotations = [];
    lanes.forEach(([lane, key, kind]) => {
      const vals = key ? c[key] : D.colors;
      for (const [a, b, v] of runs(vals)) {
        let name, color;
        if (kind === 'mode') { color = v; name = c.slew[a] ? 'slewing' : modeName(a).toLowerCase(); }
        else if (kind === 'guid') { name = v ? 'track (MEKF)' : 'Sun-safe (FSS / CSS)'; color = LANE_COLORS.guid[v] || GREY; }
        else { name = fswName(kind, v); const L = LANE_COLORS[kind]; color = (Array.isArray(L) ? L[v] : L[String(v)]) || GREY; }
        const g = groups[lane + '|' + name] ||= { lane, name, color, x: [], base: [], cd: [] };
        g.base.push(x[a]); g.x.push(x[b] - x[a] + h); g.cd.push([utc(c.t[a]), fmt((x[b] - x[a] + h) * 60, 1)]);
        if ((x[b] - x[a]) / span > 0.07) annotations.push({ x: x[a] + (x[b] - x[a] + h) / 2, y: lane, text: esc(name), showarrow: false,
          font: { size: 11.5, family: SERIF, color: lum(color) > 0.3 ? '#0b0b0b' : '#ffffff' } });
      }
    });
    const traces = Object.values(groups).map(g => ({
      type: 'bar', orientation: 'h', y: g.x.map(() => g.lane), x: g.x, base: g.base, width: 0.66, name: g.name,
      marker: { color: g.color, line: { color: SURFACE, width: 1 } }, showlegend: false, customdata: g.cd,
      hovertemplate: `<b>${esc(g.lane)}</b>: ${esc(g.name)}<br>from %{customdata[0]} UTC for %{customdata[1]} min<extra></extra>`,
    }));
    Plotly.newPlot('fswlanes', traces, figLayout({
      barmode: 'overlay', showlegend: false, annotations, hovermode: 'closest',
      margin: { l: 118, r: 18, t: 12, b: 46 },
      xaxis: axis({ title: { text: 'Time since epoch, h' }, range: [x[0], x[D.n - 1] + h] }),
      yaxis: axis({ type: 'category', categoryorder: 'array', categoryarray: lanes.map(l => l[0]).reverse(), showgrid: false, minor: { ticks: '' }, ticks: '' }),
      shapes: timeShapes(x, false),
    }), PCFG).then(() => { $('fswlanes').on('plotly_click', ev => ev.points?.[0] && seek(ev.points[0].base * 3600)); });
  },
  bits() {
    const c = D.c, f = D.fsw;
    const bits = [...f.bits].sort((a, b) => a.owner.localeCompare(b.owner) || a.bit - b.bit);
    const nb = Math.min(D.n, 1500), step = D.n / nb;
    const xs = [], z = bits.map(() => []);
    for (let k = 0; k < nb; k++) {
      const a = Math.floor(k * step), b = Math.max(a + 1, Math.floor((k + 1) * step));
      xs.push(D.hours[a]);
      let or = 0;
      for (let i = a; i < b && i < D.n; i++) or |= c.inputs[i];
      bits.forEach((bt, r) => z[r].push((or >>> bt.bit) & 1));
    }
    const ylab = bits.map(b => b.name);
    const owners = [...new Set(bits.map(b => b.owner))];
    const ownerColor = o => S[owners.indexOf(o) % 8];
    // one colour per owning reader, so the rows group visibly by reader
    const zc = z.map((row, r) => row.map(v => (v ? owners.indexOf(bits[r].owner) + 1 : 0)));
    const nO = owners.length, scale = [];
    for (let k = 0; k <= nO; k++) {
      const col = k ? ownerColor(owners[k - 1]) : '#1f1f1f';
      scale.push([k / (nO + 1), col], [(k + 1) / (nO + 1), col]);
    }
    Plotly.newPlot('fswbits', [{
      type: 'heatmap', x: xs, y: ylab, z: zc.map(r => r.map(v => (v + 0.5) / (nO + 1) * nO)), zmin: 0, zmax: nO, colorscale: scale, showscale: false, xgap: 0, ygap: 2,
      customdata: z.map((row, r) => row.map(v => [bits[r].owner, bits[r].desc, v ? 'set' : 'clear'])),
      hovertemplate: '<b>%{y}</b> (%{customdata[0]}): %{customdata[2]}<br>%{customdata[1]}<br>t = %{x:.3f} h<extra></extra>',
    }], figLayout({
      showlegend: false, margin: { l: 118, r: 120, t: 12, b: 46 }, hovermode: 'closest',
      xaxis: axis({ title: { text: 'Time since epoch, h' }, range: [D.hours[0], D.hours[D.n - 1] + D.dt / 3600] }),
      yaxis: axis({ type: 'category', autorange: 'reversed', showgrid: false, ticks: '', minor: { ticks: '' }, tickfont: { family: 'ui-monospace, Menlo, monospace', size: 11, color: '#d6d6d6' } }),
      annotations: owners.map(o => {
        const rows = bits.map((b, r) => (b.owner === o ? r : -1)).filter(r => r >= 0);
        return { xref: 'paper', x: 1.01, xanchor: 'left', yref: 'y', y: ylab[rows[Math.floor((rows.length - 1) / 2)]],
          text: `<span style="color:${ownerColor(o)}">■</span> ${esc(o)}`, showarrow: false, font: { size: 12, family: SERIF, color: '#d6d6d6' } };
      }),
    }), PCFG).then(() => { $('fswbits').on('plotly_click', ev => ev.points?.[0] && seek(ev.points[0].x * 3600)); });
  },
  tables() {
    const f = D.fsw, R2D = 180 / Math.PI;
    const okc = b => `<span class="${b ? 'ok' : 'bad'}">${b ? 'pass' : 'fail'}</span>`;
    const caps = f.captures || [];
    $('fswcaps').innerHTML = caps.length ? `<table><tr><th>Target</th><th>Start (UTC)</th><th class="num">Duration</th><th class="num">Max true error</th><th class="num">Mean true error</th><th class="num">Max knowledge error</th><th class="num">Δω band</th><th class="num">Δω capture</th><th>Pointing</th><th>Banding</th><th>Blur</th><th>End</th></tr>` +
      caps.map(k => `<tr data-t="${k.t0}"><td>${esc(k.target)}</td><td>${utc(k.t0)}</td><td class="num">${fmt(k.t1 - k.t0, 0)} s</td>
        <td class="num">${fmt(k.perr_max_deg, 3)}°</td><td class="num">${fmt(k.perr_mean_deg, 3)}°</td><td class="num">${fmt(k.est_err_max_deg, 3)}°</td>
        <td class="num">${fmt(k.dw_band * R2D * 1e3, 2)} mdeg/s</td><td class="num">${fmt(k.dw_capture * R2D * 1e3, 2)} mdeg/s</td>
        <td>${okc(k.pointing_ok)}</td><td>${okc(k.band_ok)}</td><td>${okc(k.blur_ok)}</td><td>${esc(k.result)}</td></tr>`).join('') + '</table>'
      : '<div class="note">No capture in this run.</div>';
    const bitNames = mask => f.bits.filter(b => (mask >>> b.bit) & 1).map(b => b.name).join(', ');
    $('fswtrans').innerHTML = `<table><tr><th>Mission time</th><th>From</th><th></th><th>To</th><th class="num">Row</th><th>Reason</th></tr>` +
      f.transitions.map(([t, a, b, row, why, mask]) => `<tr data-t="${t}" title="${utc(t)} UTC; inputs set: ${esc(bitNames(mask))}"><td>${tplus(t)}</td>
        <td>${esc(a)}</td><td>→</td><td>${esc(b)}</td><td class="num">${row}</td><td class="wrap">${esc(why)}</td></tr>`).join('') + '</table>';
    $('fswtable').innerHTML = `<table><tr><th class="num">#</th><th>In state</th><th>If</th><th>Go to</th><th>Why</th><th class="num">Used</th></tr>` +
      f.table.map(r => `<tr class="${r.hits ? 'hit' : 'cold'}"><td class="num">${r.row}</td><td>${esc(r.state)}</td><td class="mono wrap">${esc(r.cond)}</td>
        <td>${esc(r.next)}</td><td class="wrap">${esc(r.why)}</td><td class="num">${r.hits || ''}</td></tr>`).join('') + '</table>';
    $('fswreaders').innerHTML = `<table><tr><th>Reader</th><th class="num">Bit</th><th>Signal</th><th>Meaning</th></tr>` +
      [...f.bits].sort((a, b) => a.owner.localeCompare(b.owner) || a.bit - b.bit).map(b => `<tr><td>${esc(b.owner)}</td><td class="num">${b.bit}</td><td class="mono">${esc(b.name)}</td><td class="wrap">${esc(b.desc)}</td></tr>`).join('') + '</table>';
    const rows = [...(f.faults || []).map(x => [x.t, 'fault', `${x.kind}${x.arg != null ? ' ' + x.arg : ''}${x.dur ? ` for ${x.dur} s` : ''}`, x.label]),
      ...(f.uplinks || []).map(u => [u[0], 'uplink', u.slice(1).join(' '), ''])].sort((a, b) => a[0] - b[0]);
    $('fswfaults').innerHTML = rows.length ? `<table><tr><th>UTC</th><th>Kind</th><th>What</th><th>Label</th></tr>` +
      rows.map(r => `<tr data-t="${r[0]}"><td>${utc(r[0])}</td><td>${r[1]}</td><td>${esc(r[2])}</td><td>${esc(r[3])}</td></tr>`).join('') + '</table>'
      : '<div class="note">None in this run. Add them under <span class="mono">[faults]</span> and <span class="mono">[ground_commands]</span> in sim.cfg, or pass <span class="mono">--fault</span> / <span class="mono">--command</span> to run.py.</div>';
    $('fswpage').querySelectorAll('tr[data-t]').forEach(tr => tr.onclick = () => seek(Math.max(0, +tr.dataset.t - 60)));
  },
  frame(s) {
    if (!this.cards || s.i === this.lastI) return;
    this.lastI = s.i;
    this.cards.forEach(k => placeCursor(k.pl, k.cur, D.hours[s.i]));
  },
};

// ---- telemetry (text, 4 Hz)
function kv(k, v) { return `<div class="kv"><span>${k}</span><b>${v}</b></div>`; }
const grp = (title, body) => `<div class="group"><h3>${title}</h3>${body}</div>`;
views.telemetry = {
  init() {},
  data() { this.lastI = -1; },
  frame(s, now) {
    if (s.i === this.lastI || now - (this.lastT || 0) < 250) return;
    this.lastI = s.i; this.lastT = now;
    const { c, m } = D, i = s.i;
    let h = '';
    h += grp('Time and mode', kv('UTC', utc(c.t[i])) + kv('mission time', tplus(c.t[i]))
      + kv('pointing', `${sw(D.colors[i])}${esc(modeLabel(i))}`) + kv('pointing error', `${fmt(c.perr[i], 2)}°`)
      + (D.bsk ? kv('satellite mode', esc(fswName('sat', c.sat_mode[i]))) + kv('EPS', esc(fswName('eps', c.eps_mode[i])))
        + kv('OBC parent', esc(fswName('obc', c.obc_state[i]))) + kv('ADCS function / status', `${esc(fswName('fn', c.adcs_fn[i]))} / ${esc(fswName('st', c.adcs_status[i]))}`)
        : (m.launch ? kv('flight phase', PHASE_NAME[c.phase[i]]) : '')));
    h += grp('Orbit', kv('altitude', `${fmt(c.alt[i], 2)} km`) + kv('latitude, longitude', `${fmt(c.lat[i], 2)}°, ${fmt(c.lon[i], 2)}°`)
      + kv('β angle', `${fmt(c.beta[i], 2)}°`) + kv('illumination', c.sunfrac[i] >= 0.999 ? 'sunlit' : c.sunfrac[i] <= 0.001 ? 'eclipse' : `penumbra ${fmt(c.sunfrac[i] * 100, 0)} %`)
      + kv('Sun elevation at nadir', `${fmt(c.sun_el_nadir[i], 1)}°`));
    h += grp('Power', kv('solar available', `${fmt(c.p_solar[i], 2)} W`) + kv('of which albedo', `${fmt(c.p_albedo[i], 2)} W`)
      + kv('load', `${fmt(c.p_load[i], 2)} W`) + kv('net', `${fmt(c.p_net[i], 2)} W`) + kv('curtailed', `${fmt(c.p_curtail[i], 2)} W`)
      + kv('battery', `${fmt(c.soc[i] * 100, 1)} % (${fmt(c.battery_wh[i], 1)} Wh)`) + `<div class="bar"><i style="width:${c.soc[i] * 100}%"></i></div>`);
    h += grp('Loads, W', kv('OBC + TTC SOM (ADRV9364-Z7020)', fmt(c.load_obc[i], 2)) + kv('ADCS', fmt(c.load_adcs[i], 3))
      + kv('S-band PA + UHF beacon', fmt(c.load_ttc[i], 2)) + kv('payload', fmt(c.load_imager[i], 2))
      + kv('EPS + housekeeping', fmt(c.load_eps[i], 2)) + kv('heater', fmt(c.load_heater[i], 2)));
    let sa = '';
    m.faces.forEach((f, k) => { sa += kv(esc(f.name.replace(' panel', '')), `${fmt(c[`face_inc_${k}`][i], 0)}° · ${fmt(c[`face_lit_${k}`][i] * 100, 0)} % · ${fmt(c[`face_p_${k}`][i], 2)} W`); });
    sa += kv('panel temperatures', [0, 1, 2, 3].map(p => fmt(c[`panel_temp_${p}`][i], 0)).join(' / ') + ' °C');
    h += grp('Solar array <small style="font:11.5px var(--sans);color:var(--ink-3)">incidence · lit · power</small>', sa);
    h += grp('ADCS', kv('body rate', `${fmt(c.wx[i], 3)}, ${fmt(c.wy[i], 3)}, ${fmt(c.wz[i], 3)} °/s`) + kv('|ω|', `${fmt(c.wmag[i], 3)} °/s`)
      + (has('est_err') ? kv('knowledge error (MEKF)', `${fmt(c.est_err[i], 3)}°`) + kv('gyro bias estimate', `${fmt(c.bias_x[i], 1)}, ${fmt(c.bias_y[i], 1)}, ${fmt(c.bias_z[i], 1)} °/h`) : '')
      + kv('|B|', `${fmt(c.bmag[i], 1)} µT`) + kv('MTQ dipole', `${fmt(c.mtq_x[i], 3)}, ${fmt(c.mtq_y[i], 3)}, ${fmt(c.mtq_z[i], 3)} A m²`)
      + kv('MTQ power', `${fmt(c.mtq_w[i], 3)} W`) + kv('wheel speeds', `${fmt(c.rpm_x[i], 0)}, ${fmt(c.rpm_y[i], 0)}, ${fmt(c.rpm_z[i], 0)}${has('rpm_s') ? ', ' + fmt(c.rpm_s[i], 0) : ''} rpm`)
      + kv('wheel |h| / rated', `${fmt(Math.max(Math.abs(c.hw_x[i]), Math.abs(c.hw_y[i]), Math.abs(c.hw_z[i])), 2)} / ${fmt(m.wheel?.h_rated_mnms, 2)} mNms`)
      + kv('wheel power', `${fmt(c.wheel_w[i], 2)} W`) + kv('τ gravity gradient / aero', `${fmt(c.tau_gg[i], 3)} / ${fmt(c.tau_aero[i], 3)} µNm`)
      + (has('tau_res') ? kv('τ residual dipole / SRP', `${fmt(c.tau_res[i], 3)} / ${fmt(c.tau_srp[i], 4)} µNm`) : '')
      + kv('Sun to Sun axis', `${fmt(c.sun_axis_angle[i], 1)}°`) + kv('station to antenna', `${fmt(c.antenna_gs_angle[i], 1)}°`) + kv('nadir to imager', `${fmt(c.imager_nadir_angle[i], 1)}°`));
    h += grp(`Link: ${esc(D.stations[stIdx(i)].name)}`, kv('elevation / azimuth', `${fmt(c.gs_el[i], 1)}° / ${fmt(c.gs_az[i], 0)}°`) + kv('range', `${fmt(c.gs_range[i], 0)} km`)
      + kv('C/N₀', c.cn0[i] > -90 ? `${fmt(c.cn0[i], 1)} dBHz` : '—') + kv('rate / margin', c.link_rate[i] > 0 ? `${fmt(c.link_rate[i], 2)} Mbps / ${fmt(c.link_margin[i], 1)} dB` : '—'));
    h += grp('Data', kv('camera flash', `${fmt(c.camera_gb[i], 3)} GB`) + kv('OBC storage', `${fmt(c.obc_gb[i], 3)} GB`) + kv('downlinked', `${fmt(c.downlinked_gb[i], 3)} GB`)
      + kv(D.bsk ? 'imaged (raw)' : 'imaged', `${fmt(c.imaged_gb[i], 3)} GB`) + kv('imager', ['off', 'warm-up / idle', 'imaging', 'readout to OBC'][c.imager[i]]));
    $('telemetry').innerHTML = h;
  },
};

// ---- report (static per run)
views.report = {
  init() {},
  data() {
    const { m } = D;
    $('tasks').innerHTML = `<table><tr><th>Type</th><th>Target</th><th>Start (UTC)</th><th class="num">Window</th><th class="num">Geometry</th><th>Status</th><th class="num">Data</th><th>Note</th></tr>` +
      m.tasks.map(t => {
        const st = t.status === 'done' ? '<span class="ok">done</span>' : `<span class="bad">${esc(t.status)}</span>`;
        const extra = t.type === 'imaging' ? `roll ${fmt(t.roll, 1)}°` : `max el ${fmt(t.max_el, 1)}°`;
        return `<tr data-t="${t.t0}"><td><span class="pill">${sw(t.type === 'imaging' ? GREEN : VIOLET, true)}${t.type}</span></td><td>${esc(t.label)}</td><td>${utc(t.t0)}</td><td class="num">${(t.t1 - t.t0 + 1) | 0} s</td><td class="num">${extra}</td><td>${st}</td><td class="num">${fmt(t.gb, 3)} GB</td><td class="wrap">${esc(t.reason || '')}</td></tr>`;
      }).join('') + '</table>';
    const keep = new Set(['DEPLOY', 'ADCS', 'TTC', 'WHEEL', 'SAFE', 'SKIP', 'TASK', 'AOS', 'LOS', 'IMG']);
    $('events').innerHTML = `<table><tr><th>UTC</th><th>Kind</th><th>Event</th></tr>` +
      m.events.filter(e => D.bsk || keep.has(e[1])).map(e => `<tr data-t="${e[0]}"><td>${utc(e[0])}</td><td class="mono">${esc(e[1])}</td><td class="wrap">${esc(e[2])}</td></tr>`).join('') + '</table>';
    document.querySelectorAll('#tab-report tr[data-t]').forEach(tr => tr.onclick = () => seek(Math.max(0, +tr.dataset.t - 60)));
    $('console').textContent = D.sim.console || D.m.console || '';
  },
  frame() {},
};

// ---- setup tab: summary cards
function buildSummary() {
  const s = D.m.summary, m = D.m;
  const stat = (k, v) => `<div class="stat"><span>${k}</span><b>${v}</b></div>`;
  $('summary').innerHTML = [
    stat('run', `${fmt(m.duration_s / 3600, 1)} h from ${m.epoch_utc.replace('T', ' ').slice(0, 16)}`),
    stat('orbit', `${fmt(m.altitude_km, 0)} km, i ${fmt(m.inclination_deg, 2)}°, LTAN ${fmt(m.ltan_h, 2)} h`),
    stat('mass', `${fmt(s.mass_kg, 3)} kg`),
    stat('array available / used', `${fmt(s.avg_avail_w, 2)} / ${fmt(s.avg_gen_w, 2)} W`),
    stat('mean load', `${fmt(s.avg_load_w, 2)} W`),
    stat('battery minimum', `${fmt(s.soc_min * 100, 1)} %`),
    stat('eclipse', `${fmt(s.eclipse_frac * 100, 1)} % of the run`),
    volStat(s, stat),
    ...(s.t_det_end > 0 || m.launch ? [stat('detumble', s.t_det_end > 0 ? `T+${fmt(s.t_det_start / 60, 1)} → T+${fmt(s.t_det_end / 60, 1)} min` : 'not complete')] : []),
    stat('peak wheel momentum', `${fmt(s.hw_max_mnms, 2)} / ${fmt(m.wheel?.h_rated_mnms, 2)} mNms`),
    ...(s.est_err_median_deg != null && isFinite(s.est_err_median_deg) ? [stat('knowledge error, median / 95 %', `${fmt(s.est_err_median_deg, 2)}° / ${fmt(s.est_err_p95_deg, 2)}°`)] : []),
    stat('engine time', `${fmt(m.wall_s, 1)} s`),
  ].join('');
}

// ================================================================ tabs
let active = null, dataGen = 0;
function showTab(name) {
  if (!TAB_NAME[name]) name = 'orbit';
  active = name;
  document.querySelectorAll('#tabs [data-tab]').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === name));
  document.querySelectorAll('main .tab').forEach(s => s.classList.toggle('active', s.id === 'tab-' + name));
  const v = views[name];
  if (v) {
    if (!v.inited) { v.init(); v.inited = true; }
    if (D && v.dataGen !== dataGen) { v.data(); v.dataGen = dataGen; }
    v.lastI = -1; v.lastKey = null;
    requestAnimationFrame(() => {
      document.querySelectorAll(`#tab-${name} .js-plotly-plot`).forEach(el => Plotly.Plots.resize(el));
      v.lastI = -1; v.lastKey = null;
    });
  }
  if (!SOLO) { try { history.replaceState(null, '', '#' + name); } catch (e) { /* ignore */ } }
}

// =============================================================== engine
function load(sim, consoleText) {
  if (consoleText) sim.console = consoleText;
  window.__SIM = sim;
  D = prep(sim);
  dataGen++;
  simT = Math.min(simT, D.tmax);
  buildLegend();
  drawStrip();
  const m = D.m;
  $('runline').textContent = `${D.bsk ? 'Basilisk' : 'C++'} engine · ${m.launch ? 'LEOP' : 'mission'} · ${m.epoch_utc.replace('T', ' ').slice(0, 16)} UTC · ${fmt(m.duration_s / 3600, 1)} h · ${fmt(m.altitude_km, 0)} km`;
  if (!SOLO) buildSummary();
  const v = views[active];
  if (v && v.inited) { v.data(); v.dataGen = dataGen; v.lastI = -1; v.lastKey = null; }
  if (!SOLO) bc?.postMessage({ type: 'sim', src: WIN_ID });
  lastUi = 0;
}
function buildLegend() {
  const items = D.m.modes.map((n, k) => [n.toLowerCase(), MODE_COLORS[k]]).concat([['slewing', SLEW_COLOR]]);
  $('legend').innerHTML = '<span style="color:var(--ink-3)">pointing</span>' + items.map(([t, c]) => `<span>${sw(c)}${t}</span>`).join('')
    + `<span>${sw('rgba(120,130,190,.45)', true)}eclipse (figures)</span>`;
}
function drawStrip() {
  const cv = $('modestrip');
  if (!D || !cv) return;
  const W = cv.clientWidth || 600, dpr = Math.min(2, devicePixelRatio);
  cv.width = Math.round(W * dpr); cv.height = Math.round(5 * dpr);
  const g = cv.getContext('2d');
  for (const [a, b, col] of runs(D.colors)) { g.fillStyle = col; g.fillRect(a / D.n * cv.width, 0, Math.max(1, (b - a + 1) / D.n * cv.width), cv.height); }
}
function setStatus(msg, err = false) { $('status').textContent = msg; $('status').className = err ? 'err' : ''; }
let toastT = 0;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('on'), 2600); }

// ---- pass planner: windows for the sites and stations, a moment after the last edit (Basilisk server only)
let planT = 0, planSeq = 0;
function schedulePlan() {
  clearTimeout(planT);
  if (!engines) {
    if (serverMode && readRows(cfgText, 'ground_stations').filter(r => r.on).length > 1) sites.setPlan(null, 'The C++ engine uses the first station only');
    return;
  }
  const bad = sites.problem();
  $('run').disabled = !!bad;
  if (bad) { planSeq++; sites.setPlan(null, bad); return; }
  sites.setPlan(null, 'Finding passes…');
  planT = setTimeout(async () => {
    const seq = ++planSeq;
    try {
      const j = await post('api/plan', currentConfig());
      if (seq !== planSeq) return;
      const n = k => j.tasks.filter(t => t.type === k).length;
      sites.setPlan(j, `${n('imaging')} imaging windows and ${n('downlink')} downlink windows in ${fmt(j.hours, 0)} h`);
    } catch (e) { if (seq === planSeq) sites.setPlan(null, 'Plan: ' + e.message); }
  }, 700);
}
async function post(url, body = '') {
  const r = await fetch(url, { method: 'POST', body }), j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// ---- runs on the Basilisk server: start, progress, open
let myRun = null, runsT = 0;
async function startRun() {
  const text = currentConfig(), on = k => readRows(text, k).filter(r => r.on).length;
  $('run').disabled = true;
  setStatus('Checking the configuration…');
  try {
    const name = $('runname').value.trim() || `${iniGet(text, 'flightplan', 'start')}-${iniGet(text, 'simulation', 'duration_hours')}h-${on('targets')}sites-${on('ground_stations')}gs`;
    myRun = (await post(`api/run?where=${$('where').value}&name=${encodeURIComponent(name)}`, text)).id;
    setStatus('Started. The run opens here when it is done.');
  } catch (e) { setStatus('Error: ' + e.message, true); }
  $('run').disabled = !!sites.problem();
  pollRuns();
}
async function pollRuns() {
  clearTimeout(runsT);
  let list = [];
  try { list = await (await fetch('api/runs')).json(); } catch (e) { runsT = setTimeout(pollRuns, 8000); return; }
  const live = list.filter(r => r.state === 'running');
  const where = id => engines.find(e => e.id === id)?.name || '';
  $('runs').innerHTML = list.slice(0, 14).map(r => `<div class="runrow" data-id="${esc(r.id)}"><b>${esc(r.id)}</b>`
    + (r.state === 'running' ? `<progress max="1" value="${r.frac}"></progress><span>${esc(r.note)} · ${esc(where(r.where))} · ${fmt(r.elapsed_s / 60, 0)} min</span><button data-run="cancel">Stop</button>`
      : r.state === 'done' ? `<span>${new Date(r.saved * 1000).toLocaleString()}</span><button data-run="open">Open</button>`
        : `<span class="err">${esc(r.state)}${r.note ? ': ' + esc(r.note) : ''}</span>`) + '</div>').join('') || '<div class="runrow">No runs yet</div>';
  const mine = list.find(r => r.id === myRun);
  if (mine && mine.state !== 'running') {
    myRun = null;
    if (mine.state === 'done') openRun(mine.id, false); else setStatus(`Run ${mine.state}${mine.note ? ': ' + mine.note : ''}`, mine.state === 'failed');
  }
  if (live.length) runsT = setTimeout(pollRuns, 2000);
}
// inputs: also put the run's configuration back in the form
async function openRun(id, inputs = true) {
  setStatus(`Opening ${id}…`);
  try {
    const r = await fetch(`runs/${id}/sim_data_bsk.js`);
    if (!r.ok) throw new Error(r.statusText);
    const { sim, con } = parseRunFile(await r.text());
    simT = 0; load(sim, con);
    if (inputs && sim.meta.config) setConfig(sim.meta.config); else sites.draw();
    setStatus(`Showing ${id}`);
  } catch (e) { setStatus(`Could not open ${id}: ${e.message}`, true); }
}

async function runEngine() {
  if (engines) return startRun();
  currentConfig();
  if (!serverMode) { setStatus('Opened as a file. Start the server with  .venv/bin/python basilisk/serve.py  and open http://127.0.0.1:8080', true); return; }
  $('run').disabled = true;
  setStatus('Running the engine…');
  const t0 = performance.now();
  try {
    const r = await fetch('api/run', { method: 'POST', body: cfgText });
    const j = await r.json();
    if (!j.ok) throw new Error(j.error);
    load(j.sim, j.console);
    setStatus(`Done: ${D.n} samples, engine ${fmt(j.sim.meta.wall_s, 2)} s, total ${fmt((performance.now() - t0) / 1000, 2)} s`);
  } catch (e) {
    console.error(e && e.stack ? e.stack : e);
    setStatus('Error: ' + (e && e.message ? e.message : String(e)), true);
  } finally {
    $('run').disabled = false;
  }
}

// =============================================================== export
const curIdx = () => Math.max(0, Math.min(D.n - 1, Math.round(simT / D.dt)));
const stamp = () => (D ? `T+${fmt(D.c.t[curIdx()] / 3600, 2)}h` : 'now');
function download(name, data, type = 'text/plain') {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
const csvCell = v => (v == null ? '' : typeof v === 'number' ? (isFinite(v) ? String(v) : '') : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
const toCSV = (head, rows) => [head.map(csvCell).join(','), ...rows.map(r => r.map(csvCell).join(','))].join('\n') + '\n';

function exportPlot(pl, base, kind) {
  const W = pl.clientWidth || 900, H = pl.clientHeight || 320;
  if (kind === 'svg') return Plotly.downloadImage(pl, { format: 'svg', width: W, height: H, filename: base });
  return Plotly.downloadImage(pl, { format: 'png', width: W, height: H, scale: 3, filename: base });
}
function exportFigure(card, kind) {
  const p = card.def, base = `anantsat_${p.id}`;
  if (kind !== 'csv') return exportPlot(card.pl, base, kind);
  const keys = plotSeries(p).map(s => s[1]).filter(k => D.c[k]);
  download(`${base}.csv`, toCSV(['t_s', 'utc', ...keys], D.c.t.map((t, i) => [t, utc(t), ...keys.map(k => D.c[k][i])])), 'text/csv');
}
function exportData(kind) {
  if (kind === 'config') return download('sim.cfg', configFromInputs($('adv').value || cfgText || (D ? D.m.config : '') || ''));
  if (!D) return toast('No run loaded');
  const { c, m } = D;
  if (kind === 'timeline') {
    const keys = Object.keys(c);
    return download('anantsat_timeline.csv', toCSV(['utc', ...keys], c.t.map((t, i) => [utc(t), ...keys.map(k => c[k][i])])), 'text/csv');
  }
  if (kind === 'events') return download('anantsat_events.csv', toCSV(['t_s', 'utc', 'kind', 'event'], m.events.map(e => [e[0], utc(e[0]), e[1], e[2]])), 'text/csv');
  if (kind === 'tasks') return download('anantsat_tasks.csv', toCSV(['type', 'target', 't0_s', 't1_s', 'start_utc', 'status', 'reason', 'gb', 'max_el_deg', 'roll_deg'],
    m.tasks.map(t => [t.type, t.label, t.t0, t.t1, utc(t.t0), t.status, t.reason, t.gb, t.max_el, t.roll])), 'text/csv');
  if (kind === 'transitions') {
    if (!D.fsw) return toast('This run has no flight-software model');
    return download('anantsat_obc_transitions.csv', toCSV(['t_s', 'utc', 'from', 'to', 'row', 'reason', 'inputs'], D.fsw.transitions.map(r => [r[0], utc(r[0]), r[1], r[2], r[3], r[4], r[5]])), 'text/csv');
  }
  if (kind === 'captures') {
    const caps = D.fsw?.captures || [];
    if (!caps.length) return toast('No captures in this run');
    const keys = Object.keys(caps[0]);
    return download('anantsat_captures.csv', toCSV(keys, caps.map(k => keys.map(x => k[x]))), 'text/csv');
  }
  if (kind === 'summary') return download('anantsat_summary.json', JSON.stringify({ epoch: m.epoch_utc, engine: D.bsk ? 'basilisk' : 'cpp', ...m.summary }, null, 2), 'application/json');
}
async function exportAllFigures(kind) {
  if (active !== 'plots') showTab('plots');
  await new Promise(r => setTimeout(r, 400));
  const cards = Object.values(views.plots.cards || {}).filter(k => k.built && k.el.style.display !== 'none');
  for (const k of cards) { await exportPlot(k.pl, `anantsat_${k.def.id}`, kind); await new Promise(r => setTimeout(r, 200)); }
  toast(`${cards.length} figures exported as ${kind.toUpperCase()}`);
}

// Screenshot of the current view. WebGL canvases and Plotly figures are
// rasterised directly (exact pixels); the HTML around them (HUD panels,
// captions, tables) is drawn with html-to-image on top; a caption bar with the
// run, time and mode goes along the bottom.
let h2i = null;
async function screenshot() {
  const sec = $('tab-' + active);
  if (!sec) return;
  const btn = $('shot'); btn.disabled = true;
  try {
    const pr = 2, R = sec.getBoundingClientRect();
    const W = Math.ceil(Math.max(sec.scrollWidth, R.width)), H = Math.ceil(Math.max(sec.scrollHeight, R.height));
    const layers = [], skip = new Set();
    const rel = el => { const r = el.getBoundingClientRect(); return [r.left - R.left, r.top - R.top, r.width, r.height]; };
    const v = views[active];
    if (v && v.v && v.v.renderer) {                 // three.js: render and read back in the same task
      v.v.render();
      const cv = v.v.renderer.domElement;
      layers.push([cv.toDataURL('image/png'), ...rel(cv)]);
      skip.add(cv);
    }
    for (const pl of sec.querySelectorAll('.js-plotly-plot')) {
      if (!pl.offsetParent) continue;
      const r = rel(pl);
      // figures inside a card go on top of the HTML layer (the card background would hide them)
      layers.push([await Plotly.toImage(pl, { format: 'png', width: Math.round(r[2]), height: Math.round(r[3]), scale: pr }), ...r, !!pl.closest('.card')]);
      skip.add(pl);
    }
    for (const cv of sec.querySelectorAll('canvas')) {
      if (skip.has(cv) || !cv.offsetParent || cv.closest('.js-plotly-plot')) continue;
      layers.push([cv.toDataURL('image/png'), ...rel(cv)]);
      skip.add(cv);
    }
    let overlay = null;
    try {
      h2i ||= await import('https://cdn.jsdelivr.net/npm/html-to-image@1.11.11/+esm');
      overlay = await h2i.toCanvas(sec, { pixelRatio: pr, width: W, height: H, filter: n => !skip.has(n), style: { background: 'transparent' } });
    } catch (e) { console.warn('html-to-image failed, saving the figures only', e); }
    const capH = 34;
    const out = document.createElement('canvas');
    out.width = W * pr; out.height = (H + capH) * pr;
    const g = out.getContext('2d');
    g.scale(pr, pr);
    g.fillStyle = PAGE; g.fillRect(0, 0, W, H + capH);
    const img = src => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
    for (const [src, x, y, w, h, top] of layers) if (!top) g.drawImage(await img(src), x, y, w, h);
    if (overlay) g.drawImage(overlay, 0, 0, W, H);
    for (const [src, x, y, w, h, top] of layers) if (top) g.drawImage(await img(src), x, y, w, h);
    // caption bar
    g.fillStyle = '#121212'; g.fillRect(0, H, W, capH);
    g.fillStyle = 'rgba(255,255,255,.12)'; g.fillRect(0, H, W, 1);
    g.textBaseline = 'middle';
    g.font = `500 14px ${SERIF}`; g.fillStyle = INK;
    g.fillText(`AnantSAT-II · ${TAB_NAME[active]}`, 14, H + capH / 2);
    if (D) {
      const i = curIdx();
      g.font = `12px ${SANS}`; g.fillStyle = INK2;
      const right = `${utc(D.c.t[i])} UTC · ${tplus(D.c.t[i])} · ${modeLabel(i)} · ${D.bsk ? 'Basilisk' : 'C++'} engine`;
      g.textAlign = 'right'; g.fillText(right, W - 14, H + capH / 2); g.textAlign = 'left';
      g.fillStyle = D.colors[i]; g.beginPath(); g.arc(W - 14 - g.measureText(right).width - 12, H + capH / 2, 4.5, 0, 7); g.fill();
    }
    const blob = await new Promise(r => out.toBlob(r, 'image/png'));
    const name = `anantsat_${active}_${stamp()}.png`;
    download(name, blob);
    let copied = false;
    try { if (window.ClipboardItem && navigator.clipboard?.write) { await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]); copied = true; } } catch (e) { /* not allowed here */ }
    toast(`Saved ${name}${copied ? ' and copied it to the clipboard' : ''}`);
  } catch (e) {
    console.error(e);
    toast('Screenshot failed: ' + (e.message || e));
  } finally { btn.disabled = false; }
}

// sim_data*.js is "window.SIM = {json};\nwindow.SIM.meta.console = "...";"
function parseRunFile(text) {
  text = text.trim();
  if (text[0] === '{') return { sim: JSON.parse(text), con: '' };
  const a = text.indexOf('{');
  const mc = text.match(/;\s*window\.SIM\.meta\.console\s*=\s*("(?:[^"\\]|\\.)*")\s*;?\s*$/s);
  const body = mc ? text.slice(a, mc.index) : text.slice(a).replace(/;\s*$/, '');
  return { sim: JSON.parse(body.replace(/\bNaN\b/g, 'null')), con: mc ? JSON.parse(mc[1]) : '' };
}

// =============================================================== player
let lastUi = 0, lastBc = 0, following = 0;
function seek(t, fromRemote = false) {
  if (!D) return;
  simT = Math.max(0, Math.min(D.tmax, t));
  lastUi = 0;
  if (!fromRemote) broadcastTime(true);
}
function setPlayIcon() {
  $('playicon').setAttribute('d', playing ? 'M4 2.5h3v11H4zM9 2.5h3v11H9z' : 'M4 2.5v11l9-5.5z');
  $('animate').setAttribute('aria-label', playing ? 'Pause' : 'Play');
}
function setPlaying(p) {
  playing = p;
  if (p && D && simT >= D.tmax) simT = 0;
  setPlayIcon();
  broadcastTime(true);
}
function broadcastTime(force) {
  const now = performance.now();
  if (!bc || (!force && now - lastBc < 50)) return;
  lastBc = now;
  bc.postMessage({ type: 't', src: WIN_ID, t: simT, playing, speed });
}
function jump(kind) {
  if (!D) return;
  const { c, m } = D;
  let t = null;
  const i0 = Math.max(1, Math.floor(simT / D.dt) + 1);
  if (kind === 'pass' || kind === 'imaging') {
    const want = kind === 'pass' ? 'downlink' : 'imaging';
    const tk = m.tasks.find(x => x.type === want && x.t0 - 90 > simT + 1);
    if (tk) t = tk.t0 - 90;
  } else if (kind === 'phase') {
    const key = c.sat_mode ? 'sat_mode' : 'phase';
    for (let i = i0; i < D.n; i++)
      if ((c[key][i] !== c[key][i - 1] || (m.launch && c.t[i] >= m.t_deploy && c.t[i - 1] < m.t_deploy)) && c.t[i] - 30 > simT + 1) { t = c.t[i] - 30; break; }
  } else {
    for (let i = i0; i < D.n; i++)
      if (c.sunfrac[i] < 0.5 && c.sunfrac[i - 1] >= 0.5 && c.t[i] - 60 > simT + 1) { t = c.t[i] - 60; break; }
  }
  if (t != null) seek(t); else toast('Nothing further in this run');
}

let lastFrame = performance.now();
function frame(now) {
  const dtw = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  if (D) {
    if (playing && now - following > 300) {
      simT += dtw * speed;
      if (simT >= D.tmax) { simT = D.tmax; setPlaying(false); }
      broadcastTime(false);
    }
    const s = sampleAt(simT / D.dt);
    const v = views[active];
    if (v && v.inited) v.frame(s, now);
    if (now - lastUi > 100) {
      lastUi = now;
      $('clock').textContent = `${utc(D.c.t[s.i])} UTC`;
      $('tplus').textContent = `${tplus(D.c.t[s.i])} · ${fmt(D.c.t[s.i] / 3600, 2)} h`;
      $('slider').value = Math.round(simT / D.tmax * 10000);
      $('modebadge').innerHTML = `${sw(D.colors[s.i])}${esc(modeLabel(s.i))}`;
    }
  }
  requestAnimationFrame(frame);
}

// =============================================================== startup
async function init() {
  if (SOLO) { document.body.classList.add('solo'); document.title = `AnantSAT-II · ${TAB_NAME[SOLO] || SOLO}`; }
  buildInputs();
  sites = new Sites($('sites'), { onchange: () => { currentConfig(); schedulePlan(); }, img: EARTH_IMG, track: () => D && D.c });
  $('patch').innerHTML = Object.entries(PATCHES).map(([k, p]) => `<option value="${k}">${esc(p.name)}</option>`).join('') + '<option value="custom">Custom (link and attitude inputs below)</option>';
  $('patch').onchange = e => setPatch(e.target.value);
  try {
    const r = await fetch('api/config', { cache: 'no-store' });
    if (r.ok) { cfgText = await r.text(); serverMode = true; }
  } catch (e) { /* file:// or static server */ }
  if (!serverMode && window.SIM) cfgText = window.SIM.meta.config || '';
  if (serverMode) try {
    const r = await fetch('api/engines', { cache: 'no-store' });
    if (r.ok) engines = await r.json();
  } catch (e) { /* C++ server */ }
  $('where').hidden = $('runname').hidden = $('runsbox').hidden = !engines;
  if (engines) {
    $('where').innerHTML = engines.map(e => `<option value="${e.id}">Run on ${esc(e.name)}</option>`).join('');
    $('where').value = engines.at(-1).id;
    $('runs').onclick = e => {
      const id = e.target.closest('[data-id]')?.dataset.id, act = e.target.dataset.run;
      if (act === 'open') openRun(id);
      if (act === 'cancel') post(`api/cancel?id=${id}`).then(pollRuns, err => setStatus(err.message, true));
    };
    if (!SOLO) pollRuns();
  }
  cfgDefault = cfgText;
  setConfig(cfgText);
  $('inputs').addEventListener('change', () => { $('patch').value = patchOf(currentConfig()); schedulePlan(); });
  if (!serverMode) setStatus('Viewing a saved run. For live runs start  .venv/bin/python basilisk/serve.py  and open http://127.0.0.1:8080');

  document.querySelectorAll('#tabs [data-tab]').forEach(b => b.onclick = () => showTab(b.dataset.tab));
  $('popout').onclick = () => window.open(`index.html?view=${active}`, `anantsat_${active}`, 'width=1200,height=800');

  // export menu
  const menu = $('exportmenu'), mbtn = $('exportbtn');
  const closeMenu = () => { menu.hidden = true; mbtn.setAttribute('aria-expanded', 'false'); };
  mbtn.onclick = e => { e.stopPropagation(); menu.hidden = !menu.hidden; mbtn.setAttribute('aria-expanded', String(!menu.hidden)); };
  document.addEventListener('click', e => { if (!menu.contains(e.target)) closeMenu(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeMenu(); });
  menu.querySelectorAll('[data-exp]').forEach(b => b.onclick = () => {
    closeMenu();
    const k = b.dataset.exp;
    if (k === 'shot') screenshot();
    else if (k === 'figs-svg') exportAllFigures('svg');
    else if (k === 'figs-png') exportAllFigures('png');
    else if (k === 'print') window.print();
    else if (k === 'load') $('loadfile').click();
    else exportData(k);
  });
  $('shot').onclick = screenshot;
  $('loadfile').onchange = async e => {
    const f = e.target.files[0];
    if (!f) return;
    try { const { sim, con } = parseRunFile(await f.text()); simT = 0; load(sim, con); toast(`Loaded ${f.name}`); }
    catch (err) { console.error(err); toast('Could not read that file: ' + err.message); }
    e.target.value = '';
  };

  $('run').onclick = runEngine;
  const setFlight = start => {
    setConfig(iniSet(currentConfig(), 'flightplan', 'start', start));
  };
  // The C++ engine takes a second, so it runs at once; a Basilisk run waits for the Run button
  document.querySelectorAll('[data-flight]').forEach(b => b.onclick = () => { setFlight(b.dataset.flight); if (!engines) { simT = 0; runEngine(); } });
  $('reset').onclick = () => { setConfig(cfgDefault); setStatus('Inputs reset to the configuration file'); };
  $('advbtn').onclick = () => { currentConfig(); $('adv').hidden = !$('adv').hidden; };
  $('adv').onchange = () => setConfig($('adv').value);
  $('download').onclick = () => exportData('config');
  const sso = fieldEls.find(f => f.key === 'orbit.sun_synchronous');
  const inc = fieldEls.find(f => f.key === 'orbit.inclination_deg');
  $(sso.id).onchange = () => { $(inc.id).disabled = $(sso.id).checked; };

  $('animate').onclick = () => setPlaying(!playing);
  $('speed').onchange = e => { speed = +e.target.value; broadcastTime(true); };
  $('slider').oninput = e => { if (D) seek(e.target.value / 10000 * D.tmax); };
  document.querySelectorAll('[data-jump]').forEach(b => b.onclick = () => jump(b.dataset.jump));
  document.addEventListener('keydown', e => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
    if (e.code === 'ArrowRight' && D) seek(simT + (e.shiftKey ? 600 : 60));
    if (e.code === 'ArrowLeft' && D) seek(simT - (e.shiftKey ? 600 : 60));
    if (e.key === 's' || e.key === 'S') { e.preventDefault(); screenshot(); }
  });
  window.addEventListener('resize', () => drawStrip());

  // cross-window sync: every window follows whichever one last moved the clock
  if (bc) bc.onmessage = e => {
    const msg = e.data;
    if (msg.src === WIN_ID) return;
    if (msg.type === 't' && D) {
      following = performance.now();
      simT = Math.max(0, Math.min(D.tmax, msg.t));
      if (msg.playing !== playing) { playing = msg.playing; setPlayIcon(); }
      speed = msg.speed; $('speed').value = String(speed);
    }
    if (msg.type === 'sim' && SOLO && window.opener?.__SIM) load(window.opener.__SIM);
  };

  // let the serif face arrive before Plotly measures text (at most 1.5 s)
  try { await Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 1500))]); } catch (e) { /* ignore */ }
  const src = (SOLO && window.opener?.__SIM) || window.SIM;
  showTab(SOLO || location.hash.slice(1) || 'orbit');
  if (src) load(src, src.meta.console || '');
  else if (serverMode && !engines) runEngine();
  else toast('No run yet: run python basilisk/run.py, then reload (or Export -> Open a run file)');
  requestAnimationFrame(frame);
}
// debugging / benchmarking handle
window.__cubesat = { views, sampleAt: fi => sampleAt(fi), screenshot, get D() { return D; } };
init();

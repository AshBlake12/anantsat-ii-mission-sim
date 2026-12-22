// Setup tab: imaging sites and ground stations as editable lists, with a paste box and a map.
// The lists are the [targets] and [ground_stations] sections of the configuration. A site that is
// switched off stays in the configuration as a comment line "# name = lat, lon, x".

// ------------------------------------------------------------ configuration rows
const NUM = '[+-]?\\d+(?:\\.\\d+)?';
const ROW = new RegExp(`^\\s*(#?)\\s*([^#=\\[]+?)\\s*=\\s*(${NUM})\\s*,\\s*(${NUM})\\s*,\\s*(${NUM})\\s*(?:#.*)?$`);

function section(lines, sec) {
  const a = lines.findIndex(l => l.trim().startsWith(`[${sec}]`));
  if (a < 0) return null;
  let b = lines.findIndex((l, i) => i > a && l.trim().startsWith('['));
  return [a + 1, b < 0 ? lines.length : b];
}
export function readRows(text, sec) {
  const lines = text.split('\n'), s = section(lines, sec);
  if (!s) return [];
  return lines.slice(...s).map(l => l.match(ROW)).filter(Boolean)
    .map(m => ({ on: !m[1], name: m[2], lat: m[3], lon: m[4], x: m[5] }));
}
export function writeRows(text, sec, rows) {
  if (JSON.stringify(readRows(text, sec)) === JSON.stringify(rows)) return text;  // keep the file's own layout
  const lines = text.split('\n');
  let s = section(lines, sec);
  if (!s) { lines.push('', `[${sec}]`); s = [lines.length, lines.length]; }
  const body = lines.slice(...s), at = body.findIndex(l => ROW.test(l));
  const keep = l => !ROW.test(l);
  const out = rows.map(r => `${r.on ? '' : '# '}${r.name} = ${r.lat}, ${r.lon}, ${r.x}`);
  const head = at < 0 ? body.filter(l => l.trim()) : body.slice(0, at).filter(keep);
  const tail = at < 0 ? [''] : body.slice(at).filter(keep);
  lines.splice(s[0], s[1] - s[0], ...head, ...out, ...tail);
  return lines.join('\n');
}

// ------------------------------------------------------------ reading typed or pasted coordinates
const DMS = `${NUM}\\s*(?:°|º|deg)?\\s*(?:\\d+(?:\\.\\d+)?\\s*['′’]\\s*)?(?:\\d+(?:\\.\\d+)?\\s*(?:"|″|”|'')\\s*)?(?:[NSEW](?![a-z]))?`;
function angle(s) {
  const n = s.match(/\d+(?:\.\d+)?/g).map(Number), h = (s.match(/[NSEW]\s*$/i) || [''])[0].trim().toUpperCase();
  const v = n[0] + (n[1] || 0) / 60 + (n[2] || 0) / 3600;
  return { v: /^\s*-/.test(s) || h === 'S' || h === 'W' ? -v : v, h };
}
// One line -> { name, lat, lon, x } or null. Accepts "26.5, 73.5", "Name, 26.5, 73.5, 50",
// "26°30'N 73°30'E" and Google Maps links.
export function parseLine(line) {
  line = line.trim();
  let m = line.match(new RegExp(`!3d(${NUM})!4d(${NUM})`)) || line.match(new RegExp(`[@=/](${NUM}),\\+?(${NUM})`));
  if (/^https?:/.test(line)) {
    if (!m) return null;
    const place = line.match(/\/place\/([^/@]+)/);
    return check(place ? decodeURIComponent(place[1].replace(/\+/g, ' ')).replace(/[#=[\]]/g, ' ') : '', +m[1], +m[2]);
  }
  const parts = line.split(/[,\t;=]/).map(p => p.trim()).filter(Boolean);
  if (!parts.length) return null;
  const pure = new RegExp(`^(?:${DMS}\\s*)+(?:km|m)?$`, 'i');
  let name = '';
  if (!pure.test(parts[0])) {
    const rest = (parts.slice(1).join(' , ').match(new RegExp(DMS, 'gi')) || []).length;
    if (rest > 1) name = parts.shift();             // "Name, lat, lon"; else "Name lat, lon"
    else { const i = line.search(/[+-]?\d/); if (i < 0) return null; name = line.slice(0, i).trim(); parts[0] = parts[0].slice(parts[0].search(/[+-]?\d/)); }
  }
  const v = (parts.join(' , ').match(new RegExp(DMS, 'gi')) || []).map(angle);
  if (v.length < 2 || v.length > 3) return null;
  let [a, b] = v;
  if ('EW'.includes(a.h || '-') || 'NS'.includes(b.h || '-')) [a, b] = [b, a];
  return check(name, a.v, b.v, v[2]?.v);
}
function check(name, lat, lon, x) {
  if (!(Math.abs(lat) <= 90 && Math.abs(lon) <= 180)) return null;
  return { name: name.replace(/[#=[\]:]/g, ' ').trim(), lat: +lat.toFixed(5), lon: +lon.toFixed(5), x };
}

// ------------------------------------------------------------ the two lists and the map
const KINDS = {
  targets: { title: 'Imaging sites', one: 'Site', col: 'Radius, km', x: 50, color: '#33c26b', none: 'no window' },
  ground_stations: { title: 'Ground stations (downlink)', one: 'Station', col: 'Altitude, m', x: 0, color: '#a78bfa', none: 'no pass' },
};
const esc = s => String(s ?? '').replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));

export class Sites {
  // host: element; onchange: called after each edit; img: Earth map; track: () => {lat, lon} of the loaded run
  constructor(host, { onchange, img, track }) {
    this.onchange = onchange; this.track = track;
    this.rows = { targets: [], ground_stations: [] };
    this.plan = null; this.msg = '';
    this.add = 'targets';
    this.view = { lon: 0, lat: 0, k: 1 };
    host.innerHTML = Object.entries(KINDS).map(([k, d]) => `
      <section class="group sitelist" data-sec="${k}">
        <h3><i style="background:${d.color}"></i>${d.title}</h3>
        <div class="sitescroll"><table><thead><tr><th title="Use in the run">Use</th><th>Name</th><th>Latitude, °</th><th>Longitude, °</th><th>${d.col}</th><th>In this plan</th><th></th></tr></thead><tbody></tbody></table></div>
        <div class="siteadd"><textarea rows="1" aria-label="Add ${d.title}" placeholder="Name, 26.5, 73.5 &nbsp;·&nbsp; 26°30'N 73°30'E &nbsp;·&nbsp; Google Maps link"></textarea><button data-act="add">Add</button></div>
        <div class="sitebar"><button data-act="all">Use all</button><button data-act="none">Use none</button><span class="sitemsg" role="status"></span></div>
      </section>`).join('') + `
      <section class="group sitemap">
        <h3>Map</h3>
        <canvas aria-label="Map of the sites and stations"></canvas>
        <div class="sitebar"><span>Click adds</span><span class="seg">${Object.entries(KINDS).map(([k, d]) => `<button data-add="${k}">${d.one.toLowerCase()}</button>`).join('')}</span><button data-act="fit">Zoom to sites</button><button data-act="world">World</button><span class="plannote" role="status"></span></div>
      </section>`;
    this.host = host;
    this.cv = host.querySelector('canvas');
    this.im = new Image(); this.im.onload = () => this.draw(); this.im.src = img;
    for (const el of host.querySelectorAll('[data-sec]')) this.bindList(el, el.dataset.sec);
    this.bindMap();
    new ResizeObserver(() => this.draw()).observe(this.cv);
  }
  load(text) { for (const k in KINDS) this.rows[k] = readRows(text, k); this.render(); this.fit(); }
  write(text) { for (const k in KINDS) text = writeRows(text, k, this.rows[k]); return text; }
  // Why the lists cannot be used yet, or ''
  problem() {
    for (const [k, d] of Object.entries(KINDS)) {
      const names = new Set();
      for (const r of this.rows[k].filter(r => r.on)) {
        if (!r.name || /[#=[\]]/.test(r.name)) return `${d.one} names cannot be empty or contain # = [ ]`;
        if (names.has(r.name)) return `Two entries in ${d.title.toLowerCase()} have the name "${r.name}"`;
        names.add(r.name);
        for (const c of ['lat', 'lon', 'x']) if (!this.valid(r, c)) return `${r.name}: check the ${{ lat: 'latitude', lon: 'longitude', x: d.col.split(',')[0].toLowerCase() }[c]}`;
      }
    }
    return this.rows.ground_stations.some(r => r.on) ? '' : 'Switch on at least one ground station';
  }
  valid(r, c) {
    const s = String(r[c]).trim(), v = Number(s);
    return s !== '' && isFinite(v) && (c === 'lat' ? Math.abs(v) <= 90 : c === 'lon' ? Math.abs(v) <= 180 : v > -500 && v <= 9000);
  }
  setPlan(plan, note = '') { this.plan = plan; this.host.querySelector('.plannote').textContent = note; for (const k in KINDS) this.marks(k); }
  changed() { this.plan = null; for (const k in KINDS) this.marks(k); this.draw(); this.onchange(); }

  render() { for (const k in KINDS) this.renderList(k); this.draw(); }
  renderList(k) {
    const tb = this.host.querySelector(`[data-sec="${k}"] tbody`);
    tb.innerHTML = this.rows[k].map((r, i) => `<tr data-i="${i}"><td><input type="checkbox" data-c="on" aria-label="Use ${esc(r.name)}" ${r.on ? 'checked' : ''}></td>`
      + ['name', 'lat', 'lon', 'x'].map(c => `<td><input type="text" data-c="${c}" aria-label="${c === 'x' ? KINDS[k].col : c}" value="${esc(r[c])}"></td>`).join('')
      + '<td class="inplan"></td><td><button data-act="del" title="Remove" aria-label="Remove">×</button></td></tr>').join('');
    this.marks(k);
  }
  marks(k) {
    for (const tr of this.host.querySelectorAll(`[data-sec="${k}"] tbody tr`)) {
      const r = this.rows[k][tr.dataset.i], cell = tr.lastChild.previousSibling;
      tr.classList.toggle('off', !r.on);
      tr.querySelectorAll('input[type=text]').forEach(el => el.classList.toggle('bad', el.dataset.c === 'name' ? !r.name : !this.valid(r, el.dataset.c)));
      const w = this.plan && r.on ? this.plan.tasks.filter(t => t.label === r.name && (t.type === 'imaging') === (k === 'targets')) : null;
      const first = this.plan?.first_h?.[r.name];
      cell.textContent = !w ? '' : w.length ? `${w.length} × · ${Math.round(w.reduce((a, t) => a + t.seconds, 0))} s`
        : k === 'targets' && first ? `first at ${Math.ceil(first)} h` : KINDS[k].none;
      cell.classList.toggle('zero', !!w && !w.length);
      cell.title = w ? w.map(t => `${t.start.replace('T', ' ')} UTC, ${Math.round(t.seconds)} s${t.max_el != null ? `, up to ${t.max_el}°` : ''}`).join('\n')
        || (k === 'targets' ? (first ? `Not in view during this run. A run longer than ${Math.ceil(first)} h reaches it.` : 'Not in view in daylight in the next 15 days') : '') : '';
    }
  }
  addRow(k, p) {
    const d = KINDS[k], names = new Set(this.rows[k].map(r => r.name));
    let name = p.name, n = 1;
    if (!name) do name = `${d.one} ${n++}`; while (names.has(name));
    else if (names.has(name)) { const base = name; n = 2; do name = `${base} ${n++}`; while (names.has(name)); }
    this.rows[k].push({ on: true, name, lat: String(p.lat), lon: String(p.lon), x: String(p.x ?? d.x) });
  }
  bindList(el, k) {
    const ta = el.querySelector('textarea'), msg = el.querySelector('.sitemsg');
    const add = () => {
      const lines = ta.value.split('\n').filter(l => l.trim()), bad = [];
      if (!lines.length) return;
      for (const l of lines) { const p = parseLine(l); if (p) this.addRow(k, p); else bad.push(l); }
      ta.value = bad.join('\n');
      ta.rows = Math.min(6, Math.max(1, bad.length));
      const n = lines.length - bad.length;
      msg.textContent = (n ? `Added ${n}. ` : '') + (bad.length ? `Could not read ${bad.length}: use latitude, longitude` : '');
      if (n) { this.renderList(k); this.fit(); this.changed(); el.querySelector('.sitescroll').scrollTop = 1e6; }
    };
    ta.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); add(); } };
    ta.oninput = () => { ta.rows = Math.min(6, ta.value.split('\n').length); };
    el.addEventListener('input', e => {
      const c = e.target.dataset.c;
      if (!c) return;
      const r = this.rows[k][e.target.closest('tr').dataset.i];
      r[c] = c === 'on' ? e.target.checked : e.target.value.trim();
      this.changed();
    });
    el.addEventListener('click', e => {
      const act = e.target.dataset.act;
      if (act === 'add') return add();
      if (act === 'del') this.rows[k].splice(e.target.closest('tr').dataset.i, 1);
      else if (act === 'all' || act === 'none') this.rows[k].forEach(r => { r.on = act === 'all'; });
      else return;
      this.renderList(k); this.changed();
    });
  }

  // ---- map: equirectangular, wheel zooms, drag moves, click adds
  px(lon, lat) { const { w, h, view: v } = this, s = w / 360 * v.k; return [w / 2 + (lon - v.lon) * s, h / 2 - (lat - v.lat) * s]; }
  geo(x, y) { const { w, h, view: v } = this, s = w / 360 * v.k; return [v.lon + (x - w / 2) / s, v.lat - (y - h / 2) / s]; }
  clamp() {
    const v = this.view, a = 180 / v.k;
    v.lon = Math.max(-180 + a, Math.min(180 - a, v.lon)); v.lat = Math.max(-90 + a / 2, Math.min(90 - a / 2, v.lat));
  }
  fit() {
    const p = Object.values(this.rows).flat().filter(r => r.on && this.valid(r, 'lat') && this.valid(r, 'lon'));
    if (!p.length) return;
    const la = p.map(r => +r.lat), lo = p.map(r => +r.lon), mid = a => (Math.min(...a) + Math.max(...a)) / 2, span = a => Math.max(...a) - Math.min(...a);
    this.view = { lon: mid(lo), lat: mid(la), k: Math.max(1, Math.min(12, 360 / Math.max(24, span(lo) * 1.5, span(la) * 3))) };
    this.clamp(); this.draw();
  }
  bindMap() {
    const cv = this.cv, seg = () => this.host.querySelectorAll('[data-add]').forEach(b => b.classList.toggle('on', b.dataset.add === this.add));
    seg();
    this.host.querySelector('.sitemap').addEventListener('click', e => {
      if (e.target.dataset.add) { this.add = e.target.dataset.add; seg(); }
      if (e.target.dataset.act === 'fit') this.fit();
      if (e.target.dataset.act === 'world') { this.view = { lon: 0, lat: 0, k: 1 }; this.draw(); }
    });
    const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let drag = null;
    cv.onpointerdown = e => { drag = { p: at(e), v: { ...this.view }, moved: false }; cv.setPointerCapture(e.pointerId); };
    cv.onpointermove = e => {
      const [x, y] = at(e);
      this.hover = [x, y];
      if (drag) {
        const dx = x - drag.p[0], dy = y - drag.p[1], s = this.w / 360 * this.view.k;
        if (Math.hypot(dx, dy) > 4) drag.moved = true;
        if (drag.moved) { this.view.lon = drag.v.lon - dx / s; this.view.lat = drag.v.lat + dy / s; this.clamp(); }
      }
      this.draw();
    };
    cv.onpointerup = e => {
      if (drag && !drag.moved) {
        const [lon, lat] = this.geo(...at(e));
        if (Math.abs(lat) <= 90 && Math.abs(lon) <= 180) { this.addRow(this.add, { name: '', lat: +lat.toFixed(3), lon: +lon.toFixed(3) }); this.renderList(this.add); this.changed(); }
      }
      drag = null;
    };
    cv.onpointerleave = () => { this.hover = null; this.draw(); };
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      const [x, y] = at(e), g = this.geo(x, y), v = this.view;
      v.k = Math.max(1, Math.min(60, v.k * Math.exp(-e.deltaY * 0.0015)));
      const s = this.w / 360 * v.k;
      v.lon = g[0] - (x - this.w / 2) / s; v.lat = g[1] + (y - this.h / 2) / s;
      this.clamp(); this.draw();
    }, { passive: false });
  }
  draw() {
    const cv = this.cv, dpr = Math.min(2, devicePixelRatio);
    this.w = cv.clientWidth; this.h = this.w / 2;
    if (!this.w) return;
    cv.width = this.w * dpr; cv.height = this.h * dpr;
    const g = cv.getContext('2d');
    g.scale(dpr, dpr);
    g.fillStyle = '#0b0b0b'; g.fillRect(0, 0, this.w, this.h);
    const [x0, y0] = this.px(-180, 90), [x1, y1] = this.px(180, -90);
    if (this.im.complete && this.im.naturalWidth) { g.globalAlpha = 0.7; g.drawImage(this.im, x0, y0, x1 - x0, y1 - y0); g.globalAlpha = 1; }
    const tr = this.track();
    if (tr) {                                       // ground track of the loaded run
      g.strokeStyle = 'rgba(255,255,255,.35)'; g.lineWidth = 0.8; g.beginPath();
      for (let i = 0; i < tr.lat.length; i += 3) {
        const p = this.px(tr.lon[i], tr.lat[i]);
        if (i && Math.abs(tr.lon[i] - tr.lon[i - 3]) < 180) g.lineTo(...p); else g.moveTo(...p);
      }
      g.stroke();
    }
    g.font = '11.5px system-ui, sans-serif'; g.textBaseline = 'middle';
    for (const [k, d] of Object.entries(KINDS)) for (const r of this.rows[k]) {
      if (!this.valid(r, 'lat') || !this.valid(r, 'lon')) continue;
      const [x, y] = this.px(+r.lon, +r.lat);
      g.globalAlpha = r.on ? 1 : 0.35; g.strokeStyle = g.fillStyle = d.color; g.lineWidth = 1.3;
      if (k === 'targets' && +r.x > 0) {
        const ry = +r.x / 111.2 * this.w / 360 * this.view.k;
        g.beginPath(); g.ellipse(x, y, ry / Math.max(0.05, Math.cos(r.lat * Math.PI / 180)), ry, 0, 0, 7); g.stroke();
      }
      g.beginPath();
      if (k === 'targets') g.arc(x, y, 3, 0, 7); else { g.moveTo(x, y - 6); g.lineTo(x + 5.5, y + 4); g.lineTo(x - 5.5, y + 4); }
      g.fill();
      if (r.on) { g.fillStyle = '#efefef'; g.shadowColor = '#000'; g.shadowBlur = 3; g.fillText(r.name, x + 8, y); g.shadowBlur = 0; }
      g.globalAlpha = 1;
    }
    if (this.hover) {
      const [lon, lat] = this.geo(...this.hover), t = `${lat.toFixed(2)}, ${lon.toFixed(2)}`;
      g.fillStyle = 'rgba(0,0,0,.7)'; g.fillRect(6, this.h - 24, g.measureText(t).width + 12, 18);
      g.fillStyle = '#efefef'; g.fillText(t, 12, this.h - 15);
    }
  }
}

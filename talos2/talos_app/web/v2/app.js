/* TALOS — interface de mission simplifiee (meme API que l'interface expert : /api/region, /api/route,
   /api/mission/*, /ws). Mode simple par defaut ; « Detaille » ajoute calques, indicateurs, vue robot, journal. */
const $ = id => document.getElementById(id);
const S = { policy: null, region: null, A: null, B: null, labA: '', labB: '', route: null, profile: 'equilibre', mode: 'go2', level: 'sat',
            picking: null, mission: false, trackE: [], trackT: [], err: [], events: [], total: null };
let MX, MY, LON0, LAT0;
const toLL = (x, y) => [LON0 + x / MX, LAT0 + y / MY];
const fmtT = s => { s = Math.max(0, Math.round(s || 0)); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return h ? `${h} h ${String(m).padStart(2, '0')}` : m ? `${m} min` : `${s % 60} s`; };
const clock = s => { s = Math.max(0, Math.round(s || 0)); return [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map(v => String(v).padStart(2, '0')).join(':'); };
const km = m => m == null ? '—' : m >= 1000 ? (m / 1000).toFixed(m >= 10000 ? 0 : 1).replace('.', ',') + ' km' : Math.round(m) + ' m';
const PHASE = { NAV: 'Navigation', APPROACH: 'Approche de la tranchée', DROP: 'Dépôt', RETREAT: 'Retrait', DONE: 'Terminé' };
const fc = (f = []) => ({ type: 'FeatureCollection', features: f });
const pt = (c, p = {}) => ({ type: 'Feature', geometry: { type: 'Point', coordinates: c }, properties: p });
const ln = c => ({ type: 'Feature', geometry: { type: 'LineString', coordinates: c }, properties: {} });
const circle = (lon, lat, r, n = 48) => { const c = []; for (let i = 0; i <= n; i++) { const a = i / n * 2 * Math.PI; c.push([lon + r * Math.cos(a) / MX, lat + r * Math.sin(a) / MY]); } return { type: 'Feature', geometry: { type: 'Polygon', coordinates: [c] }, properties: {} }; };
function toast(t, ms = 3500) { const e = $('toast'); e.textContent = t; e.classList.remove('hidden'); clearTimeout(e._t); e._t = setTimeout(() => e.classList.add('hidden'), ms); }

/* ---------------------------------------------------------------- mode detaille */
const detail = $('detail');
detail.checked = localStorage.getItem('talos-detail') === '1';
function applyDetail() {
  document.body.classList.toggle('detail', detail.checked);
  localStorage.setItem('talos-detail', detail.checked ? '1' : '0');
  LAYERS.forEach(L => { if (L.detailOnly) setLayer(L, detail.checked && L.on); });
  const phys = ['go2', 'go1', 'g1'].includes(S.runMode);
  $('cam').classList.toggle('hidden', !(S.mission && phys) && !detail.checked);
  $('camEmpty').classList.toggle('hidden', !!(S.mission && phys));
  document.body.classList.toggle('cam', !!(S.mission && phys));
  if (S.mission && phys && !$('mjimg').src.includes('mjpg')) $('mjimg').src = '/api/mujoco.mjpg?' + Date.now();
  if (!(S.mission && phys)) $('mjimg').removeAttribute('src');
  $('journal').classList.toggle('hidden', !S.mission);
  if (!detail.checked) $('layers').classList.toggle('closed', !!S.mission && phys);
  $('walkBox').classList.toggle('hidden', S.mode !== 'go2');
}
detail.onchange = applyDetail;
$('layersHead').onclick = () => $('layers').classList.toggle('closed');

/* ---------------------------------------------------------------- segments */
function seg(id, cb) { $(id).querySelectorAll('button').forEach(b => b.onclick = () => { selectSeg(id, b.dataset.v); cb(b.dataset.v); }); }
function selectSeg(id, v) { $(id).querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.v === v)); if (id === 'mode') S.mode = v; }
seg('profile', v => { S.profile = v; if (S.A && S.B) computeRoute(); });
seg('mode', v => { S.mode = v; if (S.route) routeBox(S.route); applyDetail(); });
seg('level', v => S.level = v);
seg('camsel', v => { ctl('camera', v); $('cam').classList.toggle('libre', v === 'libre'); $('orbitHint').classList.toggle('hidden', v !== 'libre'); if (v === 'libre') sendOrbit(); });
/* onglets du mode detaille */
$('tabs').querySelectorAll('button').forEach(b => b.onclick = () => {
  $('tabs').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); $('side').dataset.tab = b.dataset.t; });
$('side').dataset.tab = 'cam';
/* vue 3D agrandie */
$('bBigL').onclick = () => { $('lidar').classList.toggle('big'); $('bBigL').textContent = $('lidar').classList.contains('big') ? '✕' : '⤢'; };
$('bBig').onclick = () => { $('cam').classList.toggle('big'); $('bBig').textContent = $('cam').classList.contains('big') ? '✕' : '⤢'; };
/* vue 3D libre : glisser = tourner, molette = zoom (le serveur rend l'image MuJoCo avec cette camera) */
const ORB = { az: 135, el: -20, d: 6 }; let orbT = 0, orbPending = false;
function sendOrbit() {
  const now = performance.now(); if (now - orbT < 90) { if (!orbPending) { orbPending = true; setTimeout(() => { orbPending = false; sendOrbit(); }, 100); } return; }
  orbT = now; ctl('orbit', `${ORB.az.toFixed(1)},${ORB.el.toFixed(1)},${ORB.d.toFixed(2)}`);
}
let drag = null;
$('mjimg').addEventListener('mousedown', e => { if (!$('cam').classList.contains('libre')) return; drag = [e.clientX, e.clientY]; e.preventDefault(); });
window.addEventListener('mouseup', () => drag = null);
window.addEventListener('mousemove', e => { if (!drag) return;
  ORB.az = (ORB.az - (e.clientX - drag[0]) * 0.4 + 360) % 360; ORB.el = Math.max(-89, Math.min(-2, ORB.el - (e.clientY - drag[1]) * 0.3));
  drag = [e.clientX, e.clientY]; sendOrbit(); });
$('mjimg').addEventListener('wheel', e => { if (!$('cam').classList.contains('libre')) return; e.preventDefault();
  ORB.d = Math.max(1.5, Math.min(120, ORB.d * (e.deltaY > 0 ? 1.15 : 1 / 1.15))); sendOrbit(); }, { passive: false });
$('payload').oninput = e => $('payV').textContent = (+e.target.value).toFixed(1);

/* ---------------------------------------------------------------- carte */
const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
const map = new maplibregl.Map({
  container: 'map', attributionControl: false, center: [37.6, 48.65], zoom: 9, maxPitch: 60,
  style: { version: 8, glyphs: 'https://protomaps.github.io/basemaps-assets/fonts/{fontstack}/{range}.pbf',
    sources: { sat: { type: 'raster', tiles: [ESRI], tileSize: 256, maxzoom: 19, attribution: 'Imagerie © Esri, Maxar, Earthstar Geographics' } },
    layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#05080c' } },
             { id: 'sat', type: 'raster', source: 'sat', paint: { 'raster-saturation': -0.45, 'raster-brightness-max': 0.78, 'raster-contrast': 0.05 } }] }
});
map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right');
map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-right');
map.addControl(new maplibregl.AttributionControl({ compact: true, customAttribution: 'Ligne de contact : DeepStateMap · © OpenStreetMap (ODbL) · ESA WorldCover · Copernicus DEM' }), 'bottom-right');

function marker(kind) {
  const c = document.createElement('canvas'), s = 48; c.width = c.height = s; const g = c.getContext('2d');
  if (kind === 'robot') {
    g.translate(24, 24); g.shadowColor = '#2de0ff'; g.shadowBlur = 10; g.fillStyle = '#2de0ff'; g.strokeStyle = '#012a33'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(0, -16); g.lineTo(11, 12); g.lineTo(0, 6); g.lineTo(-11, 12); g.closePath(); g.fill(); g.stroke();
  } else if (kind === 'ghost') {
    g.translate(24, 24); g.strokeStyle = '#2fd9a0'; g.lineWidth = 2.5;
    g.beginPath(); g.moveTo(0, -14); g.lineTo(10, 11); g.lineTo(0, 5); g.lineTo(-10, 11); g.closePath(); g.stroke();
  } else if (kind === 'A' || kind === 'B') {
    g.shadowColor = 'rgba(0,0,0,.6)'; g.shadowBlur = 8; g.fillStyle = kind === 'A' ? '#2fd9a0' : '#ffb547';
    g.beginPath(); g.arc(24, 24, 14, 0, 7); g.fill(); g.shadowBlur = 0; g.lineWidth = 3; g.strokeStyle = '#05080c'; g.stroke();
    g.fillStyle = '#05080c'; g.font = 'bold 15px Segoe UI'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(kind, 24, 25);
  } else {                                                 // position amie : petit losange bleu
    g.translate(24, 24); g.rotate(Math.PI / 4); g.fillStyle = kind === 'depot' ? '#9fd3ff' : '#58b4ff'; g.strokeStyle = '#0a2238'; g.lineWidth = 2;
    g.fillRect(-7, -7, 14, 14); g.strokeRect(-7, -7, 14, 14);
  }
  return g.getImageData(0, 0, s, s);
}

/* calques : [cle, libelle, couches, visible par defaut, couleur, detailOnly] */
const LAYERS = [
  { k: 'front', lab: 'Ligne de contact', ids: ['front-glow', 'front-line'], on: true, col: '#ff4b4b' },
  { k: 'occ', lab: 'Zone occupée', ids: ['occ-fill'], on: true, col: 'rgba(255,75,75,.5)' },
  { k: 'allied', lab: 'Positions amies (fictives)', ids: ['allied-sym', 'allied-lbl'], on: true, col: '#58b4ff' },
  { k: 'places', lab: 'Localités', ids: ['places-lbl'], on: true, col: '#e9f0f6' },
  { k: 'roads', lab: 'Routes et pistes', ids: ['roads'], on: false, col: '#e0c070', detailOnly: true },
  { k: 'danger', lab: 'Dangerosité (proximité ligne)', ids: ['ov-danger'], on: false, col: '#ff7a00', detailOnly: true },
  { k: 'landcover', lab: 'Occupation du sol', ids: ['ov-landcover'], on: false, col: '#3c8f3c', detailOnly: true },
  { k: 'truth', lab: 'Trajectoire vraie (simulation)', ids: ['track-true', 'robot-true'], on: true, col: '#2fd9a0', detailOnly: true },
  { k: 'pf', lab: 'Particules du filtre', ids: ['particles'], on: false, col: '#ffffff', detailOnly: true },
  { k: 'scan', lab: 'Obstacles vus (LiDAR)', ids: ['scan'], on: true, col: '#ff5fa2', detailOnly: true },
  { k: 'lpath', lab: 'Chemin local planifié', ids: ['lpath'], on: true, col: '#ffffff', detailOnly: true },
];
function setLayer(L, vis) { L.ids.forEach(id => map.getLayer(id) && map.setLayoutProperty(id, 'visibility', vis ? 'visible' : 'none')); }
function buildLayers() {
  const box = $('layerList'); box.innerHTML = '';
  LAYERS.forEach(L => {
    const lab = document.createElement('label');
    lab.innerHTML = `<input type="checkbox" ${L.on ? 'checked' : ''}><i style="background:${L.col}"></i>${L.lab}`;
    lab.querySelector('input').onchange = e => { L.on = e.target.checked; setLayer(L, L.on); };
    box.appendChild(lab);
  });
}

async function loadRegion() {
  const R = await (await fetch('/api/region')).json(); S.region = R;
  const [lo0, la0, lo1, la1] = R.summary.bbox; LON0 = lo0; LAT0 = la0;
  MX = 111320 * Math.cos((la0 + la1) / 2 * Math.PI / 180); MY = 110574;
  const corners = [[lo0, la1], [lo1, la1], [lo1, la0], [lo0, la0]];
  ['robot', 'ghost', 'A', 'B', 'friend', 'depot'].forEach(k => map.addImage(k, marker(k), { pixelRatio: 2 }));
  ['landcover', 'danger'].forEach(k => {
    map.addSource('ov-' + k, { type: 'image', url: `/api/overlay/${k}.png`, coordinates: corners });
    map.addLayer({ id: 'ov-' + k, type: 'raster', source: 'ov-' + k, layout: { visibility: 'none' }, paint: { 'raster-opacity': 0.6 } });
  });
  map.addSource('roads', { type: 'geojson', data: '/api/layer/roads' });
  map.addLayer({ id: 'roads', type: 'line', source: 'roads', minzoom: 9, layout: { visibility: 'none' }, paint: { 'line-color': '#e0c070', 'line-width': 1, 'line-opacity': 0.6 } });
  const F = R.front;
  map.addSource('occ', { type: 'geojson', data: { type: 'Feature', geometry: F.occupied, properties: {} } });
  map.addLayer({ id: 'occ-fill', type: 'fill', source: 'occ', paint: { 'fill-color': '#ff4b4b', 'fill-opacity': 0.14 } });
  map.addSource('front', { type: 'geojson', data: { type: 'Feature', geometry: F.line, properties: {} } });
  map.addLayer({ id: 'front-glow', type: 'line', source: 'front', paint: { 'line-color': '#ff4b4b', 'line-width': 10, 'line-opacity': 0.15, 'line-blur': 5 } });
  map.addLayer({ id: 'front-line', type: 'line', source: 'front', paint: { 'line-color': '#ff5a5a', 'line-width': 2 } });
  map.addSource('places', { type: 'geojson', data: fc(R.places.filter(p => p.k !== 'village').map(p => pt([p.lon, p.lat], { n: p.n, r: p.k === 'city' ? 2 : 1 }))) });
  map.addLayer({ id: 'places-lbl', type: 'symbol', source: 'places', layout: { 'text-field': ['get', 'n'], 'text-font': ['Noto Sans Regular'], 'text-size': ['match', ['get', 'r'], 2, 13, 11] },
    paint: { 'text-color': '#dbe6ee', 'text-halo-color': '#000', 'text-halo-width': 1.3, 'text-opacity': 0.85 } });
  map.addSource('allied', { type: 'geojson', data: fc(R.allied.map(a => pt([a.lon, a.lat], a))) });
  map.addLayer({ id: 'allied-sym', type: 'symbol', source: 'allied', layout: { 'icon-image': ['match', ['get', 'kind'], 'depot', 'depot', 'friend'], 'icon-allow-overlap': true } });
  map.addLayer({ id: 'allied-lbl', type: 'symbol', source: 'allied', minzoom: 11, layout: { 'text-field': ['get', 'id'], 'text-font': ['Noto Sans Regular'], 'text-size': 10.5, 'text-offset': [0, 1.4] }, paint: { 'text-color': '#9fd3ff', 'text-halo-color': '#000', 'text-halo-width': 1.2 } });
  const gj = id => map.addSource(id, { type: 'geojson', data: fc() });
  ['route', 'ab', 'track-est', 'track-true', 'robot', 'robot-true', 'sigma', 'particles', 'scan', 'lpath'].forEach(gj);
  map.addLayer({ id: 'route-casing', type: 'line', source: 'route', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': '#02161c', 'line-width': 8, 'line-opacity': 0.7 } });
  map.addLayer({ id: 'route', type: 'line', source: 'route', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': '#2de0ff', 'line-width': 3.5, 'line-opacity': 0.9 } });
  map.addLayer({ id: 'lpath', type: 'line', source: 'lpath', layout: { visibility: 'none' }, paint: { 'line-color': '#fff', 'line-width': 1.5, 'line-dasharray': [1, 1] } });
  map.addLayer({ id: 'track-true', type: 'line', source: 'track-true', layout: { visibility: 'none' }, paint: { 'line-color': '#2fd9a0', 'line-width': 2, 'line-opacity': 0.8 } });
  map.addLayer({ id: 'track-est', type: 'line', source: 'track-est', paint: { 'line-color': '#ffffff', 'line-width': 3, 'line-opacity': 0.9 } });
  map.addLayer({ id: 'sigma-fill', type: 'fill', source: 'sigma', paint: { 'fill-color': '#2de0ff', 'fill-opacity': 0.14 } });
  map.addLayer({ id: 'sigma-line', type: 'line', source: 'sigma', paint: { 'line-color': '#2de0ff', 'line-width': 1, 'line-opacity': 0.6 } });
  map.addLayer({ id: 'particles', type: 'circle', source: 'particles', layout: { visibility: 'none' }, paint: { 'circle-radius': 1.3, 'circle-color': '#fff', 'circle-opacity': 0.6 } });
  map.addLayer({ id: 'scan', type: 'circle', source: 'scan', layout: { visibility: 'none' }, paint: { 'circle-radius': ['interpolate', ['linear'], ['zoom'], 14, 1, 19, 3], 'circle-color': '#ff5fa2' } });
  map.addLayer({ id: 'robot-true', type: 'symbol', source: 'robot-true', layout: { visibility: 'none', 'icon-image': 'ghost', 'icon-rotate': ['get', 'r'], 'icon-rotation-alignment': 'map', 'icon-allow-overlap': true } });
  map.addLayer({ id: 'robot', type: 'symbol', source: 'robot', layout: { 'icon-image': 'robot', 'icon-rotate': ['get', 'r'], 'icon-rotation-alignment': 'map', 'icon-allow-overlap': true } });
  map.addLayer({ id: 'ab', type: 'symbol', source: 'ab', layout: { 'icon-image': ['get', 'k'], 'icon-allow-overlap': true } });
  buildLayers();
  map.fitBounds([[lo0, la0], [lo1, la1]], { padding: { top: 80, bottom: 40, left: 400, right: 40 }, duration: 0 });
  R.allied.forEach(a => {
    const txt = `${a.id} — ${km(a.front_m)} de la ligne`;
    if (a.kind === 'depot') $('selA').appendChild(new Option(txt, a.id)); else $('selB').appendChild(new Option(txt, a.id));
  });
  const pick = (sel, k) => $(sel).onchange = e => { const a = R.allied.find(x => x.id === e.target.value); if (a) { setPoint(k, [a.lon, a.lat], a.id); } };
  pick('selA', 'A'); pick('selB', 'B');
  applyDetail();
  connect();                                     // flux temps reel une fois la carte prete
}
map.on('load', loadRegion);

/* ---------------------------------------------------------------- politiques de marche entrainees */
async function loadPolicies() {
  const P = await (await fetch('/api/policies')).json();
  $('benchNote').textContent = P.bench_desc ? '· arrivées sur ' + P.bench_desc : '';
  const box = $('policies'); box.innerHTML = '';
  P.policies.forEach(p => {
    const b = document.createElement('button'); b.className = 'pol'; b.dataset.v = p.id;
    const sc = p.bench ? `${p.bench.arrived}/${p.bench.n} · ${p.bench.falls} chutes` : 'non mesurée';
    b.innerHTML = `<b>${p.name}</b><span class="sc">${sc}</span><small>${p.note}</small>`;
    b.onclick = () => { S.policy = p.id; box.querySelectorAll('.pol').forEach(x => x.classList.toggle('on', x === b)); };
    box.appendChild(b);
  });
  const def = box.querySelector(`[data-v="${P.default}"]`); if (def) def.click();
}
loadPolicies();

/* ---------------------------------------------------------------- choix A / B */
async function pointInfo(lon, lat) { return (await fetch(`/api/point?lon=${lon}&lat=${lat}`)).json(); }
async function setPoint(k, ll, label) {
  const info = await pointInfo(...ll);
  if (info.status !== 'controlled') { toast(`Point refusé : zone ${info.status === 'occupied' ? 'occupée' : 'grise'}.`); return; }
  S[k] = ll; S['lab' + k] = label || '';
  const v = $('val' + k); v.classList.add('set');
  v.innerHTML = `${label ? `<b>${label}</b> · ` : ''}${ll[1].toFixed(4)}° N, ${ll[0].toFixed(4)}° E<br><small>${info.landcover} · ${info.alt_m} m · ligne à ${km(info.front_m)}</small>`;
  map.getSource('ab').setData(fc(['A', 'B'].filter(x => S[x]).map(x => pt(S[x], { k: x }))));
  if (S.A && S.B) computeRoute(); else { map.easeTo({ center: ll, zoom: Math.max(map.getZoom(), 11) }); $('hint').textContent = k === 'A' ? 'Choisir maintenant la destination.' : 'Choisir maintenant le départ.'; }
}
function startPick(k) {
  S.picking = k; document.body.classList.add('picking');
  document.querySelectorAll('[data-pick]').forEach(b => b.classList.toggle('on', b.dataset.pick === k));
  toast(k === 'A' ? 'Cliquer le point de départ sur la carte' : 'Cliquer la destination sur la carte');
}
document.querySelectorAll('[data-pick]').forEach(b => b.onclick = () => startPick(b.dataset.pick));
map.on('click', async e => {
  const ll = [e.lngLat.lng, e.lngLat.lat];
  if (S.picking) {
    const k = S.picking; S.picking = null; document.body.classList.remove('picking');
    document.querySelectorAll('[data-pick]').forEach(b => b.classList.remove('on'));
    $('toast').classList.add('hidden'); setPoint(k, ll); return;
  }
  if (S.mission) return;
  const f = map.queryRenderedFeatures(e.point, { layers: ['allied-sym'] })[0];
  const at = f ? f.geometry.coordinates : ll, lab = f ? f.properties.id : '';
  const info = await pointInfo(...at);
  const ok = info.status === 'controlled';
  const pop = new maplibregl.Popup({ maxWidth: '280px' }).setLngLat(at).setHTML(`<div class="pop">
    ${lab ? `<b>${lab}</b><br>` : ''}<span style="color:${ok ? '#2fd9a0' : '#ff7a7a'}">${{ controlled: 'Zone contrôlée', occupied: 'Zone occupée', grey: 'Zone grise' }[info.status]}</span>
    · ligne à ${km(Math.abs(info.front_m))}<br><span style="color:#8a9aa9">${info.landcover} · ${info.alt_m} m</span>
    ${ok ? '<div class="row"><button class="btn sm" id="popA">Départ ici</button><button class="btn sm" id="popB">Destination ici</button></div>' : ''}</div>`).addTo(map);
  setTimeout(() => { if ($('popA')) $('popA').onclick = () => { setPoint('A', at, lab); pop.remove(); };
                     if ($('popB')) $('popB').onclick = () => { setPoint('B', at, lab); pop.remove(); }; }, 0);
});

/* ---------------------------------------------------------------- itineraire */
const SPEED = { go2: 0.5, go1: 0.5, g1: 0.45, point: 0.45 };      // m/s moyens indicatifs (missions simulees)
function routeBox(r) {
  const eta = r.length_m / (SPEED[S.mode] || 0.45);
  $('routeBox').innerHTML = `<div class="big">${km(r.length_m)} · ${fmtT(eta)}</div>
    <div class="sub">${r.cover_pct} % sous couvert · ligne de contact à ${km(r.front_min_m)} au plus près · +${r.climb_m} m de dénivelé</div>
    ${r.length_m > 3000 && S.mode !== 'point' ? '<div class="sub" style="color:#ffb547">Long trajet : la simulation physique prendra du temps (accélération réglable en mode détaillé).</div>' : ''}`;
}
async function computeRoute() {
  const box = $('routeBox'); box.classList.remove('hidden'); box.innerHTML = '<div class="sub">Calcul de l’itinéraire…</div>';
  const r = await (await fetch('/api/route', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ a: S.A, b: S.B, profile: S.profile }) })).json();
  if (!r.ok) { box.innerHTML = `<span class="err">${r.error}</span>`; S.route = null; $('bStart').disabled = true; map.getSource('route').setData(fc()); return; }
  S.route = r; routeBox(r);
  map.getSource('route').setData(fc([ln(r.coords)]));
  const b = new maplibregl.LngLatBounds(); r.coords.forEach(c => b.extend(c));
  map.fitBounds(b, { padding: { top: 100, bottom: 60, left: 420, right: detail.checked ? 300 : 60 }, maxZoom: 15 });
  $('bStart').disabled = false; $('hint').textContent = 'Itinéraire prêt.';
}

/* ---------------------------------------------------------------- mission */
async function ctl(action, value) { if (!S.mission) return; return (await fetch('/api/mission/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action, value }) })).json(); }
$('bStart').onclick = async () => {
  if (!S.route) return;
  const body = { xy: S.route.xy, mode: S.mode, level: S.level, policy: S.mode === 'go2' ? (S.policy || '') : '',
                 scene: $('scene3d').checked ? 'real' : 'simple', delivery: $('delivery').checked, payload_kg: +$('payload').value,
                 speed: +$('speed').value, seed: Math.floor(Math.random() * 1000), target: S.labB };
  const r = await fetch('/api/mission/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) { toast((await r.json()).detail || 'Refusé'); return; }
  resetMission(); S.mission = true; showRun(true);
};
$('bPause').onclick = async () => { const r = await ctl('pause'); $('bPause').textContent = r && r.paused ? 'Reprendre' : 'Pause'; };
$('bStop').onclick = () => ctl('stop');
$('bNew').onclick = () => { S.mission = false; showRun(false); resetMission(); setState('PRÊT', ''); };
$('speed').onchange = e => ctl('speed', +e.target.value);
$('bReport').onclick = async () => {
  const r = await (await fetch('/api/mission/report')).json();
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(r, null, 1)], { type: 'application/json' }));
  a.download = `talos_mission_${new Date().toISOString().slice(0, 19).replace(/:/g, '')}.json`; a.click();
};
function showRun(on) {
  $('plan').classList.toggle('hidden', on); $('run').classList.toggle('hidden', !on);
  $('bNew').classList.add('hidden'); $('bPause').classList.remove('hidden'); $('bStop').classList.remove('hidden');
  applyDetail();
}
function resetMission() {
  Object.assign(S, { trackE: [], trackT: [], err: [], events: [], total: null });
  $('log').innerHTML = ''; $('last').innerHTML = ''; lastLog = null;
  ['track-est', 'track-true', 'robot', 'robot-true', 'sigma', 'particles', 'scan', 'lpath'].forEach(s => map.getSource(s) && map.getSource(s).setData(fc()));
}
function setState(t, cls) { const p = $('state'); p.textContent = t; p.className = 'pill ' + cls; }

/* ---------------------------------------------------------------- temps reel */
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $('link').textContent = '● Liaison'; $('link').className = 'chip ok'; };
  ws.onclose = () => { $('link').textContent = '○ Liaison perdue'; $('link').className = 'chip red'; setTimeout(connect, 1500); };
  ws.onmessage = e => { const m = JSON.parse(e.data);
    if (m.type === 'reset') { resetMission(); window.LIDAR && LIDAR.reset(); return; }
    if (m.type === 'tick') { tick(m); if (window.LIDAR) { if (m.cloud && m.cloud.length) LIDAR.add(m.cloud); if (m.state) LIDAR.setRobot(m.state); } } };
}
let lastFollow = 0;
function tick(m) {
  const st = m.state || {};
  if (!S.mission && !st.est && !m.route) return;
  if (!S.mission) { S.mission = true; showRun(true); }
  if (m.route) {
    S.runMode = m.route.mode;
    map.getSource('route').setData(fc([ln(m.route.coords)]));
    const c = m.route.coords; map.getSource('ab').setData(fc([pt(c[0], { k: 'A' }), pt(c[c.length - 1], { k: 'B' })]));
    const bb = new maplibregl.LngLatBounds(); c.forEach(q => bb.extend(q));
    map.fitBounds(bb, { padding: { top: 100, bottom: 60, left: 420, right: detail.checked ? 420 : 60 }, maxZoom: 16 });
    applyDetail();
    if (['go2', 'go1', 'g1'].includes(m.route.mode) && !$('mjimg').src.includes('mjpg')) $('mjimg').src = '/api/mujoco.mjpg?' + Date.now();
  }
  (m.track || []).forEach(r => { S.trackE.push([r[0], r[1]]); S.trackT.push([r[2], r[3]]); });
  (m.err || []).forEach(r => S.err.push(r));
  (m.events || []).forEach(addLog);
  if (st.est) {
    const rot = a => 90 - a * 180 / Math.PI;
    map.getSource('track-est').setData(fc([ln(S.trackE)]));
    map.getSource('track-true').setData(fc([ln(S.trackT)]));
    map.getSource('robot').setData(fc([pt(st.est, { r: rot(st.eyaw) })]));
    map.getSource('robot-true').setData(fc([pt(st.true, { r: rot(st.yaw) })]));
    map.getSource('sigma').setData(fc([circle(st.est[0], st.est[1], Math.max(2 * st.sigma, 1.5))]));
    if (detail.checked) {
      map.getSource('particles').setData(fc((m.particles || []).map(p => pt(toLL(...p)))));
      map.getSource('scan').setData(fc((m.scan || []).map(p => pt(toLL(...p)))));
      map.getSource('lpath').setData(fc(m.path && m.path.length ? [ln(m.path.map(p => toLL(...p)))] : []));
    }
    if (performance.now() - lastFollow > 2500) { lastFollow = performance.now(); if (!map.getBounds().contains(st.est)) map.easeTo({ center: st.est }); }
    if (S.total == null && st.remaining_m) S.total = st.remaining_m;
    kpis(st);
  }
  $('simt').textContent = 'T+' + clock(st.t);
  const ph = st.phase || 'NAV';
  if (st.final) {
    const ok = /accompli|arriv/.test(st.status || '');
    $('phase').textContent = ok ? 'Mission accomplie' : 'Mission interrompue';
    setState(ok ? 'MISSION ACCOMPLIE' : String(st.status || 'FIN').toUpperCase(), ok ? 'ok' : 'bad');
    $('bPause').classList.add('hidden'); $('bStop').classList.add('hidden'); $('bNew').classList.remove('hidden');
  } else if (st.est) {
    $('phase').textContent = PHASE[ph] || ph; setState('EN MISSION · ' + (PHASE[ph] || ph).toUpperCase(), 'run');
  } else { $('phase').textContent = st.status || 'Préparation'; setState('PRÉPARATION', 'run'); }
}
function kpis(s) {
  const set = (id, v, cls = '') => { $(id).textContent = v; $(id).parentElement.className = 'k ' + cls; };
  set('kRem', km(s.remaining_m));
  set('kEta', fmtT(s.eta_s));
  set('kSig', '± ' + (2 * s.sigma).toFixed(1).replace('.', ',') + ' m', s.sigma > 3 ? 'warn' : 'good');
  set('kBat', Math.round(s.battery_pct) + ' %', s.battery_pct < 25 ? 'bad' : s.battery_pct < 40 ? 'warn' : '');
  if (S.total) $('prog').style.width = Math.min(100, 100 * (1 - s.remaining_m / S.total)).toFixed(1) + '%';
  if (detail.checked) {
    const k = (v, l, cls = '') => `<div class="k ${cls}"><b>${v}</b><span>${l}</span></div>`;
    $('kMore').innerHTML = k(s.err.toFixed(1).replace('.', ',') + ' m', 'erreur vraie', s.err > 5 ? 'bad' : s.err < 2 ? 'good' : 'warn') +
      k(s.v.toFixed(2).replace('.', ',') + ' m/s', 'vitesse') + k(km(s.front_m), 'ligne', s.front_m < 2000 ? 'bad' : s.front_m < 4000 ? 'warn' : '') +
      k('+' + s.dT.toFixed(0) + ' K', 'thermique') + k(s.payload.toFixed(1).replace('.', ',') + ' kg', 'charge') +
      k(`${s.leg}/${s.legs}`, 'tronçon') + k(s.replans, 'replanif.') + k(s.contacts, 'contacts', s.contacts ? 'warn' : '') + k(fmtT(s.wall_s), 'calcul');
    errChart();
  }
}
let CH = null;
function errChart() {
  if (!S.err.length) return;
  const d = S.err.map(r => ({ x: r[0] / 60, y: r[1] })), sg = S.err.map(r => ({ x: r[0] / 60, y: 2 * r[2] }));
  if (!CH) CH = new Chart($('errChart'), { type: 'line', data: { datasets: [
      { label: 'erreur vraie', data: d, borderColor: '#2fd9a0', pointRadius: 0, borderWidth: 1.5 },
      { label: '± 2σ annoncé', data: sg, borderColor: '#2de0ff', borderDash: [4, 3], pointRadius: 0, borderWidth: 1.2 }] },
    options: { animation: false, maintainAspectRatio: false, plugins: { legend: { labels: { color: '#8a9aa9', boxWidth: 10, font: { size: 10 } } } },
      scales: { x: { type: 'linear', ticks: { color: '#5d6d7c', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,.04)' }, title: { display: true, text: 'min', color: '#5d6d7c', font: { size: 10 } } },
                y: { ticks: { color: '#5d6d7c', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,.04)' }, title: { display: true, text: 'm', color: '#5d6d7c', font: { size: 10 } } } } } });
  else { CH.data.datasets[0].data = d; CH.data.datasets[1].data = sg; CH.update('none'); }
}
let lastLog = null;
function addLog(e) {
  S.events.push(e);
  if (['delivery', 'anomaly', 'contact', 'error'].includes(e.type) || (e.type === 'info' && !/tron.on/.test(e.text)))
    $('last').innerHTML = `<b>${clock(e.t)}</b> ${e.text}`;
  if (lastLog && lastLog.text === e.text) {                    // messages repetes : un seul, avec compteur
    lastLog.n += 1; lastLog.el.querySelector('time').textContent = clock(e.t);
    lastLog.el.querySelector('em').textContent = '× ' + lastLog.n; return;
  }
  const d = document.createElement('div'); d.className = e.type; d.innerHTML = `<time>${clock(e.t)}</time>${e.text}<em></em>`;
  lastLog = { text: e.text, n: 1, el: d };
  if (e.lon) { d.style.cursor = 'pointer'; d.onclick = () => map.flyTo({ center: [e.lon, e.lat], zoom: 17 }); }
  $('log').prepend(d); while ($('log').childNodes.length > 300) $('log').lastChild.remove();
}

/* credits */
$('bCred').onclick = () => $('credits').classList.toggle('hidden');
$('bCredX').onclick = () => $('credits').classList.add('hidden');

/* Carte LiDAR 3D dense (onglet « LiDAR 3D ») : points recus par le WebSocket (tick.cloud = [x, y, z, h_sol, sol]),
   repere global estime ; x = est, y = nord, z = altitude. three.js : x -> x, nord -> -z, altitude -> y. */
import * as THREE from 'three';
import { OrbitControls } from '/web/vendor/OrbitControls.js';

const $ = id => document.getElementById(id);
const cv = $('lidarCanvas');
const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, preserveDrawingBuffer: true });
renderer.setClearColor(0x06090d);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x06090d, 60, 180);
const cam = new THREE.PerspectiveCamera(55, 1, 0.1, 2000);
cam.position.set(-18, 14, 18);
const ctrl = new OrbitControls(cam, cv);
ctrl.enableDamping = true; ctrl.maxPolarAngle = Math.PI * 0.495;

const MAXP = 2500000;
const geo = new THREE.BufferGeometry();
const pos = new Float32Array(MAXP * 3), col = new Float32Array(MAXP * 3);
geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
geo.setDrawRange(0, 0);
const mat = new THREE.PointsMaterial({ size: 0.09, vertexColors: true, sizeAttenuation: true });
scene.add(new THREE.Points(geo, mat));

const robot = new THREE.Group();
const body = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.25, 0.3), new THREE.MeshBasicMaterial({ color: 0x2de0ff }));
const nose = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.3, 12), new THREE.MeshBasicMaterial({ color: 0xffffff }));
nose.rotation.z = -Math.PI / 2; nose.position.x = 0.5; robot.add(body, nose); scene.add(robot);
const ring = new THREE.Mesh(new THREE.RingGeometry(0.95, 1.05, 48), new THREE.MeshBasicMaterial({ color: 0x2de0ff, side: THREE.DoubleSide, transparent: true, opacity: 0.55 }));
ring.rotation.x = -Math.PI / 2; scene.add(ring);
const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x2de0ff }));
scene.add(trail);

let O = null, n = 0, nGround = 0, zLo = null, zHi = null, rz = 0;
const trailPts = [];
const C = new THREE.Color();
/* couleurs : sol = ombrage terre/herbe selon l'altitude ; le reste selon la hauteur au-dessus du sol
   (rochers et herbes basses -> jaune, troncs -> orange/rouge, couronnes -> vert) */
function colorOf(p) {
  const h = p[3];
  if (p[4] || h < 0.12) {
    const a = zHi > zLo ? (p[2] - zLo) / (zHi - zLo) : 0.5;
    C.setRGB(0.20 + 0.22 * a, 0.22 + 0.20 * a, 0.16 + 0.10 * a);
  } else if (h < 0.6) C.setRGB(0.93, 0.80, 0.30);
  else if (h < 2.5) C.setRGB(0.95, 0.45 - 0.08 * (h - 0.6), 0.18);
  else { const a = Math.min(1, (h - 2.5) / 9); C.setRGB(0.25 - 0.1 * a, 0.75 - 0.25 * a, 0.35 - 0.1 * a); }
  return C;
}
function add(list) {
  if (!list.length) return;
  if (!O) { O = [list[0][0], list[0][1], list[0][2] - list[0][3]]; }
  for (const p of list) { if (p[4]) { if (zLo === null) { zLo = p[2] - 1; zHi = p[2] + 1; } zLo = Math.min(zLo, p[2]); zHi = Math.max(zHi, p[2]); } }
  for (const p of list) {
    if (n >= MAXP) break;
    const i = n * 3;
    pos[i] = p[0] - O[0]; pos[i + 1] = p[2] - O[2]; pos[i + 2] = -(p[1] - O[1]);
    const c = colorOf(p); col[i] = c.r; col[i + 1] = c.g; col[i + 2] = c.b;
    n++; if (p[4]) nGround++;
  }
  geo.setDrawRange(0, n);
  geo.attributes.position.needsUpdate = true; geo.attributes.color.needsUpdate = true;
  geo.computeBoundingSphere();
  $('lidarInfo').textContent = `${n.toLocaleString('fr')} points · sol ${nGround.toLocaleString('fr')} · obstacles et végétation ${(n - nGround).toLocaleString('fr')}`;
}
function setRobot(st) {
  if (!O || !st || !st.est_xy) return;
  const x = st.est_xy[0] - O[0], z = -(st.est_xy[1] - O[1]);
  /* altitude : moyenne des points de sol proches (la carte ne connait que ce qu'elle a vu) */
  let s = 0, k = 0;
  for (let i = Math.max(0, n - 40000); i < n; i++) { const dx = pos[i * 3] - x, dz = pos[i * 3 + 2] - z; if (dx * dx + dz * dz < 2.5 && col[i * 3] < 0.5) { s += pos[i * 3 + 1]; k++; } }
  if (k) rz = s / k;
  robot.position.set(x, rz + 0.35, z); robot.rotation.set(0, st.eyaw, 0);
  ring.position.set(x, rz + 0.05, z); ring.scale.setScalar(Math.max(0.6, 2 * (st.sigma || 0.5)));
  trailPts.push(new THREE.Vector3(x, rz + 0.08, z)); if (trailPts.length > 4000) trailPts.shift();
  trail.geometry.setFromPoints(trailPts);
  if ($('lidarFollow').checked) { const t = new THREE.Vector3(x, rz, z), d = t.clone().sub(ctrl.target); ctrl.target.add(d); cam.position.add(d); }
}
function reset() { n = 0; nGround = 0; O = null; zLo = zHi = null; trailPts.length = 0; geo.setDrawRange(0, 0); $('lidarInfo').textContent = 'En attente des premiers balayages…'; }
$('lidarSize').oninput = e => { mat.size = +e.target.value; };
function loop() {
  const panel = $('lidar');
  if (panel.offsetWidth > 0 && panel.offsetHeight > 0) {
    const r = cv.getBoundingClientRect();
    if (r.width && (cv.width !== Math.round(r.width * devicePixelRatio) || cv.height !== Math.round(r.height * devicePixelRatio))) {
      renderer.setPixelRatio(devicePixelRatio); renderer.setSize(r.width, r.height, false);
      cam.aspect = r.width / r.height; cam.updateProjectionMatrix();
    }
    ctrl.update(); renderer.render(scene, cam);
  }
  requestAnimationFrame(loop);
}
loop();
window.LIDAR = { add, setRobot, reset, _dbg: () => ({ n, O, target: ctrl.target.toArray(), cam: cam.position.toArray(), bs: geo.boundingSphere && [geo.boundingSphere.center.toArray(), geo.boundingSphere.radius], w: cv.width, h: cv.height }) };

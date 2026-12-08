// DeepUS-Nav demo: replay a recorded closed-loop episode of both controllers.
// Everything drawn is read from docs/demo/data (scripts/report/export_web_demo.py):
// the patient's meshes, each controller's 81 logged probe poses, its B-mode frames
// and its true distance to the goal. Nothing is simulated in the browser.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

const DATA = "demo/data/";
const COLOURS = { atlas: 0x5b8fc7, wm: 0xee6677, gold: 0xe0b048 };
const CSS = { atlas: "#5b8fc7", wm: "#ee6677", gold: "#e0b048", grid: "#243047", muted: "#94a0b4" };
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- the 3-D view
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
view.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 5, 5000);
camera.position.set(-780, 340, 40);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 25, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 180;
controls.maxDistance = 1400;

scene.add(new THREE.HemisphereLight(0xe6eeff, 0x141a26, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 2.0);
key.position.set(-300, 600, -200);
scene.add(key);
const rim = new THREE.DirectionalLight(0xbfd4ff, 0.9);
rim.position.set(300, 200, 500);
scene.add(rim);

function resize() {
  const w = view.clientWidth;
  const h = view.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);

// ---------------------------------------------------------------- loading
const anatomy = new THREE.Group();
scene.add(anatomy);
let episode = null; // { manifest, buffer, sprites, controllers }
const actors = {};

function typed(buffer, meta) {
  const ctor = meta.dtype === "float32" ? Float32Array : Uint32Array;
  return new ctor(buffer, meta.offset, meta.length);
}

function material(kind) {
  if (kind === "skin")
    return new THREE.MeshStandardMaterial({
      color: 0xeee4db, roughness: 0.5, metalness: 0, transparent: true, opacity: 0.2,
      depthWrite: false, side: THREE.DoubleSide,
    });
  if (kind === "target")
    return new THREE.MeshStandardMaterial({ color: COLOURS.gold, roughness: 0.45, emissive: 0x3a2806 });
  if (kind === "spine") return new THREE.MeshStandardMaterial({ color: 0xeae3d4, roughness: 0.6 });
  return new THREE.MeshStandardMaterial({
    color: 0xd6d0c4, roughness: 0.7, transparent: true, opacity: 0.32, depthWrite: false,
  });
}

function probe(colour) {
  const group = new THREE.Group();
  const tint = new THREE.Color(0xeef0f3).lerp(new THREE.Color(colour), 0.16);
  const plastic = new THREE.MeshStandardMaterial({ color: tint, roughness: 0.35, metalness: 0.05, transparent: true, opacity: 0.8 });
  const add = (geom, mat, z) => {
    const m = new THREE.Mesh(geom, mat);
    m.position.z = z;
    group.add(m);
  };
  add(new RoundedBoxGeometry(78, 19, 22, 4, 4), plastic, -11);
  add(new RoundedBoxGeometry(54, 17, 18, 4, 4), plastic, -27);
  add(new RoundedBoxGeometry(28, 19, 46, 4, 6), plastic, -56);
  add(new RoundedBoxGeometry(30, 20.6, 5, 2, 1.5), new THREE.MeshStandardMaterial({ color: colour, roughness: 0.4 }), -38);
  // the image plane: 75 mm wide, 100 mm deep, hanging from the probe face
  const canvas = document.createElement("canvas");
  canvas.width = 150;
  canvas.height = 200;
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(75, 100).rotateX(-Math.PI / 2).translate(0, 0, 50),
    new THREE.MeshBasicMaterial({ map: tex, alphaMap: tex, transparent: true, side: THREE.DoubleSide, depthWrite: false })
  );
  group.add(plane);
  const frame = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(
      [[-37.5, 0, 0], [37.5, 0, 0], [37.5, 0, 100], [-37.5, 0, 100]].map((p) => new THREE.Vector3(...p))
    ),
    new THREE.LineBasicMaterial({ color: 0xc8d0dc, transparent: true, opacity: 0.7 })
  );
  group.add(frame);
  group.matrixAutoUpdate = false;
  return { group, canvas, tex, plane, frame };
}

async function load(tag) {
  $("status").textContent = "Loading the patient…";
  const manifest = await (await fetch(`${DATA}${tag}.json`)).json();
  const buffer = await (await fetch(`${DATA}${manifest.bin}`)).arrayBuffer();
  const sprites = {};
  await Promise.all(
    Object.entries(manifest.controllers).map(
      ([k, c]) =>
        new Promise((res) => {
          const img = new Image();
          img.onload = () => res((sprites[k] = img));
          img.src = DATA + c.sprite;
        })
    )
  );
  anatomy.clear();
  for (const [name, m] of Object.entries(manifest.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(typed(buffer, m.positions), 3));
    g.setIndex(new THREE.BufferAttribute(typed(buffer, m.index), 1));
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, material(m.kind));
    mesh.name = name;
    mesh.renderOrder = m.kind === "skin" ? 3 : m.kind === "context" ? 2 : 0;
    if (m.kind === "skin") mesh.visible = $("skin").checked;
    anatomy.add(mesh);
  }
  const gp = manifest.goal_plane.map((p) => new THREE.Vector3(...p));
  anatomy.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(gp), new THREE.LineBasicMaterial({ color: COLOURS.gold })));
  const fill = new THREE.BufferGeometry().setFromPoints([gp[0], gp[1], gp[2], gp[0], gp[2], gp[3]]);
  anatomy.add(
    new THREE.Mesh(fill, new THREE.MeshBasicMaterial({ color: COLOURS.gold, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }))
  );

  const controllers = {};
  for (const [k, c] of Object.entries(manifest.controllers)) {
    const poses = typed(buffer, c.poses);
    if (!actors[k]) {
      actors[k] = probe(COLOURS[k]);
      scene.add(actors[k].group);
    }
    controllers[k] = { ...c, poses };
  }
  episode = { manifest, sprites, controllers, n: Math.min(...Object.values(controllers).map((c) => c.n)) };
  $("step").max = episode.n - 1;
  $("episode-tag").textContent = manifest.label;
  $("status").textContent = "Same start, same encoder, same planner";
  setStep(0);
}

// ---------------------------------------------------------------- one step
let step = 0;
const paths = {};

function poseMatrix(c, i) {
  const p = c.poses.subarray(16 * i, 16 * i + 16); // row-major T_display_from_probe
  return new THREE.Matrix4().set(...p);
}

function drawFrame(canvas, sprite, c, i) {
  const [w, h] = c.tile;
  const col = i % c.cols;
  const row = Math.floor(i / c.cols);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false; // an integer zoom of the simulated pixels, no blur
  ctx.drawImage(sprite, col * w, row * h, w, h, 0, 0, canvas.width, canvas.height);
}

function setStep(i) {
  if (!episode) return;
  step = Math.max(0, Math.min(episode.n - 1, i));
  $("step").value = step;
  $("step-v").textContent = `step ${step} / ${episode.n - 1}`;
  for (const [k, c] of Object.entries(episode.controllers)) {
    const a = actors[k];
    a.group.matrix.copy(poseMatrix(c, step));
    a.group.matrixWorldNeedsUpdate = true;
    drawFrame(a.canvas, episode.sprites[k], c, step);
    a.tex.needsUpdate = true;
    drawFrame($(`frame-${k}`), episode.sprites[k], c, step);
    $(`err-${k}`).textContent = `${c.err[step].toFixed(1)} mm`;
    // the path so far, lifted 1.5 mm out of the skin (the probe's -z)
    if (paths[k]) {
      scene.remove(paths[k]);
      paths[k].geometry.dispose();
    }
    if (step > 0) {
      const curve = new THREE.CurvePath();
      const pts = [];
      for (let j = 0; j <= step; j++) {
        const m = poseMatrix(c, j).elements; // column-major
        pts.push(new THREE.Vector3(m[12] - 1.5 * m[8], m[13] - 1.5 * m[9], m[14] - 1.5 * m[10]));
      }
      for (let j = 1; j < pts.length; j++) curve.add(new THREE.LineCurve3(pts[j - 1], pts[j]));
      paths[k] = new THREE.Mesh(
        new THREE.TubeGeometry(curve, Math.max(2, 4 * step), 1.3, 8, false),
        new THREE.MeshStandardMaterial({ color: COLOURS[k], roughness: 0.4, emissive: COLOURS[k], emissiveIntensity: 0.25 })
      );
      scene.add(paths[k]);
    }
  }
  drawChart();
}

// ---------------------------------------------------------------- the chart
function drawChart() {
  const canvas = $("chart");
  const dpr = Math.min(window.devicePixelRatio, 2);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const pad = { l: 34, r: 10, t: 8, b: 22 };
  const all = Object.values(episode.controllers).flatMap((c) => c.err);
  const ymax = Math.ceil(Math.max(...all) / 20) * 20;
  const X = (s) => pad.l + ((W - pad.l - pad.r) * s) / (episode.n - 1);
  const Y = (v) => H - pad.b - ((H - pad.t - pad.b) * v) / ymax;
  ctx.font = "11px -apple-system, Segoe UI, sans-serif";
  ctx.fillStyle = CSS.muted;
  ctx.strokeStyle = CSS.grid;
  ctx.lineWidth = 1;
  for (let v = 0; v <= ymax; v += 20) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(W - pad.r, Y(v));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${v}`, pad.l - 6, Y(v) + 4);
  }
  ctx.setLineDash([3, 4]);
  ctx.strokeStyle = "rgba(224,176,72,0.7)";
  ctx.beginPath();
  ctx.moveTo(pad.l, Y(30));
  ctx.lineTo(W - pad.r, Y(30));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.textAlign = "left";
  ctx.fillStyle = "rgba(224,176,72,0.85)";
  ctx.fillText("30 mm", pad.l + 4, Y(30) - 4);
  for (const [k, c] of Object.entries(episode.controllers)) {
    for (const [upto, alpha, width] of [[episode.n - 1, 0.18, 1.5], [step, 1, 2.2]]) {
      ctx.strokeStyle = CSS[k];
      ctx.globalAlpha = alpha;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (let s = 0; s <= upto; s++) (s ? ctx.lineTo : ctx.moveTo).call(ctx, X(s), Y(c.err[s]));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = CSS[k];
    ctx.beginPath();
    ctx.arc(X(step), Y(c.err[step]), 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.fillStyle = CSS.muted;
  ctx.textAlign = "center";
  ctx.fillText("step", W / 2, H - 4);
}

// ---------------------------------------------------------------- playback
let playing = false;
let last = 0;
let acc = 0;
$("play").onclick = () => {
  if (!episode) return;
  if (!playing && step >= episode.n - 1) setStep(0);
  playing = !playing;
  $("play").textContent = playing ? "Pause" : "Play";
};
$("step").oninput = (e) => {
  playing = false;
  $("play").textContent = "Play";
  setStep(+e.target.value);
};
$("skin").onchange = (e) => anatomy.children.forEach((m) => m.name === "skin" && (m.visible = e.target.checked));
$("planes").onchange = (e) =>
  Object.values(actors).forEach((a) => {
    a.plane.visible = e.target.checked;
    a.frame.visible = e.target.checked;
  });
$("episode").onchange = (e) => load(e.target.value);
window.addEventListener("resize", () => episode && drawChart());

function tick(t) {
  requestAnimationFrame(tick);
  const dt = Math.min(0.1, (t - last) / 1000);
  last = t;
  if (playing && episode) {
    acc += dt * +$("speed").value;
    if (acc >= 1) {
      const n = Math.floor(acc);
      acc -= n;
      setStep(step + n);
      if (step >= episode.n - 1) {
        playing = false;
        $("play").textContent = "Replay";
      }
    }
  }
  controls.update();
  renderer.render(scene, camera);
}

(async () => {
  resize();
  const index = await (await fetch(`${DATA}index.json`)).json();
  for (const e of index) $("episode").add(new Option(e.label, e.tag));
  $("episode").hidden = index.length < 2;
  await load(index[0].tag);
  const q = new URLSearchParams(location.search);
  if (q.has("step")) setStep(+q.get("step"));
  requestAnimationFrame(tick);
})();

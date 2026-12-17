// DeepUS-Nav: one recorded closed-loop episode of both methods, replayed in 3-D.
// Every probe pose, image and distance is read from demo/data, written by
// scripts/report/export_web_demo.py; the arm is display only (inverse kinematics).
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { bytes, createStage, fail, fit, glass, reduced, unpackMesh } from "./stage.js";

const $ = (id) => document.getElementById(id);
const KEYS = ["atlas", "wm"];
const CSS = { atlas: "#6fabec", wm: "#f08394", gold: "#ecba55" };
const REACH = 30; // mm, the reach radius of the evaluation
const RATE = 5; // logged steps per second
const MOVE = 0.72; // the share of a step spent moving, then a short rest, as the robot does
const HOLD = 2.6; // seconds on the last step before it starts over

const box = $("stage");
try {
  await start();
} catch (err) {
  fail(box, err);
}

async function start() {
  const image = (src) => new Promise((ok, no) => Object.assign(new Image(), { onload: (e) => ok(e.target), onerror: no, src }));
  const [meta, bin, atlasImg, wmImg] = await Promise.all([
    fetch("demo/data/episode.json").then((r) => r.json()),
    bytes("demo/data/episode.bin.gz"),
    image("demo/data/atlas.jpg"),
    image("demo/data/wm.jpg"),
  ]);
  const sprites = { atlas: atlasImg, wm: wmImg };
  const runs = meta.controllers;
  const N = runs.atlas.n;

  // ---------------------------------------------------------------- the room
  const stage = createStage(box, { position: [1.98, -0.92, 1.38], target: [0.33, 0.0, 0.475], fov: 25, shadow: 1.1, distance: [0.7, 3.4], light: [1.2, -1.5, 2.6] });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.25, radius: 3.6, centre: [0.3, 0] });

  const [x0, x1, y0, y1] = meta.bounds;
  const top = meta.couch;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const add = (geometry, material, x, y, z, { cast = true, receive = true } = {}) => {
    const m = new THREE.Mesh(geometry, material);
    m.position.set(x, y, z);
    m.castShadow = cast;
    m.receiveShadow = receive;
    scene.add(m);
    return m;
  };
  const leather = new THREE.MeshStandardMaterial({ color: 0x3a4350, roughness: 0.62 });
  const steel = new THREE.MeshStandardMaterial({ color: 0xaeb6c0, roughness: 0.35, metalness: 0.7 });
  const lx = x1 - x0 + 0.08;
  const ly = y1 - y0 + 0.16;
  add(new RoundedBoxGeometry(lx, ly, 0.06, 5, 0.024), leather, cx, cy, top - 0.03);
  add(new RoundedBoxGeometry(lx - 0.05, ly - 0.05, 0.022, 2, 0.006), steel, cx, cy, top - 0.071);
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) add(new THREE.CylinderGeometry(0.013, 0.013, top - 0.08, 24).rotateX(Math.PI / 2), steel, cx + sx * (lx / 2 - 0.05), cy + sy * (ly / 2 - 0.06), (top - 0.08) / 2);

  // ---------------------------------------------------------------- the patient
  const bone = new THREE.MeshStandardMaterial({ color: 0xf0e7d6, roughness: 0.62 });
  const gold = new THREE.MeshStandardMaterial({ color: 0xe6ad3e, roughness: 0.45, emissive: 0xe09a1c, emissiveIntensity: 0.1 });
  for (const [name, m] of Object.entries(meta.bones)) {
    const mesh = new THREE.Mesh(unpackMesh(bin, m), name === "L4" ? gold : bone);
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
  }
  const skin = new THREE.Mesh(unpackMesh(bin, meta.skin), glass({ color: 0xd6e6f7, clear: 0.045, edge: 0.62, power: 2.1, ends: { axis: "y", lo: y0, hi: y1, over: 0.07 } }));
  skin.renderOrder = 5;
  scene.add(skin);

  // the target: the imaging plane through L4
  const corner = meta.goal.map((p) => new THREE.Vector3(...p));
  const planeFill = new THREE.Mesh(
    new THREE.BufferGeometry().setFromPoints([corner[0], corner[1], corner[2], corner[0], corner[2], corner[3]]),
    new THREE.MeshBasicMaterial({ color: CSS.gold, transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false }),
  );
  planeFill.renderOrder = 3;
  scene.add(planeFill);
  const edgeMat = new THREE.MeshBasicMaterial({ color: CSS.gold });
  for (let i = 0; i < 4; i++) scene.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(corner[i], corner[(i + 1) % 4]), 1, 0.0009, 8), edgeMat));

  // ---------------------------------------------------------------- the arm
  const white = new THREE.MeshStandardMaterial({ color: 0xf4f6f8, roughness: 0.36 });
  const links = meta.arm.links.map((l) => {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    for (const p of l.parts) {
      const bright = Math.min(...p.rgb) > 0.8;
      const mat = bright ? white : new THREE.MeshStandardMaterial({ color: new THREE.Color(...p.rgb).multiplyScalar(0.5), roughness: 0.42 });
      const m = new THREE.Mesh(unpackMesh(bin, p), mat);
      m.castShadow = m.receiveShadow = true;
      g.add(m);
    }
    scene.add(g);
    return { g, T: new THREE.Matrix4().set(...l.T), joint: l.joint };
  });
  const toolT = new THREE.Matrix4().set(...meta.arm.tool);
  const M = new THREE.Matrix4();
  const Rz = new THREE.Matrix4();
  function forward(q, out) {
    M.identity();
    let k = 0;
    for (const l of links) {
      M.multiply(l.T);
      if (l.joint) M.multiply(Rz.makeRotationZ(q[k++]));
      l.g.matrix.copy(M);
      l.g.matrixWorldNeedsUpdate = true;
    }
    out.multiplyMatrices(M, toolT);
  }

  // ---------------------------------------------------------------- the probes
  function makeProbe(key) {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    const shell = new THREE.MeshStandardMaterial({ color: 0xf2f4f6, roughness: 0.34, transparent: true });
    const band = new THREE.MeshStandardMaterial({ color: CSS[key], roughness: 0.4, transparent: true });
    const part = (geometry, material, z) => {
      const m = new THREE.Mesh(geometry, material);
      m.position.z = z;
      m.castShadow = true;
      g.add(m);
      return m;
    };
    part(new RoundedBoxGeometry(0.078, 0.021, 0.022, 5, 0.007), shell, -0.011);
    part(new RoundedBoxGeometry(0.056, 0.022, 0.022, 5, 0.008), shell, -0.028);
    part(new RoundedBoxGeometry(0.036, 0.026, 0.046, 5, 0.011), shell, -0.056);
    part(new RoundedBoxGeometry(0.038, 0.028, 0.006, 3, 0.003), band, -0.04);
    const holder = part(new THREE.CylinderGeometry(0.027, 0.027, 0.062, 48).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xefb8c4, roughness: 0.5 }), -0.099);
    const canvas = Object.assign(document.createElement("canvas"), { width: 150, height: 200 });
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const view = new THREE.Mesh(
      new THREE.PlaneGeometry(0.075, 0.1).rotateX(-Math.PI / 2).translate(0, 0, 0.05),
      new THREE.MeshBasicMaterial({ map: tex, alphaMap: tex, transparent: true, side: THREE.DoubleSide, depthWrite: false, toneMapped: false }),
    );
    view.renderOrder = 4;
    g.add(view);
    scene.add(g);
    return { g, shell, band, holder, canvas, tex, view };
  }
  const probes = { atlas: makeProbe("atlas"), wm: makeProbe("wm") };

  // each path as one tube, uncovered up to the current step
  const poses = Object.fromEntries(
    KEYS.map((k) => {
      const f = new Float32Array(bin, runs[k].poses, 16 * N);
      return [k, Array.from({ length: N }, (_, i) => new THREE.Matrix4().set(...f.subarray(16 * i, 16 * i + 16)))];
    }),
  );
  const joints = Object.fromEntries(KEYS.map((k) => [k, new Float32Array(bin, runs[k].joints, 7 * N)]));
  const trails = Object.fromEntries(
    KEYS.map((k) => {
      const pts = poses[k].map((m) => {
        const e = m.elements;
        return new THREE.Vector3(e[12] - 0.002 * e[8], e[13] - 0.002 * e[9], e[14] - 0.002 * e[10]);
      });
      const path = new THREE.CurvePath();
      const at = [0];
      for (let i = 1; i < N; i++) {
        path.add(new THREE.LineCurve3(pts[i - 1], pts[i]));
        at.push(at[i - 1] + pts[i - 1].distanceTo(pts[i]));
      }
      const seg = 700;
      const tube = new THREE.Mesh(new THREE.TubeGeometry(path, seg, 0.0016, 8), new THREE.MeshStandardMaterial({ color: CSS[k], emissive: CSS[k], emissiveIntensity: 0.35, roughness: 0.5 }));
      scene.add(tube);
      return [k, { tube, at, seg, total: at[N - 1] }];
    }),
  );

  // ---------------------------------------------------------------- one moment of the episode
  let armed = "atlas";
  let s = 0; // the continuous step
  let shown = { atlas: -1, wm: -1 };
  const q = new Float32Array(7);
  const A = { p: new THREE.Vector3(), q: new THREE.Quaternion(), s: new THREE.Vector3() };
  const B = { p: new THREE.Vector3(), q: new THREE.Quaternion(), s: new THREE.Vector3() };
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (x) => x * x * (3 - 2 * x);
  const eased = (v) => Math.floor(v) + ease(Math.min(1, (v % 1) / MOVE));

  function draw(ctx, key, i, w, h) {
    const c = runs[key];
    const [tw, th] = c.tile;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(sprites[key], (i % c.cols) * tw, Math.floor(i / c.cols) * th, tw, th, 0, 0, w, h);
  }

  function pose(v) {
    const x = eased(Math.min(v, N - 1));
    const i = Math.min(N - 2, Math.floor(x));
    const t = x - i;
    for (const k of KEYS) {
      const P = probes[k];
      if (k === armed) {
        for (let j = 0; j < 7; j++) q[j] = lerp(joints[k][7 * i + j], joints[k][7 * (i + 1) + j], t);
        forward(q, P.g.matrix);
      } else {
        poses[k][i].decompose(A.p, A.q, A.s);
        poses[k][i + 1].decompose(B.p, B.q, B.s);
        P.g.matrix.compose(A.p.lerp(B.p, t), A.q.slerp(B.q, t), A.s.set(1, 1, 1));
      }
      P.g.matrixWorldNeedsUpdate = true;
      const T = trails[k];
      const idx = T.tube.geometry.index.count / T.seg;
      T.tube.geometry.setDrawRange(0, Math.round((lerp(T.at[i], T.at[i + 1], t) / T.total) * T.seg) * idx);
      const step = Math.min(N - 1, Math.floor(x + 1e-6));
      if (shown[k] !== step) {
        shown[k] = step;
        draw(P.canvas.getContext("2d"), k, step, 150, 200);
        P.tex.needsUpdate = true;
        const big = $(`frame-${k}`);
        draw(big.getContext("2d"), k, step, big.width, big.height);
        const mm = runs[k].err[step];
        $(`mm-${k}`).textContent = Math.round(mm);
        const there = mm < REACH;
        $(`to-${k}`).textContent = there ? `within ${REACH} mm` : "from L4";
        $(`to-${k}`).classList.toggle("is-there", there);
        if (k === "atlas") $("curve").setAttribute("aria-valuenow", step);
      }
    }
  }

  function carry(key) {
    armed = key;
    for (const k of KEYS) {
      const on = k === key;
      probes[k].holder.visible = on;
      for (const m of [probes[k].shell, probes[k].band]) m.opacity = on ? 1 : 0.45;
      probes[k].view.material.opacity = on ? 1 : 0.5;
    }
    document.querySelectorAll("[data-arm]").forEach((b) => b.classList.toggle("is-on", b.dataset.arm === key));
    pose(s);
  }
  document.querySelectorAll("[data-arm]").forEach((b) => b.addEventListener("click", () => carry(b.dataset.arm)));

  // ---------------------------------------------------------------- the curve, which is the timeline
  const curve = $("curve");
  const pad = { l: 4, r: 106, t: 14, b: 12 };
  const ymax = 76;
  function drawCurve() {
    const { ctx, w, h } = fit(curve);
    const X = (i) => pad.l + ((w - pad.l - pad.r) * i) / (N - 1);
    const Y = (v) => h - pad.b - ((h - pad.t - pad.b) * v) / ymax;
    const font = getComputedStyle(document.body).fontFamily;
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(0));
    ctx.lineTo(w - pad.r, Y(0));
    ctx.stroke();
    ctx.setLineDash([2, 5]);
    ctx.strokeStyle = "rgba(236,186,85,0.75)";
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(REACH));
    ctx.lineTo(w - pad.r, Y(REACH));
    ctx.stroke();
    ctx.setLineDash([]);
    const x = eased(Math.min(s, N - 1));
    const labels = [];
    for (const k of ["wm", "atlas"]) {
      const e = runs[k].err;
      const i = Math.min(N - 2, Math.floor(x));
      const now = lerp(e[i], e[i + 1], x - i);
      ctx.strokeStyle = CSS[k];
      ctx.globalAlpha = 0.24;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      e.forEach((v, j) => (j ? ctx.lineTo(X(j), Y(v)) : ctx.moveTo(X(j), Y(v))));
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let j = 0; j <= i; j++) j ? ctx.lineTo(X(j), Y(e[j])) : ctx.moveTo(X(j), Y(e[j]));
      ctx.lineTo(X(x), Y(now));
      ctx.stroke();
      ctx.fillStyle = CSS[k];
      ctx.beginPath();
      ctx.arc(X(x), Y(now), 5, 0, 7);
      ctx.fill();
      labels.push([k, Y(e[N - 1]), k === "wm" ? "World model" : "Atlas"]);
    }
    ctx.font = `15px ${font}`;
    ctx.textBaseline = "middle";
    for (const [k, y, name] of labels) {
      ctx.fillStyle = CSS[k];
      ctx.fillText(name, w - pad.r + 10, y);
    }
    ctx.font = `14px ${font}`;
    ctx.fillStyle = "rgba(236,186,85,0.95)";
    ctx.fillText("30 mm", pad.l + 2, Y(REACH) + 12);
  }
  const seek = (e) => {
    const r = curve.getBoundingClientRect();
    s = Math.max(0, Math.min(N - 1, ((e.clientX - r.left - pad.l) / (r.width - pad.l - pad.r)) * (N - 1)));
    held = 0;
  };
  let scrubbing = false;
  let resume = false;
  curve.addEventListener("pointerdown", (e) => {
    scrubbing = true;
    resume = playing;
    playing = false;
    curve.setPointerCapture(e.pointerId);
    seek(e);
  });
  curve.addEventListener("pointermove", (e) => scrubbing && seek(e));
  for (const t of ["pointerup", "pointercancel"]) curve.addEventListener(t, () => scrubbing && ((scrubbing = false), (playing = resume)));
  curve.addEventListener("keydown", (e) => {
    const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    toggle(false);
    s = Math.max(0, Math.min(N - 1, Math.round(s) + d));
  });

  // ---------------------------------------------------------------- playing
  const ICON = { pause: '<svg viewBox="0 0 16 16"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z"/></svg>', play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.2 13.2 8l-8.7 5.8z"/></svg>' };
  let playing = !reduced;
  let held = 0;
  function toggle(on) {
    playing = on;
    $("play").innerHTML = on ? ICON.pause : ICON.play;
    $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  }
  $("play").addEventListener("click", () => {
    if (!playing && s >= N - 1) s = 0;
    toggle(!playing);
  });
  toggle(playing);

  let idle = !reduced;
  controls.addEventListener("start", () => {
    idle = false;
    $("hint").classList.add("is-done");
  });
  const offset = new THREE.Spherical();
  const rel = new THREE.Vector3();
  const base = Math.atan2(camera.position.y - controls.target.y, camera.position.x - controls.target.x);
  let clock = 0;
  let lit = 0;

  const query = new URLSearchParams(location.search);
  if (query.has("step")) {
    s = +query.get("step");
    toggle(false);
  }
  carry("atlas");
  stage.run((dt) => {
    if (playing) {
      if (s >= N - 1) {
        held += dt;
        if (held > HOLD) s = held = 0;
      } else s = Math.min(N - 1, s + dt * RATE);
    }
    pose(s);
    drawCurve();
    const near = runs[armed].err[Math.min(N - 1, Math.floor(eased(s) + 1e-6))] < REACH;
    lit += ((near ? 1 : 0) - lit) * Math.min(1, dt * 5);
    gold.emissiveIntensity = 0.1 + 0.55 * lit;
    planeFill.material.opacity = 0.1 + 0.2 * lit;
    if (idle) {
      // a slow look from side to side until the visitor takes over
      clock += dt;
      rel.copy(camera.position).sub(controls.target);
      const r = Math.hypot(rel.x, rel.y);
      const a = base + 0.2 * Math.sin(clock * 0.16);
      camera.position.set(controls.target.x + r * Math.cos(a), controls.target.y + r * Math.sin(a), camera.position.z);
    }
  });
}

// The 3-D stage shared by the project demos: renderer, camera, light, the
// checkered floor, the glass body, and small helpers for the page around it.
// The same file sits in each repository.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

export const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
document.documentElement.classList.add("js");

/** A lit, resizing, orbitable scene inside `el`. `up` is "y" or "z"; `unit` is one metre. */
export function createStage(el, { up = "z", unit = 1, fov = 30, position, target, near = 0.02, far = 60, shadow = 2.2, distance = [0.4, 6], light, aspect = 1.25 } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  el.prepend(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", el.dataset.label || "Interactive 3-D view");
  renderer.domElement.tabIndex = 0;

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.42;

  const camera = new THREE.PerspectiveCamera(fov, 1, near * unit, far * unit);
  if (up === "z") camera.up.set(0, 0, 1);
  camera.position.set(...position);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.enablePan = false;
  controls.enableZoom = true;
  controls.minDistance = distance[0] * unit;
  controls.maxDistance = distance[1] * unit;
  controls.maxPolarAngle = Math.PI * 0.485;
  renderer.domElement.style.touchAction = "pan-y"; // a vertical swipe still scrolls the page
  // the page keeps the wheel until the visitor holds ctrl / cmd or pinches
  renderer.domElement.addEventListener("wheel", (e) => !(e.ctrlKey || e.metaKey) && e.stopImmediatePropagation(), { capture: true });
  controls.update();

  const V = (x, y, z) => (up === "z" ? new THREE.Vector3(x, y, z) : new THREE.Vector3(x, z, -y)).multiplyScalar(unit);
  const T = new THREE.Vector3(...target);
  scene.add(new THREE.HemisphereLight(0xe8f1ff, 0x1a2431, 0.85));
  if (up === "z") scene.children.at(-1).position.set(0, 0, 1);
  const key = new THREE.DirectionalLight(0xffffff, 2.5);
  key.position.copy(T).add(V(...(light || [1.3, -1.6, 2.9])));
  key.target.position.copy(T);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.radius = 5;
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.004 * unit;
  Object.assign(key.shadow.camera, { left: -shadow * unit, right: shadow * unit, top: shadow * unit, bottom: -shadow * unit, near: 0.1 * unit, far: 9 * unit });
  scene.add(key, key.target);
  const rim = new THREE.DirectionalLight(0xbcd8ff, 0.8);
  rim.position.copy(T).add(V(-1.8, 2.2, 1.4));
  rim.target.position.copy(T);
  scene.add(rim, rim.target);

  function resize() {
    const w = el.clientWidth;
    const h = el.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // a narrow window keeps the same width of scene in view
    camera.fov = w / h < aspect ? Math.min(66, (2 * 180 * Math.atan(Math.tan((fov * Math.PI) / 360) * (aspect / (w / h)))) / Math.PI) : fov;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(el);
  resize();

  // draw only while the stage is on screen
  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting), { rootMargin: "80px" }).observe(el);
  let last = performance.now();
  function run(draw) {
    const loop = (now) => {
      requestAnimationFrame(loop);
      const dt = Math.min(0.05, Math.max(0, (now - last) / 1000)); // the first frame can be stamped before the stage was made
      last = now;
      if (!visible || document.hidden) return;
      draw(dt, now / 1000);
      controls.update();
      renderer.render(scene, camera);
    };
    requestAnimationFrame(loop);
    el.classList.add("is-ready");
  }

  /** The navy checkered floor, dissolving into the stage with distance. */
  function floor({ square = 0.25, radius = 4.5, z = 0, centre = [0, 0], dark = "#22364e", light: pale = "#36506f" } = {}) {
    const n = Math.ceil((2 * radius) / (2 * square));
    const tile = document.createElement("canvas");
    tile.width = tile.height = 128;
    const c = tile.getContext("2d");
    c.fillStyle = dark;
    c.fillRect(0, 0, 128, 128);
    c.fillStyle = pale;
    c.fillRect(0, 0, 64, 64);
    c.fillRect(64, 64, 64, 64);
    const map = new THREE.CanvasTexture(tile);
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.repeat.set(n, n);
    map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const mat = new THREE.MeshStandardMaterial({ map, roughness: 0.86, metalness: 0, transparent: true, envMapIntensity: 0.5 });
    mat.onBeforeCompile = (s) => {
      s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec2 vFloor;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvFloor = uv * 2.0 - 1.0;");
      s.fragmentShader = s.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying vec2 vFloor;")
        .replace("#include <dithering_fragment>", "#include <dithering_fragment>\ngl_FragColor.a *= 1.0 - smoothstep(0.32, 0.98, length(vFloor));");
    };
    const side = n * 2 * square * unit;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(side, side), mat);
    if (up === "y") mesh.rotation.x = -Math.PI / 2;
    mesh.position.copy(V(centre[0], centre[1], z));
    mesh.receiveShadow = true;
    mesh.renderOrder = -10;
    scene.add(mesh);
    return mesh;
  }

  return { renderer, scene, camera, controls, key, run, floor, resize, V, el };
}

/** Clear where it faces you, denser towards its silhouette: a body you can see into. */
export function glass({ color = 0xdfe9f5, clear = 0.05, edge = 0.6, power = 2.2, ends = null } = {}) {
  // ends: { axis: "x" | "y" | "z", lo, hi, over }: the body dissolves where the scan was cropped
  const cut = ends ? `smoothstep(0.0, ${ends.over.toFixed(4)}, min(w.${ends.axis} - (${ends.lo.toFixed(4)}), (${ends.hi.toFixed(4)}) - w.${ends.axis}))` : "1.0";
  return new THREE.ShaderMaterial({
    uniforms: { c: { value: new THREE.Color(color) }, a: { value: new THREE.Vector3(clear, edge, power) }, fade: { value: 1 } },
    vertexShader: `varying vec3 n; varying vec3 v; varying vec3 w;
      void main() {
        w = position;
        vec4 p = modelViewMatrix * vec4(position, 1.0);
        n = normalize(normalMatrix * normal);
        v = normalize(-p.xyz);
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: `uniform vec3 c; uniform vec3 a; uniform float fade; varying vec3 n; varying vec3 v; varying vec3 w;
      void main() {
        vec3 N = normalize(n);
        float f = pow(1.0 - abs(dot(N, normalize(v))), a.z);
        gl_FragColor = vec4(c * (0.82 + 0.18 * N.y), (a.x + (a.y - a.x) * f) * fade * ${cut});
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

/** Bytes of a file, inflated if it is gzipped. */
export async function bytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const buf = new Uint8Array(await res.arrayBuffer());
  if (buf[0] !== 0x1f || buf[1] !== 0x8b) return buf.buffer;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

/** Meshes packed by scripts/*export_web_demo.py: int16 positions, int8 normals, indices. */
export function unpackMesh(buffer, m) {
  const g = new THREE.BufferGeometry();
  const q = new Int16Array(buffer, m.p, m.n * 3);
  const pos = new Float32Array(m.n * 3);
  for (let i = 0; i < pos.length; i++) pos[i] = m.o[i % 3] + (q[i] / 32767) * m.s;
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(buffer, m.k, m.n * 3), 3, true));
  g.setIndex(new THREE.BufferAttribute(m.w === 2 ? new Uint16Array(buffer, m.i, m.f * 3) : new Uint32Array(buffer, m.i, m.f * 3), 1));
  return g;
}

/** A 2-D canvas sized to its box at the screen's resolution. */
export function fit(canvas) {
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** Bars grow when they come into view; clips play only on screen. */
const seen = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && (e.target.classList.add("is-in"), seen.unobserve(e.target))), { threshold: 0.4 });
document.querySelectorAll(".duel").forEach((d) => seen.observe(d));
const watch = new IntersectionObserver((es) => es.forEach(({ target: v, isIntersecting }) => (isIntersecting && !reduced ? v.play().catch(() => {}) : v.pause())), { threshold: 0.25 });
document.querySelectorAll("video[data-loop]").forEach((v) => {
  if (reduced) v.controls = true;
  watch.observe(v);
});

/** Shown instead of the stage where WebGL or a file is missing. */
export function fail(el, err) {
  console.error(err);
  const w = el.querySelector(".stage__wait");
  if (w) w.textContent = "This view needs WebGL and could not start here.";
}

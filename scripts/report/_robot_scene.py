"""The simulation with a robot in it: an FR3 scanning a CT patient, for the card and the trailer.

Everything here is display. The patient (skin, lumbar spine, L4 in gold), the probe poses and the
B-mode frames come from a logged episode of the navigation simulator; the arm is placed by
inverse kinematics (``_fr3.py``) so that its probe sits at each logged pose, which is how the real
robot carries the probe. The floor, the table, the patient's placement on it, the colours, the
lights and the camera are chosen for the picture.

World frame: the robot base at the origin, z up, millimetres. The patient lies prone along the
world y axis with its back up, in front of the robot.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from _fr3 import FR3, HOME

GOLD = (224, 176, 72)
ATLAS_RGB = (68, 119, 170)
LUMBAR = ("L1", "L2", "L3", "L4", "L5")
SPINE = LUMBAR + ("T12", "T11", "T10", "S1", "sacrum")
#: the floor: Genesis-like navy checks, faded into the background with distance
BG = (26, 36, 52)
CHECK = ((84, 106, 138), (50, 72, 104))
#: link 7 -> the probe face: the flange, a 50 mm holder (pink, like the rig's printed one), the 80 mm
#: probe; the array at -45 deg
ADAPTER_MM, PROBE_MM = 50.0, 80.0
#: the couch: cushion top height and thickness, mm
COUCH_Z, CUSHION_MM = 250.0, 60.0


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def world_from_ct(scene: dict, goal_T: np.ndarray, probe_xy=(470.0, 0.0), table_z=COUCH_Z) -> np.ndarray:
    """Lying flat and prone on the couch, as the CT was taken but back up: the CT's posterior axis
    (-y) points up, its cranial axis (+z) along world +y. The goal's skin point lands at
    ``probe_xy``, the body's lowest point on the cushion at ``table_z``."""
    R = np.array([[1.0, 0.0, 0.0],        # CT x (patient left-right)   -> world x
                  [0.0, 0.0, 1.0],        # CT z (cranial)              -> world y
                  [0.0, -1.0, 0.0]])      # CT -y (posterior, the back) -> world z
    skin = scene["meshes"]["skin"][0]
    T = np.eye(4)
    T[:3, :3] = R
    g = R @ goal_T[:3, 3]
    T[:3, 3] = [probe_xy[0] - g[0], probe_xy[1] - g[1], table_z - (skin @ R.T)[:, 2].min()]
    return T


def floor_texture(n=2048, extent=8000.0, square=250.0, fade=(3000.0, 7500.0), centre=(300.0, 0.0)):
    """A checker texture for a square floor of side ``extent`` mm, centred at the origin; row 0
    is the floor's -y edge."""
    xs = ((np.arange(n, dtype=np.float32) + 0.5) / n * extent - extent / 2)
    X, Y = np.meshgrid(xs, xs)
    chk = ((np.floor(X / square) + np.floor(Y / square)) % 2).astype(bool)
    col = np.where(chk[..., None], np.array(CHECK[0], np.float32), np.array(CHECK[1], np.float32))
    r = np.hypot(X - centre[0], Y - centre[1])
    f = smooth((r - fade[0]) / (fade[1] - fade[0]))[..., None]
    img = (1 - f) * col + f * np.array(BG, np.float32)
    return np.ascontiguousarray(img.astype(np.uint8))


class RobotStage:
    """``set_state(T_probe, frame, path)`` poses the arm and the probe; ``render()`` -> image."""

    IMG_W, IMG_D = 75.0, 100.0

    def __init__(self, scene: dict, goal_T: np.ndarray, size: tuple[int, int], fr3_dir=None,
                 skin_alpha=(0.07, 0.50), shadows=True, rgb=ATLAS_RGB):
        import pyvista as pv
        self.pv = pv
        pv.OFF_SCREEN = True
        tool = np.eye(4)
        tool[2, 3] = 107.0 + ADAPTER_MM + PROBE_MM
        tool = tool @ _rz(-np.pi / 4)
        self.robot = FR3(fr3_dir, tool=tool) if fr3_dir else FR3(tool=tool)
        self.W = world_from_ct(scene, goal_T)
        self.q = HOME.copy()
        self.size = size
        self.rgb = rgb                           # the controller's colour: the probe's band and its path
        pl = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        pl.set_background(tuple(c / 255 for c in BG))
        pl.enable_anti_aliasing("ssaa")
        self.pl = pl
        self._lights(shadows)

        # floor and table
        ext = 8000.0
        floor = pv.Plane(center=(0, 0, 0), direction=(0, 0, 1), i_size=ext, j_size=ext)
        p = floor.points
        floor.active_texture_coordinates = np.c_[p[:, 0] / ext + 0.5, p[:, 1] / ext + 0.5]
        tex = pv.Texture(floor_texture(extent=ext))
        tex.mipmap = True
        tex.interpolate = True
        pl.add_mesh(floor, texture=tex, ambient=0.55, diffuse=0.55, specular=0.05)

        def poly(v, f):
            return pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64).ravel())

        M = scene["meshes"]
        # the CT's slice terraces would show as contour rings in the glass: smooth them away
        skin = poly(*M["skin"]).transform(self.W, inplace=False).smooth_taubin(n_iter=120, pass_band=0.01)
        skin = skin.decimate(0.4).smooth_taubin(n_iter=40, pass_band=0.02)
        b = skin.bounds
        self._couch(b)
        # skin: an x-ray glass body -- nearly clear where it faces the camera, denser towards its
        # silhouette (alpha set per frame in render()), fading out at the CT crop
        skin = skin.compute_normals(auto_orient_normals=True)
        y = skin.points[:, 1]
        edge = np.minimum(y - b[2], b[3] - y)
        self.skin_fade = smooth(edge / 55.0)
        self.skin_alpha = skin_alpha
        rgba = np.zeros((skin.n_points, 4), np.uint8)
        rgba[:, :3] = (242, 220, 204)
        rgba[:, 3] = np.round(255 * skin_alpha[1] * self.skin_fade).astype(np.uint8)
        skin["rgba"] = rgba
        self.skin_mesh = skin
        self.skin = pl.add_mesh(skin, scalars="rgba", rgba=True, smooth_shading=True, specular=0.35,
                                specular_power=25, ambient=0.3, diffuse=0.7, show_scalar_bar=False)
        # the same skin, opaque and unlit, only while the shadows are rendered: it casts the body's
        # shadow, and its flat colour gives it no shadow of its own (no self-shadowing acne)
        solid = skin.extract_points(self.skin_fade > 0.5, adjacent_cells=False).extract_surface(
            algorithm="dataset_surface")
        self.skin_proxy = pl.add_mesh(solid, color=(1.0, 0.0, 1.0), ambient=1.0, diffuse=0.0, specular=0.0)
        self.skin_proxy.SetVisibility(False)
        for name in SPINE:
            if name not in M:
                continue
            m = poly(*M[name]).transform(self.W, inplace=False)
            if not b[2] + 15 < float(np.median(m.points[:, 1])) < b[3] - 15:
                continue
            m = m.smooth(n_iter=15).decimate(0.3)
            if name == "L4":
                self.l4 = pl.add_mesh(m, color=tuple(c / 255 for c in GOLD), smooth_shading=True,
                                      specular=0.5, specular_power=25, ambient=0.35, diffuse=0.8)
            else:
                pl.add_mesh(m, color=(0.93, 0.90, 0.83), smooth_shading=True, specular=0.3,
                            specular_power=20, ambient=0.25, diffuse=0.8)

        # the goal: the imaging plane through L4, a gold outline
        w, d = self.IMG_W / 2, self.IMG_D
        corners = np.array([[-w, 0, 0, 1], [w, 0, 0, 1], [w, 0, d, 1], [-w, 0, d, 1]], float)
        gc = (corners @ (self.W @ goal_T).T)[:, :3]
        self.goal_line = pl.add_mesh(pv.lines_from_points(np.vstack([gc, gc[:1]])).tube(radius=0.9),
                                     color=tuple(c / 255 for c in GOLD), ambient=0.7)
        self.goal_fill = pl.add_mesh(pv.PolyData(gc, np.array([4, 0, 1, 2, 3])),
                                     color=tuple(c / 255 for c in GOLD), opacity=0.10, ambient=1.0)

        # the robot: one actor per link and material
        self.link_actors = []
        cache = {}
        for i, ln in enumerate(self.robot.links):
            groups = {}
            for mesh, rgba in ln.visuals:
                groups.setdefault(rgba, []).append(mesh)
            for rgba, meshes in groups.items():
                parts = []
                for mname in meshes:
                    if mname not in cache:
                        cache[mname] = pv.read(str(self.robot.mesh_files[mname])).scale(1000.0, inplace=False)
                    parts.append(cache[mname])
                mm = parts[0].merge(parts[1:]) if len(parts) > 1 else parts[0]
                white = min(rgba[:3]) > 0.8
                # white parts: matte and bright, like the arm in a Genesis render
                a = pl.add_mesh(mm, color=tuple(0.97 * c for c in rgba[:3]), smooth_shading=True,
                                specular=0.20 if white else 0.25, specular_power=20,
                                ambient=0.55 if white else 0.2, diffuse=1.0 if white else 0.85)
                self.link_actors.append((i, a))

        # the probe (probe frame: x along the array, z the beam, the handle towards -z) and adapter
        def shell(r, z, n=0.18):
            m = pv.ParametricSuperEllipsoid(xradius=r[0], yradius=r[1], zradius=r[2], n1=n, n2=n,
                                            u_res=48, v_res=48, w_res=48)
            return m.translate((0, 0, z), inplace=False)
        plastic = {"color": (0.93, 0.93, 0.95), "smooth_shading": True, "specular": 0.5,
                   "specular_power": 35, "ambient": 0.2, "diffuse": 0.8}
        self.probe = [pl.add_mesh(shell((39, 11, 11), -11), **plastic),
                      pl.add_mesh(shell((28, 11, 9), -27, 0.3), **plastic),
                      pl.add_mesh(shell((19, 14, 25), -55, 0.35), **plastic),
                      pl.add_mesh(shell((15, 10.3, 2.6), -38, 0.3), color=tuple(c / 255 for c in rgb),
                                  smooth_shading=True, specular=0.4, ambient=0.3),
                      pl.add_mesh(shell((38.6, 9.2, 0.8), -0.6, 0.1), color=(0.16, 0.17, 0.19),
                                  smooth_shading=True),
                      pl.add_mesh(pv.Cylinder(center=(0, 0, -PROBE_MM - ADAPTER_MM / 2 + 6), direction=(0, 0, 1),
                                              radius=27.0, height=ADAPTER_MM + 12, resolution=60),
                                  color=(0.95, 0.72, 0.78), smooth_shading=True, specular=0.35,
                                  specular_power=20, ambient=0.3, diffuse=0.8)]
        plane = pv.PolyData(np.array([[-w, 0, 0], [w, 0, 0], [w, 0, d], [-w, 0, d]], float),
                            np.array([4, 0, 1, 2, 3]))
        plane.active_texture_coordinates = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
        self.plane = pl.add_mesh(plane, texture=self._texture(np.zeros((200, 150))), ambient=1.0,
                                 diffuse=0.0, opacity=0.99)
        self.frame_line = pl.add_mesh(
            pv.lines_from_points(np.array([[-w, 0, 0], [-w, 0, d], [w, 0, d], [w, 0, 0]], float)).tube(radius=0.5),
            color=(0.85, 0.87, 0.92), ambient=0.8)
        self.path = None
        self.shadows = shadows
        self.pl.enable_depth_peeling(number_of_peels=8)

    def _lights(self, shadows: bool) -> None:
        pv, pl = self.pv, self.pl
        key = pv.Light(position=(1400, -1500, 2600), focal_point=(400, 0, 300), intensity=0.95,
                       light_type="scene light")
        key.positional = True
        key.cone_angle = 40
        fill = pv.Light(position=(-1500, 1200, 1400), focal_point=(400, 0, 300), intensity=0.35,
                        light_type="scene light")
        rim = pv.Light(position=(600, 2600, 900), focal_point=(400, 0, 300), intensity=0.30,
                       light_type="scene light")
        for li in (key, fill, rim):
            pl.add_light(li)

    def _couch(self, b) -> None:
        """A low examination couch under the body: a dark cushion on a slim frame and four legs."""
        pv, pl = self.pv, self.pl
        x0, x1 = b[0] - 40.0, b[1] + 40.0
        y0, y1 = b[2] - 90.0, b[3] + 90.0
        top = COUCH_Z
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cushion = pv.ParametricSuperEllipsoid(xradius=(x1 - x0) / 2, yradius=(y1 - y0) / 2,
                                              zradius=CUSHION_MM / 2, n1=0.12, n2=0.12,
                                              u_res=80, v_res=80, w_res=80)
        pl.add_mesh(cushion.translate((cx, cy, top - CUSHION_MM / 2), inplace=False),
                    color=(0.31, 0.34, 0.40), smooth_shading=True, specular=0.25, specular_power=12,
                    ambient=0.25, diffuse=0.75)
        frame_z = top - CUSHION_MM
        pl.add_mesh(pv.Box((x0 + 20, x1 - 20, y0 + 20, y1 - 20, frame_z - 30, frame_z)),
                    color=(0.55, 0.57, 0.60), specular=0.5, specular_power=30, ambient=0.2)
        for lx in (x0 + 55, x1 - 55):
            for ly in (y0 + 70, y1 - 70):
                pl.add_mesh(pv.Cylinder(center=(lx, ly, (frame_z - 30) / 2), direction=(0, 0, 1),
                                        radius=16.0, height=frame_z - 30, resolution=40),
                            color=(0.70, 0.72, 0.75), smooth_shading=True, specular=0.6,
                            specular_power=40, ambient=0.2)

    def glow(self, a: float) -> None:
        """Light up L4 and the target plane (a in [0, 1]), e.g. once the logged error is within
        the reach radius. Display only."""
        self.l4.GetProperty().SetAmbient(0.35 + 0.45 * a)
        self.goal_fill.GetProperty().SetOpacity(0.10 + 0.22 * a)
        self.goal_line.GetProperty().SetAmbient(0.7 + 0.3 * a)

    def world(self, p_ct: np.ndarray) -> np.ndarray:
        """A CT point (mm) in the world frame."""
        return (self.W @ np.r_[np.asarray(p_ct, float)[:3], 1.0])[:3]

    def _texture(self, frame: np.ndarray):
        g = np.clip(np.asarray(frame, float) / max(np.percentile(frame, 99.5), 1.0), 0, 1) ** 0.75
        rgba = np.empty(g.shape + (4,), np.uint8)
        rgba[..., :3] = (g[..., None] * np.array([255, 250, 240])).astype(np.uint8)
        rgba[..., 3] = np.round(255 * (0.30 + 0.70 * np.sqrt(g))).astype(np.uint8)
        return self.pv.Texture(np.ascontiguousarray(rgba))

    # ------------------------------------------------------------------ per frame
    def solve(self, T_probe_ct: np.ndarray) -> tuple[np.ndarray, float, float]:
        q, pe, ae = self.robot.ik(self.W @ T_probe_ct, self.q)
        self.q = q
        return q, pe, ae

    def set_state(self, T_probe_ct: np.ndarray, frame: np.ndarray | None, path_ct: np.ndarray | None,
                  q: np.ndarray | None = None) -> None:
        pv = self.pv
        if q is None:
            q = self.solve(T_probe_ct)[0]
        poses = self.robot.fk(q)
        for i, a in self.link_actors:
            a.user_matrix = pv.vtkmatrix_from_array(poses[i])
        Tw = self.W @ T_probe_ct
        Mw = pv.vtkmatrix_from_array(Tw)
        for a in self.probe + [self.plane, self.frame_line]:
            a.user_matrix = Mw
        if frame is not None:
            self.plane.texture = self._texture(frame)
        if self.path is not None:
            self.pl.remove_actor(self.path)
            self.path = None
        if path_ct is not None and len(path_ct) >= 2:
            pts = np.c_[path_ct, np.ones(len(path_ct))] @ self.W.T
            self.path = self.pl.add_mesh(pv.Spline(pts[:, :3], 4 * len(pts)).tube(radius=2.2),
                                         color=tuple(c / 255 for c in self.rgb), ambient=0.45,
                                         smooth_shading=True)

    def camera(self, pos, focal, up=(0, 0, 1), view_angle=30.0) -> None:
        self.pl.camera_position = [tuple(pos), tuple(focal), tuple(up)]
        self.pl.camera.view_angle = view_angle

    def _shot(self) -> np.ndarray:
        self.pl.render()
        return self.pl.screenshot(return_img=True).astype(np.float32)

    def render(self) -> Image.Image:
        """VTK's shadow pass draws only opaque geometry, so the shadows are rendered separately:
        the opaque scene (the skin made opaque, so the body casts its shadow) with and without
        shadows, their ratio is the shadow, and it darkens the full, translucent render."""
        cam = np.array(self.pl.camera.position)
        v = cam - self.skin_mesh.points
        cos = np.abs(np.einsum("ij,ij->i", self.skin_mesh.point_data["Normals"], v)) / np.linalg.norm(v, axis=1)
        lo, hi = self.skin_alpha
        alpha = (lo + (hi - lo) * (1.0 - cos) ** 1.8) * self.skin_fade
        self.skin_mesh["rgba"][:, 3] = np.round(255 * alpha).astype(np.uint8)
        self.skin_mesh.GetPointData().GetArray("rgba").Modified()
        if not self.shadows:
            return Image.fromarray(self._shot().astype(np.uint8))
        from scipy.ndimage import gaussian_filter
        translucent = [self.skin, self.goal_fill, self.plane]
        for a in translucent:
            a.SetVisibility(False)
        self.skin_proxy.SetVisibility(True)
        rp = self.pl.renderer._render_passes
        sp = rp.enable_shadow_pass()
        sp.GetShadowMapBakerPass().SetResolution(4096)
        lit = self._shot().mean(axis=2)
        rp.disable_shadow_pass()
        flat = self._shot().mean(axis=2)
        self.skin_proxy.SetVisibility(False)
        for a in translucent:
            a.SetVisibility(True)
        full = self._shot()
        shade = gaussian_filter(np.clip((lit + 4.0) / (flat + 4.0), 0.35, 1.0), 1.6)
        return Image.fromarray(np.clip(full * shade[..., None], 0, 255).astype(np.uint8))

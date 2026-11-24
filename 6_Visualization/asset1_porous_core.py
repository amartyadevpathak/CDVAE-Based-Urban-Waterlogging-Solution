"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Visualization
File: asset1_porous_core.py
Description: Generates the continuous 35% porous matrix and FEM stress visual.
===============================================================================
"""

"""
Asset 1 - numerical core (no Manim needed).

Builds a 2D "glued rocks" pervious-pavement cross-section:
  1. random sequential packing of rounded aggregate particles
  2. morphological closing to create the thin binder necks between touching rocks
  3. exact porosity (default 35.0 %) + keeps only the load-bearing, top-to-bottom connected network
  4. plane-stress finite-element solve (Q4 pixel elements) with a rigid plate pressing down
  5. von-Mises stress map, scaled so the nominal pressure on the slab equals LOAD_MPA

NOTE FOR THE VIDEO: this is a 2D, homogeneous-solid, schematic FEM. It shows WHERE stress
concentrates (the necks). Do not quote the absolute peak values as results of your project.

Run  `python asset1_porous_core.py`  to write asset1_preview.png (three states) and print diagnostics.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage as ndi

# ----------------------------------------------------------------------------- look
BG = np.array([4, 7, 13], float)             # near-black navy (matches the Manim background)
ROCK = np.array([138, 147, 160], float)      # solid grey
RAMP_POS = [0.0, 0.30, 0.65, 1.0]            # stress ramp: grey -> teal -> orange-red -> intense red
RAMP_COL = np.array([[138, 147, 160], [30, 170, 190], [255, 100, 60], [255, 28, 48]], float)
GLOW_COL = np.array([255, 30, 45], float)

LOAD_MPA = 40.0


# ----------------------------------------------------------------------------- geometry
def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _set_solid_count(solid, n_target, rng):
    """Add/remove pixels nearest the solid/void boundary until exactly n_target solid pixels."""
    solid = solid.copy()
    n = int(solid.sum())
    if n == n_target:
        return solid
    jitter = rng.random(solid.shape) * 1e-3
    if n > n_target:                                     # erode
        score = ndi.distance_transform_edt(solid) + jitter
        cand = np.flatnonzero(solid.ravel())
        pick = cand[np.argsort(score.ravel()[cand])[: n - n_target]]
        solid.ravel()[pick] = False
    else:                                                # dilate
        score = ndi.distance_transform_edt(~solid) + jitter
        cand = np.flatnonzero(~solid.ravel())
        pick = cand[np.argsort(score.ravel()[cand])[: n_target - n]]
        solid.ravel()[pick] = True
    return solid


def _spanning_network(solid):
    lab, _ = ndi.label(solid, structure=np.ones((3, 3)))
    span = set(lab[0][lab[0] > 0]) & set(lab[-1][lab[-1] > 0])
    if not span:
        return None
    return np.isin(lab, list(span))


def _pack_rocks(h, w, rng, r_lo, r_hi, n_try=4000):
    """Random sequential packing, then every rock is grown until it touches a neighbour (dense, many contacts)."""
    c, r = [], []
    for _ in range(n_try):
        rr = rng.uniform(r_lo, r_hi)
        p = np.array([rng.uniform(-0.25 * rr, w + 0.25 * rr), rng.uniform(-0.25 * rr, h + 0.25 * rr)])
        if all(np.hypot(*(p - q)) >= rr + rq for q, rq in zip(c, r)):
            c.append(p); r.append(rr)
    c, r = np.array(c), np.array(r)
    cap = r_hi * 1.15
    for _ in range(120):
        D = np.hypot(*(c[:, None, :] - c[None, :, :]).transpose(2, 0, 1))
        gap = D - r[:, None] - r[None, :]
        np.fill_diagonal(gap, np.inf)
        g = gap.min(1)
        r = np.minimum(r + np.clip(0.45 * g, 0, 0.35), cap)
    return c, r


def _paint(h, w, c, r, shrink, bridge_w, bridge_gap):
    """Rocks (shrunk) + thin binder bridges between near-touching rocks."""
    yy, xx = np.mgrid[0:h, 0:w]
    rs = r * shrink
    solid = np.zeros((h, w), bool)
    for (x, y), rr in zip(c, rs):
        solid |= (xx - x) ** 2 + (yy - y) ** 2 <= rr * rr
    D = np.hypot(*(c[:, None, :] - c[None, :, :]).transpose(2, 0, 1))
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            if D[i, j] - rs[i] - rs[j] > bridge_gap:
                continue
            a, b = c[i], c[j]
            ab = b - a
            L2 = float(ab @ ab)
            t = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / L2, 0, 1)
            dist = np.hypot(xx - (a[0] + t * ab[0]), yy - (a[1] + t * ab[1]))
            solid |= dist <= bridge_w / 2
    return solid


def make_porous(h=90, w=150, porosity=0.35, seed=4, r_lo=6.5, r_hi=9.5, bridge_w=2.6, bridge_gap=3.2):
    """Boolean (h, w) array, True = solid: aggregate rocks glued by thin binder necks. Porosity exact to 1 px."""
    n_target = int(round((1 - porosity) * h * w))
    for attempt in range(60):
        rng = np.random.default_rng(seed + attempt)
        c, r = _pack_rocks(h, w, rng, r_lo, r_hi)
        lo, hi = 0.70, 1.0                                # bisect the shrink factor onto the target solid fraction
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            f = _paint(h, w, c, r, mid, bridge_w, bridge_gap).mean()
            lo, hi = (mid, hi) if f < (1 - porosity) else (lo, mid)
        solid = _paint(h, w, c, r, 0.5 * (lo + hi), bridge_w, bridge_gap)
        net = _spanning_network(solid)
        if net is None:
            continue
        net = _set_solid_count(net, n_target, rng)
        net = _spanning_network(net)
        if net is not None and abs(int(net.sum()) - n_target) <= 3:
            return net
    raise RuntimeError("could not build a connected network - try another seed")


# ----------------------------------------------------------------------------- FEM
def _q4(nu):
    """Unit-square plane-stress Q4 stiffness (E=1) + centre strain-displacement matrix."""
    D = 1.0 / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    def Bm(xi, eta):
        dxi = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                               [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        dN = 2.0 * dxi                                   # unit square: d/dx = 2 d/dxi
        B = np.zeros((3, 8))
        B[0, 0::2], B[1, 1::2], B[2, 0::2], B[2, 1::2] = dN[0], dN[1], dN[1], dN[0]
        return B
    g = 1 / np.sqrt(3)
    Ke = sum(Bm(a, b).T @ D @ Bm(a, b) * 0.25 for a in (-g, g) for b in (-g, g))
    return Ke, D, Bm(0.0, 0.0)


def solve_compression(solid, nu=0.3, e_void=1e-5):
    """Rigid plate on top pushes down; bottom fixed vertically. Returns dict of fields (unit E)."""
    h, w = solid.shape
    nn = (h + 1) * (w + 1)
    node = lambda i, j: i * (w + 1) + j                  # i = row from top, j = column
    I, J = np.mgrid[0:h, 0:w]
    BL, BR, TR, TL = node(I + 1, J), node(I + 1, J + 1), node(I, J + 1), node(I, J)
    edof = np.stack([2 * BL, 2 * BL + 1, 2 * BR, 2 * BR + 1, 2 * TR, 2 * TR + 1, 2 * TL, 2 * TL + 1], -1).reshape(-1, 8)
    E = np.where(solid, 1.0, e_void).ravel()
    Ke, D, Bc = _q4(nu)
    iK = np.repeat(edof, 8, axis=1).ravel()
    jK = np.tile(edof, (1, 8)).ravel()
    K = sp.coo_matrix(((Ke.ravel()[None, :] * E[:, None]).ravel(), (iK, jK)), shape=(2 * nn, 2 * nn)).tocsr()

    delta = 1.0
    top_nodes = [node(0, j) for j in range(w + 1)]
    touches = [(j < w and solid[0, j]) or (j > 0 and solid[0, j - 1]) for j in range(w + 1)]
    top_fix = np.array([2 * n + 1 for n, t in zip(top_nodes, touches) if t])
    bot_fix = np.array([2 * node(h, j) + 1 for j in range(w + 1)])
    fixed = np.unique(np.concatenate([top_fix, bot_fix, [2 * node(h, 0)]]))
    u = np.zeros(2 * nn)
    u[top_fix] = -delta
    free = np.setdiff1d(np.arange(2 * nn), fixed)
    rhs = -K[free][:, fixed] @ u[fixed]
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)

    ue = u[edof]
    strain = ue @ Bc.T
    sig = (strain @ D.T) * E[:, None]
    vm = np.sqrt(np.maximum(sig[:, 0] ** 2 - sig[:, 0] * sig[:, 1] + sig[:, 1] ** 2 + 3 * sig[:, 2] ** 2, 0)).reshape(h, w)
    reaction = abs((K @ u)[top_fix].sum())               # total vertical force through the plate
    nominal = reaction / w                               # force per unit width (same units as sigma)
    scale = LOAD_MPA / nominal                           # -> MPa
    ux = u[0::2].reshape(h + 1, w + 1)
    uy = u[1::2].reshape(h + 1, w + 1)
    c = lambda a: 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
    return dict(vm_mpa=vm * scale * solid, ux=c(ux), uy=c(uy), top_uy=float(uy[0].mean()))


# ----------------------------------------------------------------------------- model + frames
def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class PorousModel:
    def __init__(self, h=90, w=150, porosity=0.35, seed=4, max_defo_px=3.0):
        self.h, self.w = h, w
        self.solid = make_porous(h, w, porosity, seed)
        self.porosity = 1 - self.solid.mean()
        f = solve_compression(self.solid)
        vm = ndi.gaussian_filter(f["vm_mpa"], 0.9) * self.solid
        self.stress_mpa = vm
        p99 = np.percentile(vm[self.solid], 95.0)
        self.stress_norm = np.clip(vm / p99, 0, 1)
        self.ref_mpa = float(p99)
        umax = max(np.abs(f["ux"]).max(), np.abs(f["uy"]).max())
        self.s_def = max_defo_px / umax                  # exaggeration so the squeeze is visible
        self.ux, self.uy = f["ux"], f["uy"]
        self.top_shift_px = -f["top_uy"] * self.s_def    # how far the plate travels (base px, downward)
        void_depth = ndi.distance_transform_edt(~self.solid)
        self.t_open = np.where(self.solid, 2.0, 1.0 - void_depth / max(void_depth.max(), 1e-9))
        self.edt_solid = ndi.distance_transform_edt(self.solid)
        rng = np.random.default_rng(5)
        self.noise = ndi.gaussian_filter(rng.standard_normal((h, w)), 2.0)
        self.noise /= np.abs(self.noise).max()

    # pixel (row, col) of the k strongest, well-separated stress peaks
    def neck_points(self, k=6, min_dist=14):
        s = self.stress_norm.copy()
        pts = []
        for _ in range(k):
            r, c = np.unravel_index(np.argmax(s), s.shape)
            if s[r, c] <= 0.2:
                break
            pts.append((r, c))
            s[max(r - min_dist, 0):r + min_dist + 1, max(c - min_dist, 0):c + min_dist + 1] = 0
        return pts

    def displaced(self, r, c, defo=1.0):
        """Where does pixel (r, c) end up (base px, row down) at deformation fraction `defo`?"""
        return r - self.uy[r, c] * self.s_def * defo, c + self.ux[r, c] * self.s_def * defo

    def frame(self, tau=1.0, defo=0.0, stress=0.0, up=5):
        """RGB uint8 image of shape (h*up, w*up, 3). tau: pores opening 0..1, defo: squeeze 0..1, stress: glow 0..1."""
        h, w = self.h, self.w
        H, W = h * up, w * up
        open_amt = np.where(self.solid, 0.0, np.clip((tau - self.t_open) / 0.14, 0, 1))
        alpha = ndi.zoom(1.0 - open_amt, up, order=1)
        alpha = _smoothstep(0.35, 0.65, ndi.gaussian_filter(alpha, up * 0.45))

        thick = ndi.zoom(np.minimum(self.edt_solid, 8.0) / 8.0, up, order=1)
        tex = ndi.zoom(self.noise, up, order=1)
        shade = 0.62 + 0.30 * (tau * thick + (1 - tau) * 0.5) + 0.07 * tex
        rim = np.clip(alpha - ndi.gaussian_filter(alpha, up * 1.3), 0, 1) * 1.2
        rock = ROCK[None, None, :] / 255.0 * (shade + rim)[..., None]

        s_eff = stress * ndi.zoom(self.stress_norm, up, order=1) ** 1.1
        k = np.clip(s_eff * 2.6, 0, 1)[..., None]
        ramp = np.stack([np.interp(s_eff, RAMP_POS, RAMP_COL[:, i]) for i in range(3)], -1) / 255.0
        rgb = np.clip(rock * (1 - k) + ramp * k * (0.85 + 0.3 * rim[..., None]), 0, 1)
        glow_src = (s_eff ** 2.0) * alpha

        if defo > 0:
            R, C = np.mgrid[0:H, 0:W].astype(float)
            uy = ndi.zoom(self.uy, up, order=1) * up * self.s_def * defo
            ux = ndi.zoom(self.ux, up, order=1) * up * self.s_def * defo
            warp = lambda a: ndi.map_coordinates(a, [R + uy, C - ux], order=1, mode="nearest")
            alpha, glow_src = warp(alpha), warp(glow_src)
            rgb = np.stack([warp(rgb[..., i]) for i in range(3)], -1)

        out = BG[None, None, :] / 255.0 * (1 - alpha[..., None]) + rgb * alpha[..., None]
        glow = ndi.gaussian_filter(glow_src, up * 2.4) * 2.2 + ndi.gaussian_filter(glow_src, up * 0.8) * 0.9
        out = 1 - (1 - out) * (1 - np.clip(glow[..., None], 0, 1) * (GLOW_COL / 255.0)[None, None, :])  # screen blend
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    import time
    from PIL import Image
    t0 = time.time()
    m = PorousModel()
    print(f"built + solved in {time.time() - t0:.1f}s")
    print(f"porosity            : {100 * m.porosity:.2f} %")
    print(f"grid                : {m.h} x {m.w} px")
    print(f"95th pct VM stress  : {m.ref_mpa:.0f} MPa (schematic, nominal load {LOAD_MPA:.0f} MPa)")
    print(f"necks found         : {m.neck_points()}")
    a = m.frame(0.0, 0, 0); b = m.frame(1.0, 0, 0); c = m.frame(1.0, 1.0, 1.0)
    Image.fromarray(np.concatenate([a, b, c], 0)).save("asset1_preview.png")
    print("wrote asset1_preview.png")

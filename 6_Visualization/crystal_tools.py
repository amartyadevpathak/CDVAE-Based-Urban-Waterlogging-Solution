"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Visualization
File: crystal_tools.py
Description: Custom 3D software rasterizer for the atomic crystal graphics engine.
===============================================================================
"""

"""
crystal_tools.py - shared helpers for Assets 3 and 5 (needs only numpy + Pillow; no PyMOL/Blender/ASE).

  read_cif()      tiny reader for pymatgen-style CIFs (P1, fractional coordinates)  -> works on your binder_candidate_*.cif
  supercell()     replicate a cell
  render()        software sphere renderer: shaded spheres, approximate ambient occlusion, rim light,
                  glowing bonds + unit-cell wireframe, bloom, vignette  (anti-aliased by supersampling)
  text helpers    glow text with proper subscripts for the overlay in Asset 5

It is NOT a ray tracer. If you want true ray-traced output use the PyMOL file for Asset 5.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ----------------------------------------------------------------------------- element look
COLORS = {  # sRGB 0-255, chosen for a dark teal/blue theme (Fe = warm accent so it pops against Mo)
    "Fe": (255, 110, 60), "Mo": (25, 230, 209), "Mn": (190, 110, 255), "Na": (120, 140, 255),
    "K": (60, 130, 255), "O": (210, 225, 255), "P": (255, 185, 60), "Cl": (80, 230, 150), "F": (150, 235, 255),
}
DISPLAY_R = {"Fe": 0.95, "Mo": 1.10, "Mn": 0.95, "Na": 1.00, "K": 1.25, "O": 0.55, "P": 0.75, "Cl": 0.85, "F": 0.50}
COV_R = {"Fe": 1.32, "Mo": 1.54, "Mn": 1.39, "Na": 1.66, "K": 2.03, "O": 0.66, "P": 1.07, "Cl": 1.02, "F": 0.57}
BG_CENTER, BG_EDGE = np.array([11, 22, 40]) / 255.0, np.array([2, 4, 9]) / 255.0


def color_of(sym):
    return np.array(COLORS.get(sym, (143, 163, 191)), float) / 255.0


# ----------------------------------------------------------------------------- CIF
def read_cif(path):
    """Return dict(symbols, frac (N,3), cell (3,3) lattice vectors as rows in Angstrom, formula)."""
    txt = open(path, encoding="utf-8", errors="ignore").read().replace("\r\n", "\n").replace("\r", "\n")
    lines = [l.strip() for l in txt.split("\n")]
    kv = {}
    for l in lines:
        if l.startswith("_cell_") or l.startswith("_chemical_formula_sum") or l.startswith("data_"):
            p = l.split(None, 1)
            if len(p) == 2:
                kv[p[0]] = p[1].strip("'\"")
    a, b, c = (float(kv[f"_cell_length_{k}"]) for k in "abc")
    al, be, ga = (math.radians(float(kv[f"_cell_angle_{k}"])) for k in ("alpha", "beta", "gamma"))
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    cell = np.array([[a, 0, 0], [b * math.cos(ga), b * math.sin(ga), 0], [cx, cy, cz]])

    sym, frac = [], []
    i = 0
    while i < len(lines):
        if lines[i] == "loop_":
            j, heads = i + 1, []
            while j < len(lines) and lines[j].startswith("_"):
                heads.append(lines[j]); j += 1
            if "_atom_site_fract_x" in heads:
                ix = [heads.index(f"_atom_site_fract_{k}") for k in "xyz"]
                isym = heads.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in heads else heads.index("_atom_site_label")
                while j < len(lines) and lines[j] and not lines[j].startswith(("_", "loop_", "data_")):
                    f = lines[j].split()
                    s = "".join(ch for ch in f[isym] if ch.isalpha())
                    sym.append(s[:2].capitalize() if len(s) > 1 and s[1].islower() else s[:1].upper())
                    frac.append([float(f[k].split("(")[0]) for k in ix])
                    j += 1
                break
            i = j
        else:
            i += 1
    return dict(symbols=sym, frac=np.array(frac), cell=cell, formula=kv.get("_chemical_formula_sum", ""), name=kv.get("data_", ""))


def supercell(cif, reps):
    rx, ry, rz = reps
    sym, pos = [], []
    for i in range(rx):
        for j in range(ry):
            for k in range(rz):
                for s, f in zip(cif["symbols"], cif["frac"]):
                    sym.append(s)
                    pos.append((f + np.array([i, j, k])) @ cif["cell"])
    big = cif["cell"] * np.array(reps)[:, None]
    pos = np.array(pos)
    centre = big.sum(0) / 2
    return sym, pos - centre, big          # positions centred on the supercell centre


def best_reps(n_atoms, target=48):
    best, score = (1, 1, 1), 1e9
    for rx in range(1, 5):
        for ry in range(1, 5):
            for rz in range(1, 5):
                sc = abs(n_atoms * rx * ry * rz - target) + 0.01 * (rx + ry + rz)
                if sc < score:
                    best, score = (rx, ry, rz), sc
    return best


def cell_edges(big):
    """12 edges (pairs of 3D points) of a cell centred on the origin."""
    c = big.sum(0) / 2
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    P = corners @ big - c
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(np.abs(corners[a] - corners[b])) == 1]
    return [(P[a], P[b]) for a, b in pairs]


# ----------------------------------------------------------------------------- rendering
def _rot(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Ry


def _background(W, H):
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H * 0.46) / (H / 2)) / 1.25
    t = np.clip(r, 0, 1)[..., None] ** 1.4
    return BG_CENTER[None, None, :] * (1 - t) + BG_EDGE[None, None, :] * t


def _ao(pos, rad):
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1) + np.eye(len(pos)) * 1e6
    occ = ((rad[None, :] * 1.15) / d) ** 2 * 0.22
    return 1.0 - np.clip(occ.sum(1), 0, 0.55)


def render(pos, rad, col, W=1920, H=1080, yaw=0.0, pitch=0.30, fit=3.0, ss=2, bonds=None, edges=None,
           edge_alpha=0.55, glow_boost=None, scene_radius=None, bloom=0.9, cx=0.5, cy=0.5):
    """
    pos (N,3) Angstrom, rad (N,) display radius, col (N,3) 0..1.
    bonds : list of (i, j, alpha) ; edges : list of (p, q) 3D points ; glow_boost (N,) extra emissive 0..1.
    fit   : camera distance in units of the scene radius (smaller = tighter).
    """
    Ws, Hs = W * ss, H * ss
    R = _rot(yaw, pitch)
    Q = pos @ R.T
    sr = scene_radius or float(np.linalg.norm(pos, axis=1).max() + rad.max())
    cam = sr * fit
    focal = 0.42 * Hs * cam / sr
    z = Q[:, 2] + cam
    s = focal / z
    sx, sy = Q[:, 0] * s + Ws * cx, -Q[:, 1] * s + Hs * cy
    rpx = rad * s
    ao = _ao(Q, rad)
    boost = np.zeros(len(pos)) if glow_boost is None else glow_boost

    canvas = np.zeros((Hs, Ws, 3), np.float32)
    zbuf = np.full((Hs, Ws), np.inf, np.float32)
    cover = np.zeros((Hs, Ws), np.float32)
    L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L)
    Hv = L + np.array([0, 0, 1.0]); Hv /= np.linalg.norm(Hv)
    zmin, zmax = z.min() - sr * 0.2, z.max() + sr * 0.2

    for i in np.argsort(-z):
        if rpx[i] < 0.5:
            continue
        x0, x1 = max(int(sx[i] - rpx[i]) - 1, 0), min(int(sx[i] + rpx[i]) + 2, Ws)
        y0, y1 = max(int(sy[i] - rpx[i]) - 1, 0), min(int(sy[i] + rpx[i]) + 2, Hs)
        if x0 >= x1 or y0 >= y1:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx, dy = (xs + 0.5 - sx[i]) / rpx[i], (ys + 0.5 - sy[i]) / rpx[i]
        d2 = dx * dx + dy * dy
        m = d2 <= 1.0
        nz = np.sqrt(np.clip(1 - d2, 0, 1))
        n = np.stack([dx, -dy, nz], -1)
        diff = np.clip(n @ L, 0, 1)
        spec = np.clip(n @ Hv, 0, 1) ** 60
        rim = (1 - nz) ** 2.6
        base = col[i]
        c = (base[None, None, :] * (0.16 * ao[i] + 0.88 * diff[..., None] * (0.55 + 0.45 * ao[i]))
             + spec[..., None] * 0.55
             + rim[..., None] * (0.35 * base + 0.25 * np.array([0.2, 0.7, 1.0]))[None, None, :]
             + boost[i] * base[None, None, :] * 0.8)
        fog = np.clip((z[i] - zmin) / (zmax - zmin), 0, 1) ** 1.3 * 0.55
        c = c * (1 - fog) + BG_CENTER[None, None, :] * fog
        depth = z[i] - nz * rad[i]
        upd = m & (depth < zbuf[y0:y1, x0:x1])
        canvas[y0:y1, x0:x1][upd] = c[upd]
        zbuf[y0:y1, x0:x1][upd] = depth[upd]
        cover[y0:y1, x0:x1][upd] = 1.0

    # ---- bonds + cell wireframe on a separate glow layer (drawn *behind* the spheres)
    layer = Image.new("RGBA", (Ws, Hs), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    if edges:
        for p, q in edges:
            a, b = np.array(p) @ R.T, np.array(q) @ R.T
            za, zb = a[2] + cam, b[2] + cam
            pa = (a[0] * focal / za + Ws * cx, -a[1] * focal / za + Hs * cy)
            pb = (b[0] * focal / zb + Ws * cx, -b[1] * focal / zb + Hs * cy)
            dr.line([pa, pb], fill=(45, 156, 255, int(255 * edge_alpha)), width=max(1, int(1.4 * ss)))
    if bonds:
        for i, j, a in bonds:
            m_col = tuple(int(255 * v) for v in (0.5 * col[i] + 0.5 * col[j] * 0.0 + 0.5 * np.array([0.1, 0.9, 0.85])))
            dr.line([(sx[i], sy[i]), (sx[j], sy[j])], fill=m_col + (int(200 * a),), width=max(1, int(3.0 * ss * min(s[i], s[j]) / s.mean())))
    glow = layer.filter(ImageFilter.GaussianBlur(5 * ss))
    lay = np.asarray(layer, np.float32) / 255.0
    gl = np.asarray(glow, np.float32) / 255.0

    out = _background(Ws, Hs).astype(np.float32)
    out = out + gl[..., :3] * gl[..., 3:4] * 1.4
    out = out * (1 - lay[..., 3:4]) + lay[..., :3] * lay[..., 3:4]
    out = out * (1 - cover[..., None]) + canvas * cover[..., None]

    # ---- bloom from the bright parts of the spheres
    bright = np.clip(canvas * cover[..., None] - 0.45, 0, 1)
    bl = Image.fromarray((bright * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9 * ss))
    bl2 = Image.fromarray((bright * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(28 * ss))
    out = 1 - (1 - np.clip(out, 0, 1)) * (1 - np.asarray(bl, np.float32) / 255.0 * bloom) * (1 - np.asarray(bl2, np.float32) / 255.0 * bloom * 0.7)
    img = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    return img.resize((W, H), Image.LANCZOS) if ss > 1 else img


def find_bonds(pos, syms, alpha=1.0, scale=1.12):
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    cov = np.array([COV_R.get(s, 1.3) for s in syms])
    lim = scale * (cov[:, None] + cov[None, :])
    ii, jj = np.where(np.triu((d < lim) & (d > 0.1), 1))
    return [(int(i), int(j), alpha) for i, j in zip(ii, jj)]


# ----------------------------------------------------------------------------- text overlay (Pillow)
_FONTS = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "Helvetica.ttc", "SegoeUI-Bold.ttf", "Inter-Bold.ttf"]
_FONTS_R = ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "Helvetica.ttc", "SegoeUI.ttf", "Inter-Regular.ttf"]


def font(size, bold=True):
    for name in (_FONTS if bold else _FONTS_R):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_runs(img, xy, runs, glow_color=(25, 230, 209), alpha=1.0, glow=1.0):
    """runs = [(text, size, drop, (r,g,b), bold)] drawn left to right on ONE baseline with a soft glow.
    drop is a fraction of that run's size moved DOWN from the baseline (0.25 = subscript). xy = top-left of the tallest run."""
    if alpha <= 0:
        return img
    x, y = xy
    base_y = y + max(r[1] for r in runs) * 0.92
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for text, size, drop, colr, bold in runs:
        f = font(size, bold)
        d.text((x, base_y + drop * size), text, font=f, fill=tuple(colr) + (int(255 * min(alpha, 1.0)),), anchor="ls")
        x += f.getlength(text)
    g = layer.filter(ImageFilter.GaussianBlur(10)).point(lambda v: min(255, int(v * 1.6 * glow)))
    tint = Image.new("RGBA", img.size, tuple(glow_color) + (0,))
    tint.putalpha(g.split()[3])
    base = Image.alpha_composite(img.convert("RGBA"), tint)
    return Image.alpha_composite(base, layer).convert("RGB")


def formula_runs(formula, size, color=(240, 246, 255)):
    """'Na1 Mn4 O7' -> runs for draw_runs with real subscripts (the digit 1 is dropped)."""
    runs = []
    for tok in formula.replace("'", "").split():
        el = "".join(ch for ch in tok if ch.isalpha())
        n = "".join(ch for ch in tok if ch.isdigit() or ch == ".")
        runs.append((el, size, 0.0, color, True))
        if n and n != "1":
            runs.append((n, int(size * 0.62), 0.22, color, True))
    return runs


def ease_out_back(t, k=1.70158):
    t = min(max(t, 0.0), 1.0) - 1
    return 1 + (k + 1) * t ** 3 + k * t ** 2

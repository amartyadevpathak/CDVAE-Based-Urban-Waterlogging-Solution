"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Visualization
File: asset3_latent_mutation.py
Description: Renders the 3D atomic crystal structure morphing from noise to FeMo5.
===============================================================================
"""

"""
ASSET 3 - CDVAE latent space & crystal mutation: atoms dissolve into noise, mutate into the next candidate, and snap into place.

    python asset3_latent_mutation.py --preview            # 6 test frames of the last hop  -> frames_asset3/preview_*.png
    python asset3_latent_mutation.py                      # full sequence (about 360 frames, 12 s @ 30 fps)
    python asset3_latent_mutation.py --loop               # adds FeMo5 -> first structure so the clip loops seamlessly
    python asset3_latent_mutation.py --no-render          # only write latent_morph.extxyz (open in ASE / OVITO / VMD)

    ffmpeg -framerate 30 -i frames_asset3/mut_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 14 asset3_mutation.mp4

Uses ONLY your five binder_candidate_*.cif files. Order: lam0.2 -> 0.4 -> 0.8 -> 0.6 -> 0.5 (FeMo5 last = the discovery).

HONEST NOTE (for your narration): this is an illustration of the diffusion idea, not a decoded latent path.
  * the five candidates come from five separate latent optimisations (one per lambda), not from a single path;
  * the noise level follows CDVAE's real geometric schedule (sigma 10 -> 0.01, 50 levels, read from your checkpoint);
  * positions in between are an interpolation, not CDVAE decoder output.
"""
import argparse, math, os
import numpy as np
from crystal_tools import (read_cif, supercell, best_reps, cell_edges, find_bonds, render, color_of, DISPLAY_R,
                           draw_runs, formula_runs)

SEQ = ["lam0.2", "lam0.4", "lam0.8", "lam0.6", "FeMo5"]
FILE = "binder_candidate_35porosity_economic_{}.cif"
SIGMA_BEGIN, SIGMA_END = 10.0, 0.01          # CDVAE noise schedule (checkpoint hyper-parameters)
AMP_MAX = 3.2                                # Angstrom of visual scatter at sigma = 10
SCALE = 0.72                                 # sphere size factor
MUTED, WHITE, TEAL = (143, 163, 191), (240, 246, 255), (25, 230, 209)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def amp_from_progress(p):
    """p = denoising progress (0 pure noise, 1 clean) -> (sigma, visual amplitude in Angstrom)."""
    sigma = SIGMA_BEGIN * (SIGMA_END / SIGMA_BEGIN) ** p
    return sigma, AMP_MAX * (sigma / SIGMA_BEGIN) ** 0.42


def load(key, folders):
    # Ensure the absolute path is in the search folders
    abs_folder = r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\final_colab\cdvae-main\generated_binders_economic"
    if abs_folder not in folders:
        folders.append(abs_folder)
        
    if key == "FeMo5":
        p = r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\FeMo5.cif"
        cif = read_cif(p)
        syms, pos, big = supercell(cif, best_reps(len(cif["symbols"])))
        return dict(key=key, lam="0.5 (FeMo5)", syms=syms, pos=pos, big=big, formula=cif["formula"])
    
    filename = f"binder_candidate_35porosity_economic_{key}.cif"
    for d in folders:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            cif = read_cif(p)
            syms, pos, big = supercell(cif, best_reps(len(cif["symbols"])))
            lam = key.replace("lam", "")
            return dict(key=key, lam=lam, syms=syms, pos=pos, big=big, formula=cif["formula"])
            
    raise SystemExit(f"cannot find {filename} - please check the file paths!")


def pad(S, n):
    k = n - len(S["syms"])
    if k > 0:
        S = dict(S, syms=S["syms"] + ["X"] * k, pos=np.vstack([S["pos"], np.zeros((k, 3))]))
    return S


def match(pa, pb):
    """index array j so that atom i of A morphs into atom j of B (nearest-neighbour assignment)."""
    d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(d)
        out = np.empty(len(pa), int); out[r] = c
        return out
    except Exception:
        out, used = -np.ones(len(pa), int), set()
        for i in np.argsort(d.min(1)):
            for j in np.argsort(d[i]):
                if j not in used:
                    out[i] = j; used.add(j); break
        return out


def rad_col(S):
    rad = np.array([0.0 if s == "X" else DISPLAY_R.get(s, 1.0) * SCALE for s in S["syms"]])
    col = np.array([np.zeros(3) if s == "X" else color_of(s) for s in S["syms"]])
    return rad, col


def write_extxyz(path, frames):
    with open(path, "w") as f:
        for syms, pos, big in frames:
            keep = [i for i, s in enumerate(syms) if s != "X"]
            f.write(f"{len(keep)}\n")
            f.write('Lattice="' + " ".join(f"{v:.6f}" for v in big.ravel()) + '" Properties=species:S:1:pos:R:3 pbc="T T T"\n')
            shift = big.sum(0) / 2
            for i in keep:
                x, y, z = pos[i] + shift
                f.write(f"{syms[i]} {x:.5f} {y:.5f} {z:.5f}\n")


def hop(A, B, n, rng, frame0, total):
    """Yield per-frame dicts for the transition A -> B (n frames)."""
    N = max(len(A["syms"]), len(B["syms"]))
    A, B = pad(A, N), pad(B, N)
    j = match(A["pos"], B["pos"])
    Bp, Bs = B["pos"][j], [B["syms"][k] for k in j]
    radA, colA = rad_col(A)
    radB, colB = rad_col(dict(B, syms=Bs))
    ph, om = rng.uniform(0, 2 * math.pi, (N, 3)), rng.uniform(2.5, 6.0, (N, 3))
    delay = rng.uniform(0.0, 0.04, N)
    for k in range(n):
        u = k / n
        if u < 0.12:   p = 1.0
        elif u < 0.42: p = 1.0 - smooth((u - 0.12) / 0.30)          # noising
        elif u < 0.58: p = 0.0                                       # fully scrambled: identity swap happens here
        else:          p = smooth((u - 0.58) / 0.32)                # denoising
        sigma, amp = amp_from_progress(p)
        amp *= 1.0 - smooth((u - 0.90) / 0.10)                      # last bit: lock exactly onto the lattice
        mix = smooth((u - 0.40) / 0.20)
        t = (frame0 + k) / 30.0
        pos = (1 - mix) * A["pos"] + mix * Bp + amp * np.sin(ph + om * t)
        pulse = np.exp(-(((u - 0.93 - delay) / 0.022) ** 2))        # the "snap"
        rad = ((1 - mix) * radA + mix * radB) * (1 + 0.30 * pulse)
        col = (1 - mix) * colA + mix * colB
        syms = A["syms"] if mix < 0.5 else Bs
        big = (1 - mix) * A["big"] + mix * B["big"]
        stable = float(np.clip(1.0 - amp / 0.9, 0, 1))
        yield dict(pos=pos, rad=rad, col=col, syms=syms, big=big, boost=0.9 * pulse, stable=stable, sigma=sigma,
                   mix=mix, label=(A if mix < 0.5 else B), u=u)


def finish(img, fr, W, H):
    s = H / 1080.0
    X = int(90 * s)
    S = fr["label"]
    alpha = fr["stable"]
    img = draw_runs(img, (X, H - 150 * s), formula_runs(S["formula"], int(60 * s)), glow_color=TEAL, alpha=alpha, glow=0.7)
    img = draw_runs(img, (X, H - 80 * s), [(f"\u03bb = {S['lam']}   |   CDVAE latent candidate", int(26 * s), 0, MUTED, False)],
                    glow_color=TEAL, alpha=alpha * 0.9, glow=0.2)
    img = draw_runs(img, (W - 520 * s, 70 * s), [(f"noise level  \u03c3 = {fr['sigma']:.2f}", int(30 * s), 0, WHITE if fr['sigma'] > 0.2 else MUTED, False)],
                    glow_color=(45, 156, 255), alpha=0.9, glow=0.5 if fr['sigma'] > 0.2 else 0.15)
    return img


def render_frame_wrapper(args):
    import math, os
    from crystal_tools import find_bonds, cell_edges, render
    n, fr, width, height, ss, total, sr, out_dir, preview = args
    yaw = 2 * math.pi * n / total
    bonds = [(i, j, al * fr["stable"]) for i, j, al in find_bonds(fr["pos"], fr["syms"], 0.8)] if fr["stable"] > 0.05 else []
    img = render(fr["pos"], fr["rad"], fr["col"], width, height, yaw=yaw, pitch=0.30, fit=3.0, ss=ss,
                 bonds=bonds, edges=cell_edges(fr["big"]), edge_alpha=0.15 + 0.4 * fr["stable"],
                 glow_boost=fr["boost"], scene_radius=sr)
    img = finish(img, fr, width, height)
    img_path = os.path.join(out_dir, f"preview_{n:04d}.png" if preview else f"mut_{n:04d}.png")
    img.save(img_path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="folder with the binder_candidate_*.cif files")
    ap.add_argument("--out", default="frames_asset3")
    ap.add_argument("--hop-frames", type=int, default=72)
    ap.add_argument("--hold", type=int, default=36, help="frames to hold the final structure")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    folders = [x for x in (a.dir, here, ".", "/mnt/user-data/uploads") if x]
    S = [load(k, folders) for k in SEQ]
    if a.loop:
        S.append(S[0])
    rng = np.random.default_rng(7)
    seq = []                                   # (hop index, frame dict)
    f0 = 0
    for h in range(len(S) - 1):
        for fr in hop(S[h], S[h + 1], a.hop_frames, rng, f0, None):
            seq.append(fr)
        f0 += a.hop_frames
    # hold on the final structure (stable, slowly rotating)
    last = S[-1]
    rad, col = rad_col(last)
    for k in range(a.hold):
        seq.append(dict(pos=last["pos"], rad=rad, col=col, syms=last["syms"], big=last["big"], 
                        boost=np.zeros(len(last["pos"])), stable=1.0,
                        sigma=SIGMA_END, mix=1.0, label=last, u=1.0))
    total = len(seq)
    print(f"{len(S)} structures, {total} frames ({total / 30:.1f} s @ 30 fps)")

    write_extxyz("latent_morph.extxyz", [(fr["syms"], fr["pos"], fr["big"]) for fr in seq])
    print("wrote latent_morph.extxyz")
    if a.no_render:
        return

    sr = max(float(np.linalg.norm(fr["pos"], axis=1).max()) for fr in seq[:: max(1, total // 40)]) + 1.2
    os.makedirs(a.out, exist_ok=True)
    if a.preview:
        base = (len(S) - 2) * a.hop_frames
        picks = [base + int(u * a.hop_frames) for u in (0.08, 0.30, 0.50, 0.72, 0.86, 0.95)]
    else:
        picks = range(total)
        
    print(f"Rendering {len(picks)} frames using 8-core MULTIPROCESSING (at 1080p to prevent OOM)...")
    
    # We create a list of argument tuples for the worker
    task_args = []
    for n in picks:
        task_args.append((n, seq[n], a.width, a.height, a.ss, total, sr, a.out, a.preview))
        
    import concurrent.futures
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
        for done_n in executor.map(render_frame_wrapper, task_args):
            if done_n % 20 == 0:
                print(f"frame {done_n} rendered on core")
        
    print("done ->", a.out)


if __name__ == "__main__":
    main()

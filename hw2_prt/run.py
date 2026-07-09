"""HW2 - Precomputed Radiance Transfer (PRT) with order-2 spherical harmonics.

Offline software version of the GAMES202 WebGL PRT assignment. We:
  1. project procedural HDR environment maps onto 9 SH light coefficients,
  2. precompute a per-vertex diffuse transport vector (9 coeffs) in two modes:
       - unshadowed  T = A_hat_l * Y(n)         (analytic cosine lobe)
       - shadowed    T = MC over the sphere of V(w) max(0,n.w) Y(w),
         with visibility V from BVH ray casts against the scene mesh,
  3. relight in real time as a 9-dim dot product  L = albedo/pi * <l, T>.

Shadowed transport captures self-shadowing / contact shadows that the
unshadowed version misses; rotating the env is a cheap column shift + reproject.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import geometry as G
from common.geometry import look_at, perspective, normalize
from common.rasterizer import rasterize
from common.raytracer import BVH
from common import sh as SH
from common import img as IM

RES = 512
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def env_sky(H=64, W=128, sun_dir=(0.5, 0.7, 0.4), sun_col=(6.0, 5.4, 4.2),
            sun_sharp=60.0, sky_top=(0.25, 0.45, 0.95), sky_bot=(0.55, 0.42, 0.30)):
    th = (np.arange(H) + 0.5) / H * np.pi
    ph = (np.arange(W) + 0.5) / W * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    x = np.sin(TH) * np.cos(PH)
    y = np.cos(TH)
    z = np.sin(TH) * np.sin(PH)
    d = np.stack([x, y, z], -1)
    t = (y * 0.5 + 0.5)[..., None]
    sky = np.array(sky_bot) * (1 - t) + np.array(sky_top) * t
    sd = normalize(np.array(sun_dir))
    cosang = np.clip(d @ sd, -1, 1)
    sun = np.array(sun_col) * (np.clip(cosang, 0, 1) ** sun_sharp)[..., None]
    return sky + sun


def compute_transport(V, F, Nrm, ndir=400, shadowed=True):
    dirs = SH.sample_sphere(ndir, seed=3)          # (D,3) on full sphere
    Yd = SH.sh_basis(dirs)                          # (D,9)
    nverts = len(V)
    T = np.zeros((nverts, 9))
    cos = Nrm @ dirs.T                              # (Nv,D)
    weight = np.clip(cos, 0, None)                  # cosine, upper hemi
    if not shadowed:
        # analytic: T = A_hat_l * Y(n)  (equivalently MC without visibility)
        Yn = SH.sh_basis(Nrm)
        return Yn * SH.A_HAT[None, :]
    bvh = BVH(V, F)
    # cast only rays with positive cosine
    vi, di = np.where(weight > 1e-4)
    origins = V[vi] + Nrm[vi] * 1e-3
    raydirs = dirs[di]
    print(f"    casting {len(vi)} visibility rays over {len(F)} tris ...")
    blocked = bvh.occluded(origins, raydirs, tmax=1e3)
    vis = (~blocked).astype(float)
    contrib = (weight[vi, di] * vis)[:, None] * Yd[di]   # (K,9)
    np.add.at(T, vi, contrib)
    T *= (4.0 * np.pi / ndir)
    return T


def shade_prt(T, albedo, light_sh):
    """Per-vertex radiance from transport T (Nv,9) and light SH (9,3)."""
    irr = T @ light_sh                     # (Nv,3) irradiance
    return (albedo / np.pi) * irr


def main():
    t0 = time.time()
    torus = G.make_torus(R=1.1, r=0.4, nu=64, nv=32, center=(0, 0.46, 0))
    torus.albedo = np.array([0.85, 0.80, 0.72])
    ground = G.make_plane(size=2.6, y=0.0, albedo=(0.75, 0.75, 0.78), n=40)
    V, F, Nrm, Alb = G.merge([torus, ground])
    print(f"scene: {len(V)} verts, {len(F)} tris")

    print("  precomputing transport (unshadowed) ...")
    T_un = compute_transport(V, F, Nrm, shadowed=False)
    print("  precomputing transport (shadowed, ray-traced visibility) ...")
    T_sh = compute_transport(V, F, Nrm, ndir=400, shadowed=True)

    eye = np.array([2.6, 2.2, 3.0])
    cam_view = look_at(eye, np.array([0, 0.35, 0]), (0, 1, 0))
    CVP = perspective(40.0, 1.0, 0.1, 50.0) @ cam_view

    envs = {
        "skyA": env_sky(sun_dir=(0.6, 0.6, 0.5), sun_col=(7.0, 6.0, 4.5)),
        "skyB": env_sky(sun_dir=(-0.5, 0.5, -0.3), sun_col=(4.0, 5.0, 7.0),
                        sky_top=(0.15, 0.30, 0.75), sky_bot=(0.7, 0.55, 0.35)),
    }

    for ename, env in envs.items():
        lsh = SH.project_env_equirect(env)          # (9,3)
        # save the SH-band-limited env (what PRT actually "sees")
        recon = IM.reinhard(np.maximum(SH.env_from_sh(lsh, 64, 128), 0))
        IM.save_png(os.path.join(OUT, f"hw2_env_{ename}_sh.png"), recon)
        IM.save_png(os.path.join(OUT, f"hw2_env_{ename}_ref.png"),
                    IM.reinhard(env))
        for mode, T in [("unshadow", T_un), ("shadow", T_sh)]:
            col = shade_prt(T, Alb, lsh)
            r = rasterize(V, F, CVP, RES, RES, {"col": col})
            mask = r["tri"] >= 0
            out = IM.reinhard(np.maximum(r["col"], 0))
            out = np.where(mask[..., None], out, 0.03)
            IM.save_png(os.path.join(OUT, f"hw2_{ename}_{mode}.png"), out)
        print(f"  {ename}: rendered unshadowed + shadowed")

    # cheap relighting: rotate env about Y and reproject (shadowed)
    env = envs["skyA"]
    for k, ang in enumerate(np.linspace(0, 2 * np.pi, 4, endpoint=False)):
        rot = SH.rotate_env_y(env, ang)
        lsh = SH.project_env_equirect(rot)
        col = shade_prt(T_sh, Alb, lsh)
        r = rasterize(V, F, CVP, RES, RES, {"col": col})
        mask = r["tri"] >= 0
        out = np.where(mask[..., None], IM.reinhard(np.maximum(r["col"], 0)), 0.03)
        IM.save_png(os.path.join(OUT, f"hw2_relight_{k}.png"), out)
    print(f"  rendered 4-frame rotating-light relight sequence")

    # quantitative: energy under a uniform white env should return albedo
    white = np.ones((32, 64, 3))
    lsh = SH.project_env_equirect(white)
    col = shade_prt(T_un, Alb, lsh)
    print(f"  furnace check (unshadowed, white env): mean radiance/albedo = "
          f"{float(np.mean(col / np.maximum(Alb,1e-6))):.4f} (expect ~1.0)")
    print(f"done in {time.time()-t0:.1f}s -> results/hw2_*.png")


if __name__ == "__main__":
    main()

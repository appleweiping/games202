"""HW3 - Screen-space techniques: SSAO and SSR.

Offline software version of the GAMES202 screen-space assignment. A deferred
G-buffer (view-space position + normal, albedo, reflectivity) is rasterized on
the CPU, then:
  - SSAO: hemisphere-kernel occlusion sampling in view space with a range check,
    then a box blur -> ambient occlusion factor,
  - SSR: per-pixel view-space reflection ray marched in screen space with a
    binary-search refinement, sampling the shaded buffer at the hit.
Everything is vectorized over all pixels; kernel/march steps are the only loops.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import geometry as G
from common.geometry import look_at, perspective, normalize
from common.rasterizer import rasterize
from common import img as IM

RES = 512
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def build_scene():
    floor = G.make_plane(size=4.0, y=0.0, albedo=(0.62, 0.62, 0.66), n=48)
    objs = [
        G.make_box((-1.7, 0.0, -0.8), (-0.7, 1.3, 0.2)),
        G.make_sphere(0.65, 40, 80, center=(0.4, 0.65, -0.3)),
        G.make_box((1.0, 0.0, 0.3), (1.9, 0.9, 1.1)),
        G.make_sphere(0.4, 40, 80, center=(-0.4, 0.4, 1.0)),
    ]
    objs[0].albedo = np.array([0.85, 0.35, 0.30])
    objs[1].albedo = np.array([0.90, 0.80, 0.30])
    objs[2].albedo = np.array([0.30, 0.55, 0.85])
    objs[3].albedo = np.array([0.45, 0.80, 0.50])
    meshes = [floor] + objs
    refl = [np.full(len(floor.verts), 0.9)] + [np.zeros(len(m.verts)) for m in objs]
    V, F, N, A = G.merge(meshes)
    R = np.concatenate(refl)[:, None]
    return V, F, N, A, R


def view_to_screen(vpos, P, W, H):
    flat = vpos.reshape(-1, 3)
    h = np.c_[flat, np.ones(len(flat))]
    clip = h @ P.T
    w = clip[:, 3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    ndc = clip[:, :3] / w[:, None]
    u = (ndc[:, 0] * 0.5 + 0.5) * W
    v = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * H
    return u.reshape(vpos.shape[:-1]), v.reshape(vpos.shape[:-1])


def main():
    t0 = time.time()
    V, F, N, A, R = build_scene()
    print(f"scene: {len(V)} verts, {len(F)} tris")

    eye = np.array([0.0, 2.6, 4.6])
    view = look_at(eye, np.array([0.0, 0.55, 0.0]), (0, 1, 0))
    proj = perspective(42.0, 1.0, 0.1, 50.0)
    CVP = proj @ view

    Vh = np.c_[V, np.ones(len(V))]
    Vview = (Vh @ view.T)[:, :3]
    Nview = normalize(N @ np.linalg.inv(view[:3, :3]))

    g = rasterize(V, F, CVP, RES, RES,
                  {"vp": Vview, "vn": Nview, "alb": A, "refl": R})
    mask = g["tri"] >= 0
    vp = g["vp"]                       # view-space position
    vn = normalize(g["vn"])
    alb = g["alb"]
    refl = g["refl"][..., 0]
    geo_z = vp[..., 2]                 # view z (more negative = farther)

    IM.save_png(os.path.join(OUT, "hw3_gbuffer_normal.png"),
                np.where(mask[..., None], vn * 0.5 + 0.5, 0.0), gamma=False)
    IM.save_gray(os.path.join(OUT, "hw3_gbuffer_depth.png"),
                 np.where(mask, -geo_z, 0), vmin=2.0, vmax=7.0, cmap="magma")

    # ---- direct shading (view-space light) ----
    Ldir = normalize(np.array([0.4, 0.9, 0.5]))
    Ldir_v = normalize(view[:3, :3] @ Ldir)
    NoL = np.clip(np.sum(vn * Ldir_v, axis=-1), 0, 1)
    ambient = 0.25

    # ---- SSAO ----
    rng = np.random.default_rng(7)
    K = 48
    ker = rng.normal(size=(K, 3))
    ker[:, 2] = np.abs(ker[:, 2])
    ker = normalize(ker)
    scales = (np.arange(K) / K) ** 2
    ker *= (0.2 + 0.8 * scales)[:, None]      # cluster near origin
    radius = 0.16
    # tangent basis from view normal
    up = np.tile(np.array([0.0, 1.0, 0.0]), (RES, RES, 1))
    alt = np.tile(np.array([1.0, 0.0, 0.0]), (RES, RES, 1))
    use_alt = np.abs(vn[..., 1]) > 0.9
    upv = np.where(use_alt[..., None], alt, up)
    tang = normalize(np.cross(upv, vn))
    bitan = np.cross(vn, tang)
    occ = np.zeros((RES, RES))
    for k in range(K):
        s = ker[k]
        samp = vp + (tang * s[0] + bitan * s[1] + vn * s[2]) * radius
        su, sv = view_to_screen(samp, proj, RES, RES)
        iu = np.clip(np.round(su).astype(int), 0, RES - 1)
        iv = np.clip(np.round(sv).astype(int), 0, RES - 1)
        sample_geo_z = geo_z[iv, iu]                # geometry depth at sample px
        valid = mask[iv, iu]
        # occluded if real geometry is closer to camera than the sample point
        occluded = sample_geo_z >= (samp[..., 2] + 0.04)
        # smooth range falloff: distant occluders (beyond radius) don't count
        rangecheck = np.clip(radius / (np.abs(geo_z - sample_geo_z) + 1e-5), 0, 1)
        occ += np.where(occluded & valid, rangecheck, 0.0)
    ao = 1.0 - occ / K
    # box blur AO
    ao_b = ao.copy()
    for _ in range(2):
        p = np.pad(ao_b, 1, mode="edge")
        ao_b = sum(p[i:i + RES, j:j + RES] for i in range(3) for j in range(3)) / 9.0
    ao_b = np.where(mask, ao_b, 1.0)
    IM.save_gray(os.path.join(OUT, "hw3_ssao.png"), np.where(mask, ao_b, 0.0),
                 vmin=0, vmax=1)

    base_noao = alb * (ambient + 0.9 * NoL[..., None])
    shaded = alb * (ambient * ao_b[..., None] + 0.9 * NoL[..., None])
    shaded = np.where(mask[..., None], shaded, 0.03)
    base_noao = np.where(mask[..., None], base_noao, 0.03)
    IM.save_png(os.path.join(OUT, "hw3_no_ao.png"), base_noao)
    IM.save_png(os.path.join(OUT, "hw3_with_ao.png"), shaded)

    # ---- SSR: march reflection ray in view space, project to screen ----
    Vd = normalize(vp)                            # view dir from eye(origin) to point
    Rdir = Vd - 2.0 * np.sum(Vd * vn, axis=-1, keepdims=True) * vn
    Rdir = normalize(Rdir)
    do_ssr = (refl > 0.01) & mask
    refl_color = np.zeros((RES, RES, 3))
    hit_mask = np.zeros((RES, RES), bool)
    pos = vp.copy()
    step = 0.06
    NSTEP = 90
    prev_pos = pos.copy()
    active = do_ssr.copy()
    for i in range(NSTEP):
        prev_pos = pos.copy()
        pos = pos + Rdir * step
        su, sv = view_to_screen(pos, proj, RES, RES)
        iu = np.round(su).astype(int)
        iv = np.round(sv).astype(int)
        on = (iu >= 0) & (iu < RES) & (iv >= 0) & (iv < RES)
        iu_c = np.clip(iu, 0, RES - 1)
        iv_c = np.clip(iv, 0, RES - 1)
        gz = geo_z[iv_c, iu_c]
        gmask = mask[iv_c, iu_c]
        ray_z = pos[..., 2]
        # ray passed behind geometry -> potential hit (thickness limited)
        behind = (ray_z < gz - 1e-3) & (ray_z > gz - 0.35)
        newhit = active & on & gmask & behind & (~hit_mask)
        if newhit.any():
            # binary-search refine between prev_pos and pos
            lo = prev_pos[newhit]
            hi = pos[newhit]
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                mu, mv = view_to_screen(mid, proj, RES, RES)
                miu = np.clip(np.round(mu).astype(int), 0, RES - 1)
                miv = np.clip(np.round(mv).astype(int), 0, RES - 1)
                mgz = geo_z[miv, miu]
                mbehind = mid[..., 2] < mgz
                hi = np.where(mbehind[..., None], mid, hi)
                lo = np.where(mbehind[..., None], lo, mid)
            fu, fv = view_to_screen(hi, proj, RES, RES)
            fiu = np.clip(np.round(fu).astype(int), 0, RES - 1)
            fiv = np.clip(np.round(fv).astype(int), 0, RES - 1)
            refl_color[newhit] = shaded[fiv, fiu]
            hit_mask[newhit] = True
            active[newhit] = False
    # fresnel-ish falloff on the floor
    fres = 0.04 + 0.5 * np.clip(1.0 - np.abs(vn[..., 1]), 0, 1) ** 2
    k = (refl * np.where(hit_mask, 1.0, 0.0))[..., None]
    final = shaded * (1 - k) + refl_color * k
    final = np.where(mask[..., None], final, 0.03)
    IM.save_png(os.path.join(OUT, "hw3_ssr_layer.png"),
                np.where(hit_mask[..., None], refl_color, 0.0))
    IM.save_png(os.path.join(OUT, "hw3_final.png"), final)

    print(f"  SSAO mean AO over surfaces = {float(ao_b[mask].mean()):.4f}")
    print(f"  SSR pixels with a reflection hit = {int(hit_mask.sum())} "
          f"({100*hit_mask.sum()/max(do_ssr.sum(),1):.1f}% of reflective floor)")
    print(f"done in {time.time()-t0:.1f}s -> results/hw3_*.png")


if __name__ == "__main__":
    main()

"""HW1 - Real-time shadows: shadow mapping, PCF, and PCSS.

Software-rendered offline version of the GAMES202 WebGL assignment. A shadow
map (linear light-space distance) is rasterized from the light; the camera pass
then does hard shadow test, Percentage-Closer Filtering (fixed kernel), and
Percentage-Closer Soft Shadows (blocker search -> penumbra estimate -> variable
kernel). Produces real PNGs with increasingly soft, contact-hardening penumbrae.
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
SM = 1024
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def build_scene():
    meshes = [
        G.make_plane(size=6.0, y=0.0, albedo=(0.70, 0.70, 0.72)),
        G.make_sphere(0.9, 32, 64, center=(-1.4, 0.9, -0.3)),
        G.make_sphere(0.6, 32, 64, center=(1.3, 0.6, 0.8)),
        G.make_box((0.2, 0.0, -1.6), (1.4, 1.5, -0.9)),
    ]
    meshes[1].albedo = np.array([0.85, 0.35, 0.30])
    meshes[2].albedo = np.array([0.30, 0.55, 0.85])
    meshes[3].albedo = np.array([0.35, 0.75, 0.45])
    V, F, Nrm, Alb = G.merge(meshes)
    return V, F, Nrm, Alb


def main():
    t0 = time.time()
    V, F, Nrm, Alb = build_scene()
    print(f"scene: {len(V)} verts, {len(F)} tris")

    Lpos = np.array([3.2, 5.5, 3.0])
    Ltarget = np.array([0.0, 0.4, 0.0])
    light_view = look_at(Lpos, Ltarget, (0, 1, 0))
    light_proj = perspective(55.0, 1.0, 1.0, 20.0)
    LVP = light_proj @ light_view

    # ---- shadow map: linear distance from light ----
    smr = rasterize(V, F, LVP, SM, SM, {"wpos": V})
    covered = smr["tri"] >= 0
    wpos_sm = smr["wpos"]
    sm_dist = np.where(covered, np.linalg.norm(wpos_sm - Lpos, axis=-1), 1e9)
    IM.save_gray(os.path.join(OUT, "hw1_shadowmap.png"),
                 np.where(covered, np.linalg.norm(wpos_sm - Lpos, axis=-1), 0),
                 vmin=4.0, vmax=9.0, cmap="viridis")

    # ---- camera G-buffer ----
    eye = np.array([4.5, 3.2, 5.0])
    cam_view = look_at(eye, np.array([0, 0.6, 0]), (0, 1, 0))
    cam_proj = perspective(42.0, 1.0, 0.1, 50.0)
    CVP = cam_proj @ cam_view
    g = rasterize(V, F, CVP, RES, RES, {"wpos": V, "n": Nrm, "alb": Alb})
    mask = g["tri"] >= 0
    wpos = g["wpos"]
    nrm = normalize(g["n"])
    alb = g["alb"]

    # project world pos into light clip space -> shadow uv + receiver distance
    h = np.c_[wpos.reshape(-1, 3), np.ones(RES * RES)]
    lclip = (h @ LVP.T).reshape(RES, RES, 4)
    lw = lclip[..., 3:4]
    lndc = lclip[..., :3] / np.where(np.abs(lw) < 1e-9, 1e-9, lw)
    su = (lndc[..., 0] * 0.5 + 0.5) * SM
    sv = (1.0 - (lndc[..., 1] * 0.5 + 0.5)) * SM
    recv = np.linalg.norm(wpos - Lpos, axis=-1)

    Lvec = normalize(Lpos - wpos)
    NoL = np.clip(np.sum(nrm * Lvec, axis=-1), 0, 1)
    bias = np.clip(0.06 * (1.0 - NoL), 0.02, 0.08) + 0.02

    def sample_dist(u, v):
        iu = np.clip(np.round(u).astype(int), 0, SM - 1)
        iv = np.clip(np.round(v).astype(int), 0, SM - 1)
        return sm_dist[iv, iu]

    def in_map(u, v):
        return (u >= 0) & (u < SM) & (v >= 0) & (v < SM)

    # Poisson-ish disk offsets (texels) for PCF/PCSS
    rng = np.random.default_rng(1)
    ang = rng.random(25) * 2 * np.pi
    rad = np.sqrt(rng.random(25))
    disk = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)

    def hard():
        d = sample_dist(su, sv)
        lit = (recv - bias) <= d
        return np.where(in_map(su, sv), lit.astype(float), 1.0)

    def pcf(radius_tex):
        acc = np.zeros((RES, RES))
        for dx, dy in disk:
            d = sample_dist(su + dx * radius_tex, sv + dy * radius_tex)
            acc += ((recv - bias) <= d).astype(float)
        vis = acc / len(disk)
        return np.where(in_map(su, sv), vis, 1.0)

    def pcss(light_size_tex=45.0, search_tex=35.0):
        # 1) blocker search
        bsum = np.zeros((RES, RES))
        bcnt = np.zeros((RES, RES))
        for dx, dy in disk:
            d = sample_dist(su + dx * search_tex, sv + dy * search_tex)
            isb = d < (recv - bias)
            bsum += np.where(isb, d, 0.0)
            bcnt += isb.astype(float)
        d_blocker = np.where(bcnt > 0, bsum / np.maximum(bcnt, 1), recv)
        # 2) penumbra estimate (similar triangles)
        penumbra = np.clip((recv - d_blocker) / np.maximum(d_blocker, 1e-3), 0, None)
        radius = penumbra * light_size_tex
        radius = np.clip(radius, 0.6, 60.0)
        # 3) variable-kernel PCF
        acc = np.zeros((RES, RES))
        for dx, dy in disk:
            d = sample_dist(su + dx * radius, sv + dy * radius)
            acc += ((recv - bias) <= d).astype(float)
        vis = acc / len(disk)
        # fully-lit where no blockers found
        vis = np.where(bcnt > 0, vis, 1.0)
        return np.where(in_map(su, sv), vis, 1.0)

    def shade(vis):
        ambient = 0.18
        diff = NoL * vis
        col = alb * (ambient + 0.95 * diff[..., None])
        col = np.where(mask[..., None], col, 0.04)   # bg
        return col

    for name, vis in [("hard", hard()), ("pcf", pcf(2.2)), ("pcss", pcss())]:
        IM.save_png(os.path.join(OUT, f"hw1_{name}.png"), shade(vis))
        litfrac = float(vis[mask].mean())
        print(f"  {name:5s}: mean visibility over surfaces = {litfrac:.4f}")

    # penumbra metric: PCSS softens with distance from contact
    print(f"done in {time.time()-t0:.1f}s -> results/hw1_*.png")


if __name__ == "__main__":
    main()

"""HW5 - Real-time ray tracing + denoising.

Offline software version of the GAMES202 RTRT assignment. A vectorized
(wavefront) Monte-Carlo path tracer renders a Cornell box; a 1-sample-per-pixel
image is extremely noisy. We reconstruct it with the edge-avoiding a-trous
wavelet filter (Dammertz et al. 2010, the spatial core of SVGF): albedo is
demodulated, then 5 a-trous passes with increasing dilation filter the
irradiance using joint weights from luminance, G-buffer normal and world
position, and albedo is remodulated back. PSNR against a high-spp reference
quantifies the reconstruction.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.geometry import normalize
from common import img as IM

RES = 256
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


class Sphere:
    def __init__(self, c, r, albedo=(0.8, 0.8, 0.8), emiss=(0, 0, 0)):
        self.c = np.array(c, float)
        self.r = float(r)
        self.albedo = np.array(albedo, float)
        self.emiss = np.array(emiss, float)

    def intersect(self, O, D):
        oc = O - self.c
        b = np.sum(D * oc, axis=-1)
        c2 = np.sum(oc * oc, axis=-1) - self.r * self.r
        disc = b * b - c2
        t = np.full(len(O), np.inf)
        ok = disc > 0
        sq = np.sqrt(np.where(ok, disc, 0))
        t0 = -b - sq
        t1 = -b + sq
        cand = np.where(t0 > 1e-4, t0, t1)
        t = np.where(ok & (cand > 1e-4), cand, np.inf)
        return t

    def normal(self, p):
        return normalize(p - self.c)


class Quad:
    def __init__(self, p0, e1, e2, albedo=(0.8, 0.8, 0.8), emiss=(0, 0, 0)):
        self.p0 = np.array(p0, float)
        self.e1 = np.array(e1, float)
        self.e2 = np.array(e2, float)
        self.n = normalize(np.cross(self.e1, self.e2))
        self.i1 = self.e1 / np.dot(self.e1, self.e1)
        self.i2 = self.e2 / np.dot(self.e2, self.e2)
        self.albedo = np.array(albedo, float)
        self.emiss = np.array(emiss, float)

    def intersect(self, O, D):
        denom = D @ self.n
        ok = np.abs(denom) > 1e-9
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(ok, ((self.p0 - O) @ self.n) / np.where(ok, denom, 1), np.inf)
            tf = np.where(np.isfinite(t), t, 0.0)
            p = O + tf[:, None] * D
            u = (p - self.p0) @ self.i1
            v = (p - self.p0) @ self.i2
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (t > 1e-4)
        return np.where(inside, t, np.inf)

    def normal(self, p):
        return np.tile(self.n, (len(p), 1))


def cornell():
    white = (0.75, 0.75, 0.75)
    red = (0.75, 0.20, 0.20)
    green = (0.20, 0.75, 0.20)
    S = 2.0
    prims = [
        Quad([-S, -S, -S], [2 * S, 0, 0], [0, 0, 2 * S], white),        # floor
        Quad([-S, S, -S], [0, 0, 2 * S], [2 * S, 0, 0], white),         # ceiling
        Quad([-S, -S, -S], [0, 2 * S, 0], [0, 0, 2 * S], red),          # left (red)
        Quad([S, -S, -S], [0, 0, 2 * S], [0, 2 * S, 0], green),         # right (green)
        Quad([-S, -S, -S], [2 * S, 0, 0], [0, 2 * S, 0], white),        # back
        Sphere([-0.8, -S + 0.7, -0.6], 0.7, (0.85, 0.85, 0.88)),
        Sphere([0.9, -S + 0.55, 0.5], 0.55, (0.9, 0.75, 0.35)),
        Quad([-0.7, S - 0.001, -0.7], [1.4, 0, 0], [0, 0, 1.4],
             (0, 0, 0), emiss=(14.0, 13.0, 11.0)),                      # ceiling light
    ]
    return prims


def scene_intersect(prims, O, D):
    best_t = np.full(len(O), np.inf)
    best_id = np.full(len(O), -1, int)
    for i, pr in enumerate(prims):
        t = pr.intersect(O, D)
        closer = t < best_t
        best_t = np.where(closer, t, best_t)
        best_id = np.where(closer, i, best_id)
    return best_t, best_id


def gather(prims, best_id, p):
    n = np.zeros_like(p)
    alb = np.zeros_like(p)
    emi = np.zeros_like(p)
    for i, pr in enumerate(prims):
        m = best_id == i
        if not m.any():
            continue
        n[m] = pr.normal(p[m])
        alb[m] = pr.albedo
        emi[m] = pr.emiss
    return n, alb, emi


def cosine_sample(n, rng):
    u1 = rng.random(len(n))
    u2 = rng.random(len(n))
    r = np.sqrt(u1)
    phi = 2 * np.pi * u2
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    z = np.sqrt(np.clip(1 - u1, 0, 1))
    a = np.where(np.abs(n[:, 0:1]) > 0.9, np.array([0, 1, 0.0]), np.array([1, 0, 0.0]))
    t = normalize(np.cross(a * np.ones_like(n), n))
    b = np.cross(n, t)
    return normalize(t * x[:, None] + b * y[:, None] + n * z[:, None])


def make_primary():
    eye = np.array([0.0, 0.0, 6.2])
    xs = (np.arange(RES) + 0.5) / RES * 2 - 1
    ys = 1 - (np.arange(RES) + 0.5) / RES * 2
    gx, gy = np.meshgrid(xs, ys)
    scale = 0.55
    D = np.stack([gx * scale, gy * scale, -np.ones_like(gx)], -1).reshape(-1, 3)
    D = normalize(D)
    O = np.tile(eye, (RES * RES, 1))
    return O, D


def path_trace(prims, O, D, spp, max_depth, seed, light_idx=-1):
    """Vectorized diffuse path tracer with next-event estimation (direct area-
    light sampling + shadow ray). Emission is only added on the camera ray to
    avoid double counting; all other light transport comes from NEE."""
    rng = np.random.default_rng(seed)
    light = prims[light_idx]
    l_p0, l_e1, l_e2 = light.p0, light.e1, light.e2
    l_n = light.n
    l_Le = light.emiss
    l_area = np.linalg.norm(np.cross(l_e1, l_e2))
    light_id = list(range(len(prims)))[light_idx]
    R = len(O)
    accum = np.zeros((R, 3))
    for s in range(spp):
        o = O.copy()
        d = D.copy()
        thr = np.ones((R, 3))
        radiance = np.zeros((R, 3))
        alive = np.ones(R, bool)
        for depth in range(max_depth):
            if not alive.any():
                break
            t, bid = scene_intersect(prims, o[alive], d[alive])
            idx = np.where(alive)[0]
            miss = ~np.isfinite(t)
            alive[idx[miss]] = False
            hit = ~miss
            if not hit.any():
                continue
            hidx = idx[hit]
            dh = d[hidx]
            p = o[hidx] + t[hit][:, None] * dh
            n, alb, emi = gather(prims, bid[hit], p)
            n = np.where(np.sum(n * dh, -1)[:, None] > 0, -n, n)   # face the ray
            is_emit = np.any(emi > 0, -1)
            if depth == 0:                       # camera directly sees the light
                radiance[hidx] += thr[hidx] * emi
            # --- next-event estimation on diffuse (non-emitter) hits ---
            diff = ~is_emit
            if diff.any():
                di = hidx[diff]
                pd = p[diff]
                nd = n[diff]
                ad = alb[diff]
                u = rng.random(len(di))
                v = rng.random(len(di))
                q = l_p0 + u[:, None] * l_e1 + v[:, None] * l_e2
                w = q - pd
                dist = np.linalg.norm(w, axis=-1)
                wi = w / dist[:, None]
                cos_s = np.clip(np.sum(nd * wi, -1), 0, 1)
                cos_l = np.clip(np.sum(l_n * -wi, -1), 0, 1)
                so = pd + nd * 1e-3
                st, sid = scene_intersect(prims, so, wi)
                vis = (sid == light_id)
                geom = cos_s * cos_l / np.maximum(dist * dist, 1e-6)
                contrib = (thr[di] * (ad / np.pi) * l_Le[None, :]
                           * (geom * l_area * vis)[:, None])
                radiance[di] += contrib
            # --- indirect diffuse bounce (cosine sampled) ---
            newd = cosine_sample(n, rng)
            thr[hidx] *= alb
            o[hidx] = p + n * 1e-3
            d[hidx] = newd
            alive[hidx[is_emit]] = False         # emitter is a sink
        accum += radiance
    return accum / spp


def gbuffer(prims, O, D):
    t, bid = scene_intersect(prims, O, D)
    hit = np.isfinite(t)
    p = O + np.where(hit, t, 0)[:, None] * D
    n, alb, emi = gather(prims, bid, p)
    n = np.where(np.sum(n * D, -1)[:, None] > 0, -n, n)
    n = np.where(hit[:, None], n, 0)
    p = np.where(hit[:, None], p, 0)
    alb = np.where(hit[:, None], alb, 0)
    return (hit.reshape(RES, RES), p.reshape(RES, RES, 3),
            n.reshape(RES, RES, 3), alb.reshape(RES, RES, 3))


def atrous_denoise(color, albedo, normal, pos, mask,
                   sigma_c=4.0, sigma_n=64.0, sigma_p=0.6, iters=5):
    """Edge-avoiding a-trous wavelet filter on albedo-demodulated irradiance."""
    eps = 1e-3
    irr = color / np.maximum(albedo, eps)          # demodulate albedo
    irr = np.where(mask[..., None], irr, 0)
    # clamp fireflies to a high percentile of the lit pixels
    if mask.any():
        hi = np.percentile(irr[mask], 99.5, axis=0)
        irr = np.minimum(irr, np.maximum(hi, eps)[None, None, :])
    lum = irr @ np.array([0.2126, 0.7152, 0.0722])
    h = np.array([1, 4, 6, 4, 1.0]) / 16.0
    offs = np.arange(-2, 3)
    out = irr.copy()
    cur = irr.copy()
    for it in range(iters):
        step = 1 << it
        acc = np.zeros_like(cur)
        wsum = np.zeros(cur.shape[:2])
        for di in offs:
            for dj in offs:
                ky = h[di + 2] * h[dj + 2]
                sy = np.clip(np.arange(RES) + di * step, 0, RES - 1)
                sx = np.clip(np.arange(RES) + dj * step, 0, RES - 1)
                cq = cur[np.ix_(sy, sx)]
                nq = normal[np.ix_(sy, sx)]
                pq = pos[np.ix_(sy, sx)]
                lq = lum[np.ix_(sy, sx)]
                mq = mask[np.ix_(sy, sx)]
                wc = np.exp(-np.abs(lum - lq) / (sigma_c + eps))
                wn = np.power(np.clip(np.sum(normal * nq, -1), 0, 1), sigma_n)
                dp = np.sum((pos - pq) ** 2, -1)
                wp = np.exp(-dp / (sigma_p * sigma_p + eps))
                w = ky * wc * wn * wp * mq
                acc += w[..., None] * cq
                wsum += w
        cur = np.where(wsum[..., None] > 1e-8, acc / np.maximum(wsum[..., None], 1e-8), cur)
    return np.where(mask[..., None], cur * np.maximum(albedo, eps), 0)


def main():
    t0 = time.time()
    prims = cornell()
    O, D = make_primary()

    print("  rasterizing G-buffer (primary hits) ...")
    mask, pos, nrm, alb = gbuffer(prims, O, D)
    IM.save_png(os.path.join(OUT, "hw5_gbuffer_albedo.png"), alb, gamma=True)
    IM.save_png(os.path.join(OUT, "hw5_gbuffer_normal.png"),
                np.where(mask[..., None], nrm * 0.5 + 0.5, 0), gamma=False)

    light_idx = len(prims) - 1
    print("  path tracing 1 spp (noisy input, with NEE) ...")
    noisy = path_trace(prims, O, D, spp=1, max_depth=4, seed=1,
                       light_idx=light_idx).reshape(RES, RES, 3)
    REF_SPP = int(os.environ.get("REF_SPP", "256"))
    print(f"  path tracing {REF_SPP}-spp reference ...")
    ref = path_trace(prims, O, D, spp=REF_SPP, max_depth=4, seed=99,
                     light_idx=light_idx).reshape(RES, RES, 3)

    def tonemap(x):
        return IM.reinhard(np.maximum(x, 0))

    IM.save_png(os.path.join(OUT, "hw5_noisy_1spp.png"), tonemap(noisy))
    IM.save_png(os.path.join(OUT, f"hw5_reference_{REF_SPP}spp.png"), tonemap(ref))

    print("  denoising with edge-avoiding a-trous wavelet filter ...")
    den = atrous_denoise(noisy, alb, nrm, pos, mask)
    IM.save_png(os.path.join(OUT, "hw5_denoised.png"), tonemap(den))

    # PSNR in tonemapped LDR space (what the viewer sees)
    r_t, n_t, d_t = tonemap(ref), tonemap(noisy), tonemap(den)
    psnr_noisy = IM.psnr(n_t, r_t)
    psnr_den = IM.psnr(d_t, r_t)
    # also side-by-side
    strip = np.concatenate([n_t, d_t, r_t], axis=1)
    IM.save_png(os.path.join(OUT, "hw5_compare_noisy_denoised_ref.png"), strip)

    print(f"  reference spp                = {REF_SPP}")
    print(f"  PSNR  noisy(1spp) vs ref     = {psnr_noisy:6.2f} dB")
    print(f"  PSNR  denoised    vs ref     = {psnr_den:6.2f} dB")
    print(f"  improvement                  = +{psnr_den - psnr_noisy:5.2f} dB")
    print(f"done in {time.time()-t0:.1f}s -> results/hw5_*.png")


if __name__ == "__main__":
    main()

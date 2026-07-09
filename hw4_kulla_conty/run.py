"""HW4 - Kulla-Conty microfacet BRDF + real-time environment lighting.

Offline software version of the GAMES202 assignment. Single-scattering GGX
microfacet BRDFs lose energy at high roughness (the classic "rough metal goes
dark") because masking-shadowing throws away multiply-scattered paths. We:

  1. precompute the directional-albedo LUT  E(mu, roughness)  by GGX
     importance-sampled Monte Carlo (F=1 white furnace),
  2. compute E_avg(roughness),
  3. build the Kulla-Conty multiple-scattering compensation lobe f_ms and show,
     with a WHITE FURNACE TEST, that single scatter darkens with roughness while
     single + multi scatter conserves energy (reflectance -> 1.0 everywhere),
  4. render environment-lit metal spheres of increasing roughness (real GGX
     importance-sampled env reflection) with vs without the compensation.
"""
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import brdf as B
from common.geometry import normalize
from common import img as IM

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def build_lut(nr=24, nmu=24, nsamp=2048):
    roughs = (np.arange(nr) + 0.5) / nr
    mus = (np.arange(nmu) + 0.5) / nmu
    E = np.zeros((nr, nmu))
    for i, r in enumerate(roughs):
        for j, m in enumerate(mus):
            E[i, j] = B.directional_albedo(m, r, nsamples=nsamp, seed=100 + i * nmu + j)
    Eavg = np.array([B.E_avg(mus, E[i]) for i in range(nr)])
    return roughs, mus, E, Eavg


def lookupE(E, roughs, mus, r, mu):
    """Bilinear lookup into the LUT."""
    r = np.clip(r, roughs[0], roughs[-1])
    mu = np.clip(mu, mus[0], mus[-1])
    fi = np.interp(r, roughs, np.arange(len(roughs)))
    fj = np.interp(mu, mus, np.arange(len(mus)))
    i0 = np.floor(fi).astype(int)
    j0 = np.floor(fj).astype(int)
    i1 = np.minimum(i0 + 1, len(roughs) - 1)
    j1 = np.minimum(j0 + 1, len(mus) - 1)
    ti = fi - i0
    tj = fj - j0
    return ((1 - ti) * (1 - tj) * E[i0, j0] + (1 - ti) * tj * E[i0, j1]
            + ti * (1 - tj) * E[i1, j0] + ti * tj * E[i1, j1])


def sphere_field(res, cx, cy, rad):
    """Return (mask, normal) for an analytic sphere disk centered (cx,cy)."""
    ys, xs = np.mgrid[0:res, 0:res]
    x = (xs - cx) / rad
    y = -(ys - cy) / rad
    r2 = x * x + y * y
    mask = r2 <= 1.0
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    n = np.stack([x, y, z], -1)
    return mask, n


def furnace_test(E, roughs, mus, Eavg):
    """White furnace: uniform L=1, metal F0=1. Reflectance should be 1."""
    K = 6
    rough_vals = np.linspace(0.1, 1.0, K)
    res = 180
    W = res * K
    uncomp = np.zeros((res, W, 3))
    comp = np.zeros((res, W, 3))
    stats = []
    for k, r in enumerate(rough_vals):
        cx = res // 2
        mask, n = sphere_field(res, cx, res // 2, res * 0.42)
        mu = np.clip(n[..., 2], 1e-3, 1)
        Ess = lookupE(E, roughs, mus, r, mu)              # single-scatter albedo
        eavg = np.interp(r, roughs, Eavg)
        # multi-scatter albedo E_ms(mu): integrate the KC f_ms lobe over the
        # incident hemisphere (analytically this equals 1 - E_ss(mu))
        mi = mus
        Ei = lookupE(E, roughs, mus, r, mi)
        fms_col = (1 - Ess)[..., None] * (1 - Ei)[None, None, :] / (np.pi * (1 - eavg) + 1e-8)
        Ems = 2 * np.pi * np.sum(fms_col * (mi * (mi[1] - mi[0]))[None, None, :], axis=-1)
        band = slice(k * res, (k + 1) * res)
        for c in range(3):
            uncomp[:, band, c] = np.where(mask, Ess, 0.0)
            comp[:, band, c] = np.where(mask, Ess + Ems, 0.0)
        stats.append((r, float(Ess[mask].mean()), float((Ess + Ems)[mask].mean())))
    IM.save_png(os.path.join(OUT, "hw4_furnace_uncompensated.png"), uncomp, gamma=False)
    IM.save_png(os.path.join(OUT, "hw4_furnace_compensated.png"), comp, gamma=False)
    return stats


def env_sky(H=64, W=128):
    th = (np.arange(H) + 0.5) / H * np.pi
    ph = (np.arange(W) + 0.5) / W * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    y = np.cos(TH)
    t = (y * 0.5 + 0.5)[..., None]
    sky = np.array([0.5, 0.35, 0.25]) * (1 - t) + np.array([0.35, 0.55, 1.1]) * t
    d = np.stack([np.sin(TH) * np.cos(PH), y, np.sin(TH) * np.sin(PH)], -1)
    sd = normalize(np.array([0.4, 0.6, 0.5]))
    sun = np.array([8.0, 7.2, 6.0]) * (np.clip(d @ sd, 0, 1) ** 80)[..., None]
    return sky + sun


def env_lookup(env, dirs):
    H, W, _ = env.shape
    d = normalize(dirs)
    th = np.arccos(np.clip(d[..., 1], -1, 1))
    ph = np.arctan2(d[..., 2], d[..., 0]) % (2 * np.pi)
    iy = np.clip((th / np.pi * H).astype(int), 0, H - 1)
    ix = np.clip((ph / (2 * np.pi) * W).astype(int), 0, W - 1)
    return env[iy, ix]


def onb(n):
    """Orthonormal basis around n (...,3)."""
    a = np.where(np.abs(n[..., 0:1]) > 0.9, np.array([0, 1, 0.0]), np.array([1, 0, 0.0]))
    t = normalize(np.cross(a * np.ones_like(n), n))
    b = np.cross(n, t)
    return t, b


def env_render(E, roughs, mus, Eavg, env, compensate):
    K = 5
    rough_vals = np.linspace(0.05, 0.9, K)
    res = 200
    Wtot = res * K
    out = np.zeros((res, Wtot, 3))
    F0 = np.array([1.0, 0.85, 0.4])       # gold-ish metal
    rng = np.random.default_rng(0)
    NS = 96
    for k, r in enumerate(rough_vals):
        alpha = max(r * r, 1e-3)
        mask, n = sphere_field(res, res // 2, res // 2, res * 0.42)
        idx = np.where(mask)
        nn = n[idx]                                     # (P,3)
        V = np.array([0.0, 0.0, 1.0])
        t, b = onb(nn)
        col = np.zeros((len(nn), 3))
        NoV = np.clip(nn[:, 2], 1e-3, 1)
        for s in range(NS):
            u1, u2 = rng.random(len(nn)), rng.random(len(nn))
            Ht = B.sample_ggx(u1, u2, alpha)            # tangent space (P,3)
            H = (t * Ht[:, 0:1] + b * Ht[:, 1:2] + nn * Ht[:, 2:3])
            VoH = np.clip(np.sum(H * V, -1), 0, 1)
            L = 2 * VoH[:, None] * H - V
            NoL = np.sum(nn * L, -1)
            NoH = np.clip(np.sum(nn * H, -1), 1e-4, 1)
            valid = NoL > 0
            G = B.smith_G(NoV, np.clip(NoL, 1e-4, 1), alpha)
            w = np.where(valid, G * VoH / (NoV * NoH + 1e-6), 0.0)
            Fr = B.fresnel_schlick(VoH[:, None], F0[None, :])
            Li = env_lookup(env, L)
            col += (w[:, None] * Fr) * Li
        col /= NS
        if compensate:
            Ess = lookupE(E, roughs, mus, r, NoV)
            eavg = np.interp(r, roughs, Eavg)
            # multi-scatter tint (Fdez-Aguera): color = Favg^2 Eavg/(1-Favg(1-Eavg))
            Favg = (F0 + (1 - F0) / 21.0)
            ms_scale = (1 - Ess)[:, None]
            tint = Favg[None, :] * Favg[None, :] * eavg / (1 - Favg * (1 - eavg))[None, :]
            avg_rad = env.reshape(-1, 3).mean(0)
            col += ms_scale * tint * avg_rad[None, :]
        band = slice(k * res, (k + 1) * res)
        canvas = np.zeros((res, res, 3))
        canvas[idx] = col
        out[:, band, :] = canvas
    return IM.reinhard(np.maximum(out, 0))


def main():
    t0 = time.time()
    print("  building directional-albedo LUT E(mu, roughness) ...")
    roughs, mus, E, Eavg = build_lut()
    np.save(os.path.join(OUT, "hw4_Emu_lut.npy"), E)

    # LUT heatmap
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    im = ax[0].imshow(E, origin="lower", aspect="auto", cmap="viridis",
                      extent=[mus[0], mus[-1], roughs[0], roughs[-1]], vmin=0, vmax=1)
    ax[0].set_xlabel("cos(theta_v) = mu"); ax[0].set_ylabel("roughness")
    ax[0].set_title("Directional albedo E(mu, roughness)  [GGX, F=1]")
    fig.colorbar(im, ax=ax[0])
    ax[1].plot(roughs, Eavg, "o-")
    ax[1].set_xlabel("roughness"); ax[1].set_ylabel("E_avg")
    ax[1].set_title("Cosine-weighted average albedo E_avg(roughness)")
    ax[1].grid(True, alpha=0.3); ax[1].set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hw4_lut.png"), dpi=110)
    plt.close(fig)

    print("  white furnace test (single vs single+multi scatter) ...")
    stats = furnace_test(E, roughs, mus, Eavg)
    print("    roughness | reflectance(single) | reflectance(single+multi=KC)")
    for r, u, c in stats:
        print(f"      {r:4.2f}   |      {u:6.4f}        |        {c:6.4f}")
    lost = np.mean([1 - u for _, u, _ in stats])
    kept = np.mean([c for _, _, c in stats])
    print(f"    mean single-scatter energy lost = {lost*100:5.2f}%  |  "
          f"KC-compensated mean reflectance = {kept:6.4f} (target 1.0)")

    print("  environment-lit metal spheres (GGX importance sampling) ...")
    env = env_sky()
    IM.save_png(os.path.join(OUT, "hw4_env_ref.png"), IM.reinhard(env))
    no_kc = env_render(E, roughs, mus, Eavg, env, compensate=False)
    kc = env_render(E, roughs, mus, Eavg, env, compensate=True)
    IM.save_png(os.path.join(OUT, "hw4_env_no_compensation.png"), no_kc, gamma=True)
    IM.save_png(os.path.join(OUT, "hw4_env_kulla_conty.png"), kc, gamma=True)
    print(f"done in {time.time()-t0:.1f}s -> results/hw4_*.png")


if __name__ == "__main__":
    main()

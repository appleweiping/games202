"""Cook-Torrance GGX microfacet BRDF + Kulla-Conty multiple-scattering
energy compensation (HW4). Pure NumPy, Monte-Carlo integration on CPU.
"""
import numpy as np


def ggx_D(NoH, alpha):
    a2 = alpha * alpha
    d = NoH * NoH * (a2 - 1.0) + 1.0
    return a2 / (np.pi * d * d + 1e-12)


def smith_G1(NoV, alpha):
    """Schlick-GGX / Smith geometry term (one direction)."""
    k = alpha * alpha / 2.0
    return NoV / (NoV * (1.0 - k) + k + 1e-12)


def smith_G(NoV, NoL, alpha):
    return smith_G1(NoV, alpha) * smith_G1(NoL, alpha)


def fresnel_schlick(cos_t, F0):
    return F0 + (1.0 - F0) * np.power(np.clip(1.0 - cos_t, 0, 1), 5.0)


def sample_ggx(u1, u2, alpha):
    """Importance-sample a half vector H in tangent space (+Z normal)."""
    phi = 2 * np.pi * u1
    ct = np.sqrt((1.0 - u2) / (1.0 + (alpha * alpha - 1.0) * u2))
    st = np.sqrt(np.clip(1.0 - ct * ct, 0, 1))
    return np.stack([st * np.cos(phi), st * np.sin(phi), ct], axis=-1)


def directional_albedo(mu, roughness, nsamples=2048, seed=0):
    """E(mu) = white-furnace directional albedo of the single-scatter GGX BRDF
    (F=1). Monte-Carlo with GGX importance sampling. mu = cos(theta_v)."""
    rng = np.random.default_rng(seed)
    alpha = max(roughness * roughness, 1e-3)
    mu = np.clip(mu, 1e-3, 1.0)
    V = np.array([np.sqrt(1 - mu * mu), 0.0, mu])   # view in tangent space (+Z up)
    u1 = rng.random(nsamples)
    u2 = rng.random(nsamples)
    H = sample_ggx(u1, u2, alpha)                   # (S,3)
    VoH = H @ V
    L = 2.0 * VoH[:, None] * H - V[None, :]         # reflect V about H
    NoL = L[:, 2]
    NoV = mu
    NoH = np.clip(H[:, 2], 0, 1)
    valid = NoL > 0
    # importance-sampling weight for GGX: f*NoL / pdf = G * VoH / (NoV * NoH)
    G = smith_G(NoV, np.clip(NoL, 1e-4, 1), alpha)
    w = G * np.clip(VoH, 0, None) / (NoV * NoH + 1e-8)
    w = np.where(valid, w, 0.0)
    return float(np.mean(w))


def compute_Emu(roughness, nmu=32, nsamples=4096):
    """E(mu) table over mu in (0,1] for a given roughness."""
    mus = (np.arange(nmu) + 0.5) / nmu
    return mus, np.array([directional_albedo(m, roughness, nsamples) for m in mus])


def E_avg(mus, Emu):
    """Cosine-weighted average albedo  E_avg = 2 * int_0^1 E(mu) mu dmu."""
    dmu = mus[1] - mus[0]
    return float(2.0 * np.sum(Emu * mus) * dmu)


def kulla_conty_fms(mu_o, mu_i, Eo, Ei, Eavg):
    """Multiple-scattering compensation lobe f_ms (Kulla-Conty 2017)."""
    return (1.0 - Eo) * (1.0 - Ei) / (np.pi * (1.0 - Eavg) + 1e-8)

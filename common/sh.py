"""Real spherical harmonics up to l=2 (9 coefficients) for PRT (HW2).

Convention: unit direction w = (sin th cos ph, cos th, sin th sin ph), th from
+Y in [0,pi], ph in [0,2pi) -- matches common.geometry.make_sphere.
"""
import numpy as np

# cosine-lobe (Lambert) convolution coefficients A_hat_l per band
A_HAT = np.array([np.pi, 2 * np.pi / 3, 2 * np.pi / 3, 2 * np.pi / 3,
                  np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4])


def sh_basis(dirs):
    """Evaluate the 9 real SH basis functions for directions (...,3)->(...,9)."""
    d = np.asarray(dirs, float)
    x = d[..., 0]
    y = d[..., 1]
    z = d[..., 2]
    out = np.empty(d.shape[:-1] + (9,))
    out[..., 0] = 0.282095
    out[..., 1] = 0.488603 * y
    out[..., 2] = 0.488603 * z
    out[..., 3] = 0.488603 * x
    out[..., 4] = 1.092548 * x * y
    out[..., 5] = 1.092548 * y * z
    out[..., 6] = 0.315392 * (3 * z * z - 1)
    out[..., 7] = 1.092548 * x * z
    out[..., 8] = 0.546274 * (x * x - y * y)
    return out


def sample_sphere(n, seed=0):
    """n uniform directions on the unit sphere (Fibonacci lattice)."""
    rng = np.random.default_rng(seed)
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)          # polar from +Y
    theta = np.pi * (1 + 5 ** 0.5) * i      # golden angle
    x = np.sin(phi) * np.cos(theta)
    y = np.cos(phi)
    z = np.sin(phi) * np.sin(theta)
    return np.stack([x, y, z], axis=-1)


def project_env_equirect(env):
    """Project an equirectangular HDR env map (H,W,3) to (9,3) SH light coeffs."""
    H, W, _ = env.shape
    th = (np.arange(H) + 0.5) / H * np.pi          # 0..pi from +Y
    ph = (np.arange(W) + 0.5) / W * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    x = np.sin(TH) * np.cos(PH)
    y = np.cos(TH)
    z = np.sin(TH) * np.sin(PH)
    dirs = np.stack([x, y, z], axis=-1)
    Y = sh_basis(dirs)                              # (H,W,9)
    dw = np.sin(TH) * (np.pi / H) * (2 * np.pi / W)  # solid angle
    coeffs = np.einsum("hwk,hwc,hw->kc", Y, env, dw)  # (9,3)
    return coeffs


def env_from_sh(coeffs, H, W):
    """Reconstruct an equirect map from SH coeffs (for visualization)."""
    th = (np.arange(H) + 0.5) / H * np.pi
    ph = (np.arange(W) + 0.5) / W * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    dirs = np.stack([np.sin(TH) * np.cos(PH), np.cos(TH),
                     np.sin(TH) * np.sin(PH)], axis=-1)
    Y = sh_basis(dirs)
    return np.einsum("hwk,kc->hwc", Y, coeffs)


def rotate_env_y(coeffs_or_env, angle):
    """Convenience: rotate an equirect env about +Y by shifting columns."""
    env = coeffs_or_env
    shift = int(round(angle / (2 * np.pi) * env.shape[1])) % env.shape[1]
    return np.roll(env, shift, axis=1)

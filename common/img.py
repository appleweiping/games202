"""Image I/O and tone mapping helpers (CPU, NumPy + Pillow)."""
import numpy as np
from PIL import Image


def to_srgb(linear):
    """Linear -> sRGB gamma (approx 2.2 / IEC 61966-2-1)."""
    linear = np.clip(linear, 0.0, 1.0)
    a = 0.055
    lo = linear * 12.92
    hi = (1 + a) * np.power(np.maximum(linear, 1e-8), 1 / 2.4) - a
    return np.where(linear <= 0.0031308, lo, hi)


def reinhard(hdr):
    """Simple Reinhard tone map for HDR radiance images."""
    return hdr / (1.0 + hdr)


def save_png(path, arr, gamma=True):
    """Save an HxW or HxWx3 float array in [0,1] as 8-bit PNG."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if gamma:
        a = to_srgb(a)
    a = np.clip(a, 0.0, 1.0)
    img = Image.fromarray((a * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    img.save(path)
    return path


def save_gray(path, arr, vmin=None, vmax=None, cmap=None):
    """Save a scalar field, optionally with a matplotlib colormap."""
    a = np.asarray(arr, dtype=np.float64)
    vmin = a.min() if vmin is None else vmin
    vmax = a.max() if vmax is None else vmax
    if vmax - vmin < 1e-12:
        vmax = vmin + 1.0
    n = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    if cmap is not None:
        import matplotlib
        rgb = matplotlib.colormaps[cmap](n)[..., :3]
        img = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8), mode="RGB")
    else:
        img = Image.fromarray((n * 255 + 0.5).astype(np.uint8), mode="L")
    img.save(path)
    return path


def psnr(a, b, peak=1.0):
    """Peak signal-to-noise ratio between two [0,peak] images."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-20:
        return 99.0
    return 10.0 * np.log10(peak * peak / mse)

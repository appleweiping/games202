"""Minimal software triangle rasterizer with z-buffer and G-buffer output.

Loops over triangles in Python but vectorizes each triangle's bounding-box
pixels with NumPy, giving perspective-correct barycentric interpolation of
arbitrary per-vertex attributes. Fast enough for a few-thousand-triangle scene
at 256-512 px on CPU.
"""
import numpy as np


def rasterize(verts_world, faces, MVP, W, H, vattribs, cull_back=False):
    """Rasterize a mesh into a G-buffer.

    verts_world : (N,3) world-space vertices
    faces       : (M,3) int
    MVP         : (4,4) projection @ view (@ model already applied to verts)
    vattribs    : dict name -> (N,C) per-vertex attribute to interpolate
    Returns dict with 'zbuf' (NDC z, +inf empty), 'tri' (M idx, -1 empty),
    and one (H,W,C) array per attribute (0 where empty).
    """
    N = len(verts_world)
    h = np.c_[verts_world, np.ones(N)]
    clip = h @ MVP.T                      # (N,4)
    w = clip[:, 3].copy()
    w[np.abs(w) < 1e-9] = 1e-9
    ndc = clip[:, :3] / w[:, None]        # (N,3)
    # screen coords (pixel centers); flip Y so +Y is up
    sx = (ndc[:, 0] * 0.5 + 0.5) * W
    sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * H
    sz = ndc[:, 2]
    inv_w = 1.0 / w

    zbuf = np.full((H, W), np.inf)
    tri = np.full((H, W), -1, dtype=np.int64)
    out = {k: np.zeros((H, W, v.shape[1])) for k, v in vattribs.items()}

    for t, (i0, i1, i2) in enumerate(faces):
        x0, y0 = sx[i0], sy[i0]
        x1, y1 = sx[i1], sy[i1]
        x2, y2 = sx[i2], sy[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        if cull_back and area > 0:        # screen Y flipped -> CCW gives area<0 front
            continue
        # clip against near plane crudely: skip tri with any vertex behind camera
        if w[i0] <= 0 or w[i1] <= 0 or w[i2] <= 0:
            continue
        minx = max(int(np.floor(min(x0, x1, x2))), 0)
        maxx = min(int(np.ceil(max(x0, x1, x2))), W - 1)
        miny = max(int(np.floor(min(y0, y1, y2))), 0)
        maxy = min(int(np.ceil(max(y0, y1, y2))), H - 1)
        if minx > maxx or miny > maxy:
            continue
        xs = np.arange(minx, maxx + 1)
        ys = np.arange(miny, maxy + 1)
        px, py = np.meshgrid(xs + 0.5, ys + 0.5)   # pixel centers
        # barycentric via edge functions
        inv_area = 1.0 / area
        l0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_area
        l1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_area
        l2 = 1.0 - l0 - l1
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not inside.any():
            continue
        z = l0 * sz[i0] + l1 * sz[i1] + l2 * sz[i2]
        gx, gy = np.meshgrid(xs, ys)
        cur = zbuf[gy, gx]
        better = inside & (z < cur)
        if not better.any():
            continue
        yy = gy[better]
        xx = gx[better]
        zb = z[better]
        b0, b1, b2 = l0[better], l1[better], l2[better]
        zbuf[yy, xx] = zb
        tri[yy, xx] = t
        # perspective-correct weights
        pw0 = b0 * inv_w[i0]
        pw1 = b1 * inv_w[i1]
        pw2 = b2 * inv_w[i2]
        denom = pw0 + pw1 + pw2
        pw0 /= denom
        pw1 /= denom
        pw2 /= denom
        for k, v in vattribs.items():
            out[k][yy, xx] = (pw0[:, None] * v[i0] + pw1[:, None] * v[i1]
                              + pw2[:, None] * v[i2])
    res = {"zbuf": zbuf, "tri": tri}
    res.update(out)
    return res


def depth_only(verts_world, faces, MVP, W, H):
    """Render just an NDC depth buffer (for shadow maps)."""
    r = rasterize(verts_world, faces, MVP, W, H, {})
    return r["zbuf"]

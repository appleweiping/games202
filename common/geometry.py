"""Vector math, procedural meshes, and camera helpers (right-handed, +Y up)."""
import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def look_at(eye, center, up=(0, 1, 0)):
    """World->view matrix (4x4), right-handed, camera looks down -Z."""
    eye = np.asarray(eye, float)
    center = np.asarray(center, float)
    up = np.asarray(up, float)
    f = normalize(center - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -s @ eye
    m[1, 3] = -u @ eye
    m[2, 3] = f @ eye
    return m


def perspective(fovy_deg, aspect, near, far):
    """Perspective projection (clip space, NDC z in [-1,1])."""
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(l, r, b, t, n, f):
    m = np.eye(4)
    m[0, 0] = 2 / (r - l)
    m[1, 1] = 2 / (t - b)
    m[2, 2] = -2 / (f - n)
    m[0, 3] = -(r + l) / (r - l)
    m[1, 3] = -(t + b) / (t - b)
    m[2, 3] = -(f + n) / (f - n)
    return m


class Mesh:
    """Triangle mesh: vertices (N,3), faces (M,3) int, per-vertex normals."""

    def __init__(self, verts, faces, normals=None, albedo=(0.8, 0.8, 0.8)):
        self.verts = np.asarray(verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.albedo = np.array(albedo, dtype=np.float64)
        self.normals = normals if normals is not None else self.compute_normals()

    def compute_normals(self):
        v = self.verts
        f = self.faces
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        vn = np.zeros_like(v)
        for i in range(3):
            np.add.at(vn, f[:, i], fn)
        return normalize(vn)

    def transformed(self, M):
        h = np.c_[self.verts, np.ones(len(self.verts))]
        vw = (h @ M.T)[:, :3]
        R = M[:3, :3]
        nrm = normalize(self.normals @ np.linalg.inv(R))
        return Mesh(vw, self.faces, nrm, self.albedo)


def make_sphere(radius=1.0, nlat=48, nlon=96, center=(0, 0, 0)):
    center = np.asarray(center, float)
    lats = np.linspace(0, np.pi, nlat + 1)
    lons = np.linspace(0, 2 * np.pi, nlon + 1)
    verts = []
    for i, th in enumerate(lats):
        for j, ph in enumerate(lons):
            x = np.sin(th) * np.cos(ph)
            y = np.cos(th)
            z = np.sin(th) * np.sin(ph)
            verts.append([x, y, z])
    verts = np.array(verts) * radius + center
    faces = []
    W = nlon + 1
    for i in range(nlat):
        for j in range(nlon):
            a = i * W + j
            b = a + 1
            c = a + W
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    return Mesh(verts, np.array(faces))


def make_torus(R=1.0, r=0.4, nu=64, nv=32, center=(0, 0, 0)):
    center = np.asarray(center, float)
    verts = []
    for i in range(nu):
        u = 2 * np.pi * i / nu
        for j in range(nv):
            v = 2 * np.pi * j / nv
            x = (R + r * np.cos(v)) * np.cos(u)
            y = r * np.sin(v)
            z = (R + r * np.cos(v)) * np.sin(u)
            verts.append([x, y, z])
    verts = np.array(verts) + center
    faces = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = i * nv + (j + 1) % nv
            c = ((i + 1) % nu) * nv + j
            d = ((i + 1) % nu) * nv + (j + 1) % nv
            faces.append([a, b, c])
            faces.append([b, d, c])
    return Mesh(verts, np.array(faces))


def make_plane(size=5.0, y=0.0, albedo=(0.7, 0.7, 0.7), n=24):
    """Tessellated XZ plane (n x n cells). Tessellation matters for a software
    rasterizer with only near-plane vertex culling: big triangles that span
    behind the camera would otherwise be dropped whole."""
    xs = np.linspace(-size, size, n + 1)
    zs = np.linspace(-size, size, n + 1)
    verts = []
    for z in zs:
        for x in xs:
            verts.append([x, y, z])
    verts = np.array(verts, float)
    faces = []
    W = n + 1
    for i in range(n):
        for j in range(n):
            a = i * W + j
            b = a + 1
            c = a + W
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    normals = np.tile([0, 1, 0], (len(verts), 1)).astype(float)
    return Mesh(verts, np.array(faces), normals, albedo)


def make_box(lo, hi, albedo=(0.8, 0.8, 0.8)):
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], float)
    f = np.array([
        [0, 3, 2], [0, 2, 1],   # -z
        [4, 5, 6], [4, 6, 7],   # +z
        [0, 4, 7], [0, 7, 3],   # -x
        [1, 2, 6], [1, 6, 5],   # +x
        [3, 7, 6], [3, 6, 2],   # +y
        [0, 1, 5], [0, 5, 4],   # -y
    ])
    return Mesh(v, f, albedo=albedo)


def merge(meshes):
    """Merge meshes -> (verts, faces, per-vertex normals, per-vertex albedo)."""
    V, F, N, A = [], [], [], []
    off = 0
    for m in meshes:
        V.append(m.verts)
        F.append(m.faces + off)
        N.append(m.normals)
        A.append(np.tile(m.albedo, (len(m.verts), 1)))
        off += len(m.verts)
    return (np.vstack(V), np.vstack(F), np.vstack(N), np.vstack(A))

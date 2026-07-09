"""BVH over a triangle mesh with a batched, NumPy-vectorized occlusion query.

Traversal is depth-first over an explicit node stack; at each node the whole
set of still-active rays is tested against the node AABB at once (SIMD-style
packet), so total work is far below the naive rays*triangles brute force.
Used by HW2 (PRT) to compute per-vertex visibility for the transport vectors.
"""
import numpy as np


class BVH:
    def __init__(self, verts, faces, leaf_size=4):
        self.v = np.asarray(verts, float)
        self.f = np.asarray(faces, np.int64)
        self.leaf_size = leaf_size
        tri = self.v[self.f]                       # (M,3,3)
        self.tmin = tri.min(axis=1)
        self.tmax = tri.max(axis=1)
        self.centroid = tri.mean(axis=1)
        self.node_min = []
        self.node_max = []
        self.left = []
        self.right = []
        self.start = []
        self.count = []
        self.order = np.arange(len(self.f))
        self._build(0, len(self.f))
        self.node_min = np.array(self.node_min)
        self.node_max = np.array(self.node_max)
        self.left = np.array(self.left)
        self.right = np.array(self.right)
        self.start = np.array(self.start)
        self.count = np.array(self.count)
        # precompute edges for Moller-Trumbore
        self.p0 = tri[:, 0]
        self.e1 = tri[:, 1] - tri[:, 0]
        self.e2 = tri[:, 2] - tri[:, 0]

    def _build(self, start, count):
        idx = len(self.node_min)
        self.node_min.append(None)
        self.node_max.append(None)
        self.left.append(-1)
        self.right.append(-1)
        self.start.append(-1)
        self.count.append(0)
        sub = self.order[start:start + count]
        bmin = self.tmin[sub].min(axis=0)
        bmax = self.tmax[sub].max(axis=0)
        self.node_min[idx] = bmin
        self.node_max[idx] = bmax
        if count <= self.leaf_size:
            self.start[idx] = start
            self.count[idx] = count
            return idx
        axis = int(np.argmax(bmax - bmin))
        c = self.centroid[sub][:, axis]
        order = np.argsort(c)
        self.order[start:start + count] = sub[order]
        mid = count // 2
        li = self._build(start, mid)
        ri = self._build(start + mid, count - mid)
        self.left[idx] = li
        self.right[idx] = ri
        return idx

    def occluded(self, origins, dirs, tmax, eps=1e-4):
        """Return bool array: is each ray blocked by the mesh within (eps, tmax)?"""
        O = np.ascontiguousarray(origins, float)
        D = np.ascontiguousarray(dirs, float)
        R = len(O)
        hit = np.zeros(R, bool)
        tmaxarr = np.full(R, tmax) if np.isscalar(tmax) else np.asarray(tmax, float)
        inv = 1.0 / np.where(np.abs(D) < 1e-12, 1e-12, D)
        stack = [(0, np.arange(R))]
        nmin, nmax = self.node_min, self.node_max
        while stack:
            node, active = stack.pop()
            if len(active) == 0:
                continue
            active = active[~hit[active]]
            if len(active) == 0:
                continue
            # slab test against node AABB (vectorized over active rays)
            t1 = (nmin[node] - O[active]) * inv[active]
            t2 = (nmax[node] - O[active]) * inv[active]
            tnear = np.max(np.minimum(t1, t2), axis=1)
            tfar = np.min(np.maximum(t1, t2), axis=1)
            m = (tnear <= tfar) & (tfar >= eps) & (tnear <= tmaxarr[active])
            act = active[m]
            if len(act) == 0:
                continue
            if self.left[node] == -1:                 # leaf
                s, c = self.start[node], self.count[node]
                tris = self.order[s:s + c]
                self._leaf_occlude(act, O, D, tmaxarr, hit, tris, eps)
            else:
                stack.append((self.left[node], act))
                stack.append((self.right[node], act))
        return hit

    def _leaf_occlude(self, act, O, D, tmaxarr, hit, tris, eps):
        Oa = O[act]                       # (K,3)
        Da = D[act]
        tm = tmaxarr[act]
        for t in tris:
            p0 = self.p0[t]
            e1 = self.e1[t]
            e2 = self.e2[t]
            pv = np.cross(Da, e2)         # (K,3)
            det = pv @ e1                 # (K,)
            ok = np.abs(det) >= 1e-12
            invdet = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            tv = Oa - p0
            u = np.einsum("ij,ij->i", tv, pv) * invdet
            qv = np.cross(tv, e1)         # (K,3)
            v = np.einsum("ij,ij->i", Da, qv) * invdet
            tt = (qv @ e2) * invdet
            inside = ok & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
            blocked = inside & (tt > eps) & (tt < tm)
            if blocked.any():
                hit[act[blocked]] = True

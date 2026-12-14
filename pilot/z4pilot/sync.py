"""Z4 synchronisation of per-photo orientations from pairwise relative turns.

Notation: o_i in Z4 is the unknown offset of photo i's input from upright (input =
rot90(upright, o_i)). The matcher says that photo j turned by r best matches photo i, i.e.
o_j + r = o_i, so r_ij = o_i - o_j. With z_i = 1j**o_i, H_ij = w_ij * 1j**r_ij is close to
the rank-one w * z z^H, and the top eigenvector recovers z up to one global phase per
connected component (the gauge). The correction applied to photo i is -o_i.
"""

from __future__ import annotations

import numpy as np

MIN_INLIERS = 20


def edges_from_table(T: np.ndarray, min_inliers: int = MIN_INLIERS):
    """T[i, j, r] (i < j) -> list of (i, j, r_ij, weight); weight = log(1 + best - second best).

    The log keeps one strong wrong edge (repetitive structure) from outvoting several
    moderate correct ones (tested on synthetic graphs in scripts/test_sync.py)."""
    n = T.shape[0]
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sort(T[i, j])[::-1]
            if s[0] >= min_inliers:
                out.append((i, j, int(np.argmax(T[i, j])), float(np.log1p(s[0] - s[1]))))
    return out


def components(n: int, edges) -> list[list[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _, w in edges:
        if w > 0:
            parent[find(i)] = find(j)
    comp = {}
    for x in range(n):
        comp.setdefault(find(x), []).append(x)
    return sorted(comp.values(), key=lambda c: (-len(c), c[0]))


def spectral(n: int, edges) -> np.ndarray:
    """Relative offsets (Z4, arbitrary gauge per component) from the top eigenvector."""
    H = np.zeros((n, n), complex)
    for i, j, r, w in edges:
        H[i, j] = w * 1j**r
        H[j, i] = np.conj(H[i, j])
    o = np.zeros(n, int)
    for comp in components(n, edges):
        if len(comp) == 1:
            continue
        sub = H[np.ix_(comp, comp)]
        _, vecs = np.linalg.eigh(sub)
        v = vecs[:, -1]
        v = v * np.conj(v[0]) / (abs(v[0]) + 1e-12)  # fix the phase at the first photo
        o[comp] = np.round(np.angle(v) / (np.pi / 2)).astype(int) % 4
    return o


def refine(n: int, edges, o: np.ndarray, iters: int = 20) -> np.ndarray:
    """Coordinate ascent on the weighted number of satisfied edges, from the spectral start."""
    o = o.copy()
    nbr = [[] for _ in range(n)]
    for i, j, r, w in edges:
        nbr[i].append((j, r, w, +1))
        nbr[j].append((i, r, w, -1))
    for _ in range(iters):
        changed = False
        for i in range(n):
            s = np.zeros(4)
            for j, r, w, sign in nbr[i]:
                s[(o[j] + sign * r) % 4] += w  # i is first: o_i = o_j + r; i is second: o_i = o_j - r
            if s.max() > 0 and s[o[i]] < s.max() - 1e-9:
                o[i] = int(np.argmax(s))
                changed = True
        if not changed:
            break
    return o


def solve(n: int, edges, cls_logp: np.ndarray | None = None, min_comp_majority: int = 3) -> np.ndarray:
    """Estimated offsets o_i (correction = -o_i).

    cls_logp None: majority gauge (the most common offset in a component is upright; ties
    keep the photo as given; components smaller than min_comp_majority are left unchanged).
    cls_logp (n, 4): per component, the gauge that maximises the summed classifier
    log-probability of the resulting offsets; an isolated photo takes the classifier's argmax.
    """
    rel = refine(n, edges, spectral(n, edges))
    o = np.zeros(n, int)
    for comp in components(n, edges):
        comp = np.array(comp)
        if cls_logp is None:
            if len(comp) < min_comp_majority:
                continue
            counts = np.bincount(rel[comp], minlength=4)
            best = np.flatnonzero(counts == counts.max())
            if len(best) > 1:
                continue
            g = int(best[0])
        else:
            scores = [cls_logp[comp, (rel[comp] - g) % 4].sum() for g in range(4)]
            g = int(np.argmax(scores))
        o[comp] = (rel[comp] - g) % 4
    return o

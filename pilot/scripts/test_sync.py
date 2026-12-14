"""Synthetic check of the Z4 solver (no images): 12 photos, 3 turned, 30% of pairs missing,
8% of pairs with a strong wrong relative turn (repetitive structure)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import sync  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    ok_maj = ok_cls = 0
    trials = 200
    for _ in range(trials):
        n = 12
        o = np.zeros(n, int)
        idx = rng.choice(n, 3, replace=False)
        o[idx] = rng.integers(1, 4, 3)
        T = np.zeros((n, n, 4), int)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.3:
                    continue
                r = (o[i] - o[j]) % 4
                T[i, j] = rng.integers(0, 30, 4)
                T[i, j, r] += rng.integers(30, 300)
                if rng.random() < 0.08:
                    T[i, j, (r + rng.integers(1, 4)) % 4] += 400
        e = sync.edges_from_table(T)
        lp = np.log(np.full((n, 4), 0.01))
        lp[np.arange(n), o] = np.log(0.97)
        ok_maj += np.array_equal(sync.solve(n, e), o)
        ok_cls += np.array_equal(sync.solve(n, e, lp), o)
    print(f"exact set recovery: majority gauge {ok_maj}/{trials}, classifier gauge {ok_cls}/{trials}")
    assert ok_maj >= 0.95 * trials and ok_cls >= 0.95 * trials


if __name__ == "__main__":
    main()

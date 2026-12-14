"""Unit tests for Round-2 Joint-MAP Z4-Sync solver (CPU only)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z4pilot import sync  # noqa: E402


def test_confident_classifier_resists_noisy_edges():
    """When unary classifier is confident (~8 nats) and 35% of edges are corrupted, Joint-MAP preserves OA=1."""
    rng = np.random.default_rng(7)
    n = 12
    for _ in range(30):
        o = np.zeros(n, int)
        o[rng.choice(n, 3, replace=False)] = rng.integers(1, 4, 3)
        T = np.zeros((n, n, 4), int)
        for i in range(n):
            for j in range(i + 1, n):
                r = (o[i] - o[j]) % 4
                if rng.random() < 0.35:
                    T[i, j, (r + rng.integers(1, 4)) % 4] = rng.integers(25, 90)
                else:
                    T[i, j, r] = rng.integers(40, 200)
        lp = np.full((n, 4), -8.5)
        lp[np.arange(n), o] = -0.001
        edges = sync.edges_from_table(T, min_ratio=2.0)
        est = sync.solve_joint(n, edges, lp, alpha=0.5, prior0=math.log(12.0))
        assert np.array_equal(est, o)


def test_clean_edges_rescue_uncertain_classifier_without_false_flips():
    """With uncertain classifier mistakes, Joint-MAP rescues rotated frames while keeping upright false flips low."""
    rng = np.random.default_rng(13)
    n = 12
    ff, tot_up, rot_ok, rot_tot = 0, 0, 0, 0
    for _ in range(100):
        o = np.zeros(n, int)
        rot_idx = rng.choice(n, 3, replace=False)
        o[rot_idx] = rng.integers(1, 4, 3)
        T = np.zeros((n, n, 4), int)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.25:
                    continue
                r = (o[i] - o[j]) % 4
                T[i, j] = rng.integers(0, 15, 4)
                T[i, j, r] += rng.integers(40, 220)
        # Classifier is uncertain (margin ~1.0) and makes mistakes on 15% of photos
        lp = np.full((n, 4), -3.0)
        for i in range(n):
            if rng.random() < 0.15:
                wrong = (o[i] + rng.integers(1, 4)) % 4
                lp[i, wrong] = -0.5
                lp[i, o[i]] = -1.5
            else:
                lp[i, o[i]] = -0.05
        edges = sync.edges_from_table(T, min_ratio=2.0)
        est = sync.solve_joint(n, edges, lp, alpha=0.5, prior0=math.log(12.0))
        for i in range(n):
            if o[i] == 0:
                tot_up += 1
                ff += int(est[i] != 0)
            else:
                rot_tot += 1
                rot_ok += int(est[i] == o[i])
    assert ff / tot_up <= 0.005
    assert rot_ok / rot_tot >= 0.98

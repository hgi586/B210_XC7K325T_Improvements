#!/usr/bin/env python3
# Copyright 2026 hgi586
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bit-exact model of a block (sliding window) normalizer in front of
ofdmdet_core. Integer only. The Verilog is fpga/lib/detect/blocknorm.v (mbits = 3,
centred), compared sample by sample by fpga/sim/blocknorm.py.

Input x[n]: sc16 (int16 I, Q), one sample per clock, zero history.

  p[n] = I^2 + Q^2                                   32 bits unsigned
  S[n] = S[n - 1] + p[n] - p[n - W]                  W = 2^wlog2, 32 + wlog2 bits
  z[n] = x[n - D]                                    D = W / 2 (centred) or 0

The window of S[n] holds x[n - W + 1 .. n], so it contains z[n] and
|z[n]|^2 <= S[n]: the gain below can never saturate.

  S = 0: y = 0. Otherwise k = floor(log2 S), f = the MBITS bits below the
  leading one, G = LUT[{k[0], f}] (Q9, 10 bits), h = k >> 1,
  y = sat16((z * G * 2^5 + (h ? 2^(h - 1) : 0)) >> h)       per component

so |y|^2 is about 2^28 * |z|^2 / S: the mean power over the window becomes
2^28 / W (amplitude 1448 rms for W = 128). mbits = None replaces the LUT by a
constant G, i.e. a power-of-two gain (no multiplier, 6 dB steps).
"""

import numpy as np

S0 = 14             # |y|^2 ~ 2^(2 S0) |z|^2 / S
Q = 9


def lut(mbits):
    out = []
    for par in (0, 1):
        for f in range(1 << mbits):
            s = 2.0 ** par * (1 + (f + 0.5) / (1 << mbits))
            out.append(int(round(2 ** Q / np.sqrt(s))))
    return np.array(out, np.int64)


def power_sum(iq, wlog2):
    """S[n], int64 exact"""
    iq = np.asarray(iq).astype(np.int64)
    p = iq[:, 0] ** 2 + iq[:, 1] ** 2
    cs = np.cumsum(p)
    w = 1 << wlog2
    s = cs.copy()
    s[w:] -= cs[:-w]
    return s


def run(iq, wlog2=7, mbits=3, centred=True):
    """(n, 2) int64 normalized samples, with the same length as iq"""
    iq = np.asarray(iq).astype(np.int64)
    s = power_sum(iq, wlog2)
    d = (1 << wlog2) // 2 if centred else 0
    z = np.zeros_like(iq)
    z[d:] = iq[:max(iq.shape[0] - d, 0)]
    nz = s > 0
    k = np.zeros(s.size, np.int64)
    k[nz] = np.frexp(s[nz].astype(np.float64))[1] - 1        # exact: S < 2^53
    if mbits is None:
        # power of two: the geometric mean of the gain over 2 bits of S
        g = np.full(s.size, int(round(2 ** Q / np.sqrt(2.0))), np.int64)
    else:
        f = np.where(k >= mbits, (s >> np.maximum(k - mbits, 0)), (s << np.maximum(mbits - k, 0))) & ((1 << mbits) - 1)
        g = lut(mbits)[((k & 1) << mbits) | f]
    h = k >> 1
    half = np.where(h > 0, 1 << np.maximum(h - 1, 0), 0)
    y = z
    del s, k
    for c in (0, 1):                                  # in place: |z * G * 32| < 2^30
        y[:, c] *= g * 32
        y[:, c] += half
        y[:, c] >>= h
    y[~nz] = 0
    return np.clip(y, -32768, 32767, out=y)


def self_test():
    rng = np.random.default_rng(1)
    n = 20000
    w = 128
    cases = dict(
        noise1=rng.normal(0, 30, (n, 2)),
        tiny=rng.integers(-1, 2, (n, 2)),
        full=rng.choice([-32768, 32767], (n, 2)),
        impulses=np.where(rng.random((n, 1)) < 0.003, 32767, 0) * np.ones((1, 2)),
        steps=rng.normal(0, 1, (n, 2)) * (10 ** (np.arange(n) // 2000 % 5))[:, None],
        zeros=np.zeros((n, 2)),
        edge=np.tile(np.array([[16, 0], [0, 0], [-32768, -32768], [0, 0]]), (n // 4, 1)))
    for name, x in cases.items():
        x = np.clip(np.round(x), -32768, 32767).astype(np.int64)
        for mb in (3, 4, None):
            for cen in (True, False):
                y = run(x, 7, mb, cen)
                s = power_sum(x, 7)
                # scalar reference, every 97th sample
                d = w // 2 if cen else 0
                for i in range(0, n, 97):
                    lo = max(0, i - w + 1)
                    sref = sum(int(a) ** 2 + int(b) ** 2 for a, b in x[lo:i + 1])
                    assert sref == int(s[i]), (name, i)
                    z = x[i - d] if i >= d else np.zeros(2, np.int64)
                    if sref == 0:
                        r = [0, 0]
                    else:
                        k = sref.bit_length() - 1
                        if mb is None:
                            g = int(round(2 ** Q / np.sqrt(2.0)))
                        else:
                            f = (sref >> (k - mb) if k >= mb else sref << (mb - k)) & ((1 << mb) - 1)
                            g = int(lut(mb)[((k & 1) << mb) | f])
                        h = k >> 1
                        r = [max(-32768, min(32767, (int(v) * g * 32 + ((1 << (h - 1)) if h else 0)) >> h)) for v in z]
                    assert list(y[i]) == r, (name, mb, cen, i, y[i], r)
                assert np.abs(y).max() <= 32767
                if mb is not None and cen:
                    assert np.abs(y).max() <= 2 ** S0 * 1.04 + 1, (name, np.abs(y).max())
    # level: white noise of any power comes out at 2^28 / W
    for rms in (5, 50, 500, 5000):
        x = np.round(rng.normal(0, rms, (n, 2))).astype(np.int64)
        y = run(np.clip(x, -32768, 32767), 7, 3)[500:]
        pw = float((y.astype(float) ** 2).sum(1).mean()) / (2 ** 28 / 128)
        assert abs(10 * np.log10(pw)) < 0.15, (rms, pw)
    print("PASS")


if __name__ == "__main__":
    self_test()

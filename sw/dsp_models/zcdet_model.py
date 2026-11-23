#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bit-exact model of fpga/top/b200/zc_monitor.v: 1-bit (sign) complex
correlation of the raw samples with a 2^taps_log2-tap template, local-maximum
peak picking over a threshold with a holdoff.

Samples are sc16 (I, Q as int); a sign bit is 1 when the value is negative.
Template taps are (ti, tq) sign bits, tap 0 the earliest sample of the window.
For the window ending at sample n:
  re = T - pc(a ^ c) - pc(b ^ d), im = pc(a ^ d) - pc(b ^ c), mag2 = re^2 + im^2
Before the first sample the shift register holds zeros (sign 0).
"""
import numpy as np


def correlate(i, q, ti, tq):
    """re, im, mag2 for every sample n (window ending at n), as int64 arrays"""
    T = len(ti)
    a = np.r_[np.zeros(T - 1, np.int64), (np.asarray(i) < 0).astype(np.int64)]
    b = np.r_[np.zeros(T - 1, np.int64), (np.asarray(q) < 0).astype(np.int64)]
    c = np.asarray(ti, np.int64)
    d = np.asarray(tq, np.int64)
    # popcount of (x ^ t) over the window = sum x + sum t - 2 sum x t
    def pc(x, t):
        xt = np.convolve(x, t[::-1], "valid")            # sum over k of x[n - T + 1 + k] t[k]
        xs = np.convolve(x, np.ones(T, np.int64), "valid")
        return xs + int(t.sum()) - 2 * xt
    p1, p2, p3, p4 = pc(a, c), pc(b, d), pc(a, d), pc(b, c)
    re = T - p1 - p2
    im = p3 - p4
    return re, im, re * re + im * im


def events(i, q, ti, tq, thresh, holdoff, tail=None):
    """[(n, re, im, mag2)] as the core reports them, with `tail` zero samples
    after the input (the testbench streams zeros after the file)"""
    T = len(ti)
    if tail is None:
        tail = T + 8
    i = np.r_[np.asarray(i, np.int64), np.zeros(tail, np.int64)]
    q = np.r_[np.asarray(q, np.int64), np.zeros(tail, np.int64)]
    re, im, m = correlate(i, q, ti, tq)
    out = []
    next_ok = 0
    for n in range(1, len(m) - 1):
        if m[n] > thresh and m[n] >= m[n - 1] and m[n] > m[n + 1] and n >= next_ok:
            out.append((n, int(re[n]), int(im[n]), int(m[n])))
            next_ok = n + holdoff + 1
    return out


def template_words(ti, tq):
    """32-bit TMPL_DATA words, 16 taps each: bit 2j = I sign, bit 2j+1 = Q sign"""
    words = []
    for w in range(len(ti) // 16):
        v = 0
        for j in range(16):
            v |= (int(ti[16 * w + j]) & 1) << (2 * j)
            v |= (int(tq[16 * w + j]) & 1) << (2 * j + 1)
        words.append(v)
    return words

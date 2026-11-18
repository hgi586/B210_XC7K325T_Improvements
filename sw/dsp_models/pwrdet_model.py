#!/usr/bin/env python3
#
# Copyright 2026 hgi586
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
"""Bit-exact reference model of pwrdet_core.v.

The model processes sc16 samples (int16 I and Q arrays) exactly as the HDL
does, so the HDL testbench can compare its results sample by sample.
"""

import numpy as np

FRAC_W = 16
U32_MAX = 0xFFFFFFFF


def run(i, q, avg_shift=10, thresh=U32_MAX, clip_level=32000, trace=False):
    """Run the detector over int16 arrays i, q.

    Returns a dict with the final register values and, when trace is True,
    'avg_trace': the average power after each sample (uint32 array).
    """
    i = np.asarray(i, dtype=np.int64)
    q = np.asarray(q, dtype=np.int64)
    pwr = (i * i + q * q).tolist()
    clip = ((np.abs(i) >= clip_level) | (np.abs(q) >= clip_level)).tolist()

    acc = 0
    over_now = False
    over_sticky = False
    over_events = 0
    avg_trace = [0] * len(pwr) if trace else None
    for n, p in enumerate(pwr):
        # Python >> on negative ints is an arithmetic shift (floor), like >>>
        acc += ((p << FRAC_W) - acc) >> avg_shift
        over_next = (acc >> FRAC_W) >= thresh
        if over_next:
            over_sticky = True
            if not over_now:
                over_events += 1
        over_now = over_next
        if trace:
            avg_trace[n] = acc >> FRAC_W

    n_clip = int(sum(clip))
    res = {
        "avg_power": acc >> FRAC_W,
        "peak_power": max(pwr) if pwr else 0,
        "clip_count": min(n_clip, U32_MAX),
        "over_events": min(over_events, U32_MAX),
        "sample_count": min(len(pwr), U32_MAX),
        "over_now": int(over_now),
        "over_sticky": int(over_sticky),
        "clip_sticky": int(n_clip > 0),
    }
    if trace:
        res["avg_trace"] = np.array(avg_trace, dtype=np.uint32)
    return res


def power_to_dbfs(p):
    """Convert a |x|^2 value to dBFS, with full scale = a 32767 amplitude tone."""
    return 10 * np.log10(max(p, 1) / 32767.0**2)

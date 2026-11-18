#!/usr/bin/env python3
#
# Copyright 2026 hgi586
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
"""Bit-exact model of ofdmdet_core.v.

Input: sc16 samples (int16 I, Q) counted from the start of an accumulation
run. History before the start is zero.

  d[n]  = y[n - N]                    (0 for n < N)
  c[n]  = d[n] * conj(y[n])           re = dI yI + dQ yQ, im = dQ yI - dI yQ
  e[n]  = dI^2 + dQ^2 + yI^2 + yQ^2
  C[n]  = sum_{i<L} c[n - i],  E[n] = sum_{i<L} e[n - i]   (zero history)

Frames start at s_f = floor(f * PERIOD / 2^16), PERIOD = period_int * 2^16 +
period_frac. In frame f the position is p = n - s_f; when p % step == 0 and
p / step < profile_len, entry p / step of the profile receives

  cre = sat32((C.re + h) >> shift), cim = sat32((C.im + h) >> shift),
  e = usat32((E + h) >> shift),   h = 2^(shift-1) (0 when shift = 0)

(arithmetic shifts: rounding, so the accumulation is not biased). Frame 0 writes the entry, later frames add to it with
32-bit saturation (signed for cre and cim, unsigned for e). Frames
num_frames and later are not accumulated (num_frames = 0: no limit).
"""

import numpy as np

S32_MIN, S32_MAX = -(1 << 31), (1 << 31) - 1
U32_MAX = (1 << 32) - 1


def sat_s32(x):
    return np.clip(x, S32_MIN, S32_MAX)


def sat_u32(x):
    return np.clip(x, 0, U32_MAX)


def delay_sums(iq, N, L):
    """C (re, im) and E for every input sample, int64 exact."""
    yi = iq[:, 0].astype(np.int64)
    yq = iq[:, 1].astype(np.int64)
    n = yi.size
    di = np.zeros(n, np.int64)
    dq = np.zeros(n, np.int64)
    if N < n:
        di[N:] = yi[:-N]
        dq[N:] = yq[:-N]
    cre = di * yi + dq * yq
    cim = dq * yi - di * yq
    e = di * di + dq * dq + yi * yi + yq * yq

    def movsum(x):
        cs = np.cumsum(x)
        out = cs.copy()
        out[L:] -= cs[:-L]
        return out

    return movsum(cre), movsum(cim), movsum(e)


def run(iq, N, L, period_int, period_frac=0, step=1, profile_len=None, num_frames=0,
        shift=0, profile_init=None):
    """Return the profile arrays (int64), the number of frames started (at
    most num_frames), whether frame num_frames was reached (done) and the
    saturation flag.

    profile_init: profile contents before the run (entries never written keep it).
    """
    iq = np.asarray(iq)
    Cre, Cim, E = delay_sums(iq, N, L)
    n_samp = Cre.size
    period = (period_int << 16) + period_frac
    if profile_len is None:
        profile_len = period_int // step
    prof = {"cre": np.zeros(profile_len, np.int64), "cim": np.zeros(profile_len, np.int64),
            "e": np.zeros(profile_len, np.int64)}
    if profile_init is not None:
        for k in prof:
            prof[k][:] = profile_init[k][:profile_len]
    visited = np.zeros(profile_len, bool)
    sat = False
    half = (1 << (shift - 1)) if shift else 0
    vre = (Cre + half) >> shift
    vim = (Cim + half) >> shift
    ve = (E + half) >> shift
    sre, sim, se = sat_s32(vre), sat_s32(vim), sat_u32(ve)
    f = 0
    frames = 0
    done = False
    while True:
        s_f = (f * period) >> 16
        if s_f >= n_samp:
            break
        if num_frames and f >= num_frames:
            done = True
            break
        frames = f + 1
        s_next = ((f + 1) * period) >> 16
        pos = np.arange(0, min(s_next, n_samp) - s_f, step)
        idx = pos // step
        keep = idx < profile_len
        pos, idx = pos[keep], idx[keep]
        n = s_f + pos
        visited[idx] = True
        # saturation of the shifted values, on accumulated samples only
        sat |= bool(np.any(sre[n] != vre[n]) or np.any(sim[n] != vim[n]) or np.any(se[n] != ve[n]))
        if f == 0:
            prof["cre"][idx] = sre[n]
            prof["cim"][idx] = sim[n]
            prof["e"][idx] = se[n]
        else:
            for k, v, satf in (("cre", sre[n], sat_s32), ("cim", sim[n], sat_s32), ("e", se[n], sat_u32)):
                acc = prof[k][idx] + v
                sv = satf(acc)
                sat |= bool(np.any(sv != acc))
                prof[k][idx] = sv
        f += 1
    return {"profile": prof, "visited": visited, "frames": frames, "done": done, "saturated": sat}

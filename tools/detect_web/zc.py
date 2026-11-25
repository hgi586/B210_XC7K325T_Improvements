#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Template of the FPGA's Zadoff-Chu correlator (zc_monitor.v, registers
128-136, docs/registers.md) for the DJI O4 flight form.

The first symbol of the video bursts in flight (15 kHz: 1024 samples + 72 of
cyclic prefix at 15.36 MSa/s) is a Zadoff-Chu sequence of length 601 on 601
subcarriers, DC nulled, root q = floor(601 (group + 1) / 31 + 0.5). The group
is 29 on the Mini 5, in flight as on the ground, at 2.4 GHz on four days and
two sites. generate() makes it from the group alone; nothing is learned on
site. Symbols later in the bursts use the same sequence, hence about 1700
events per second on a flying drone.

learn() is the older way, kept for a drone whose sequence does not follow this
rule: it groups the first symbols found in streamed samples by sequence
(cyclic correlation, any shift) and keeps the most common one. identify()
tells which group is on the air.
"""
import numpy as np

N, CP = 1024, 72
NZC = 601
GROUPS = 30
RATE = 15.36e6                              # N = 1024 at 15 kHz
GROUP = 29                                  # Mini 5


def root(group):
    """root of the Zadoff-Chu of a group (0..29)"""
    if not 0 <= int(group) < GROUPS:
        raise ValueError(f"Zadoff-Chu group 0 to {GROUPS - 1}")
    return int(np.floor(NZC * (int(group) + 1) / 31 + 0.5))


def generate(group=GROUP):
    """the body (1024 samples at 15.36 MSa/s, unit energy) of the first symbol of
    a group, centred on 0 Hz"""
    k = np.arange(NZC)
    X = np.exp(1j * np.pi * root(group) * (k * (k + 1) % (2 * NZC)) / NZC)
    X[NZC // 2] = 0
    F = np.zeros(N, complex)
    F[(k - NZC // 2) % N] = X
    t = np.fft.ifft(F)
    return t / np.linalg.norm(t)


def identify(y, offset_hz=0.0):
    """normalised correlation (0 to 1, best sample) of y with each group's symbol
    received offset_hz from the centre: list of (level, group), best first.
    y: samples at 15.36 MSa/s"""
    y = np.asarray(y, np.complex128)
    nf = 1 << int(np.ceil(np.log2(y.size + N)))
    Y = np.fft.fft(y, nf)
    e = np.cumsum(np.r_[0.0, np.abs(y) ** 2])
    e = e[N:] - e[:-N]
    e = np.maximum(e, 1e-3 * e.max())                   # silence between bursts: no division by noise
    out = []
    for g in range(GROUPS):
        t = shift(generate(g), offset_hz, RATE)
        c = np.abs(np.fft.ifft(Y * np.conj(np.fft.fft(t, nf)))[:e.size])
        out.append((float(np.sqrt((c * c / e).max())), g))
    return sorted(out, reverse=True)


def burst_starts(y, fs, quiet_s=300e-6):
    """rising power edges preceded by quiet_s of silence"""
    p = np.convolve(np.abs(y) ** 2, np.ones(16) / 16, "same")
    floor = np.percentile(p, 5)
    on = p > 10 * floor
    edges = np.flatnonzero(np.diff(on.astype(np.int8)) == 1)
    q = int(quiet_s * fs)
    return [int(e) for e in edges if e > q and e + 2 * (N + CP) < y.size and not on[e - q:e - 50].any()]


def first_symbol(y, s):
    """the 1024-sample body after the cyclic prefix that starts near s"""
    c = [abs(np.vdot(y[s + d + N:s + d + N + CP], y[s + d:s + d + CP])) for d in range(-100, 200)]
    c0 = s - 100 + int(np.argmax(c))
    return y[c0 + CP:c0 + CP + N]


def chirp_coherence(body):
    """|mean exp(j second phase difference)| over the occupied subcarriers:
    about 1 for a Zadoff-Chu, about 0 for a data symbol"""
    X = np.fft.fft(body)
    k = np.flatnonzero(np.abs(X) > 0.3 * np.percentile(np.abs(X), 90))
    r = X[k[2:]] * np.conj(X[k[1:-1]]) ** 2 * X[k[:-2]]
    r = r[(np.diff(k)[1:] == 1) & (np.diff(k)[:-1] == 1)]
    return float(np.abs(np.mean(r / np.maximum(np.abs(r), 1e-30)))) if r.size else 0.0


def learn(y, fs, max_bursts=120):
    """the most common first-symbol sequence: dict(template, groups, chosen,
    coherence, bursts). template is the coherent average of that group's
    bodies, aligned (cyclic shift and phase) on the strongest one."""
    starts = burst_starts(y, fs)[:max_bursts]
    if len(starts) < 3:
        raise ValueError(f"only {len(starts)} bursts in the samples: is the drone flying, on this frequency?")
    bodies = [first_symbol(y, s) for s in starts]
    coh = np.array([chirp_coherence(b) for b in bodies])
    keep = [i for i in range(len(bodies)) if coh[i] > 0.6]
    if len(keep) < 3:
        raise ValueError(f"no Zadoff-Chu first symbol (chirp coherence median {np.median(coh):.2f})")
    B = np.array([bodies[i] / np.linalg.norm(bodies[i]) for i in keep])
    F = np.fft.fft(B, axis=1)
    X = np.fft.ifft(F[:, None, :] * np.conj(F[None, :, :]), axis=2)       # cyclic cross-correlations
    M = np.abs(X).max(axis=2)
    labels = -np.ones(len(B), int)
    g = 0
    for i in range(len(B)):
        if labels[i] < 0:
            labels[(M[i] > 0.5) & (labels < 0)] = g
            g += 1
    sizes = np.bincount(labels)
    best = int(np.argmax(sizes))
    idx = np.flatnonzero(labels == best)
    ref = idx[int(np.argmax([np.linalg.norm(bodies[keep[i]]) for i in idx]))]
    acc = np.zeros(N, complex)
    for i in idx:
        lag = int(np.argmax(np.abs(X[ref, i])))                           # B[i] rolled by lag matches B[ref]
        b = np.roll(B[i], lag)
        acc += b * np.exp(-1j * np.angle(np.vdot(B[ref], b)))
    return dict(template=acc / len(idx), groups=sorted(sizes.tolist(), reverse=True), chosen=int(sizes[best]),
                bursts=len(starts), zc_bursts=len(keep), coherence=float(np.median(coh[keep])))


def shift(template, df_hz, fs):
    """the template as it would be received with the LO df_hz lower"""
    return template * np.exp(2j * np.pi * df_hz / fs * np.arange(template.size))


def words(template):
    """64 TMPL_DATA words: bit 2j = sign of I of tap 16w + j, bit 2j + 1 = sign of Q"""
    ti = (template.real < 0).astype(np.int64)
    tq = (template.imag < 0).astype(np.int64)
    out = []
    for w in range(template.size // 16):
        v = 0
        for j in range(16):
            v |= int(ti[16 * w + j]) << (2 * j) | int(tq[16 * w + j]) << (2 * j + 1)
        out.append(v)
    return out

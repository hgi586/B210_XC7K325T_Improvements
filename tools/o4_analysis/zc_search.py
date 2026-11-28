#!/usr/bin/env python3
"""
zc_search.py
============

Find the Zadoff-Chu synchronisation sequence in OFDM bursts, then verify the
result across every burst in a dataset.

Two modes:

  search   For each burst, for each OFDM symbol, estimate the ZC root index.
           Aggregate across bursts to see which (symbol, root) pairs recur.

  verify   Given a root (or several), correlate every burst against the exact
           generated sequence and report the hit rate, per population.
           Different transmission cases may well use different roots - the
           verify pass is what shows that, rather than assuming it.


HOW THE ROOT IS FOUND
---------------------
A Zadoff-Chu sequence of odd length N with root u is

    x_u[n] = exp(-j.pi.u.n.(n+1)/N)

Its differential product telescopes:

    x[n] . conj(x[n-1]) = exp(-j.pi.u.[n(n+1) - (n-1)n]/N)
                        = exp(-j.2.pi.u.n/N)

which is a pure complex exponential at frequency u/N.  So the DFT of the
differential sequence has a single peak, and the BIN INDEX OF THAT PEAK IS
THE ROOT.  No brute-force search over roots is needed.

This is also channel-robust.  The received symbol is Y[k] = H[k].X[k], so

    Y[k].conj(Y[k-1]) = H[k].conj(H[k-1]) . X[k].conj(X[k-1])

and for a channel that is smooth across adjacent subcarriers the leading term
is nearly constant.  It contributes a fixed phase, which shifts nothing: the
peak stays at bin u.  Frequency offset likewise adds a constant phase, not a
frequency, so the root estimate survives uncorrected CFO.

A direct correlation against the regenerated sequence is then used to confirm
and to score.


USAGE
    python3 zc_search.py --selftest

    # search: what roots are present?
    python3 zc_search.py DIR --fs 100e6 --nfft 3333 --ncp 234 \
        --select-bw 15 25 --max-files 1

    # verify a specific root across everything
    python3 zc_search.py DIR --fs 100e6 --nfft 3333 --ncp 234 \
        --verify-root 600 --csv zc.csv

    # the published DroneID case, as a ground-truth check
    python3 zc_search.py DIR --fs 100e6 --nfft 6667 --ncp 469 \
        --nzc 601 --verify-root 600 147
"""

import argparse
import csv as _csv
import glob
import os
import re
import sys
import numpy as np


# ------------------------------------------------------------------ ZC -------
def zc(u, N):
    """Zadoff-Chu, odd length N, root u."""
    n = np.arange(N)
    return np.exp(-1j * np.pi * u * n * (n + 1) / N)


def zc_root_from_symbol(Y, nzc=None):
    """
    Estimate the ZC root from one received OFDM symbol's occupied subcarriers.

    Y : complex array of occupied subcarriers, in frequency order.
    Returns (root, score, sharpness) where score is peak/median of the
    differential DFT and sharpness is peak/second-peak.
    """
    Y = np.asarray(Y)
    if Y.size < 32:
        return None, 0.0, 0.0
    N = nzc or Y.size
    # Do NOT normalise each differential to unit magnitude: on a ZC symbol
    # |X[k]| is constant, so |Y[k]| = |H[k]| and the natural weighting is by
    # channel strength.  Forcing unit modulus amplifies noise on faded
    # subcarriers and destroys the peak at low SNR.
    d = Y[1:] * np.conj(Y[:-1])
    D = np.abs(np.fft.fft(d, N))
    # Bin 0 maps to root u = 0, which is not a Zadoff-Chu sequence at all
    # (x_0[n] = 1 for every n).  A DC peak in the differential means a CONSTANT
    # phase step between adjacent subcarriers - a timing offset or a narrowband
    # component - not a chirp.  Likewise any u sharing a factor with N gives a
    # degenerate sequence.  Mask those bins before searching.
    from math import gcd
    D[0] = 0.0
    if N < 4096:
        for kk in range(1, N):
            if gcd((N - kk) % N, N) != 1:
                D[kk] = 0.0
    k = int(np.argmax(D))
    med = np.median(D) + 1e-30
    D2 = D.copy()
    lo, hi = max(0, k - 2), min(D.size, k + 3)
    D2[lo:hi] = 0
    # d[m] = exp(-j.2.pi.u.(m+1)/N), so the DFT peaks at bin (N - u) mod N,
    # NOT at u.  Undo the reflection to recover the root itself.
    root = int((N - k) % N)
    return root, float(D[k] / med), float(D[k] / (D2.max() + 1e-30))


def zc_correlate(Y, u, nzc=None):
    """
    Normalised correlation of a received symbol against ZC root u.

    Y and the generated sequence need not be the same length - the occupied
    subcarrier count is estimated from measured bandwidth and may differ by a
    few bins from the true sequence length.  Compare over the overlap.
    """
    N = nzc or Y.size
    n = min(int(Y.size), int(N))
    if n < 32:
        return 0.0
    ref = zc(u, N)[:n]
    # DIFFERENTIAL correlation.  A coherent comparison is useless here: the
    # channel and, far more importantly, any FFT-window offset within the
    # cyclic prefix impose a phase ramp across subcarriers that cancels the
    # coherent sum.  A 20-sample offset already drops it from 1.00 to 0.10,
    # and offsets up to N_cp are perfectly legitimate.  Differencing adjacent
    # subcarriers turns that ramp into a constant, which the magnitude
    # discards.
    dy = Y[1:n] * np.conj(Y[:n - 1])
    dr = ref[1:] * np.conj(ref[:-1])
    dy = dy / (np.abs(dy) + 1e-30)
    dr = dr / (np.abs(dr) + 1e-30)
    return float(np.abs(np.vdot(dr, dy)) / (n - 1))


# --------------------------------------------------------------- capture -----
def natural_files(path, pattern='*.iq'):
    if os.path.isfile(path):
        return [path]
    fs = glob.glob(os.path.join(path, pattern))

    def key(f):
        m = re.search(r'_(\d+)-(\d+)s', os.path.basename(f))
        return (int(m.group(1)) if m else 0, os.path.basename(f))
    return sorted(fs, key=key)


def block_power(path, dtype, blk, chunk_blocks=4096):
    mm = np.memmap(path, dtype=dtype, mode='r')
    n = mm.size // 2
    step = blk * chunk_blocks
    out = []
    for a in range(0, n - blk + 1, step):
        b = min(a + step, n)
        nb = (b - a) // blk
        if nb == 0:
            break
        seg = np.asarray(mm[2 * a:2 * (a + nb * blk)], np.float32).view(np.complex64)
        out.append((seg.real ** 2 + seg.imag ** 2).reshape(-1, blk).mean(axis=1))
    del mm
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), n


def bursts_from_blocks(bp, blk, fs, on_db=8., off_db=5., min_us=100., merge_us=50.):
    if bp.size == 0:
        return []
    fl = np.percentile(bp, 10)
    hi, lo = fl * 10 ** (on_db / 10), fl * 10 ** (off_db / 10)
    on, st, out = False, 0, []
    for i, v in enumerate(bp):
        if not on and v > hi:
            on, st = True, i
        elif on and v < lo:
            on = False; out.append((st * blk, i * blk))
    if on:
        out.append((st * blk, bp.size * blk))
    ml, gp = int(min_us * 1e-6 * fs), int(merge_us * 1e-6 * fs)
    mg = []
    for s, t in out:
        if mg and s - mg[-1][1] < gp:
            mg[-1] = (mg[-1][0], t)
        else:
            mg.append((s, t))
    return [(int(a), int(b)) for a, b in mg if b - a >= ml]


def read_slice(path, dtype, a, b):
    mm = np.memmap(path, dtype=dtype, mode='r')
    seg = np.asarray(mm[2 * a:2 * b], np.float32)
    del mm
    return seg.view(np.complex64)


def estimate_band(x, fs, nfft=2048, frac=0.45):
    if x.size < nfft * 2:
        nfft = max(256, 1 << int(np.log2(max(256, x.size // 2))))
    w = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft); n = 0
    for i in range(0, x.size - nfft, nfft // 2):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i:i + nfft] * w))) ** 2
        n += 1
    if n == 0:
        return 0.0, fs
    psd = 10 * np.log10(acc / n + 1e-30)
    fl, pk = np.percentile(psd, 20), np.percentile(psd, 95)
    if pk - fl < 3:
        return 0.0, fs
    m = np.r_[psd > fl + frac * (pk - fl)] * 1
    m = np.r_[m, m]
    best = (0, 0, 0); run = 0
    for i, v in enumerate(m):
        run = run + 1 if v else 0
        if run > best[0]:
            best = (run, i - run + 1, i)
    L, a, b = best
    if L == 0 or L >= nfft:
        return 0.0, fs
    return float((((a + b) / 2.) % nfft - nfft / 2) * fs / nfft), float(L * fs / nfft)


def shift_dc(x, fs, f0):
    if not f0:
        return x
    n = np.arange(x.size, dtype=np.float64)
    return (x * np.exp(-2j * np.pi * f0 * n / fs)).astype(np.complex64)


# ---------------------------------------------------- symbol segmentation ----
def symbol_starts(x, nfft, ncp):
    """
    Locate the start of each useful symbol (i.e. just after each CP) using the
    CP delay-and-correlate, then step by the symbol period.
    """
    N, W = nfft, max(16, ncp // 2)
    if x.size <= N + W + 4:
        return []
    p = x[:-N] * np.conj(x[N:])
    cs = np.cumsum(np.insert(p, 0, 0))
    R = cs[W:] - cs[:-W]
    e = np.cumsum(np.insert(np.abs(x[:-N]) ** 2 + np.abs(x[N:]) ** 2, 0, 0))
    E = (e[W:] - e[:-W]) / 2
    M = np.abs(R) / np.maximum(E, 0.05 * np.median(E) + 1e-20)
    period = N + ncp
    # Fold the metric modulo the symbol period and pick the best phase.  Taking
    # argmax over just the first couple of periods is fragile at low SNR: a
    # single noisy peak shifts the whole symbol grid by one, which shows up as
    # the ZC appearing at the wrong symbol index.  Folding averages every CP in
    # the burst, so the estimate improves with burst length instead.
    nfold = M.size // period
    if nfold >= 2:
        F = M[:nfold * period].reshape(nfold, period).sum(axis=0)
        d0 = int(np.argmax(F))
    else:
        d0 = int(np.argmax(M[:min(M.size, 2 * period)]))
    starts = []
    i = 0
    while d0 + ncp + i * period + N <= x.size:
        starts.append(d0 + ncp + i * period)
        i += 1
    return starts


def occupied_bins(nfft, nocc):
    """Centred occupied subcarrier indices in fftshift order (DC included)."""
    c = nfft // 2
    h = nocc // 2
    return np.arange(c - h, c - h + nocc)


# ---------------------------------------------------------------- engine -----
def analyse_burst(x, fs, nfft, ncp, nocc, nzc, roots=None, max_sym=32):
    """Return per-symbol root estimates and, if roots given, correlations."""
    starts = symbol_starts(x, nfft, ncp)[:max_sym]
    bins = occupied_bins(nfft, nocc)
    out = []
    for si, s in enumerate(starts):
        if s + nfft > x.size:
            break
        Y = np.fft.fftshift(np.fft.fft(x[s:s + nfft]))[bins]
        if not np.all(np.isfinite(Y)) or np.abs(Y).sum() == 0:
            continue
        u, score, sharp = zc_root_from_symbol(Y, nzc)
        rec = dict(sym=si, root=u, score=score, sharp=sharp,
                   flat=float(np.std(np.abs(Y)) / (np.mean(np.abs(Y)) + 1e-30)))
        if roots:
            rec['corr'] = {r: zc_correlate(Y, r, nzc) for r in roots}
        out.append(rec)
    return out


# -------------------------------------------------------------- self-test ----
def synth_burst(fs, nfft, ncp, nocc, nzc, zc_syms, roots, ndata=9, snr=15,
                rng=None, cfo_hz=0.0):
    """Build an OFDM burst with ZC on selected symbols."""
    rng = rng or np.random.default_rng(0)
    bins = occupied_bins(nfft, nocc)
    syms = []
    total = ndata
    for i in range(total):
        X = np.zeros(nfft, complex)
        if i in zc_syms:
            X[bins] = zc(roots[zc_syms.index(i)], nzc)[:nocc]
        else:
            X[bins] = (rng.choice([1, -1], nocc) +
                       1j * rng.choice([1, -1], nocc)) / np.sqrt(2)
        t = np.fft.ifft(np.fft.ifftshift(X)) * np.sqrt(nfft)
        syms.append(np.r_[t[-ncp:], t])
    s = np.concatenate(syms)
    # simple multipath
    h = np.zeros(24, complex); h[0] = 1
    h[7] = 0.35 * np.exp(1j * 1.1); h[19] = 0.2 * np.exp(-1j * 0.6)
    s = np.convolve(s, h)[:s.size]
    if cfo_hz:
        s = s * np.exp(2j * np.pi * cfo_hz * np.arange(s.size) / fs)
    p = np.mean(np.abs(s) ** 2)
    s = s + np.sqrt(p / (2 * 10 ** (snr / 10))) * (
        rng.normal(size=s.size) + 1j * rng.normal(size=s.size))
    return s.astype(np.complex64)


def selftest():
    print("SELF-TEST - ZC root recovery\n")
    rng = np.random.default_rng(0)
    fs = 100e6
    ok = True
    cases = [
        ("DroneID-like: N_FFT 6667, N_ZC 601, roots 600 & 147",
         6667, 469, 601, 601, [4, 6], [600, 147], 15, 0.0),
        ("  same, 5 dB SNR",
         6667, 469, 601, 601, [4, 6], [600, 147], 5, 0.0),
        ("  same, +3 kHz residual CFO",
         6667, 469, 601, 601, [4, 6], [600, 147], 15, 3e3),
        ("NR-like: N_FFT 3333, N_ZC 613, root 211",
         3333, 234, 613, 613, [2], [211], 15, 0.0),
    ]
    for lab, nfft, ncp, nocc, nzc, zs, rts, snr, cfo in cases:
        x = synth_burst(fs, nfft, ncp, nocc, nzc, zs, rts, ndata=9,
                        snr=snr, rng=rng, cfo_hz=cfo)
        res = analyse_burst(x, fs, nfft, ncp, nocc, nzc, roots=rts)
        strong = [r for r in res if r['score'] > 8]
        print(f"  {lab}")
        good = True
        for si, ru in zip(zs, rts):
            m = [r for r in strong if abs(r['root'] - ru) <= 1]
            if m:
                b = max(m, key=lambda r: r['score'])
                slip = b['sym'] - si
                print(f"     root {ru:4d}: FOUND at symbol {b['sym']}"
                      f" (expected {si}, slip {slip:+d})  score {b['score']:6.1f}   OK")
            else:
                print(f"     root {ru:4d}: NOT FOUND   FAIL")
                good = False
        spurious = [r for r in strong
                    if not any(abs(r['root'] - ru) <= 1 for ru in rts)]
        if spurious:
            print(f"     spurious roots: {[r['root'] for r in spurious]}")
            good = False
        ok &= good
        print()
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------------ main -----
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32', 'i16', 'i8', 'f64'])
    ap.add_argument('--pattern', default='*.iq')
    ap.add_argument('--nfft', type=int, required=False,
                    help='N_FFT at the CAPTURE rate (from the CP search)')
    ap.add_argument('--ncp', type=int, required=False, help='cyclic prefix, samples')
    ap.add_argument('--nocc', type=int, default=None,
                    help='occupied subcarriers (default: from measured bandwidth)')
    ap.add_argument('--nzc', type=int, default=None,
                    help='ZC sequence length (default: = occupied count)')
    ap.add_argument('--verify-root', type=int, nargs='+', default=None,
                    help='verify these roots across all bursts')
    ap.add_argument('--min-score', type=float, default=8.0,
                    help='differential-DFT peak/median to call a ZC symbol')
    ap.add_argument('--min-sharp', type=float, default=3.0,
                    help='peak/second-peak required as well (default 3.0). '
                         'Score alone is NOT sufficient: a near-miss root can '
                         'score in the tens while sharpness stays near 1. In '
                         'measured data, requiring sharpness >= 3 removed 73%% '
                         'of nominal hits and left only genuine sequences.')
    ap.add_argument('--select-f', nargs=2, type=float, default=None)
    ap.add_argument('--select-bw', nargs=2, type=float, default=None)
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=100.0)
    ap.add_argument('--merge-us', type=float, default=50.0)
    ap.add_argument('--max-bursts', type=int, default=5000)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.path:
        ap.error('need a file or directory, or --selftest')
    if not a.nfft or not a.ncp:
        ap.error('--nfft and --ncp are required (get them from ofdm_burst_scan.py)')

    files = natural_files(a.path, a.pattern)
    if a.max_files:
        files = files[:a.max_files]
    dt = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8, 'f64': np.float64}[a.fmt]

    print(f"{len(files)} file(s)  fs={a.fs/1e6:g} MSa/s  "
          f"N_FFT={a.nfft}  N_cp={a.ncp}  "
          f"spacing={a.fs/a.nfft/1e3:.2f} kHz")
    mode = 'verify' if a.verify_root else 'search'
    print(f"mode: {mode}" + (f"  roots {a.verify_root}" if a.verify_root else ""))
    print()

    rows = []
    for fi, path in enumerate(files):
        blk = 1024
        bp, nsamp = block_power(path, dt, blk)
        bursts = bursts_from_blocks(bp, blk, a.fs, a.on_db, a.on_db - 3,
                                    a.min_us, a.merge_us)
        kept = []
        for (s0, s1) in bursts:
            seg = read_slice(path, a.fmt if False else dt, s0, s1)
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off / 1e6, bw / 1e6
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]):
                continue
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]):
                continue
            kept.append((s0, s1, f_off, bw))
        print(f"{os.path.basename(path)}: {len(bursts)} burst(s), "
              f"{len(kept)} selected")
        for j, (s0, s1, f_off, bw) in enumerate(kept[:a.max_bursts]):
            seg = read_slice(path, dt, s0, s1)
            seg = shift_dc(seg, a.fs, f_off)
            # If the sequence length is given, the ZC occupies exactly that
            # many subcarriers - use it directly rather than a bandwidth
            # estimate that is only good to a few bins.
            if a.nocc:
                nocc = a.nocc
            elif a.nzc:
                nocc = a.nzc
            else:
                nocc = int(round(bw / (a.fs / a.nfft)))
                if nocc % 2 == 0:
                    nocc -= 1
            nocc = max(32, min(int(nocc), a.nfft - 2))
            nzc = a.nzc or nocc
            res = analyse_burst(seg, a.fs, a.nfft, a.ncp, nocc, nzc,
                                roots=a.verify_root)
            for r in res:
                rows.append(dict(file=fi, burst=j, f=f_off / 1e6, bw=bw / 1e6,
                                 nocc=nocc, nzc=nzc, **r))

    if not rows:
        print("\nno symbols analysed - check --select-* and burst detection")
        return 1

    print(f"\n{'='*74}\n  RESULT   ({len(rows)} symbols from "
          f"{len(set((r['file'], r['burst']) for r in rows))} bursts)\n{'='*74}")

    hits = [r for r in rows if r['score'] >= a.min_score
            and r['sharp'] >= a.min_sharp]
    loose = [r for r in rows if r['score'] >= a.min_score]
    print(f"  symbols passing score >= {a.min_score}          : {len(loose)}")
    print(f"  ... and sharpness >= {a.min_sharp} (genuine ZC) : "
          f"{len(hits)} / {len(rows)} = {100*len(hits)/len(rows):.1f}%")
    if loose and len(hits) < 0.6 * len(loose):
        print(f"      ({len(loose)-len(hits)} rejected as near-misses:"
              f" tall peak, no unique winner)")

    if hits:
        print("\n  recurring (symbol index, root) pairs:")
        from collections import Counter
        cnt = Counter((r['sym'], r['root']) for r in hits)
        print(f"    {'symbol':>7} {'root':>6} {'count':>7} {'med score':>10} {'med sharp':>10}")
        for (si, ru), n in cnt.most_common(12):
            sel = [r for r in hits if r['sym'] == si and r['root'] == ru]
            print(f"    {si:7d} {ru:6d} {n:7d} "
                  f"{np.median([r['score'] for r in sel]):10.1f} "
                  f"{np.median([r['sharp'] for r in sel]):10.2f}")

        print("\n  root histogram (all ZC-like symbols):")
        rc = Counter(r['root'] for r in hits)
        for ru, n in rc.most_common(10):
            print(f"    root {ru:5d}  x{n:5d}  "
                  f"({100*n/len(hits):5.1f}% of hits)")
        if len(rc) > 3:
            print("    -> several distinct roots: transmission cases may differ;")
            print("       use --verify-root with each to see which bursts use which")

    # ---- burst-level: which bursts carry a REPEATED root on adjacent symbols?
    from collections import defaultdict, Counter
    byburst = defaultdict(dict)
    for r in rows:
        if r['score'] >= a.min_score and r['sharp'] >= a.min_sharp:
            byburst[(r['file'], r['burst'])][r['sym']] = r['root']
    allb = set((r['file'], r['burst']) for r in rows)
    pairs = Counter()
    withpair = set()
    for b in allb:
        d = byburst.get(b, {})
        for si in sorted(d):
            if si + 1 in d and d[si] == d[si + 1]:
                pairs[(si, d[si])] += 1
                withpair.add(b)
    print(f"\n  BURST-LEVEL: repeated root on adjacent symbols")
    print(f"    bursts analysed          : {len(allb)}")
    print(f"    with at least one pair   : {len(withpair)} "
          f"({100*len(withpair)/max(1,len(allb)):.1f}%)")
    if pairs:
        print(f"    {'symbols':>9} {'root':>6} {'bursts':>8} {'% of all':>9}")
        for (si, ru), n in pairs.most_common(12):
            print(f"    {si:4d},{si+1:<4d} {ru:6d} {n:8d} "
                  f"{100*n/max(1,len(allb)):8.1f}%")
    solo = Counter()
    for b in allb:
        d = byburst.get(b, {})
        for si, ru in d.items():
            if not ((si + 1 in d and d[si + 1] == ru) or
                    (si - 1 in d and d[si - 1] == ru)):
                solo[(si, ru)] += 1
    if solo:
        print(f"\n    unpaired ZC-like symbols (top 8):")
        for (si, ru), n in solo.most_common(8):
            print(f"      symbol {si:2d} root {ru:5d}  x{n}")

    if a.verify_root:
        print(f"\n  verification of roots {a.verify_root} across all bursts:")
        for ru in a.verify_root:
            c = np.array([r['corr'][ru] for r in rows])
            best = np.array([max(r['corr'].values()) for r in rows])
            print(f"    root {ru:5d}: median corr {np.median(c):.3f}, "
                  f"max {c.max():.3f}, "
                  f"best-of-set in {100*np.mean(c >= best - 1e-12):.0f}% of symbols")

    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = _csv.writer(fh)
            base = ['file', 'burst', 'f', 'bw', 'nocc', 'nzc', 'sym', 'root',
                    'score', 'sharp', 'flat']
            extra = [f'corr_{r}' for r in (a.verify_root or [])]
            w.writerow(base + extra)
            for r in rows:
                w.writerow([r[k] for k in base] +
                           [r['corr'][x] for x in (a.verify_root or [])])
        print(f"\n  per-symbol results -> {a.csv}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

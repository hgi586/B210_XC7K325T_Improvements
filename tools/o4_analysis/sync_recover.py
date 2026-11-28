#!/usr/bin/env python3
"""
sync_recover.py
===============

Find and recover an UNKNOWN synchronisation sequence, by exploiting the one
property every sync sequence has: it is identical in every burst, while the
data around it is not.

METHOD
------
1. Segment each burst into OFDM symbols using the cyclic prefix.
2. FFT each symbol, keep the occupied subcarriers.
3. Form the normalised differential   D[k] = Y[k].conj(Y[k-1]) / |...|
   This cancels three per-burst nuisances at once:
       - the channel        H[k].conj(H[k-1]) is nearly constant for smooth H
       - a timing offset    becomes a fixed phase, not a varying one
       - the burst's phase  divides out
   What survives is the structure of the transmitted sequence.
4. For each symbol index, average D over bursts.
       identical sequence every burst  ->  |mean| stays near 1
       independent data every burst    ->  |mean| falls as 1/sqrt(N_bursts)
   That ratio is the detector, and it needs no knowledge of the sequence.
5. For symbols that pass, integrate the averaged differential back into the
   sequence itself (cumulative product), then characterise it:
       constant modulus?   BPSK, QPSK, or something else?
       autocorrelation - impulsive like an m-sequence, or not?

The recovered sequence is determined up to one global phase, which is
irrelevant for building a matched filter.

WHY THIS MATTERS
----------------
A coherent matched filter against a known sequence gains N in POWER
(about 28 dB for 600 subcarriers).  Self-referencing detectors - cyclic
prefix, repeated-symbol - gain only sqrt(N) in amplitude and hit a floor
around -10 dB input SNR because they multiply noise by noise.  Recovering
the sequence is what unlocks the extra ~10 dB, which is a factor of ~3 in
detection range.

USAGE
    python3 sync_recover.py --selftest
    python3 sync_recover.py DIR --fs 100e6 --nfft 3334 --ncp 234 \
        --select-bw 15 25 --max-files 1 --out sync.npz
"""

import argparse
import glob
import os
import re
import sys
import numpy as np


def centre_trim(arrs, w):
    """
    Trim each occupied-subcarrier array to width w, aligning ABSOLUTE bins.

    Bins are extracted centred on DC, so an array of size n spans absolute
    bins c-n//2 .. c-n//2+n-1, and element j sits at absolute bin
    c - n//2 + j.  Different bursts have different widths, so taking the
    first w elements of each (arr[:w]) lines up element INDEX rather than
    FREQUENCY - comparing unrelated subcarriers and inverting comb parity
    between bursts.

    To make absolute bins coincide, start the window at c - w//2, which is
    element (n//2 - w//2).  No parity adjustment is needed or wanted: forcing
    that offset even shifts the window by one bin and flips the comb.
    """
    out = []
    for a in arrs:
        lo = a.size//2 - w//2
        lo = max(0, min(lo, a.size - w))
        out.append(a[lo:lo+w])
    return out


# ------------------------------------------------------------------ capture --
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
    out = []
    for a in range(0, n - blk + 1, blk * chunk_blocks):
        b = min(a + blk * chunk_blocks, n)
        nb = (b - a) // blk
        if nb == 0:
            break
        seg = np.asarray(mm[2*a:2*(a+nb*blk)], np.float32).view(np.complex64)
        out.append((seg.real**2 + seg.imag**2).reshape(-1, blk).mean(axis=1))
    del mm
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), n


def bursts_from_blocks(bp, blk, fs, on_db=8., min_us=100., merge_us=50.):
    if bp.size == 0:
        return []
    fl = np.percentile(bp, 10)
    hi, lo = fl*10**(on_db/10), fl*10**((on_db-3)/10)
    on, st, out = False, 0, []
    for i, v in enumerate(bp):
        if not on and v > hi:
            on, st = True, i
        elif on and v < lo:
            on = False; out.append((st*blk, i*blk))
    if on:
        out.append((st*blk, bp.size*blk))
    ml, gp = int(min_us*1e-6*fs), int(merge_us*1e-6*fs)
    mg = []
    for s, t in out:
        if mg and s - mg[-1][1] < gp:
            mg[-1] = (mg[-1][0], t)
        else:
            mg.append((s, t))
    return [(int(a), int(b)) for a, b in mg if b - a >= ml]


def read_slice(path, dtype, a, b):
    mm = np.memmap(path, dtype=dtype, mode='r')
    seg = np.asarray(mm[2*a:2*b], np.float32)
    del mm
    return seg.view(np.complex64)


def estimate_band(x, fs, nfft=2048, frac=0.45):
    if x.size < nfft*2:
        nfft = max(256, 1 << int(np.log2(max(256, x.size//2))))
    w = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft); n = 0
    for i in range(0, x.size-nfft, nfft//2):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i:i+nfft]*w)))**2; n += 1
    if n == 0:
        return 0.0, fs
    psd = 10*np.log10(acc/n + 1e-30)
    f0, pk = np.percentile(psd, 20), np.percentile(psd, 95)
    if pk - f0 < 3:
        return 0.0, fs
    m = np.r_[psd > f0 + frac*(pk-f0)]*1; m = np.r_[m, m]
    best = (0, 0, 0); run = 0
    for i, v in enumerate(m):
        run = run+1 if v else 0
        if run > best[0]:
            best = (run, i-run+1, i)
    L, a, b = best
    if L == 0 or L >= nfft:
        return 0.0, fs
    return float((((a+b)/2.) % nfft - nfft/2)*fs/nfft), float(L*fs/nfft)


def shift_dc(x, fs, f0):
    if not f0:
        return x
    n = np.arange(x.size, dtype=np.float64)
    return (x*np.exp(-2j*np.pi*f0*n/fs)).astype(np.complex64)


def symbol_starts(x, nfft, ncp):
    N, W = nfft, max(16, ncp//2)
    if x.size <= N+W+4:
        return []
    p = x[:-N]*np.conj(x[N:])
    cs = np.cumsum(np.insert(p, 0, 0)); R = cs[W:]-cs[:-W]
    e = np.cumsum(np.insert(np.abs(x[:-N])**2+np.abs(x[N:])**2, 0, 0))
    E = (e[W:]-e[:-W])/2
    M = np.abs(R)/np.maximum(E, 0.05*np.median(E)+1e-20)
    period = N+ncp
    nf = M.size//period
    d0 = int(np.argmax(M[:min(M.size, 2*period)])) if nf < 2 else \
         int(np.argmax(M[:nf*period].reshape(nf, period).sum(axis=0)))
    out, i = [], 0
    while d0+ncp+i*period+N <= x.size:
        out.append(d0+ncp+i*period); i += 1
    return out


# ------------------------------------------------------------------ engine ---
def fine_cfo(x, nfft, ncp):
    """
    Residual carrier offset from the cyclic prefix, in subcarriers.

    The coarse centre from estimate_band comes off a 2048-point PSD, giving
    about +/-0.8 subcarriers of error at 30 kHz spacing.  A parked channel
    suffers a fixed offset, which is harmless; a HOPPING one is estimated
    independently per burst, so the bin grid shifts randomly and any content
    that repeats across bursts decorrelates before it can be measured.
    arg(R) at the CP peak = -2.pi.eps, unambiguous over +/-0.5 subcarriers.
    """
    N, W = nfft, max(16, ncp//2)
    if x.size <= N + W + 4:
        return 0.0
    p = x[:-N]*np.conj(x[N:])
    cs = np.cumsum(np.insert(p, 0, 0)); R = cs[W:]-cs[:-W]
    e = np.cumsum(np.insert(np.abs(x[:-N])**2+np.abs(x[N:])**2, 0, 0))
    E = (e[W:]-e[:-W])/2
    M = np.abs(R)/np.maximum(E, 0.05*np.median(E)+1e-20)
    period = N+ncp; nf = M.size//period
    if nf < 1:
        return 0.0
    d0 = int(np.argmax(M[:min(M.size, 2*period)])) if nf < 2 else \
         int(np.argmax(M[:nf*period].reshape(nf, period).sum(axis=0)))
    acc = 0j
    for i in range(nf):
        a = d0 + i*period
        if a + W <= R.size:
            acc += R[a]
    return 0.0 if acc == 0 else float(-np.angle(acc)/(2*np.pi))


def _finetune(x, nfft, ncp, enabled=True):
    if not enabled:
        return x
    eps = fine_cfo(x, nfft, ncp)
    if not eps:
        return x
    n = np.arange(x.size, dtype=np.float64)
    return (x*np.exp(-2j*np.pi*eps*n/nfft)).astype(np.complex64)


def burst_symbols(x, nfft, ncp, nocc, max_sym=24):
    """Return the occupied-subcarrier FFT of each symbol in a burst."""
    st = symbol_starts(x, nfft, ncp)[:max_sym]
    c = nfft//2; h = nocc//2
    bins = np.arange(c-h, c-h+nocc)
    out = []
    for s in st:
        if s+nfft > x.size:
            break
        out.append(np.fft.fftshift(np.fft.fft(x[s:s+nfft]))[bins])
    return out


def norm_diff(Y):
    d = Y[1:]*np.conj(Y[:-1])
    return d/(np.abs(d)+1e-30)


def coherence_by_symbol(bursts, max_sym=24):
    """
    For each symbol index, |mean over bursts of the normalised differential|.
    ~1 => the same sequence every burst.  ~1/sqrt(n) => independent data.
    """
    res = {}
    for si in range(max_sym):
        D = [norm_diff(b[si]) for b in bursts if len(b) > si]
        if len(D) < 4:
            continue
        A = np.mean(np.array(D), axis=0)
        res[si] = dict(n=len(D), coh=float(np.mean(np.abs(A))),
                       floor=float(1/np.sqrt(len(D))), mean=A)
    return res


def recover_sequence(A):
    """
    Integrate an averaged differential back into a sequence estimate.

    CAVEAT: the differential contains H[k].conj(H[k-1]) as well as the
    sequence.  Differencing removes the channel from each COMPARISON, but
    integrating re-accumulates it, so this estimate drifts in phase unless
    the channel is flat.  It is useful for inspecting the alphabet, not for
    recovering the transmitted sequence exactly.

    For a matched filter you do not need the transmitted sequence: correlate
    incoming differentials against the averaged differential template
    directly.  That stays channel-robust because a smooth H contributes a
    constant.
    """
    x = np.empty(A.size+1, complex)
    x[0] = 1.0
    for k in range(A.size):
        x[k+1] = x[k]*A[k]
    return x/(np.abs(x)+1e-30)


def characterise(x):
    """Describe a recovered sequence."""
    ph = np.angle(x)
    # how well do the phases cluster into 2 / 4 groups?
    def clust(m):
        return float(np.abs(np.mean(np.exp(1j*m*ph))))
    ac = np.abs(np.fft.ifft(np.abs(np.fft.fft(x))**2))
    ac = ac/ac[0]
    side = float(np.max(ac[3:-3]))
    return dict(bpsk=clust(2), qpsk=clust(4), sidelobe=side,
                psl_db=20*np.log10(side+1e-12))


# --------------------------------------------------------------- self-test ---
def mseq(n, taps, seed=1):
    """Maximal-length LFSR sequence, +-1, length 2^n - 1."""
    reg = [(seed >> i) & 1 for i in range(n)]
    out = []
    for _ in range(2**n - 1):
        out.append(1 - 2*reg[0])
        fb = 0
        for t in taps:
            fb ^= reg[t-1]
        reg = reg[1:] + [fb]
    return np.array(out, float)


def selftest():
    print("SELF-TEST - recover a hidden sync sequence from many bursts\n")
    rng = np.random.default_rng(0)
    N, NCP, OCC = 1024, 72, 601
    SYNC_SYM = 3
    truth = mseq(10, [10, 7])[:OCC]          # length-1023 m-sequence, truncated
    truth = truth.astype(complex)

    occ = np.arange(N//2 - OCC//2, N//2 - OCC//2 + OCC)
    COMMON_H = np.zeros(20, complex); COMMON_H[0] = 1
    COMMON_H[5] = .4*np.exp(1j*0.9); COMMON_H[13] = .25*np.exp(-1j*2.0)

    def make(nb, snr, common=False):
        out = []
        for _ in range(nb):
            syms = []
            for i in range(7):
                v = truth if i == SYNC_SYM else \
                    (rng.choice([1, -1], OCC)+1j*rng.choice([1, -1], OCC))/np.sqrt(2)
                X = np.zeros(N, complex); X[occ] = v
                t = np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(N)
                syms.append(np.r_[t[-NCP:], t])
            s = np.concatenate(syms)
            if common:
                h = COMMON_H
            else:
                h = np.zeros(20, complex); h[0] = 1
                h[5] = .4*np.exp(1j*rng.uniform(0, 6.28))
                h[13] = .25*np.exp(1j*rng.uniform(0, 6.28))
            s = np.convolve(s, h)[:s.size]
            s = s*np.exp(2j*np.pi*rng.uniform(-2e3, 2e3)*np.arange(s.size)/15.36e6)
            p = np.mean(np.abs(s)**2)
            s = s+np.sqrt(p/(2*10**(snr/10)))*(rng.normal(size=s.size)+1j*rng.normal(size=s.size))
            out.append(burst_symbols(s.astype(np.complex64), N, NCP, OCC))
        return out

    ok = True
    for nb, snr, common in [(60, 15, False), (60, 5, False),
                            (200, 0, False), (60, 5, True)]:
        B = make(nb, snr, common)
        half = len(B)//2
        C = coherence_by_symbol(B[:half], max_sym=7)          # build template
        lab = f"{nb} bursts at {snr:+d} dB" + (", static channel" if common else
                                               ", channel varies per burst")
        print(f"  {lab}")
        best, bestr = None, 0
        for si in sorted(C):
            r = C[si]['coh']/C[si]['floor']
            if r > bestr:
                best, bestr = si, r
        datar = np.median([C[si]['coh']/C[si]['floor']
                           for si in C if si != SYNC_SYM])
        print(f"    symbol identified : {best} (expected {SYNC_SYM}), "
              f"ratio {bestr:.1f} vs {datar:.1f} for data")
        if best != SYNC_SYM:
            ok = False; print("    FAIL\n"); continue

        # operational test: does the template detect the HELD-OUT bursts?
        A = C[best]['mean']
        A = A/(np.abs(A)+1e-30)
        hits, miss = [], []
        for b in B[half:]:
            if len(b) <= SYNC_SYM:
                continue
            hits.append(float(np.abs(np.vdot(A, norm_diff(b[SYNC_SYM])))/A.size))
            miss.append(float(np.abs(np.vdot(A, norm_diff(b[0])))/A.size))
        if not hits:
            print("    FAIL: no held-out bursts long enough"); ok = False; print()
            continue
        h, m = float(np.median(hits)), float(np.median(miss))
        sep = h/max(m, 1e-9)
        print(f"    template vs held-out sync symbols : {h:.3f}")
        print(f"    template vs held-out data symbols : {m:.3f}")
        print(f"    separation                        : {sep:.1f}x")
        if not np.isfinite(sep) or sep < 3:
            ok = False; print("    FAIL")
        print()
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# -------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32', 'i16', 'i8', 'f64'])
    ap.add_argument('--nfft', type=int, required=False)
    ap.add_argument('--ncp', type=int, required=False)
    ap.add_argument('--nocc', type=int, default=None)
    ap.add_argument('--select-f', nargs=2, type=float, default=None)
    ap.add_argument('--select-bw', nargs=2, type=float, default=None)
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=100.0)
    ap.add_argument('--merge-us', type=float, default=50.0)
    ap.add_argument('--dur-us', nargs=2, type=float, default=None,
                    metavar=('LO','HI'),
                    help='only analyse bursts whose duration (us) is in '
                         '[LO,HI]. Selecting a homogeneous population avoids '
                         'averaging cleanly-timed bursts together with '
                         'marginal ones.')
    ap.add_argument('--max-bursts', type=int, default=2000)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--max-sym', type=int, default=20)
    ap.add_argument('--no-fine', dest='fine', action='store_false',
                    help='skip CP-based fine frequency correction. Leave ON '
                         'for hopping transmitters.')
    ap.add_argument('--out', default=None, help='save recovered sequences (.npz)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.path:
        ap.error('need a path, or --selftest')
    if not a.nfft or not a.ncp:
        ap.error('--nfft and --ncp required')

    files = natural_files(a.path)
    if a.max_files:
        files = files[:a.max_files]
    dt = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8, 'f64': np.float64}[a.fmt]
    print(f"{len(files)} file(s)  N_FFT={a.nfft}  N_cp={a.ncp}  "
          f"spacing={a.fs/a.nfft/1e3:.2f} kHz\n")

    B = []
    for path in files:
        blk = 1024
        bp, ns = block_power(path, dt, blk)
        bl = bursts_from_blocks(bp, blk, a.fs, a.on_db, a.min_us, a.merge_us)
        kept = 0
        for (s0, s1) in bl:
            if len(B) >= a.max_bursts:
                break
            seg = read_slice(path, dt, s0, s1)
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off/1e6, bw/1e6
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]):
                continue
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]):
                continue
            if a.dur_us:
                _d = (s1-s0)/a.fs*1e6
                if not (a.dur_us[0] <= _d <= a.dur_us[1]): continue
            nocc = a.nocc or int(round(bw/(a.fs/a.nfft)))
            nocc = max(32, min(nocc, a.nfft-2))
            if nocc % 2 == 0:
                nocc -= 1
            sy = burst_symbols(_finetune(shift_dc(seg, a.fs, f_off),
                                        a.nfft, a.ncp, a.fine),
                               a.nfft, a.ncp, nocc, a.max_sym)
            if sy:
                B.append(sy); kept += 1
        print(f"{os.path.basename(path)}: {len(bl)} burst(s), {kept} used")

    if len(B) < 8:
        print("\nnot enough bursts to average"); return 1
    # trim to a common occupied width
    w = min(s.size for b in B for s in b)
    wmax = max(s.size for b in B for s in b)
    if wmax > 1.15*w:
        print(f"\n  NOTE: occupied width varies {w}..{wmax}; trimming to {w}"
              f" about the centre.")
    B = [centre_trim(b, w) for b in B]

    C = coherence_by_symbol(B, a.max_sym)
    print(f"\n{'='*66}\n  CROSS-BURST COHERENCE  ({len(B)} bursts, {w} subcarriers)\n{'='*66}")
    print("  a sequence repeated every burst stays coherent; data averages away\n")
    print(f"  {'sym':>4} {'bursts':>7} {'coherence':>10} {'floor':>8} {'ratio':>7}")
    cand = []
    for si in sorted(C):
        c = C[si]; r = c['coh']/c['floor']
        tag = '   <-- REPEATED' if r > 1.8 else ''
        print(f"  {si:4d} {c['n']:7d} {c['coh']:10.3f} {c['floor']:8.3f} {r:7.1f}{tag}")
        # a ratio above the floor is not enough on its own: a uniformly
        # weak effect lifts every symbol.  Require real magnitude too.
        if r > 1.8 and c['coh'] > 0.10:
            cand.append(si)

    if not cand:
        print("\n  No symbol repeats across bursts.")
        print("  Either every symbol carries data, or the bursts are not")
        print("  aligned consistently - check N_FFT / N_cp first.")
        return 0

    print(f"\n  {len(cand)} repeated symbol(s): {cand}")
    saved = {}
    for si in cand:
        rec = recover_sequence(C[si]['mean'])
        ch = characterise(rec)
        print(f"\n  symbol {si}: recovered {rec.size}-element sequence")
        print(f"     phase clusters into 2 (BPSK-like) : {ch['bpsk']:.3f}")
        print(f"     phase clusters into 4 (QPSK-like) : {ch['qpsk']:.3f}")
        print(f"     peak autocorrelation sidelobe     : {ch['psl_db']:.1f} dB")
        if ch['bpsk'] > 0.8:
            print("     -> BPSK: consistent with an m-sequence / PN code")
        elif ch['qpsk'] > 0.8:
            print("     -> QPSK-valued sequence")
        else:
            print("     -> not a simple PSK alphabet")
        saved[f'sym{si}'] = rec
    if a.out and saved:
        np.savez(a.out, **saved)
        print(f"\n  sequences -> {a.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
preamble_search.py
==================

Look for a TIME-DOMAIN preamble at the start of each burst, by correlating
the raw samples of one burst against another.

WHY THIS IS A SEPARATE TEST
---------------------------
A receiver must locate the FFT window before it can take an FFT.  So whatever
establishes symbol timing cannot itself be a frequency-domain quantity:
pilots, and any sequence carried on subcarriers, only exist AFTER the
transform.  Acquisition needs something in the time domain, at the start of
the burst.

Earlier searches on this signal were nearly all frequency-domain: extract
symbols using the cyclic prefix, FFT them, look for a known sequence.  That
can only find an OFDM symbol carrying a sequence (an LTE PSS, say).  It
cannot find a raw preamble - a chirp, a CAZAC burst, a PN sequence - that is
not an OFDM symbol at all.

The one time-domain test already done was Schmidl-Cox, which detects a
preamble built from two identical halves.  It found nothing, so a preamble
here, if present, has no internal repetition.

METHOD
------
1. Find bursts by energy, then refine each start to sample resolution from
   the rising edge.
2. Shift each burst to baseband using its own measured centre frequency.
3. Take a window from just before to shortly after the start.
4. Cross-correlate every burst against a reference burst.
   A common preamble gives a sharp, consistent peak; independent data does
   not.  The correlation lag also corrects the residual start jitter.
5. Align on the peaks and average, recovering the preamble waveform itself.

Residual carrier offset limits the usable correlation length: at 2.45 GHz a
1 ppm error rotates the phase by a full cycle in about 400 us, so windows of
tens of microseconds are safe.

USAGE
    python3 preamble_search.py --selftest
    python3 preamble_search.py DIR --fs 100e6 --select-bw 15 25 \\
        --win-us 80 --max-files 1 --out preamble.npz
"""

import argparse, glob, os, re, sys
import numpy as np


# ------------------------------------------------------------------- I/O ----
def natural_files(path, pattern='*.iq'):
    if os.path.isfile(path):
        return [path]
    fs = glob.glob(os.path.join(path, pattern))
    def key(f):
        m = re.search(r'_(\d+)-(\d+)s', os.path.basename(f))
        return (int(m.group(1)) if m else 0, os.path.basename(f))
    return sorted(fs, key=key)


def block_power(path, dtype, blk, chunk_blocks=4096):
    mm = np.memmap(path, dtype=dtype, mode='r'); n = mm.size//2; out=[]
    for a in range(0, n-blk+1, blk*chunk_blocks):
        b = min(a+blk*chunk_blocks, n); nb = (b-a)//blk
        if nb == 0: break
        seg = np.asarray(mm[2*a:2*(a+nb*blk)], np.float32).view(np.complex64)
        out.append((seg.real**2+seg.imag**2).reshape(-1, blk).mean(axis=1))
    del mm
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), n


def bursts_from_blocks(bp, blk, fs, on_db=8., min_us=100., merge_us=50.):
    if bp.size == 0: return []
    fl = np.percentile(bp, 10); hi, lo = fl*10**(on_db/10), fl*10**((on_db-3)/10)
    on, st, out = False, 0, []
    for i, v in enumerate(bp):
        if not on and v > hi: on, st = True, i
        elif on and v < lo: on = False; out.append((st*blk, i*blk))
    if on: out.append((st*blk, bp.size*blk))
    ml, gp = int(min_us*1e-6*fs), int(merge_us*1e-6*fs); mg=[]
    for s, t in out:
        if mg and s-mg[-1][1] < gp: mg[-1] = (mg[-1][0], t)
        else: mg.append((s, t))
    return [(int(a), int(b)) for a, b in mg if b-a >= ml]


def read_slice(path, dtype, a, b):
    mm = np.memmap(path, dtype=dtype, mode='r')
    seg = np.asarray(mm[2*max(0,a):2*b], np.float32); del mm
    return seg.view(np.complex64)


def estimate_band(x, fs, nfft=2048, frac=0.45):
    if x.size < nfft*2:
        nfft = max(256, 1 << int(np.log2(max(256, x.size//2))))
    w = np.hanning(nfft).astype(np.float32); acc = np.zeros(nfft); n = 0
    for i in range(0, x.size-nfft, nfft//2):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i:i+nfft]*w)))**2; n += 1
    if n == 0: return 0.0, fs
    psd = 10*np.log10(acc/n+1e-30)
    f0, pk = np.percentile(psd, 20), np.percentile(psd, 95)
    if pk-f0 < 3: return 0.0, fs
    m = np.r_[psd > f0+frac*(pk-f0)]*1; m = np.r_[m, m]
    best = (0, 0, 0); run = 0
    for i, v in enumerate(m):
        run = run+1 if v else 0
        if run > best[0]: best = (run, i-run+1, i)
    L, a, b = best
    if L == 0 or L >= nfft: return 0.0, fs
    return float((((a+b)/2.) % nfft - nfft/2)*fs/nfft), float(L*fs/nfft)


def shift_dc(x, fs, f0):
    if not f0: return x
    n = np.arange(x.size, dtype=np.float64)
    return (x*np.exp(-2j*np.pi*f0*n/fs)).astype(np.complex64)


def refine_start(x, coarse, fs, look=4096):
    """Sample-resolution rising edge near a coarse burst start."""
    a = max(0, coarse-look); b = min(x.size, coarse+look)
    seg = np.abs(x[a:b])**2
    if seg.size < 32: return coarse
    k = max(8, seg.size//64)
    sm = np.convolve(seg, np.ones(k)/k, 'same')
    floor = np.percentile(sm, 10); pk = np.percentile(sm, 90)
    thr = floor + 0.5*(pk-floor)
    idx = np.flatnonzero(sm > thr)
    return a+int(idx[0]) if idx.size else coarse


# ---------------------------------------------------------------- search ----
def limit(x):
    """
    Hard-limit to unit modulus, keeping only phase.

    Bursts share an ENVELOPE - a rise, a body, a fall, and (after padding)
    a run of zeros.  Correlating raw samples lets that common shape produce a
    large peak even when no sequence is shared: a control of random bursts
    with no preamble scores over 500 this way.  Discarding amplitude leaves
    only phase structure, which a shared sequence has and an envelope does
    not.
    """
    return (x/(np.abs(x)+1e-20)).astype(np.complex64)


def xcorr_peak(a, b):
    """Normalised cross-correlation peak and its lag."""
    n = 1 << int(np.ceil(np.log2(a.size+b.size)))
    A = np.fft.fft(a, n); B = np.fft.fft(b, n)
    c = np.fft.ifft(A*np.conj(B))
    m = np.abs(c)
    k = int(np.argmax(m))
    denom = np.median(m)+1e-30
    lag = k if k < n//2 else k-n
    return float(m[k]/denom), int(lag)


def search(wins, nref=6, use_limiter=True):
    """Correlate every window against several references; report peak stats."""
    if use_limiter:
        wins = [limit(w) for w in wins]
    out = []
    refs = wins[:nref]
    for i, w in enumerate(wins):
        best = (0.0, 0)
        for j, r in enumerate(refs):
            if i == j: continue
            p, lag = xcorr_peak(w, r)
            if p > best[0]: best = (p, lag)
        out.append(best)
    return out


def build_template(wins, lags, keep):
    """Align on the measured lags and average, removing per-burst phase."""
    L = wins[0].size
    acc = np.zeros(L, complex); n = 0
    ref = wins[0]
    for w, lg, k in zip(wins, lags, keep):
        if not k: continue
        s = np.roll(w, -lg)
        ph = np.vdot(ref, s)
        if abs(ph) < 1e-20: continue
        acc += s*np.conj(ph/abs(ph)); n += 1
    return (acc/max(n, 1)), n


# ------------------------------------------------------------- self-test ----
def selftest():
    print("SELF-TEST - time-domain preamble at each burst start\n")
    rng = np.random.default_rng(0)
    fs = 100e6
    PRE = 2000                      # 20 us preamble
    # a CAZAC-like chirp: no internal repetition, so Schmidl-Cox would miss it
    n = np.arange(PRE)
    pre = np.exp(1j*np.pi*n*n/PRE).astype(np.complex64)

    def make(nb, snr, with_pre):
        out = []
        for _ in range(nb):
            data = (rng.normal(size=12000)+1j*rng.normal(size=12000)).astype(np.complex64)
            data = np.convolve(data, np.ones(9)/9, 'same').astype(np.complex64)
            s = np.r_[pre, data] if with_pre else data
            h = np.zeros(24, complex); h[0]=1
            h[7] = .4*np.exp(1j*rng.uniform(0, 6.3))
            s = np.convolve(s, h)[:s.size].astype(np.complex64)
            s = s*np.exp(2j*np.pi*rng.uniform(-1.5e3, 1.5e3)*np.arange(s.size)/fs)
            p = np.mean(np.abs(s)**2)
            s = s+np.sqrt(p/(2*10**(snr/10)))*(rng.normal(size=s.size)+1j*rng.normal(size=s.size))
            jit = rng.integers(-40, 40)
            out.append(np.roll(s, jit)[:6000].astype(np.complex64))
        return out

    ok = True
    for snr, wp, lab in [(20, True, 'preamble present, 20 dB'),
                         (5, True, 'preamble present,  5 dB'),
                         (20, False, 'NO preamble (control)')]:
        W = make(80, snr, wp)
        res = search(W)
        pk = np.array([r[0] for r in res])
        det = float(np.median(pk))
        good = det > 25 if wp else det < 25
        ok &= good
        print(f"  {lab:26s} median cross-burst peak {det:7.1f}   "
              f"{'DETECTED' if det>25 else 'nothing':10s} {'OK' if good else 'FAIL'}")
        if wp and det > 25:
            keep = pk > 25
            tpl, nn = build_template(W, [r[1] for r in res], keep)
            # the preamble sits at an unknown offset in the window, so
            # compare at the best lag rather than at index 0
            t = tpl/(np.abs(tpl)+1e-30)
            n2 = 1 << int(np.ceil(np.log2(t.size+PRE)))
            cc = np.abs(np.fft.ifft(np.fft.fft(t, n2) *
                                    np.conj(np.fft.fft(pre/np.abs(pre), n2))))
            c = float(cc.max()/PRE)
            print(f"      template from {nn} bursts matches the true preamble: {c:.3f}")
    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32','i16','i8','f64'])
    ap.add_argument('--win-us', type=float, default=80.0,
                    help='window from burst start to correlate (default 80 us)')
    ap.add_argument('--pre-us', type=float, default=10.0,
                    help='how much to include BEFORE the detected start '
                         '(start alignment only)')
    ap.add_argument('--align', choices=['start','end','whole'], default='start',
                    help="where to take the window.  'start': from the burst "
                         "onset - finds a preamble.  'end': the last win-us of "
                         "the burst - finds a POSTAMBLE, which start-alignment "
                         "smears whenever bursts vary in length.  'whole': "
                         "correlate entire bursts, so a sequence anywhere is "
                         "found and the peak lag says where.")
    ap.add_argument('--select-f', nargs=2, type=float, default=None)
    ap.add_argument('--select-bw', nargs=2, type=float, default=None)
    ap.add_argument('--dur-us', nargs=2, type=float, default=None,
                    metavar=('LO','HI'),
                    help='only bursts whose duration (us) is in [LO,HI]. With '
                         "--align whole this matters: the window is truncated "
                         'to the SHORTEST burst, so a wide length spread throws '
                         'away most of every long burst. Selecting a narrow '
                         'duration band lets whole bursts be compared intact.')
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=100.0)
    ap.add_argument('--merge-us', type=float, default=50.0)
    ap.add_argument('--max-bursts', type=int, default=300)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--no-limiter', action='store_true',
                    help='correlate raw samples instead of phase only. The '
                         'limiter is on by default because the shared burst '
                         'envelope otherwise produces false detections.')
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    if not a.path: ap.error('need a path, or --selftest')

    files = natural_files(a.path)
    if a.max_files: files = files[:a.max_files]
    dt = {'f32':np.float32,'i16':np.int16,'i8':np.int8,'f64':np.float64}[a.fmt]
    W = int(a.win_us*1e-6*a.fs); P = int(a.pre_us*1e-6*a.fs)
    print(f"{len(files)} file(s)   window {a.win_us:g} us = {W} samples "
          f"({a.pre_us:g} us before the start)\n")

    wins = []
    for path in files:
        blk = 1024
        bp, ns = block_power(path, dt, blk)
        for (s0, s1) in bursts_from_blocks(bp, blk, a.fs, a.on_db, a.min_us, a.merge_us):
            if len(wins) >= a.max_bursts: break
            seg = read_slice(path, dt, max(0, s0-2*blk), min(ns, s1))
            # size requirement depends on alignment: 'whole' zero-pads so
            # any length works, 'end' needs W samples, only 'start' needs the
            # full window plus the pre-roll.  A single strict test silently
            # biased the burst population toward long ones.
            need = (W+P+16) if a.align == 'start' else (W if a.align == 'end' else 256)
            if seg.size < need: continue
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off/1e6, bw/1e6
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]): continue
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]): continue
            dur_us = (s1-s0)/a.fs*1e6
            if a.dur_us and not (a.dur_us[0] <= dur_us <= a.dur_us[1]): continue
            seg = shift_dc(seg, a.fs, f_off)
            if a.align == 'start':
                st = refine_start(seg, 2*blk, a.fs)
                lo = max(0, st-P)
                if lo+W > seg.size: continue
                w = seg[lo:lo+W].astype(np.complex64)
            elif a.align == 'end':
                if seg.size < W: continue
                w = seg[seg.size-W:].astype(np.complex64)
            else:                                   # 'whole': NO padding
                # Zero-padding is fatal here.  Every padded window shares the
                # same run of zeros, and that common region correlates: a
                # control of random bursts with no shared sequence scored over
                # 500.  The limiter does not help, because zeros survive it.
                # So keep the real samples only and truncate to a common
                # length afterwards.
                w = seg[:min(W, seg.size)].astype(np.complex64)
            w = w/(np.sqrt(np.mean(np.abs(w)**2))+1e-20)
            wins.append(w)
        print(f"{os.path.basename(path)}: {len(wins)} window(s) so far")

    if len(wins) < 12:
        print("\nnot enough bursts"); return 1
    if a.align == 'whole':
        L = min(w.size for w in wins)
        lens = np.array([w.size for w in wins])/a.fs*1e6
        print(f"\n  burst lengths kept: {lens.min():.0f} to {lens.max():.0f} us "
              f"(median {np.median(lens):.0f})")
        if lens.max() > 1.5*lens.min():
            print("    spread is wide - truncation discards most of the long")
            print("    bursts.  Use --dur-us to compare similar lengths intact.")
        if L < 0.3*W:
            print(f"\n  note: truncating to the shortest burst, {L/a.fs*1e6:.0f} us"
                  f"  (window asked for {a.win_us:g} us)")
        wins = [w[:L] for w in wins]
        W = L

    res = search(wins, use_limiter=not a.no_limiter)
    pk = np.array([r[0] for r in res]); lags = [r[1] for r in res]
    print(f"\n{'='*66}\n  CROSS-BURST TIME-DOMAIN CORRELATION  ({len(wins)} bursts)\n{'='*66}")
    print(f"  median peak/median ratio : {np.median(pk):8.1f}")
    print(f"  90th percentile          : {np.percentile(pk,90):8.1f}")
    print(f"  fraction above 25        : {100*np.mean(pk>25):8.1f}%")
    print("\n  A shared preamble makes bursts correlate with each other.")
    print("  Note every burst also shares a RISING EDGE, which alone gives a")
    print("  ratio near 8 with no preamble at all - so the threshold is 25.")
    print("  A real preamble gives tens to hundreds.")

    if np.median(pk) > 25:
        keep = pk > 25
        tpl, nn = build_template(wins, lags, keep)
        e = np.abs(tpl)**2
        # smooth, then locate where the energy actually concentrates: a real
        # sequence occupies a limited stretch, not the whole window
        k = max(16, e.size//200)
        es = np.convolve(e, np.ones(k)/k, 'same')
        es = es/es.max()
        span = np.flatnonzero(es > 0.5)
        cum = np.cumsum(e)/e.sum()
        q10 = int(np.searchsorted(cum, 0.10)); q90 = int(np.searchsorted(cum, 0.90))
        print(f"\n  SHARED SEQUENCE DETECTED - template from {nn} bursts")
        if span.size:
            print(f"    strongest region : samples {span[0]}-{span[-1]}"
                  f"  ({span[0]/a.fs*1e6:.1f} to {span[-1]/a.fs*1e6:.1f} us"
                  f" into the window)")
        print(f"    80% of energy    : {q10/a.fs*1e6:.1f} to {q90/a.fs*1e6:.1f} us"
              f"  (span {(q90-q10)/a.fs*1e6:.1f} us)")
        if (q90-q10) > 0.8*W:
            print("    -> energy fills the whole window: this is probably the")
            print("       burst envelope, not a localised sequence")
        ac = np.abs(np.fft.ifft(np.abs(np.fft.fft(tpl))**2)); ac/=ac[0]
        print(f"    autocorrelation sidelobe: "
              f"{20*np.log10(np.max(ac[8:-8])+1e-12):.1f} dB")
        if a.out:
            np.savez(a.out, template=tpl, peaks=pk)
            print(f"    template -> {a.out}")
    else:
        print("\n  No shared time-domain preamble found.")
        print("  Bursts do not begin with a common waveform - so acquisition")
        print("  must rely on something else, or the burst starts are not")
        print("  being located consistently (try a larger --pre-us).")
    return 0


if __name__ == '__main__':
    sys.exit(main())

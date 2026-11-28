#!/usr/bin/env python3
"""
ofdm_burst_scan.py
==================

Scan an IQ capture, find every burst, work out where each one sits in
frequency, recentre it, and blindly estimate its OFDM parameters.

Per burst it reports:
    start / duration
    centre-frequency offset and occupied bandwidth  (measured, not assumed)
    N_FFT, subcarrier spacing, N_cp, symbol period
    fractional CFO
    a confidence metric

Why per-burst recentring matters
--------------------------------
A wideband capture (RFUAV is 100 MSa/s) contains the whole band.  The
OcuSync video downlink sits on one wide channel, but the control uplink
HOPS - successive bursts land on different frequencies.  A single global
"is the channel centred?" answer does not exist for such a file.  So each
burst gets its own band estimate and its own frequency shift before the
cyclic-prefix search runs.

Filtering to the measured bandwidth also buys real SNR: a 9 MHz uplink
burst inside a 100 MHz capture gains about 10 dB once the rest of the
band is thrown away.

Method
------
Burst detection : energy envelope with hysteresis.
Band estimate   : Welch PSD, threshold midway between floor and plateau,
                  take the widest contiguous run (handles wraparound).
N_FFT search    : FFT autocorrelation over all lags at once.  Each cyclic
                  prefix contributes with the same phase exp(-j.2.pi.eps),
                  so they add coherently at N = N_FFT.  The peak in N is
                  only a few samples wide, so a strided sweep would miss it.
Refine          : windowed normalised metric, FIXED window across candidates
                  (scaling the window with N biases the search to small N).
CFO             : arg(R) = -2.pi.eps at the correlation peak.

USAGE
    python3 ofdm_burst_scan.py --selftest
    python3 ofdm_burst_scan.py capture.iq --fs 100e6
    python3 ofdm_burst_scan.py capture.iq --fs 100e6 --list      # bursts only
    python3 ofdm_burst_scan.py capture.iq --fs 100e6 --plot d.png
"""

import argparse
import sys
import numpy as np

# ---------------------------------------------------------------- I/O --------
def load_iq(path, fmt='f32', max_samples=None):
    dt = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8, 'f64': np.float64}[fmt]
    cnt = -1 if max_samples is None else 2 * max_samples
    raw = np.fromfile(path, dtype=dt, count=cnt)
    if raw.size % 2:
        raw = raw[:-1]
    if dt == np.float32:
        return raw.view(np.complex64)
    return (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32))


# ------------------------------------------------------- burst detection -----
def block_power(path, dtype, blk, chunk_blocks=4096):
    """
    Mean |x|^2 per block of `blk` samples, computed from a memory map in
    chunks.  A 1-second RFUAV file is 100M samples / 800 MB; convolving an
    envelope over that directly is O(N.M) and will appear to hang, and
    loading it whole wastes memory when only the bursts are needed.
    """
    mm = np.memmap(path, dtype=dtype, mode='r')
    n_samp = mm.size // 2
    step = blk * chunk_blocks
    out = []
    for a in range(0, n_samp - blk + 1, step):
        b = min(a + step, n_samp)
        nb = (b - a) // blk
        if nb == 0:
            break
        seg = np.asarray(mm[2 * a: 2 * (a + nb * blk)], dtype=np.float32)
        c = seg.view(np.complex64)
        p = c.real.astype(np.float32) ** 2 + c.imag.astype(np.float32) ** 2
        out.append(p.reshape(-1, blk).mean(axis=1))
    del mm
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), n_samp


def bursts_from_blocks(bp, blk, fs, on_db=8.0, off_db=5.0,
                       min_us=20.0, merge_us=10.0):
    """Hysteresis threshold on the block-power trace -> sample index ranges."""
    if bp.size == 0:
        return []
    floor = np.percentile(bp, 10)
    hi = floor * 10 ** (on_db / 10)
    lo = floor * 10 ** (off_db / 10)
    on, start, out = False, 0, []
    for i, v in enumerate(bp):
        if not on and v > hi:
            on, start = True, i
        elif on and v < lo:
            on = False
            out.append((start * blk, i * blk))
    if on:
        out.append((start * blk, bp.size * blk))

    min_len = int(min_us * 1e-6 * fs)
    gap = int(merge_us * 1e-6 * fs)
    merged = []
    for s0, s1 in out:
        if merged and s0 - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], s1)
        else:
            merged.append((s0, s1))
    return [(int(a), int(b)) for a, b in merged if (b - a) >= min_len]


def find_bursts(x, fs, win=1024, on_db=8.0, off_db=5.0,
                min_us=20.0, merge_us=10.0):
    """In-memory version (used by the self-test)."""
    n = (x.size // win) * win
    p = (np.abs(x[:n]).astype(np.float32) ** 2).reshape(-1, win).mean(axis=1)
    return bursts_from_blocks(p, win, fs, on_db, off_db, min_us, merge_us)


def read_slice(path, dtype, a, b):
    """Read samples [a,b) from a memory-mapped IQ file as complex64."""
    mm = np.memmap(path, dtype=dtype, mode='r')
    seg = np.asarray(mm[2 * a: 2 * b], dtype=np.float32)
    del mm
    return seg.view(np.complex64)


# --------------------------------------------------------- band estimate -----
def estimate_band(x, fs, nfft=2048, frac=0.45):
    """
    Measure centre offset and occupied bandwidth from a Welch PSD.

    Threshold is placed a fraction of the way from the noise floor up to the
    in-band plateau, then the widest contiguous run above it is taken.  The
    mask is doubled so a block straddling +/- fs/2 is still found as one run.
    Returns (f_centre_Hz, bw_Hz, psd_db).
    """
    if x.size < nfft * 2:
        nfft = max(256, 1 << int(np.log2(max(256, x.size // 2))))
    w = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft)
    n = 0
    for i in range(0, x.size - nfft, nfft // 2):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i:i + nfft] * w)))**2
        n += 1
    if n == 0:
        return 0.0, fs, None
    psd = 10 * np.log10(acc / n + 1e-30)

    floor = np.percentile(psd, 20)
    plateau = np.percentile(psd, 95)
    if plateau - floor < 3.0:                       # nothing stands out
        return 0.0, fs, psd
    thr = floor + frac * (plateau - floor)

    m = np.r_[psd > thr, psd > thr]                 # doubled for wraparound
    best = (0, 0, 0)
    run = 0
    for i, v in enumerate(m):
        run = run + 1 if v else 0
        if run > best[0]:
            best = (run, i - run + 1, i)
    length, a, b = best
    if length == 0 or length >= nfft:
        return 0.0, fs, psd
    centre_bin = ((a + b) / 2.0) % nfft
    f_centre = (centre_bin - nfft / 2) * fs / nfft
    bw = length * fs / nfft
    return float(f_centre), float(bw), psd


# ------------------------------------------------- shift / filter / decim ----
def lowpass(x, cutoff_norm, ntaps=127):
    """
    Low-pass by FFT convolution, skipped when it would do nothing.

    Two traps here.  If the cutoff is near Nyquist the filter passes almost
    everything, so it costs time and buys no SNR - that happens whenever the
    signal is wide enough that no decimation is possible.  And np.convolve is
    a direct O(N.M) convolution: at 100 MSa/s with no decimation, a few
    thousand bursts of 100k+ samples each takes tens of billions of
    operations and looks like a hang.
    """
    if cutoff_norm >= 0.40:
        return x.astype(np.complex64)
    t = np.arange(ntaps) - (ntaps - 1) / 2
    h = np.sinc(2 * cutoff_norm * t) * np.hamming(ntaps)
    h = (h / h.sum()).astype(np.float32)
    # direct convolution is FASTER than an FFT for a filter this short -
    # measured 20 ms vs 50 ms on 400k samples - so keep np.convolve.
    return np.convolve(x, h, mode='same').astype(np.complex64)


def recentre(x, fs, f_centre, bw, oversample=1.6, max_decim=16, min_bw=0.0):
    """Shift f_centre to DC, low-pass to oversample*bw, decimate if it fits."""
    if f_centre:
        n = np.arange(x.size, dtype=np.float64)
        x = (x * np.exp(-2j * np.pi * f_centre * n / fs)).astype(np.complex64)
    bw = max(bw, min_bw)                 # guard against an under-estimate
    keep = min(fs, oversample * bw)
    x = lowpass(x, (keep / 2) / fs)
    D = 1
    while D * 2 <= max_decim and fs / (D * 2) > oversample * bw:
        D *= 2
    if D > 1:
        x = x[::D]
    return x, fs / D, D


# ------------------------------------------------------------ estimator ------
def moving_sum(v, w):
    c = np.cumsum(np.insert(v, 0, 0.0, axis=0), axis=0)
    return c[w:] - c[:-w]


def cp_metric(r, N, W):
    """
    Normalised CP correlation, M = |R| / energy, bounded to [0, 1].

    The energy denominator MUST be floored.  If a detected burst contains a
    silent stretch (two bursts merged across a gap), the local energy there
    falls to ~0 and an unfloored ratio explodes - producing 'confidence'
    values of 1e16 and dragging argmax onto a meaningless position.
    """
    if r.size <= N + W + 2:
        return None, None
    p = r[:-N] * np.conj(r[N:])
    R = moving_sum(p, W)
    e = moving_sum(np.abs(r[:-N])**2 + np.abs(r[N:])**2, W) / 2.0
    floor = 0.05 * np.median(e) + 1e-20        # 5% of typical burst energy
    M = np.abs(R) / np.maximum(e, floor)
    return R, np.clip(M, 0.0, 1.0)


# Analysing an arbitrarily long burst is pointless and dangerous: the
# autocorrelation FFT is sized to the next power of two above 2L, so a burst
# of 50M samples demands a 134M-point complex FFT and several GB.  The burst
# detector CAN produce such bursts when a near-continuous transmitter merges
# across gaps.  A few hundred symbols is far more than the estimator needs.
MAX_ANALYSE = 4_000_000


def autocorr_scan(r, n_min, n_max, ntop=1):
    if r.size > MAX_ANALYSE:
        r = r[:MAX_ANALYSE]
    L = r.size
    nfft = 1 << int(np.ceil(np.log2(2 * L)))
    A = np.fft.ifft(np.abs(np.fft.fft(r, nfft))**2)
    mag = np.abs(A[:min(n_max + 1, A.size)])
    if mag.size <= n_min + 1:
        return None, mag, 0.0
    band = mag[n_min:]
    N = int(n_min + np.argmax(band))
    med = np.median(band) + 1e-20
    snr = float(band.max() / med)
    if ntop > 1:
        # separated local maxima, so harmonics show up as distinct candidates
        b = band.copy(); tops = []
        for _ in range(ntop):
            k = int(np.argmax(b))
            tops.append((n_min + k, float(b[k] / med)))
            lo, hi = max(0, k - max(8, (n_min + k) // 20)), k + max(8, (n_min + k) // 20)
            b[lo:hi] = 0
        return N, mag, snr, tops
    return N, mag, snr


def top_candidates(r, n_min, n_max, fs_d, ntop=5):
    """Diagnostic: the strongest autocorrelation lags and their spacings."""
    out = autocorr_scan(r, n_min, n_max, ntop=ntop)
    if out[0] is None:
        return []
    return [(n, fs_d / n / 1e3, sc) for n, sc in out[3]]


def analyse(r, n_min, n_max, W=48, expect_N=None, tol=0.25):
    if r.size > MAX_ANALYSE:
        r = r[:MAX_ANALYSE]
    """
    expect_N: if given, restrict the lag search to expect_N*(1+/-tol).
    Short bursts (< ~10 OFDM symbols) do not contain enough cyclic prefixes
    for a blind search to be reliable - the autocorrelation locks onto
    spurious lags while the confidence metric stays high.  Once the long
    bursts have established the numerology, constraining the search fixes
    the short ones.
    """
    if expect_N:
        # expectation OVERRIDES the fraction-derived window - it must not be
        # intersected with it, or an expectation outside that window is
        # silently unreachable and the search returns the nearest edge.
        n_min = max(16, int(expect_N * (1 - tol)))
        n_max = int(expect_N * (1 + tol))
        if n_max <= n_min + 4:
            return None
    N0, mag, acsnr = autocorr_scan(r, n_min, n_max)
    if N0 is None:
        return None
    best = (0.0, N0)
    for N in range(max(n_min, N0 - 6), min(n_max, N0 + 6) + 1):
        _, M = cp_metric(r, N, W)
        if M is not None and M.max() > best[0]:
            best = (float(M.max()), N)
    peak, N = best
    R, M = cp_metric(r, N, W)
    if M is None:
        return None
    d0 = int(np.argmax(M))
    half = M[d0] / 2
    l = d0
    while l > 0 and M[l] > half:
        l -= 1
    h = d0
    while h < M.size - 1 and M[h] > half:
        h += 1

    # symbol period: autocorrelate the metric itself.  The CP peaks recur
    # every (N + N_cp) samples, so the metric is periodic; picking peaks
    # greedily instead tends to latch onto the shoulders of a single peak.
    Mz = (M - M.mean()).astype(np.float64)
    nf = 1 << int(np.ceil(np.log2(2 * Mz.size)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(Mz, nf))**2)[:Mz.size]
    lo_lag, hi_lag = int(N * 0.6), min(int(N * 2.5), ac.size - 1)
    period = None
    if hi_lag > lo_lag + 4:
        period = float(lo_lag + np.argmax(ac[lo_lag:hi_lag]))

    # peak positions (for plotting / timing only)
    m = M.copy()
    guard = max(2 * (h - l), N // 3)
    peaks = [d0]
    for _ in range(60):
        a = max(0, peaks[-1] - guard)
        m[a:peaks[-1] + guard] = 0
        nx = int(np.argmax(m))
        if m[nx] < 0.55 * M[d0]:
            break
        peaks.append(nx)
    peaks = np.sort(np.array(peaks))

    nsym = r.size / (period if period else (N + (h - l)))
    return dict(N=N, metric=peak, ac_snr=acsnr, d0=d0, fwhm=int(h - l),
                nsym=float(nsym), reliable=bool(nsym >= 10),
                eps=float(-np.angle(R[d0]) / (2 * np.pi)), period=period,
                M=M, peaks=peaks)


# --------------------------------------------------------------- report ------
HDR = ("  # |  start   dur   | f_off    BW   | dec | N_FFT@fs  spacing | N_cp@fs "
       "period | CFO      | conf")
SEP = "  " + "-" * 92


def row(i, s0, fs0, dur_us, f_off, bw, D, res, fs_d):
    if res is None:
        return f"  {i:2d} | {s0/fs0*1e3:7.2f}ms {dur_us:6.0f}us | " \
               f"{f_off/1e6:+7.2f} {bw/1e6:5.1f}M |  -  |   (no OFDM detected)"
    df = fs_d / res['N']
    per = f"{res['period']*D:6.0f}" if res['period'] else "     -"
    return (f"  {i:2d} | {s0/fs0*1e3:7.2f}ms {dur_us:6.0f}us | "
            f"{f_off/1e6:+7.2f} {bw/1e6:5.1f}M | {D:3d} | "
            f"{res['N']*D:8d} {df/1e3:7.2f}k | {res['fwhm']*D:7d} {per} | "
            f"{res['eps']*df/1e3:+7.2f}k | {res['metric']:.2f}"
            f"{'' if res.get('reliable') else '  short!'}")


# ------------------------------------------------------------- selftest ------
def selftest():
    print("SELF-TEST - hopping bursts at 100 MSa/s, offsets hidden from the tool\n")
    rng = np.random.default_rng(4)
    fs = 100e6
    N, NCP, OCC = 6667, 469, 600          # ~9 MHz uplink-like burst
    occ = np.r_[np.arange(-OCC // 2, 0), np.arange(1, OCC // 2 + 1)]
    truth = [-31e6, +12e6, -4e6, +27e6]
    rec = [np.zeros(40000, np.complex64)]
    marks = []
    for f0 in truth:
        sym = []
        for _ in range(14):
            X = np.zeros(N, complex)
            X[occ] = (rng.choice([1, -1], OCC) + 1j * rng.choice([1, -1], OCC)) / np.sqrt(2)
            xx = np.fft.ifft(X) * np.sqrt(N)
            sym.append(np.r_[xx[-NCP:], xx])
        b = np.concatenate(sym)
        n = np.arange(b.size)
        b = b * np.exp(2j * np.pi * f0 * n / fs)
        marks.append(f0)
        rec.append(b.astype(np.complex64))
        rec.append(np.zeros(40000, np.complex64))
    sig = np.concatenate(rec)
    p = np.mean(np.abs(sig)**2)
    sig = sig + np.sqrt(p / (2 * 10**(12 / 10))) * (
        rng.normal(size=sig.size) + 1j * rng.normal(size=sig.size))
    sig = sig.astype(np.complex64)

    bursts = find_bursts(sig, fs)
    print(f"  bursts found: {len(bursts)}  (expected {len(truth)})")
    print(HDR); print(SEP)
    ok = len(bursts) == len(truth)
    for i, (s0, s1) in enumerate(bursts):
        seg = sig[s0:s1]
        f_off, bw, _ = estimate_band(seg, fs)
        seg2, fsd, D = recentre(seg, fs, f_off, bw)
        nmid = fsd / 15000.0
        res = analyse(seg2, max(64, int(nmid * 0.4)), int(nmid * 2.2))
        print(row(i, s0, fs, (s1 - s0) / fs * 1e6, f_off, bw, D, res, fsd))
        if res:
            spacing = fsd / res['N']
            ok &= abs(spacing - 15000) / 15000 < 0.05
            ok &= abs(f_off - truth[i]) < 2e6
        else:
            ok = False
    print(SEP)
    print(f"  true offsets: {', '.join(f'{f/1e6:+.1f}' for f in truth)} MHz")
    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------- file handling ---
import os, re, glob


def natural_files(path, pattern='*.iq'):
    """Directory -> naturally sorted IQ file list.  pack2_0-1s, pack2_1-2s, ..."""
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, pattern)))

    def key(f):
        m = re.search(r'_(\d+)-(\d+)s', os.path.basename(f))
        return (int(m.group(1)) if m else 0, os.path.basename(f))
    return sorted(files, key=key)


def show_metadata(d):
    """Print anything useful from a sidecar .xml if present."""
    for f in glob.glob(os.path.join(d, '*.xml')):
        try:
            txt = open(f, encoding='utf-8', errors='replace').read()
        except OSError:
            continue
        print(f"  metadata: {os.path.basename(f)}")
        for tag in ('center_freq', 'centerFrequency', 'sample_rate', 'sampleRate',
                    'gain', 'bandwidth', 'datatype', 'frequency', 'rate'):
            for m in re.finditer(rf'{tag}[^>]*>([^<]+)<|{tag}\s*=\s*"([^"]+)"',
                                 txt, re.I):
                v = m.group(1) or m.group(2)
                print(f"      {tag} = {v.strip()}")
                break
        return


def scan_file(path, fmt, fs, args, t0_s, findex, rows):
    """Analyse one file; append result rows.  t0_s is its global start time."""
    dtype = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8,
             'f64': np.float64}[fmt]
    blk = 1024
    bp, n_samp = block_power(path, dtype, blk)
    bursts = bursts_from_blocks(bp, blk, fs, args.on_db, args.on_db - 3,
                                args.min_us, args.merge_us)
    print(f"\n{os.path.basename(path)}  "
          f"{n_samp:,} samples = {n_samp/fs*1e3:.0f} ms   "
          f"{len(bursts)} burst(s)")
    if not bursts:
        return

    # Selection must happen BEFORE the --max-bursts cap.  Capping first means
    # a frequency filter can only ever see the earliest bursts in the file,
    # and a population that appears later is silently invisible.
    filtering = bool(args.select_f or args.exclude_f or args.select_bw)
    if filtering:
        kept = []
        for (s0, s1) in bursts:
            seg = read_slice(path, dtype, s0, s1)
            f_off, bw, _ = estimate_band(seg, fs)
            fm, bm = f_off / 1e6, bw / 1e6
            if args.select_f and not (args.select_f[0] <= fm <= args.select_f[1]):
                continue
            if args.exclude_f and (args.exclude_f[0] <= fm <= args.exclude_f[1]):
                continue
            if args.select_bw and not (args.select_bw[0] <= bm <= args.select_bw[1]):
                continue
            kept.append((s0, s1, f_off, bw))
        print(f"  {len(kept)} of {len(bursts)} pass the selection filter")
        _lg = [(t-s0)/fs*1e6 for (s0, t, _f, _b) in kept]
        if _lg and max(_lg) > 20000:
            print(f"    warning: longest burst is {max(_lg)/1000:.1f} ms - bursts are"
                  f" merging.\n    Lower --merge-us; analysis is capped at"
                  f" {MAX_ANALYSE/fs*1e3:.0f} ms per burst.")
        sel = kept[:args.max_bursts]
    else:
        sel = [(s0, s1, None, None) for (s0, s1) in bursts[:args.max_bursts]]

    print(HDR); print(SEP)
    import time as _t
    _t0 = _t.time()
    for j, item in enumerate(sel):
        if j and j % 200 == 0:
            el = _t.time() - _t0
            print(f"    ... {j}/{len(sel)} bursts, {el:.0f}s elapsed, "
                  f"~{el/j*(len(sel)-j):.0f}s left", flush=True)
        s0, s1 = item[0], item[1]
        seg = read_slice(path, dtype, s0, s1)
        if item[2] is not None:
            f_off, bw = item[2], item[3]
        else:
            f_off, bw, _ = estimate_band(seg, fs)
        edge = (s0 < blk * 2) or (s1 > n_samp - blk * 2)
        if args.list:
            print(f"  {j:2d} | {(t0_s+s0/fs)*1e3:7.2f}ms {(s1-s0)/fs*1e6:6.0f}us | "
                  f"{f_off/1e6:+7.2f} {bw/1e6:5.1f}M |{'  (file edge)' if edge else ''}")
            rows.append(dict(file=findex, t=t0_s + s0 / fs,
                             dur=(s1 - s0) / fs, f=f_off, bw=bw, res=None, edge=edge))
            continue
        # flag bursts that are really several merged across a gap
        pw = np.abs(seg[:(seg.size//1024)*1024]).astype(np.float32)**2
        pw = pw.reshape(-1, 1024).mean(axis=1)
        gapped = bool(pw.size > 4 and np.percentile(pw, 10) < 0.02 * np.median(pw))
        seg2, fsd, D = recentre(seg, fs, f_off, bw,
                                oversample=args.bw_margin,
                                max_decim=args.max_decim,
                                min_bw=args.min_bw * 1e6)
        nm = fsd / 15000.0
        exp_N = (fsd / (args.expect_khz * 1e3)) if args.expect_khz else None
        if args.candidates:
            # Diagnostic mode deliberately uses a WIDE range, independent of
            # --nmin-frac/--nmax-frac and of --expect-khz.  The whole point is
            # to see competing peaks, so a narrow window defeats it: with the
            # 0.55-1.45 default the reachable span is only 10.3-27.3 kHz and a
            # 30 kHz (5G NR mu=1) signal cannot appear at all.
            # Span must reach far below the LTE/NR range: WiFi at 100 MSa/s
            # has N_FFT = 320 and a 400-sample symbol period, so a search that
            # starts at lag ~1700 sees a strong signal with no peak anywhere
            # and looks identical to "no structure".
            # 0.03-2.4 x N(15 kHz) spans roughly 6 kHz to 500 kHz.
            cands = top_candidates(seg2, max(32, int(nm * 0.03)),
                                   int(nm * 2.4), fsd,
                                   ntop=args.candidates)
            print(f"  {j:2d} | {(s1-s0)/fs*1e6:6.0f}us f={f_off/1e6:+7.2f} "
                  f"bw={bw/1e6:5.1f}M D={D}  candidates:")
            for n, sp, sc in cands:
                print(f"        lag {n*D:7d} @fs -> {sp:7.2f} kHz   score {sc:6.1f}")
            rows.append(dict(file=findex, t=t0_s + s0/fs, dur=(s1-s0)/fs,
                             f=f_off, bw=bw, D=D, fsd=fsd, res=None, edge=edge))
            continue
        W = 48 if exp_N is None else max(48, int(exp_N * 0.05))
        res = analyse(seg2, max(64, int(nm * args.nmin_frac)),
                      int(nm * args.nmax_frac),
                      W=W, expect_N=exp_N)
        print(row(j, s0 + t0_s * fs, fs, (s1 - s0) / fs * 1e6, f_off, bw, D, res, fsd)
              + ('  <edge>' if edge else '') + ('  <gapped>' if gapped else ''))
        rows.append(dict(file=findex, t=t0_s + s0 / fs, dur=(s1 - s0) / fs,
                         f=f_off, bw=bw, D=D, fsd=fsd, res=res, edge=edge))
    print(SEP)


def aggregate(rows, fs):
    """Cross-file summary: separate the parked channel from the hoppers."""
    print("\n" + "=" * 94)
    print("  AGGREGATE OVER ALL FILES")
    print("=" * 94)
    print(f"  bursts analysed: {len(rows)}")
    if not rows:
        return

    # --- frequency clustering: 0.5 MHz bins ---
    f = np.array([r['f'] for r in rows]) / 1e6
    bw = np.array([r['bw'] for r in rows]) / 1e6
    keys = np.round(f * 2) / 2
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    print("\n  centre frequencies seen (0.5 MHz bins):")
    print(f"    {'f_off':>8} {'count':>6} {'median BW':>10}")
    for u in uniq[order][:12]:
        m = keys == u
        print(f"    {u:+8.1f} {int(m.sum()):6d} {np.median(bw[m]):9.1f}M")

    top = uniq[order][0]
    parked = keys == top
    hoppers = ~parked
    print(f"\n  parked channel : {top:+.1f} MHz, {int(parked.sum())} burst(s), "
          f"median BW {np.median(bw[parked]):.1f} MHz")
    relsp = [r['fsd'] / r['res']['N'] for r in rows
             if r.get('res') and r['res'].get('reliable') and r['res']['metric'] > 0.4]
    sp_med = float(np.median(relsp)) if relsp else 15000.0
    nsc = np.median(bw[parked]) * 1e6 / sp_med
    note = ''
    if abs(sp_med - 15000) < 700:
        note = ' (LTE numerology; 1200 = 20 MHz, 600 = 10 MHz)'
    elif abs(sp_med - 30000) < 1400:
        note = ' (5G NR numerology mu=1; 612 = 20 MHz channel)'
    print(f"                   -> {nsc:.0f} subcarriers at the MEASURED "
          f"{sp_med/1e3:.2f} kHz{note}")
    if hoppers.sum() > 2:
        print(f"  hopping bursts : {int(hoppers.sum())}, spanning "
              f"{f[hoppers].min():+.1f} .. {f[hoppers].max():+.1f} MHz "
              f"(span {np.ptp(f[hoppers]):.1f} MHz)")
        d = np.array([r['dur'] for r in np.array(rows)[hoppers]]) * 1e6
        print(f"                   duration {np.median(d):.0f} us "
              f"(spread {d.min():.0f}-{d.max():.0f})")
        t = np.sort(np.array([r['t'] for r in np.array(rows)[hoppers]]))
        if t.size > 3:
            gaps = np.diff(t) * 1e3
            print(f"                   inter-burst gap: median {np.median(gaps):.2f} ms")

    # --- numerology across confident detections ---
    allres = [r for r in rows if r.get('res')]
    rel = [r for r in allres if r['res'].get('reliable')]
    short = [r for r in allres if not r['res'].get('reliable')]
    if short:
        print(f"\n  NOTE: {len(short)} burst(s) span fewer than ~10 OFDM symbols.")
        print(f"        A blind lag search is unreliable there (confidence stays")
        print(f"        high while the spacing is wrong). Re-run with")
        print(f"        --expect-khz {np.median([r['fsd']/r['res']['N'] for r in rel])/1e3:.2f}"
              if rel else "        --expect-khz 15")
        print(f"        to constrain the search and recover them.")
    good = [r for r in rel if r['res']['metric'] > 0.4]
    if good:
        sp = np.array([r['fsd'] / r['res']['N'] for r in good]) / 1e3
        Nf = np.array([r['res']['N'] * r['D'] for r in good])
        per = np.array([r['res']['period'] * r['D'] for r in good
                        if r['res']['period']])
        print(f"\n  confident OFDM detections: {len(good)} of {len(rows)}")
        print(f"    subcarrier spacing : median {np.median(sp):.2f} kHz  "
              f"(range {sp.min():.2f}-{sp.max():.2f})")
        if abs(np.median(sp) - 15.0) < 0.5:
            print("                         -> 15 kHz LTE numerology CONFIRMED by measurement")
        print(f"    N_FFT @ {fs/1e6:.0f} MSa/s   : median {np.median(Nf):.0f}")
        if per.size:
            ncp = np.median(per) - np.median(Nf)
            print(f"    symbol period      : median {np.median(per):.0f} samples")
            print(f"    -> N_cp            : {ncp:.0f} samples "
                  f"({ncp/fs*1e6:.2f} us)")
            print(f"       LTE short CP at this rate would be "
                  f"{72*fs/15.36e6:.0f}, long {80*fs/15.36e6:.0f}")
    else:
        print("\n  no confident OFDM detections")
    print("=" * 94)


# ----------------------------------------------------------------- main ------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?', help='IQ file OR directory of IQ files')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32', 'i16', 'i8', 'f64'])
    ap.add_argument('--pattern', default='*.iq')
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=20.0)
    ap.add_argument('--merge-us', type=float, default=10.0)
    ap.add_argument('--max-bursts', type=int, default=60,
                    help='per file')
    ap.add_argument('--max-files', type=int, default=0, help='0 = all')
    ap.add_argument('--nmin-frac', type=float, default=0.55,
                    help='lower search bound as a fraction of the N implied by '
                         '15 kHz (default 0.55)')
    ap.add_argument('--nmax-frac', type=float, default=1.45,
                    help='upper search bound (default 1.45). The old 2.2 let '
                         'the autocorrelation lock onto 2x the SYMBOL PERIOD '
                         'instead of the CP lag.')
    ap.add_argument('--bw-margin', type=float, default=1.6,
                    help='low-pass at this multiple of the MEASURED bandwidth. '
                         'Raise to 2.5-3 if bursts look under-estimated: '
                         'clipping the band edges destroys the CP redundancy '
                         'the estimator relies on.')
    ap.add_argument('--max-decim', type=int, default=16,
                    help='cap the decimation factor (default 16)')
    ap.add_argument('--min-bw', type=float, default=0.0,
                    help='floor the assumed bandwidth, MHz (e.g. 9 if you '
                         'believe the bursts are 600-subcarrier)')
    ap.add_argument('--expect-khz', type=float, default=None,
                    help='constrain the lag search to this subcarrier spacing '
                         '(kHz). Use after a first pass has established it - '
                         'fixes short bursts that a blind search gets wrong.')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--plot', default=None)
    ap.add_argument('--csv', default=None,
                    help='write per-burst results to CSV (written before plotting)')
    ap.add_argument('--select-f', nargs=2, type=float, default=None,
                    metavar=('LO', 'HI'),
                    help='only analyse bursts whose centre offset (MHz) lies '
                         'in [LO, HI]')
    ap.add_argument('--exclude-f', nargs=2, type=float, default=None,
                    metavar=('LO', 'HI'),
                    help='skip bursts whose centre offset (MHz) lies in '
                         '[LO, HI] - e.g. to drop the parked channel and '
                         'study only the hoppers')
    ap.add_argument('--select-bw', nargs=2, type=float, default=None,
                    metavar=('LO', 'HI'),
                    help='only analyse bursts whose measured bandwidth (MHz) '
                         'lies in [LO, HI]')
    ap.add_argument('--candidates', type=int, default=0, metavar='N',
                    help='diagnostic: for each burst print the top N '
                         'autocorrelation lags and their implied spacings. '
                         'Use when the winner looks wrong - competing peaks '
                         '(e.g. 15 vs 30 kHz) become visible.')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.path:
        ap.error('need a file or directory, or --selftest')

    files = natural_files(a.path, a.pattern)
    if not files:
        print(f"no files matching {a.pattern} in {a.path}")
        return 1
    if a.max_files:
        files = files[:a.max_files]

    print(f"{len(files)} file(s) to analyse @ {a.fs/1e6:g} MSa/s")
    for f in files:
        print(f"    {os.path.basename(f)}  "
              f"{os.path.getsize(f)/1e6:.0f} MB")
    if os.path.isdir(a.path):
        show_metadata(a.path)

    dtype_sz = {'f32': 4, 'i16': 2, 'i8': 1, 'f64': 8}[a.fmt]
    rows = []
    t0 = 0.0
    for i, f in enumerate(files):
        nsamp = os.path.getsize(f) // (2 * dtype_sz)
        scan_file(f, a.fmt, a.fs, a, t0, i, rows)
        t0 += nsamp / a.fs

    aggregate(rows, a.fs)

    if a.csv and rows:
        import csv as _csv
        with open(a.csv, 'w', newline='') as fh:
            w = _csv.writer(fh)
            w.writerow(['file', 't_s', 'dur_us', 'f_off_MHz', 'bw_MHz', 'decim',
                        'N_FFT_at_fs', 'spacing_kHz', 'Ncp_fwhm', 'period',
                        'cfo_kHz', 'conf', 'reliable', 'file_edge'])
            for r in rows:
                res = r.get('res')
                if res:
                    df = r['fsd'] / res['N']
                    w.writerow([r['file'], f"{r['t']:.6f}", f"{r['dur']*1e6:.0f}",
                                f"{r['f']/1e6:.3f}", f"{r['bw']/1e6:.2f}", r['D'],
                                res['N']*r['D'], f"{df/1e3:.3f}", res['fwhm']*r['D'],
                                f"{res['period']*r['D']:.0f}" if res['period'] else '',
                                f"{res['eps']*df/1e3:.3f}", f"{res['metric']:.3f}",
                                int(bool(res.get('reliable'))), int(r['edge'])])
                else:
                    w.writerow([r['file'], f"{r['t']:.6f}", f"{r['dur']*1e6:.0f}",
                                f"{r['f']/1e6:.3f}", f"{r['bw']/1e6:.2f}",
                                '', '', '', '', '', '', '', '', int(r['edge'])])
        print(f"\n  results -> {a.csv}   ({len(rows)} rows)")

    if a.plot and rows:
      try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 5))
        for r in rows:
            conf = r.get('res') and r['res']['metric'] > 0.4
            ax.add_patch(plt.Rectangle((r['t'] * 1e3, (r['f'] - r['bw'] / 2) / 1e6),
                                       r['dur'] * 1e3, r['bw'] / 1e6,
                                       color='#1F6F63' if conf else '#c9a227',
                                       alpha=.7))
        ax.set_xlim(0, max(r['t'] + r['dur'] for r in rows) * 1e3)
        ax.set_ylim(-a.fs / 2 / 1e6, a.fs / 2 / 1e6)
        ax.set_xlabel('time (ms, across all files)')
        ax.set_ylabel('frequency offset (MHz)')
        ax.set_title('burst map  -  teal = confident OFDM, amber = detected only')
        ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(a.plot, dpi=150, facecolor='white')
        print(f"\n  burst map -> {a.plot}")
      except Exception as e:
        print(f"\n  (plot skipped: {type(e).__name__}: {e})")
        print("   analysis results above are unaffected.")
        print("   matplotlib/numpy version clash? try:  pip install --upgrade matplotlib")
    return 0


if __name__ == '__main__':
    sys.exit(main())

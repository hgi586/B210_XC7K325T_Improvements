#!/usr/bin/env python3
"""
ofdm_cp_search.py
=================

Blind OFDM parameter estimation by cyclic-prefix delay-and-correlate.

Recovers, with NO prior knowledge of the waveform:
    N_FFT       FFT size in samples  ->  subcarrier spacing = fs / N_FFT
    N_cp        cyclic prefix length
    timing      symbol boundary positions
    CFO         fractional carrier frequency offset (|eps| < 0.5 subcarriers)

Method (van de Beek, Sandell & Borjesson, 1997):

    R(d,N) = SUM_{n=d}^{d+W-1}  r[n] . conj(r[n+N])

The cyclic prefix is a verbatim copy of the symbol tail, so r[n] and r[n+N]
are the same transmitted value whenever n lies in a CP and N is the true FFT
size.  |R| then peaks; everywhere else the product is zero-mean noise.

With a carrier offset eps (in subcarrier units) the received signal carries
exp(j.2.pi.eps.n/N), and

    r[n].conj(r[n+N]) = |s[n]|^2 . exp(-j.2.pi.eps)

The n-dependence cancels exactly, so arg(R) = -2.pi.eps and the SAME
computation yields both timing (magnitude) and frequency (phase).


USAGE
-----
    # validate the whole chain on synthetic data first (do this!)
    python3 ofdm_cp_search.py --selftest

    # then run on a capture
    python3 ofdm_cp_search.py capture.iq --fs 100e6
    python3 ofdm_cp_search.py capture.iq --fs 100e6 --plot diag.png

    # if the channel is not centred, shift and filter to it first
    python3 ofdm_cp_search.py capture.iq --fs 100e6 --shift -12.5e6 --bw 40e6

RFUAV data is interleaved 32-bit float IQ, which is the default format.


NOTES ON 100 MSa/s CAPTURES
---------------------------
At fs = 100 MSa/s with 15 kHz subcarrier spacing the true FFT size is
100e6/15e3 = 6666.67 samples - NOT an integer.  This is fine here:

  * The estimator runs on raw time samples and never takes an FFT, so a
    non-integer N is only a sub-sample alignment error.  Correlating at
    lag 6667 misaligns by 0.33 samples; for a ~36 MHz signal in a 100 MHz
    window (2.8x oversampled) that costs about 2% of correlation amplitude.

  * The symbol PERIOD is also non-integer (6666.67 + N_cp), so peak
    positions drift by a fraction of a sample per symbol.  Detect each
    symbol's peak independently rather than assuming a fixed stride.

  * Report subcarrier spacing as fs/N_hat.  At N_hat = 6667 that is
    14999.25 Hz - within 50 ppm of 15 kHz, which is your confirmation.

The larger risks at 100 MSa/s are not arithmetic:
  * the capture contains the WHOLE band (WiFi, BT, the hopping uplink),
    so filter to the channel of interest first (--shift / --bw)
  * the signal is bursty, so gate on energy before correlating
Both are handled below.
"""

import argparse
import sys
import numpy as np


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load_iq(path, fmt='f32', max_samples=None):
    """Load interleaved IQ. RFUAV uses 32-bit float ('f32')."""
    dt = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8, 'f64': np.float64}[fmt]
    count = -1 if max_samples is None else 2 * max_samples
    raw = np.fromfile(path, dtype=dt, count=count)
    if raw.size % 2:
        raw = raw[:-1]
    x = raw.astype(np.float32).view(np.complex64) if dt == np.float32 \
        else (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    return x


# ----------------------------------------------------------------------------
# Channel selection: shift to baseband, low-pass, decimate
# ----------------------------------------------------------------------------
def select_channel(x, fs, shift_hz=0.0, bw_hz=None, decim=1):
    """Frequency-shift by -shift_hz, low-pass to bw_hz, decimate by decim."""
    if shift_hz:
        n = np.arange(x.size, dtype=np.float64)
        x = x * np.exp(-2j * np.pi * shift_hz * n / fs).astype(np.complex64)
    if bw_hz:
        # windowed-sinc low-pass, cutoff at bw/2
        cutoff = bw_hz / 2 / (fs / 2)                    # normalised to Nyquist
        ntaps = 201
        t = np.arange(ntaps) - (ntaps - 1) / 2
        h = np.sinc(cutoff * t) * np.hamming(ntaps)
        h = (h / h.sum()).astype(np.float32)
        x = np.convolve(x, h, mode='same').astype(np.complex64)
    if decim > 1:
        x = x[::decim]
        fs = fs / decim
    return x, fs


# ----------------------------------------------------------------------------
# Burst detection - correlating over silence just adds noise
# ----------------------------------------------------------------------------
def find_bursts(x, fs, win=2048, thresh_db=6.0, min_len=20000):
    """Return list of (start, stop) sample indices where energy exceeds the floor."""
    p = np.abs(x) ** 2
    k = np.ones(win) / win
    env = np.convolve(p, k, mode='same')
    floor = np.percentile(env, 20)
    mask = env > floor * 10 ** (thresh_db / 10)
    idx = np.flatnonzero(np.diff(mask.astype(np.int8)))
    edges = np.r_[0, idx + 1, mask.size]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if mask[a] and (b - a) >= min_len:
            out.append((int(a), int(b)))
    return out


# ----------------------------------------------------------------------------
# The estimator
# ----------------------------------------------------------------------------
def moving_sum(v, w):
    """Fast boxcar sum of length w (O(1) per output via cumulative sum)."""
    c = np.cumsum(np.insert(v, 0, 0.0, axis=0), axis=0)
    return c[w:] - c[:-w]


def cp_metric(r, N, W):
    """
    Normalised CP correlation.
      returns (R, M) where |R| is the raw correlation and
      M = |R| / energy  is scale-invariant in [0,1].
    """
    if r.size <= N + W + 2:
        return None, None
    p = r[:-N] * np.conj(r[N:])
    R = moving_sum(p, W)
    e = moving_sum(np.abs(r[:-N]) ** 2 + np.abs(r[N:]) ** 2, W) / 2.0
    M = np.abs(R) / (e + 1e-20)
    return R, M


def autocorr_scan(r, n_min, n_max):
    """
    Coarse search over ALL candidate lags at once, via FFT.

    A(N) = SUM_n r[n].conj(r[n+N])   is just the autocorrelation.  Every
    cyclic prefix in the record contributes a term with the SAME phase
    exp(-j.2.pi.eps), so they add coherently at N = N_FFT and incoherently
    everywhere else.  One FFT gives every lag, which matters because the
    peak in N is only a few samples wide - a strided coarse sweep would
    step straight over it.
    """
    L = r.size
    nfft = 1 << int(np.ceil(np.log2(2 * L)))
    F = np.fft.fft(r, nfft)
    A = np.fft.ifft(np.abs(F) ** 2)[:n_max + 1]
    mag = np.abs(A)
    band = mag[n_min:n_max + 1]
    N_hat = int(n_min + np.argmax(band))
    # significance: peak vs the median of the scanned band
    snr = float(band.max() / (np.median(band) + 1e-20))
    return N_hat, mag, snr


def search_nfft(r, n_min, n_max, W=48, verbose=True):
    """
    Coarse: FFT autocorrelation over every lag.
    Fine:   windowed normalised metric in a small neighbourhood.

    W is held FIXED across candidates.  (Scaling W with N biases the
    comparison badly: a shorter window averages less noise, so its maximum
    over position is larger by chance, and the search runs away to small N.)
    """
    N0, mag, snr = autocorr_scan(r, n_min, n_max)
    if verbose:
        print(f"  autocorrelation peak at lag {N0}  (peak/median = {snr:.1f})")

    lo, hi = max(n_min, N0 - 6), min(n_max, N0 + 6)
    fine = []
    for N in range(lo, hi + 1):
        _, M = cp_metric(r, N, W)
        fine.append((N, 0.0 if M is None else float(M.max())))
    N_hat = max(fine, key=lambda t: t[1])[0]
    coarse = [(n, float(mag[n])) for n in
              range(n_min, n_max + 1, max(1, (n_max - n_min) // 400))]
    return N_hat, coarse, fine


def characterise(r, N, W=48):
    """
    At a known N, extract N_cp (peak FWHM), timing and CFO.

    The moving sum of a length-N_cp correlated region by a length-W window is
    a trapezoid whose FWHM is max(N_cp, W).  So keep W < N_cp and the FWHM
    reads N_cp directly.
    """
    R, M = cp_metric(r, N, W)
    d0 = int(np.argmax(M))

    half = M[d0] / 2.0
    l = d0
    while l > 0 and M[l] > half:
        l -= 1
    h = d0
    while h < M.size - 1 and M[h] > half:
        h += 1
    fwhm = h - l

    eps = -np.angle(R[d0]) / (2 * np.pi)

    # locate further peaks to measure the symbol period
    period = None
    guard = max(8, fwhm // 2)
    m = M.copy()
    peaks = [d0]
    for _ in range(40):
        a = max(0, peaks[-1] - guard)
        m[a:peaks[-1] + guard] = 0
        nxt = int(np.argmax(m))
        if m[nxt] < 0.4 * M[d0]:
            break
        peaks.append(nxt)
    peaks = np.sort(np.array(peaks))
    if peaks.size >= 3:
        dif = np.diff(peaks)
        dif = dif[dif > N // 2]
        if dif.size:
            period = float(np.median(dif))

    return dict(N=N, W=W, d0=d0, M_peak=float(M[d0]), fwhm=int(fwhm),
                eps=float(eps), period=period, M=M, R=R, peaks=peaks)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def report(res, fs):
    N = res['N']
    df = fs / N
    print("\n" + "=" * 62)
    print("  RESULT")
    print("=" * 62)
    print(f"  N_FFT                 : {N}")
    print(f"  subcarrier spacing    : {df:,.1f} Hz     (= fs / N_FFT)")
    if abs(df - 15000) / 15000 < 0.02:
        print(f"                          -> consistent with 15 kHz LTE numerology"
              f" ({(df/15000-1)*1e6:+.0f} ppm)")
    print(f"  N_cp (peak FWHM)      : {res['fwhm']} samples"
          f"   = {res['fwhm']/fs*1e6:.2f} us")
    if res['period']:
        print(f"  symbol period         : {res['period']:.1f} samples"
              f"   = {res['period']/fs*1e6:.2f} us")
        print(f"  implied N_cp          : {res['period']-N:.1f} samples")
    print(f"  useful symbol T_u     : {N/fs*1e6:.2f} us")
    print(f"  first symbol boundary : sample {res['d0']}")
    print(f"  peak metric           : {res['M_peak']:.4f}   "
          f"(>0.5 is a solid detection)")
    print(f"  CFO (fractional)      : {res['eps']:+.4f} subcarriers"
          f"  = {res['eps']*df:+,.0f} Hz")
    print(f"                          unambiguous only for |eps| < 0.5;")
    print(f"                          integer offsets need a known sync sequence")
    print("=" * 62)


def make_plot(res, coarse, fine, fs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    TEAL, CORAL = '#1F6F63', '#D85A30'
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    ax[0].plot(*zip(*coarse), color='#555', lw=1)
    ax[0].axvline(res['N'], color=CORAL, ls='--', lw=1.2)
    ax[0].set_xlabel('candidate N_FFT'); ax[0].set_ylabel('peak metric')
    ax[0].set_title('coarse sweep'); ax[0].grid(alpha=.3)

    ax[1].plot(*zip(*fine), color=TEAL, lw=1.4)
    ax[1].axvline(res['N'], color=CORAL, ls='--', lw=1.2)
    ax[1].set_xlabel('candidate N_FFT'); ax[1].set_title('fine sweep')
    ax[1].grid(alpha=.3)

    M = res['M']; d0 = res['d0']
    a, b = max(0, d0 - 3 * res['N']), min(M.size, d0 + 3 * res['N'])
    ax[2].plot(np.arange(a, b), M[a:b], color=TEAL, lw=1)
    ax[2].axhline(M[d0] / 2, color='#999', ls=':', lw=1)
    for p in res['peaks']:
        if a <= p < b:
            ax[2].axvline(p, color=CORAL, ls='--', lw=.8, alpha=.7)
    ax[2].set_xlabel('sample'); ax[2].set_title(
        f"metric vs position  (FWHM={res['fwhm']})")
    ax[2].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    print(f"\n  diagnostic plot -> {path}")


# ----------------------------------------------------------------------------
# Self-test: synthesise a burst with known parameters and recover them
# ----------------------------------------------------------------------------
def selftest():
    print("SELF-TEST - synthetic OFDM, parameters hidden from the estimator\n")
    rng = np.random.default_rng(0)
    cases = [
        # (fs,      N,    Ncp,  occupied, eps,   snr_dB, label)
        (15.36e6, 1024,   72,      600,  0.31,     10, "LTE 10 MHz numerology"),
        (61.44e6, 4096,  288,     2400,  0.12,     10, "61.44 MSa/s (your board)"),
        (100e6,   6667,  469,     2400, -0.22,     10, "100 MSa/s (RFUAV, non-integer)"),
    ]
    allok = True
    for fs, N, NCP, OCC, eps, snr, lab in cases:
        occ = np.r_[np.arange(-OCC // 2, 0), np.arange(1, OCC // 2 + 1)]
        sym = []
        for _ in range(40):
            X = np.zeros(N, complex)
            X[occ] = (rng.choice([1, -1], OCC) + 1j * rng.choice([1, -1], OCC)) / np.sqrt(2)
            x = np.fft.ifft(X) * np.sqrt(N)
            sym.append(np.r_[x[-NCP:], x])
        s = np.concatenate(sym)
        n = np.arange(s.size)
        r = s * np.exp(2j * np.pi * eps * n / N)
        r = r + np.sqrt(np.mean(np.abs(r) ** 2) / (2 * 10 ** (snr / 10))) * \
            (rng.normal(size=s.size) + 1j * rng.normal(size=s.size))
        r = r.astype(np.complex64)

        lo, hi = int(N * 0.5), int(N * 1.8)
        N_hat, coarse, fine = search_nfft(r, lo, hi, verbose=False)
        res = characterise(r, N_hat)
        df_hat = fs / N_hat
        ok_n = (N_hat == N)
        ok_e = abs(res['eps'] - eps) < 0.02
        ok_c = abs(res['fwhm'] - NCP) < 0.35 * NCP
        allok &= (ok_n and ok_e and ok_c)
        print(f"  {lab}")
        print(f"     N_FFT  true {N:6d}  est {N_hat:6d}   {'OK' if ok_n else 'FAIL'}")
        print(f"     N_cp   true {NCP:6d}  est {res['fwhm']:6d}   {'OK' if ok_c else 'FAIL'}"
              f"   (FWHM is approximate)")
        print(f"     CFO    true {eps:+6.3f}  est {res['eps']:+6.3f}   {'OK' if ok_e else 'FAIL'}"
              f"   ({abs(res['eps']-eps)*df_hat:.0f} Hz err)")
        print(f"     spacing fs/N_hat = {df_hat:,.1f} Hz\n")
    print("SELF-TEST", "PASSED" if allok else "FAILED")
    return 0 if allok else 1


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file', nargs='?', help='IQ capture file')
    ap.add_argument('--fs', type=float, default=100e6, help='sample rate (Hz)')
    ap.add_argument('--fmt', default='f32', choices=['f32', 'i16', 'i8', 'f64'])
    ap.add_argument('--max-samples', type=int, default=4_000_000,
                    help='cap samples read (default 4M)')
    ap.add_argument('--shift', type=float, default=0.0,
                    help='shift this frequency (Hz) to baseband first')
    ap.add_argument('--bw', type=float, default=None,
                    help='low-pass to this bandwidth (Hz) after shifting')
    ap.add_argument('--decim', type=int, default=1, help='decimate after filtering')
    ap.add_argument('--nmin', type=int, default=None, help='min candidate N_FFT')
    ap.add_argument('--nmax', type=int, default=None, help='max candidate N_FFT')
    ap.add_argument('--burst', type=int, default=0,
                    help='which detected burst to analyse (default 0)')
    ap.add_argument('--no-gate', action='store_true', help='skip burst detection')
    ap.add_argument('--plot', default=None, help='write diagnostic PNG here')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.file:
        ap.error('need a capture file, or --selftest')

    print(f"loading {a.file} ...")
    x = load_iq(a.file, a.fmt, a.max_samples)
    fs = a.fs
    print(f"  {x.size:,} samples  @ {fs/1e6:g} MSa/s  = {x.size/fs*1e3:.1f} ms")

    if a.shift or a.bw or a.decim > 1:
        x, fs = select_channel(x, fs, a.shift, a.bw, a.decim)
        print(f"  after channel select: {x.size:,} samples @ {fs/1e6:g} MSa/s")

    if not a.no_gate:
        bursts = find_bursts(x, fs)
        print(f"  {len(bursts)} burst(s) detected")
        if bursts:
            for i, (s0, s1) in enumerate(bursts[:8]):
                print(f"     [{i}] {s0:>10,} .. {s1:>10,}"
                      f"   ({(s1-s0)/fs*1e6:8.1f} us)")
            s0, s1 = bursts[min(a.burst, len(bursts) - 1)]
            x = x[s0:s1]
            print(f"  analysing burst {a.burst}: {x.size:,} samples")
        else:
            print("  (none found - analysing whole record)")

    # default search range: 15 kHz spacing +/- a wide margin
    n_mid = fs / 15000.0
    nmin = a.nmin or max(64, int(n_mid * 0.25))
    nmax = a.nmax or int(n_mid * 3.0)
    print(f"\nsearching N_FFT in [{nmin}, {nmax}] "
          f"(15 kHz spacing would give {n_mid:.0f}) ...")
    N_hat, coarse, fine = search_nfft(x, nmin, nmax)
    res = characterise(x, N_hat)
    report(res, fs)

    if res['M_peak'] < 0.3:
        print("\n  WARNING: weak peak. Likely causes:")
        print("    - wrong channel selected (use --shift/--bw)")
        print("    - interference in band, or no OFDM present in this burst")
        print("    - SNR too low; try a different burst")

    if a.plot:
        make_plot(res, coarse, fine, fs, a.plot)
    return 0


if __name__ == '__main__':
    sys.exit(main())

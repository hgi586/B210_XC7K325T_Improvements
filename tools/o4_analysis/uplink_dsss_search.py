#!/usr/bin/env python3
"""
uplink_dsss_search.py
=====================

Search bursts for 802.11b DSSS structure, by correlating against the 11-chip
Barker sequence.

WHY BARKER, NOT THE PREAMBLE BITS
---------------------------------
The 802.11b long preamble is 128 SYNC bits followed by a 16-bit SFD (0xF3A0).
But the SYNC field is 128 *scrambled* ones - the scrambler (x^7 + x^4 + 1)
makes the transmitted bits depend on its seed, so there is no fixed bit
pattern to match against.

What IS fixed is the spreading code.  Every 1 Mbps DBPSK symbol is spread by
the same 11-chip Barker sequence

        +1 -1 +1 +1 -1 +1 +1 +1 -1 -1 -1

at 11 Mchip/s, so one symbol lasts exactly 1 us.  Correlating the complex
baseband against that sequence produces a peak once per microsecond for the
whole duration of a DSSS transmission, independent of the data.  Nothing else
in the 2.4 GHz band produces a 1 us periodic correlation comb.

The detector is also naturally CFO-tolerant: the correlation window is only
1 us, so a 10 kHz offset rotates the phase by just 0.06 rad across it.

WHAT THIS DOES AND DOES NOT PROVE
---------------------------------
A strong 1 us comb identifies 802.11b DSSS (or 802.11g/n operating in a
DSSS-compatible mode).  It does NOT by itself tell you whose transmission it
is - see the note on ambient WiFi at the bottom of this file.

USAGE
    python3 uplink_dsss_search.py --selftest
    python3 uplink_dsss_search.py capture.iq --fs 100e6 --shift 12e6
    python3 uplink_dsss_search.py DIR --fs 100e6 --select-f 10 14 --max-files 1
"""

import argparse
import glob
import os
import re
import sys
import numpy as np

BARKER = np.array([+1, -1, +1, +1, -1, +1, +1, +1, -1, -1, -1], dtype=np.float32)
CHIP_RATE = 11e6           # 802.11b chip rate
SYM_RATE = 1e6             # 11 chips per symbol -> 1 Msym/s


# --------------------------------------------------------------------- I/O ---
def load_iq(path, fmt='f32', a=0, b=None):
    dt = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8, 'f64': np.float64}[fmt]
    mm = np.memmap(path, dtype=dt, mode='r')
    n = mm.size // 2
    b = n if b is None else min(b, n)
    seg = np.asarray(mm[2 * a:2 * b], dtype=np.float32)
    del mm
    return seg.view(np.complex64)


def natural_files(path, pattern='*.iq'):
    if os.path.isfile(path):
        return [path]
    fs = glob.glob(os.path.join(path, pattern))

    def key(f):
        m = re.search(r'_(\d+)-(\d+)s', os.path.basename(f))
        return (int(m.group(1)) if m else 0, os.path.basename(f))
    return sorted(fs, key=key)


# ---------------------------------------------------------------- helpers ----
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
        seg = np.asarray(mm[2 * a:2 * (a + nb * blk)], dtype=np.float32).view(np.complex64)
        p = seg.real ** 2 + seg.imag ** 2
        out.append(p.reshape(-1, blk).mean(axis=1))
    del mm
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), n


def find_bursts(bp, blk, fs, on_db=8.0, off_db=5.0, min_us=50.0, merge_us=20.0):
    if bp.size == 0:
        return []
    floor = np.percentile(bp, 10)
    hi, lo = floor * 10 ** (on_db / 10), floor * 10 ** (off_db / 10)
    on, start, out = False, 0, []
    for i, v in enumerate(bp):
        if not on and v > hi:
            on, start = True, i
        elif on and v < lo:
            on = False
            out.append((start * blk, i * blk))
    if on:
        out.append((start * blk, bp.size * blk))
    min_len, gap = int(min_us * 1e-6 * fs), int(merge_us * 1e-6 * fs)
    merged = []
    for s, t in out:
        if merged and s - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], t)
        else:
            merged.append((s, t))
    return [(int(a), int(b)) for a, b in merged if b - a >= min_len]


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
    c = ((a + b) / 2.0) % nfft
    return float((c - nfft / 2) * fs / nfft), float(L * fs / nfft)


def shift_to_dc(x, fs, f0):
    if not f0:
        return x
    n = np.arange(x.size, dtype=np.float64)
    return (x * np.exp(-2j * np.pi * f0 * n / fs)).astype(np.complex64)


# ------------------------------------------------------------- the search ----
def barker_template(fs, chip_rate=CHIP_RATE):
    """Barker sequence resampled to fs, one sample per output instant."""
    spc = fs / chip_rate                       # samples per chip
    n = int(round(11 * spc))
    idx = np.minimum((np.arange(n) / spc).astype(int), 10)
    return BARKER[idx].astype(np.complex64), spc


def code_gain(x, fs, chip_rate=CHIP_RATE, ntrial=12, seed=0):
    """
    Control test: is the spreading code actually BARKER?

    The comb test only shows that the correlation magnitude is periodic at
    1 us - any signal with a 1 us symbol rate would do that.  So correlate
    the same data against random 11-chip +/-1 codes and compare peak
    strength.  A true Barker-spread signal correlates far better against
    Barker than against a random code of the same length; a signal that is
    merely periodic correlates about equally with both.

    Returns (barker_peak / median_random_peak).  >1.5 indicates the code
    really is Barker.
    """
    rng = np.random.default_rng(seed)
    spc = fs / chip_rate
    n = int(round(11 * spc))
    idx = np.minimum((np.arange(n) / spc).astype(int), 10)

    def peak_for(code):
        t = code[idx].astype(np.complex64)
        c = np.convolve(x, np.conj(t[::-1]), mode='valid')
        m = c.real.astype(np.float64) ** 2 + c.imag.astype(np.float64) ** 2
        return np.percentile(m, 99.9) / (np.median(m) + 1e-30)

    pb = peak_for(BARKER)
    pr = [peak_for(rng.choice([1.0, -1.0], 11).astype(np.float32))
          for _ in range(ntrial)]
    return float(pb / (np.median(pr) + 1e-30)), float(pb), float(np.median(pr))


def recover_code(x, fs, sym_samp, nblk=200):
    """
    Recover the repeating waveform of a signal that is periodic at sym_samp.

    If x[n] = c[n mod L] * d[n//L] with data symbols d = +/-1, then averaging
    successive L-sample blocks cancels unless the sign is corrected first.
    So: take block 0 as reference, correlate each later block against it,
    apply the sign, then average.  What survives is the spreading waveform c.

    Returns (code_estimate, coherence) where coherence in [0,1] says how
    consistently the blocks agree - low means there is no fixed code.
    """
    L = int(round(sym_samp))
    nb = min(nblk, x.size // L)
    if nb < 8:
        return None, 0.0
    B = x[:nb * L].reshape(nb, L)
    ref = B[0]
    ph = np.array([np.vdot(ref, b) for b in B])
    ph = ph / (np.abs(ph) + 1e-30)                 # unit phasor per block
    acc = (B * np.conj(ph)[:, None]).mean(axis=0)
    # coherence: energy of the average vs mean energy of the blocks
    coh = float((np.abs(acc) ** 2).sum() /
                ((np.abs(B) ** 2).mean(axis=0).sum() + 1e-30))
    return acc, coh


def dsss_scan(x, fs, chip_rate=CHIP_RATE):
    """
    Correlate against Barker, then test whether the correlation magnitude
    is periodic at the symbol rate (1 us for 802.11b).

    Returns a dict with:
        comb      periodicity score at the symbol period (>~3 is a detection)
        sym_samp  measured symbol period in samples
        peak_snr  correlation peak vs median
    """
    tpl, spc = barker_template(fs, chip_rate)
    if x.size < 20 * tpl.size:
        return None
    # complex matched filter; |.|^2 is the sum of squares of I and Q parts
    c = np.convolve(x, np.conj(tpl[::-1]), mode='valid')
    m = (c.real.astype(np.float64) ** 2 + c.imag.astype(np.float64) ** 2)
    m /= (np.median(m) + 1e-30)

    # periodicity of the magnitude at the symbol rate
    z = m - m.mean()
    nf = 1 << int(np.ceil(np.log2(2 * z.size)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(z, nf)) ** 2)[:z.size]
    ac /= (ac[0] + 1e-30)
    sym = fs / (chip_rate / 11.0)               # samples per symbol
    lo, hi = int(sym * 0.6), int(sym * 1.6)
    if hi >= ac.size:
        return None
    k = lo + int(np.argmax(ac[lo:hi]))
    base = np.median(np.abs(ac[lo:hi]))
    return dict(comb=float(ac[k] / (base + 1e-30)),
                sym_samp=float(k), sym_expect=float(sym),
                peak_snr=float(np.percentile(m, 99.9)),
                ac=ac, mag=m)


def verdict(r, fs):
    if r is None:
        return "too short"
    err = abs(r['sym_samp'] - r['sym_expect']) / r['sym_expect']
    # The measured symbol period is the sharper discriminator: real DSSS lands
    # on it almost exactly, while noise produces a comparable comb score at a
    # wrong period.  So gate on period accuracy FIRST, then on comb strength.
    if err > 0.04:
        return "no DSSS"
    if r['comb'] > 3.5:
        return "DSSS 802.11b"
    if r['comb'] > 2.5:
        return "possible DSSS"
    return "no DSSS"


# -------------------------------------------------------------- self-test ----
def make_dsss(nsym, fs, snr_db, rng, f0=0.0):
    """Synthesise an 802.11b-style DBPSK/Barker burst."""
    spc = fs / CHIP_RATE
    bits = rng.integers(0, 2, nsym) * 2 - 1          # +-1, stands for DBPSK data
    chips = np.repeat(BARKER[None, :] * bits[:, None], 1, axis=0).ravel()
    n = int(round(chips.size * spc))
    idx = np.minimum((np.arange(n) / spc).astype(int), chips.size - 1)
    sig = chips[idx].astype(np.complex64)
    # mild pulse shaping
    h = np.hanning(int(spc) | 1).astype(np.float32); h /= h.sum()
    sig = np.convolve(sig, h, mode='same').astype(np.complex64)
    if f0:
        k = np.arange(sig.size)
        sig = (sig * np.exp(2j * np.pi * f0 * k / fs)).astype(np.complex64)
    p = np.mean(np.abs(sig) ** 2)
    sig = sig + np.sqrt(p / (2 * 10 ** (snr_db / 10))) * (
        rng.normal(size=sig.size) + 1j * rng.normal(size=sig.size))
    return sig.astype(np.complex64)


def make_ofdm(nsym, fs, snr_db, rng, N=3333, NCP=234, OCC=612):
    occ = np.r_[np.arange(-OCC // 2, 0), np.arange(1, OCC // 2 + 1)]
    sy = []
    for _ in range(nsym):
        X = np.zeros(N, complex)
        X[occ] = (rng.choice([1, -1], OCC) + 1j * rng.choice([1, -1], OCC)) / np.sqrt(2)
        x = np.fft.ifft(X) * np.sqrt(N)
        sy.append(np.r_[x[-NCP:], x])
    s = np.concatenate(sy)
    p = np.mean(np.abs(s) ** 2)
    return (s + np.sqrt(p / (2 * 10 ** (snr_db / 10))) * (
        rng.normal(size=s.size) + 1j * rng.normal(size=s.size))).astype(np.complex64)


def selftest():
    print("SELF-TEST - Barker/DSSS detector\n")
    rng = np.random.default_rng(0)
    fs = 100e6
    ok = True
    cases = [
        ("802.11b DSSS, 400 sym, 20 dB", make_dsss(400, fs, 20, rng), "DSSS 802.11b"),
        ("802.11b DSSS, 400 sym, 10 dB", make_dsss(400, fs, 10, rng), "DSSS 802.11b"),
        ("802.11b DSSS + 40 kHz CFO   ", make_dsss(400, fs, 15, rng, 40e3), "DSSS 802.11b"),
        ("OFDM 30 kHz (O4 downlink)   ", make_ofdm(14, fs, 20, rng), "no DSSS"),
        ("noise only                  ", (rng.normal(size=400000) +
                                          1j * rng.normal(size=400000)).astype(np.complex64), "no DSSS"),
    ]
    for lab, sig, expect in cases:
        r = dsss_scan(sig, fs)
        v = verdict(r, fs)
        good = (v == expect) or (expect == "DSSS 802.11b" and v == "possible DSSS")
        ok &= good
        if r:
            print(f"  {lab}  comb={r['comb']:6.2f}  sym={r['sym_samp']:6.1f}"
                  f" (expect {r['sym_expect']:.0f})  -> {v:15s} {'OK' if good else 'FAIL'}")
        else:
            print(f"  {lab}  (too short)  {'OK' if good else 'FAIL'}")
    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------------ main -----
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32', 'i16', 'i8', 'f64'])
    ap.add_argument('--pattern', default='*.iq')
    ap.add_argument('--shift', type=float, default=None,
                    help='Hz to move to DC before searching. Omit to use each '
                         'burst measured centre.')
    ap.add_argument('--select-f', nargs=2, type=float, default=None,
                    metavar=('LO', 'HI'), help='only bursts centred in [LO,HI] MHz')
    ap.add_argument('--select-bw', nargs=2, type=float, default=None,
                    metavar=('LO', 'HI'), help='only bursts with BW in [LO,HI] MHz')
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=50.0)
    ap.add_argument('--merge-us', type=float, default=20.0)
    ap.add_argument('--max-bursts', type=int, default=60)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--chip-rate', type=float, default=CHIP_RATE,
                    help='chip rate to test (default 11e6 for 802.11b)')
    ap.add_argument('--code-test', action='store_true',
                    help='also correlate against random 11-chip codes as a '
                         'control, to confirm the spreading code is Barker '
                         'and not merely that the signal is 1 us periodic')
    ap.add_argument('--recover', action='store_true',
                    help='for bursts with a clear symbol period, average the '
                         'repeating blocks to recover the underlying spreading '
                         'waveform and print its chip signs')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.path:
        ap.error('need a file or directory, or --selftest')

    files = natural_files(a.path, a.pattern)
    if a.max_files:
        files = files[:a.max_files]
    if not files:
        print("no files found"); return 1
    dt = {'f32': np.float32, 'i16': np.int16, 'i8': np.int8, 'f64': np.float64}[a.fmt]

    print(f"{len(files)} file(s), fs={a.fs/1e6:g} MSa/s, chip rate "
          f"{a.chip_rate/1e6:g} Mchip/s -> symbol {a.fs/(a.chip_rate/11):.0f} samples\n")
    hdr = ("  # |  dur    | f_off    BW    | comb  sym(meas/exp) | verdict")
    print(hdr); print("  " + "-" * 68)

    rows = []
    for fi, path in enumerate(files):
        blk = 1024
        bp, nsamp = block_power(path, dt, blk)
        bursts = find_bursts(bp, blk, a.fs, a.on_db, a.on_db - 3,
                             a.min_us, a.merge_us)
        for j, (s0, s1) in enumerate(bursts[:a.max_bursts]):
            seg = load_iq(path, a.fmt, s0, s1)
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off / 1e6, bw / 1e6
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]):
                continue
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]):
                continue
            seg = shift_to_dc(seg, a.fs, a.shift if a.shift is not None else f_off)
            r = dsss_scan(seg, a.fs, a.chip_rate)
            v = verdict(r, a.fs)
            if r and a.recover and r.get('sym_samp'):
                acc, coh = recover_code(seg, a.fs, r['sym_samp'])
                r['coh'] = coh
                if acc is not None and coh > 0.25:
                    spc = a.fs / a.chip_rate      # fractional samples per chip
                    nch = int(round(r['sym_samp'] / spc))
                    def _chip(k):
                        return acc[int(round(k*spc)):int(round((k+1)*spc))]
                    ref = _chip(0)
                    sgn = []
                    for k in range(nch):
                        c = _chip(k); m = min(len(c), len(ref))
                        sgn.append(int(np.sign(np.vdot(c[:m], ref[:m]).real)))
                    print(f"        recovered {nch}-chip code, coherence "
                          f"{coh:.2f}: {' '.join(f'{v:+d}' for v in sgn)}")
            if r and a.code_test:
                g, pb, pr = code_gain(seg, a.fs, a.chip_rate)
                r['code_gain'] = g
                if v.startswith('DSSS') and g < 1.3:
                    v = 'periodic, code NOT Barker'
            if r:
                cg = f" cg={r['code_gain']:4.2f}" if 'code_gain' in r else ""
                print(f"  {j:2d} | {(s1-s0)/a.fs*1e6:6.0f}us | {fm:+7.2f} {bm:5.1f}M | "
                      f"{r['comb']:5.2f} {r['sym_samp']:6.1f}/{r['sym_expect']:.0f}{cg}  | {v}")
                rows.append((fi, j, (s1-s0)/a.fs*1e6, fm, bm, r['comb'],
                             r['sym_samp'], v))
            else:
                print(f"  {j:2d} | {(s1-s0)/a.fs*1e6:6.0f}us | {fm:+7.2f} {bm:5.1f}M | "
                      f"  -      -        | {v}")
    print("  " + "-" * 68)

    if rows:
        comb = np.array([r[5] for r in rows])
        det = sum(1 for r in rows if r[7].startswith('DSSS'))
        pos = sum(1 for r in rows if r[7].startswith('possible'))
        print(f"\n  {len(rows)} burst(s) tested")
        print(f"    DSSS 802.11b   : {det}")
        print(f"    possible DSSS  : {pos}")
        print(f"    no DSSS        : {len(rows)-det-pos}")
        print(f"    comb score: median {np.median(comb):.2f}, max {comb.max():.2f}")
        print("    (>3.0 with symbol period within 8% is a solid DSSS detection)")
        if det + pos == 0:
            print("\n  No DSSS structure. These bursts are not 802.11b.")
            print("  Try --chip-rate for other spreading rates, or the OFDM tool.")
    if a.csv and rows:
        import csv
        with open(a.csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['file', 'burst', 'dur_us', 'f_off_MHz', 'bw_MHz',
                        'comb', 'sym_samples', 'verdict'])
            w.writerows(rows)
        print(f"\n  results -> {a.csv}")
    return 0


# -----------------------------------------------------------------------------
# NOTE ON INTERPRETATION
#
# A DSSS detection at 2462 MHz (WiFi channel 11) does not by itself mean the
# drone link uses WiFi.  On a Mini 4 Pro the RC-N2 / RC 2 connects to a phone
# by USB CABLE and the air link is O4 in both cases, so a phone acting as the
# display does not put WiFi on the air between controller and drone.  The most
# economical explanation for WiFi-shaped bursts in a 2.4 GHz capture is
# ambient traffic - the phone's own WLAN association, or any nearby access
# point.  Channels 1, 6 and 11 are the usual suspects.
#
# What would distinguish drone-related WiFi from ambient traffic:
#   - correlation with the drone's own hop cadence (2.5 ms on this dataset)
#   - burst timing that stops when the drone link stops
#   - the same DSSS bursts absent from a capture made with the drone powered
#     down, which is the clean control experiment
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    sys.exit(main())

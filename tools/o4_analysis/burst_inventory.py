#!/usr/bin/env python3
"""
burst_inventory.py
==================

Accounts for every burst in a capture: how many, how many are uplink, how many
are downlink, and which are left unidentified with where they sit.

ARRANGEMENT
The chain is the one that goes into fabric, in floating point first:

  WIDEBAND FRONT END   one FFT per block, shared by everything downstream
  BURST SEGMENTER      shaped noise floor, energy envelope -> burst extents,
                       each with its own measured centre and width
  PER-BURST CHANNEL    NCO + decimate to 15.36 MSa/s, where both numerologies
                       are exact: uplink 1024/72/1096, downlink 512/36/548
  UPLINK TEST          matched filter against the length-601 Zadoff-Chu.
                       Roots 600 and 147 are both tried and reported, because
                       two copies of 600 and a 600/147 pair are different
                       signals -- the second is DJI's DroneID, radiated by the
                       AIRCRAFT, not by the controller.
  DOWNLINK TEST        template-free. Comb-2 pilots make the pilot symbols
                       repeat with period N_FFT/2, so a correlation at lag 256
                       integrating 256 samples finds them: 7.1x the CP
                       correlator's integration, +8.5 dB, less ~3 dB for the
                       data on the odd subcarriers that does not repeat.
                       Needs no template, which matters because the pilot
                       sequence does not generalise between captures.

WHY NO TEMPLATE
Templates recovered by pilot_values.py are fixed within a capture (two disjoint
halves of one recording agree at 0.994) but do not match across captures. A
matched filter would therefore detect only the aircraft it was trained on. The
repetition test detects an aircraft never seen before.

USAGE
    python burst_inventory.py DIR                  # clean, as recorded
    python burst_inventory.py DIR --snr 0          # noise added to this in-band SNR
    python burst_inventory.py ROOT --recurse       # every capture beneath ROOT
"""
import argparse, glob, os, re, sys
import numpy as np

FS_IN_DEFAULT = 100e6
FS = 15.36e6                        # both numerologies exact here
NU_FFT, NU_CP, PU = 1024, 72, 1096  # uplink / DroneID, 15 kHz
ND_FFT, ND_CP, PD = 512, 36, 548    # downlink, 30 kHz
N_ZC, HALF = 601, 300
ZC_ROOTS = (600, 147)               # 147 is DroneID's second root
PFA = 1e-6
GRID_STEP = 1e6                     # DJI channel grid: 1 MHz steps ...
GRID_OFF = 0.5e6                    # ... centred at x.5 MHz
GRID_TOL = 0.30e6                   # how far a burst may sit off it.
#   Interferers miss the grid by a full 500 kHz, so anything comfortably
#   inside that separates them. A wider window was needed while the centre
#   estimate was biased by DC leakage; with that fixed, 300 kHz keeps
#   Bluetooth at 2402.0 out -- it measures -498 kHz from the grid -- while
#   absorbing the scatter on a real burst.


def grid_channel(centre):
    """Nearest DJI channel and the residual from it.

    The SDK documents the OcuSync grid as 1 MHz steps centred at x.5 MHz, with
    Channel Number the integer 0.5 MHz below the centre. Bluetooth sits at
    integer MHz (2402, 2426, 2480) and Wi-Fi at 2412/2437/2462, so the half
    megahertz separates DJI from the rest of the ISM band geometrically --
    before any correlation. A synthesiser scanning for the link would only
    ever visit these frequencies, so a burst that is not on one of them cannot
    be the link however it correlates."""
    ch = int(round((centre - GRID_OFF) / GRID_STEP))
    return ch, centre - (ch * GRID_STEP + GRID_OFF)


# ------------------------------------------------------------------ helpers --
def read_meta(d):
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', s)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def noise_floor(psd, k=2.0, iters=30, deg=2):
    """Shaped floor by iterative clipping then a low-order fit.

    A percentile assumes how much of the span is empty; the mode assumes the
    empty part is the majority. Neither holds for a 60 MHz signal in a 100 MHz
    capture, and a flat floor ignores the receiver's own rolloff."""
    nf = float(np.percentile(psd, 5)) or float(psd.mean())
    sel = psd < k * nf
    for _ in range(iters):
        if sel.sum() < max(8, psd.size // 50):
            break
        new = float(psd[sel].mean())
        if new <= 0 or abs(new - nf) / nf < 0.005:
            nf = new or nf
            break
        nf = new
        sel = psd < k * nf
    if sel.sum() < psd.size // 4:
        return np.full_like(psd, nf)
    x = np.linspace(-1.0, 1.0, psd.size)
    c = np.polyfit(x[sel], np.log10(psd[sel] + 1e-30), deg)
    return 10 ** np.polyval(c, x)


def zc_time(u):
    """One Zadoff-Chu OFDM symbol, time domain, unit energy."""
    k = np.arange(N_ZC)
    X = np.zeros(NU_FFT, complex)
    X[np.arange(-HALF, HALF + 1) % NU_FFT] = np.exp(-1j * np.pi * u * k * (k + 1) / N_ZC)
    X[0] = 0
    t = np.fft.ifft(X)
    return t / np.sqrt(np.vdot(t, t).real)


# ---------------------------------------------------------- burst segmenter --
class Segmenter:
    """Bursts are connected regions in TIME AND FREQUENCY, not just in time.

    An envelope detector on the wideband stream merges two emitters that
    overlap in time at different frequencies into one burst -- on a synthetic
    with a downlink and an uplink running concurrently, 43 of 48 bursts came
    back as both. A coarse spectrogram with connected-component labelling
    separates them, and is what a filterbank plus per-channel energy detector
    does in fabric.

    512 bins at 100 MSa/s is 195 kHz; a hop of 2048 is 20 us. Bursts of
    interest are 400 us and wider and channels are 9 MHz and wider, so both
    are far finer than needed."""

    NFFT, HOP = 512, 2048

    def __init__(self, fs):
        self.fs = fs

    def bursts(self, x, min_us=100.0, floor_db=4.0):
        """Bands first, then time within each band.

        Connected-component labelling in the time-frequency plane merged whole
        trains of bursts into single regions: on a real capture it returned 25
        regions per second where there are thousands. And a per-bin median over
        time sits INSIDE a signal that is present 20% of the time or more, so
        busy bands never cross their own threshold.

        Finding the occupied bands from the time-averaged spectrum and then
        segmenting each band's own envelope is what a filterbank plus a
        per-channel energy detector does, and it keeps bursts separate."""
        nf, hop = self.NFFT, self.HOP
        nfr = (x.size - nf) // hop
        if nfr < 8:
            return []
        idx = np.arange(nf)[None, :] + hop * np.arange(nfr)[:, None]
        w = np.hanning(nf)
        S = np.abs(np.fft.fftshift(np.fft.fft(x[idx] * w, axis=1), axes=1)) ** 2

        # --- occupied bands, from the time average
        from scipy.ndimage import uniform_filter1d
        # Two statistics, unioned. The mean finds a band that is busy; the
        # parked uplink is ~4 bursts/s of 500 us -- a fraction of a percent of
        # the time -- and vanishes in an average, so its bursts were segmented
        # inside a neighbouring emitter's band and inherited its width: 32
        # bursts on ch 2419 measured 4.4 MHz when 14 held a 9 MHz uplink ZC.
        # A single high percentile is no better: at 97 it cut exactly at the
        # duty of a synthetic uplink and lost it altogether.
        pav = uniform_filter1d(S.mean(axis=0), 9, mode='nearest')
        phi = uniform_filter1d(np.percentile(S, 99.5, axis=0), 9, mode='nearest')
        on = ((pav > noise_floor(pav) * 10 ** (floor_db / 10)) |
              (phi > noise_floor(phi) * 10 ** (floor_db / 10)))
        d = np.diff(on.astype(np.int8))
        bs = list(np.flatnonzero(d == 1) + 1)
        be = list(np.flatnonzero(d == -1) + 1)
        if on.size and on[0]:
            bs = [0] + bs
        if len(be) < len(bs):
            be.append(on.size)
        min_bins = max(4, int(2e6 / (self.fs / nf)))
        bands = [(a, b) for a, b in zip(bs, be) if b - a >= min_bins]
        # Split a band at internal minima. Adjacent emitters separated by only
        # a shallow gap merge into one band, and two that also overlap in time
        # then become a single burst: a synthetic with emitters at 2429.5,
        # 2435.5 and 2450.5 produced one 2423-2461 MHz band, and the 2435.5
        # family disappeared into the stronger downlink. The real capture has
        # emitters on adjacent 1 MHz channels, so this is not a corner case.
        split = []
        for a, b in bands:
            seg = pav[a:b]
            if seg.size < 2 * min_bins:
                split.append((a, b))
                continue
            cut = [a]
            lo = max(min_bins, 3)
            i = lo
            while i < seg.size - lo:
                w = seg[i - lo:i + lo + 1]
                if seg[i] == w.min() and seg[i] < 0.35 * np.median(seg):
                    cut.append(a + i)
                    i += lo
                i += 1
            cut.append(b)
            for u, v in zip(cut[:-1], cut[1:]):
                if v - u >= min_bins:
                    split.append((u, v))
        bands = split

        # --- time segmentation inside each band
        out = []
        min_fr = max(2, int(min_us * 1e-6 * self.fs / hop))
        for f0, f1 in bands:
            p = S[:, f0:f1].mean(axis=1)
            q = float(np.percentile(p, 10))          # quiet part of THIS band
            if q <= 0:
                continue
            onb = p > 4.0 * q
            dd = np.diff(onb.astype(np.int8))
            ts = list(np.flatnonzero(dd == 1) + 1)
            te = list(np.flatnonzero(dd == -1) + 1)
            if onb.size and onb[0]:
                ts = [0] + ts
            if len(te) < len(ts):
                te.append(onb.size)
            for a, b in zip(ts, te):
                if b - a < min_fr:
                    continue
                out.append((a * hop, min(x.size, b * hop + nf), f0, f1,
                            float(p[a:b].mean() / q)))
        out.sort()
        return out

def burst_band(x, fc, fs, nfft=4096):
    """Centre and width of one burst, from its own averaged spectrum."""
    nw = max(1, x.size // nfft)
    w = np.hanning(nfft)
    acc = np.zeros(nfft)
    for i in range(nw):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i * nfft:(i + 1) * nfft] * w))) ** 2
    acc /= nw
    f = fc + np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    nf = noise_floor(acc)
    on = acc > nf * 10 ** 0.4
    if not on.any():
        return fc, 0.0, 0.0
    idx = np.flatnonzero(on)
    a, b = idx[0], idx[-1] + 1
    p = acc[a:b]
    c = float(np.sum(f[a:b] * p) / np.sum(p))
    return c, float((b - a) * (f[1] - f[0])), float(10 * np.log10(p.max() / nf[a:b].mean()))


def refine_band(x, fc, fs, f0, f1, df, nfft=1024):
    """Centre and width of one burst, measured inside the band it was found in.

    Two things the obvious estimator gets wrong on a real capture.

    A power-weighted centroid is pulled toward any in-band spur. The receiver's
    DC leakage sits at the capture centre, so every burst was biased toward it
    -- the downlink at 2450.5 read a median -96 kHz in a capture tuned to
    2450.0. The midpoint between the band edges is immune to what happens
    between them, which is the right estimator for a flat-topped OFDM channel.

    And the DC bins must be excised before anything else. Both estimators pick
    a threshold relative to the peak, and once the spur IS the peak the band
    collapses onto it: measured, a 10 dB spur put every estimate at exactly the
    capture centre, 500 kHz out. Excised, a 40 dB spur costs nothing."""
    nw = max(1, x.size // nfft)
    w = np.hanning(nfft)
    acc = np.zeros(nfft)
    for i in range(nw):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i * nfft:(i + 1) * nfft] * w))) ** 2
    acc /= nw
    dc = nfft // 2
    a0, b0 = max(0, dc - 3), min(nfft, dc + 4)
    near = np.r_[acc[max(0, a0 - 8):a0], acc[b0:b0 + 8]]
    acc[a0:b0] = np.median(near) if near.size else acc.min()

    # Search wider than the band the burst was found in: a band drawn from a
    # busy neighbour can be narrower than the burst itself.
    pad = int(6e6 / (fs / nfft))
    lo = max(0, int(f0 * nfft / Segmenter.NFFT) - pad)
    hi = min(nfft, max(lo + 4, int(f1 * nfft / Segmenter.NFFT) + pad))
    seg = acc[lo:hi]
    dfn = fs / nfft
    fallback = (fc + (0.5 * (f0 + f1) - Segmenter.NFFT / 2) * df, (f1 - f0) * df)
    if seg.size < 4:
        return fallback
    # Seed inside the band the burst was found in, then grow outward. Taking
    # the threshold from the peak of the WHOLE search window let a strong
    # neighbour set it: with a +/-6 MHz pad, a burst beside the downlink had
    # its threshold set by the downlink and only a sliver survived, so a 9 MHz
    # uplink measured 4.4 MHz and was then tuned off-centre -- which is why the
    # ZC showed at 40 dB on one burst in dozens instead of on all of them.
    c0 = int(f0 * nfft / Segmenter.NFFT) - lo
    c1 = int(f1 * nfft / Segmenter.NFFT) - lo
    c0, c1 = max(0, c0), min(seg.size, max(c0 + 2, c1))
    peak = seg[c0:c1].max()
    thr = 0.25 * peak
    a2 = c0 + int(np.argmax(seg[c0:c1]))
    b2 = a2
    gap = max(2, int(0.5e6 / (fs / nfft)))     # step over notches up to 0.5 MHz
    while a2 > 0:
        w = seg[max(0, a2 - gap):a2]
        if w.size == 0 or w.max() < thr:
            break
        a2 = max(0, a2 - gap) + int(np.argmax(w >= thr))
        while a2 > 0 and seg[a2 - 1] >= thr:
            a2 -= 1
    while b2 < seg.size - 1:
        w = seg[b2 + 1:b2 + 1 + gap]
        if w.size == 0 or w.max() < thr:
            break
        b2 = b2 + 1 + int(np.flatnonzero(w >= thr)[-1])
        while b2 < seg.size - 1 and seg[b2 + 1] >= thr:
            b2 += 1
    fa = fc + (lo + a2 - nfft / 2) * dfn
    fb = fc + (lo + b2 - nfft / 2) * dfn
    return float(0.5 * (fa + fb)), float((b2 - a2 + 1) * dfn)


def to_baseband(x, fc, fs, centre, n_out):
    """NCO + decimate the burst to FS about its own centre, by FFT slice."""
    n = x.size
    X = np.fft.fft(x)
    k = int(round((centre - fc) / (fs / n)))
    m = int(round(n * FS / fs)) | 1
    idx = (np.arange(-m // 2, m // 2) + k) % n
    y = np.fft.ifft(np.fft.fftshift(X[idx]) * (m / n))
    return y[:n_out] if n_out and y.size > n_out else y


# ------------------------------------------------------------- burst tests ---
class UplinkTest:
    """Matched filter against the length-601 ZC, roots 600 and 147."""

    def __init__(self):
        self.t = {u: zc_time(u) for u in ZC_ROOTS}

    def __call__(self, y):
        if y.size < 2 * NU_FFT:
            return None
        # The filter is evaluated at every sample of the burst, over both
        # roots, so the threshold must pay for that many trials. Set for one
        # trial it fires on almost any burst: a downlink burst scored "root
        # 600, 12 dB" purely by chance, which classified most of a synthetic
        # as both uplink and downlink.
        ntrial = max(1, (y.size - NU_FFT) * len(self.t))
        self.thr = -np.log(PFA / ntrial) / (NU_FFT - 1)
        best = None
        # The analytic threshold assumes white noise, and an OFDM burst is not
        # white: measured over 400 trials, white noise never fired, while a
        # 4.4 MHz OFDM burst containing no ZC fired on 1% of trials, reaching
        # 14.7 dB. That put exactly one 14 dB "uplink" on every channel of the
        # hopping family, with the root flipping arbitrarily between 600 and
        # 147 -- the signature of noise, since a real signal keeps its root.
        # Genuine detections in the same capture read 28 to 41 dB.
        snr_min = 20.0
        e = np.convolve(np.abs(y) ** 2, np.ones(NU_FFT), 'valid')
        for u, t in self.t.items():
            r = np.convolve(y, np.conj(t[::-1]), 'valid')
            n = min(r.size, e.size)
            rho = np.zeros(n)
            m = e[:n] > 0
            rho[m] = (np.abs(r[:n]) ** 2)[m] / e[:n][m]
            j = int(np.argmax(rho))
            if rho[j] <= self.thr:
                continue
            v = min(rho[j], 1 - 1e-12)
            snr = 10 * np.log10(v * (NU_FFT - 1) / (1 - v))
            if snr < snr_min:
                continue
            if best is None or snr > best[1]:
                best = (u, float(snr), int(j), rho)
        if best is None:
            return None
        u, snr, j, rho = best
        # a second ZC in the same burst: two copies of one root, or a pair
        peaks = [i for i in np.flatnonzero(rho > self.thr)
                 if rho[i] >= rho[max(0, i - PU // 2):i + PU // 2].max()]
        return dict(root=u, snr=snr, pos=j, npeak=len(peaks),
                    spacing=int(peaks[1] - peaks[0]) if len(peaks) > 1 else 0)


class DownlinkTest:
    """Template-free: the same pilot values appear on symbols q, q+4, q+8.

    Correlate one symbol against the next-but-three on each comb:

        Z = sum over comb-p subcarriers of  Y_q[k].conj(Y_q+4[k])

    On pilot subcarriers the two symbols carry identical values, so every term
    has zero phase and the unit-modulus sum is coherent over ~144 subcarriers.
    On data subcarriers the symbols are independent and the sum is a random
    walk with floor 1/sqrt(2.144).

    Phase only, not magnitude: weighting by magnitude lets one strong bin
    dominate both the sum and its normaliser, so a bare tone scores 0.996 with
    no pilots present at all.

    An earlier attempt used the fact that a comb-2 signal repeats with period
    N_FFT/2 in time, hoping for 7x the CP correlator's integration. It does not
    work: a comb on EVEN subcarriers repeats at N/2, a comb on ODD subcarriers
    is ANTI-periodic, and a real pilot symbol carries both -- measured, the two
    cancel to 0.104 where each alone gives 1.000."""

    THR = 5.0 / np.sqrt(2 * 144)      # 5x the random-walk floor
    SPAN = 20

    def _sym_timing(self, y):
        """CP correlator at the downlink FFT lag; returns the symbol phase."""
        n = y.size - ND_FFT - ND_CP
        if n < 4 * PD:
            return None
        a, b = y[:n], y[ND_FFT:ND_FFT + n]
        p = a * np.conj(b)
        e = 0.5 * (np.abs(a) ** 2 + np.abs(b) ** 2)
        w = np.ones(ND_CP)
        c = np.convolve(p, w, 'valid')
        d = np.convolve(e, w, 'valid')
        m = min(c.size, d.size)
        acc = np.zeros(PD, complex)
        den = np.zeros(PD)
        idx = np.arange(m) % PD
        np.add.at(acc, idx, c[:m])
        np.add.at(den, idx, d[:m])
        return int(np.argmax(np.abs(acc) / np.maximum(den, 1e-30)))

    def __call__(self, y):
        ph = self._sym_timing(y)
        if ph is None:
            return None
        k = np.r_[np.arange(-144, 0), np.arange(1, 145)]
        ki, par = k % ND_FFT, (k % 2 + 2) % 2
        nsym = min(self.SPAN, (y.size - ph - ND_CP) // PD)
        # Two pilot pairs need 9 symbols, one pair needs 5. The 9-symbol
        # requirement was a choice, not a constraint: with one pair the
        # coherent sum halves, 144 terms instead of 288, so the floor rises by
        # sqrt(2) and the threshold with it. A short burst tested with one pair
        # beats a short burst not tested at all.
        if nsym < 5:
            return None
        F = []
        for i in range(nsym):
            a = ph + ND_CP + i * PD
            if a + ND_FFT > y.size:
                break
            F.append(np.fft.fft(y[a:a + ND_FFT])[ki])
        if len(F) < 5:
            return None
        npair = 2 if len(F) >= 9 else 1
        best = 0.0
        for q in range(len(F) - 4 * npair):
            for p in (0, 1):
                m = par == p
                z, n = 0j, 0
                pairs = ((F[q], F[q + 4]),)
                if npair == 2:
                    pairs = pairs + ((F[q + 4], F[q + 8]),)
                for A, B in pairs:
                    pr = A[m] * np.conj(B[m])
                    z += np.sum(pr / np.maximum(np.abs(pr), 1e-30))
                    n += pr.size
                best = max(best, abs(z) / max(n, 1))
        floor = 1.0 / np.sqrt(npair * 144)
        return dict(metric=best, contrast=best / floor, phase=ph,
                    floor=floor, npair=npair)


# ------------------------------------------------------------------- engine --
def scan_file(path, fc, fs, sigma, rng, ul, dl):
    x = np.fromfile(path, dtype=np.complex64)
    if sigma:
        x = x + (sigma / np.sqrt(2)) * (rng.standard_normal(x.size)
                                        + 1j * rng.standard_normal(x.size))
    seg = Segmenter(fs)
    rows = []
    for a, b, f0, f1, pk in seg.bursts(x):
        if b - a < 4096:
            continue
        # A band found from the time average can hold several emitters -- a
        # real capture produced one 32 MHz "band" spanning most of the lower
        # ISM. Re-measure each burst inside its band, from its own spectrum,
        # so the channel it is tuned to is its own and not the neighbours'.
        df = fs / Segmenter.NFFT
        centre, bw = refine_band(x[a:b], fc, fs, f0, f1, df)
        n = b - a
        sub = x[a:b] * np.exp(-2j * np.pi * (centre - fc) * np.arange(n) / fs)
        snr = 10 * np.log10(max(pk, 1.0))     # against this band's quiet level
        MIN_DL = 5 * PD + ND_CP          # one pilot pair; 9 symbols for two
        chan, res = grid_channel(centre)
        if abs(res) > GRID_TOL:
            # off the channel grid: cannot be the link, so it is never handed
            # to the detectors. This is the pre-filter a scanning receiver
            # applies for free by only tuning to valid channels.
            rows.append(dict(t0=a / fs, dur=(b - a) / fs, centre=centre, bw=bw,
                             snr=snr, kind='OFF-GRID', chan=chan, res=res,
                             ul=None, dl=None))
            continue
        y = to_baseband(sub, centre, fs, centre, 0)
        u = ul(y)
        # The downlink test reads 289 subcarriers about the centre, 8.7 MHz.
        # On a 4.4 MHz burst half of those are noise, and it was calling such
        # bursts downlink; require the occupancy the test assumes.
        d = dl(y) if bw >= 6.5e6 else None
        dok = d is not None and d['metric'] >= 5.0 * d['floor']
        kind = 'UNIDENTIFIED' if y.size >= MIN_DL else 'TOO-SHORT' 
        if u and not dok:
            kind = 'UPLINK'
        elif dok and not u:
            kind = 'DOWNLINK'
        elif u and dok:
            kind = 'BOTH'
        rows.append(dict(t0=a / fs, dur=(b - a) / fs, centre=centre, bw=bw,
                         snr=snr, kind=kind, chan=chan, res=res, ul=u, dl=d))
    return rows


def report(name, rows):
    ng = sum(r['kind'] == 'OFF-GRID' for r in rows)
    nu = sum(r['kind'] == 'UPLINK' for r in rows)
    nd = sum(r['kind'] == 'DOWNLINK' for r in rows)
    nb = sum(r['kind'] == 'BOTH' for r in rows)
    nx = sum(r['kind'] == 'UNIDENTIFIED' for r in rows)
    ns = sum(r['kind'] == 'TOO-SHORT' for r in rows)
    print('  %-22s %6d %7d %6d %8d %5d %6d %6d'
          % (name[:22], len(rows), len(rows) - ng, nu, nd, nb, nx, ns))
    return len(rows), len(rows) - ng, nu, nd, nb, nx, ns


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path')
    ap.add_argument('--snr', type=float, default=None,
                    help='add noise to this in-band SNR; omit for the capture as recorded')
    ap.add_argument('--recurse', action='store_true')
    ap.add_argument('--list-unidentified', action='store_true',
                    help='print every unidentified burst, not just the count')
    a = ap.parse_args()

    dirs = []
    if a.recurse:
        for root, _, fn in os.walk(a.path):
            if any(f.endswith('.iq') for f in fn):
                dirs.append(root)
    else:
        dirs = [a.path if os.path.isdir(a.path) else os.path.dirname(a.path) or '.']

    ul, dl = UplinkTest(), DownlinkTest()
    rng = np.random.default_rng(0)
    grand = np.zeros(7, int)
    for d in sorted(dirs):
        files = sorted(glob.glob(os.path.join(d, '*.iq')))
        if not files:
            continue
        fc, fs = read_meta(d)
        if fc is None:
            print('\n%s\n  no sidecar XML, skipped' % d)
            continue
        print('\n%s' % d)
        print('  centre %.1f MHz  %.1f MSa/s  %d file(s)%s'
              % (fc / 1e6, fs / 1e6, len(files),
                 '' if a.snr is None else '   noise added to %+.0f dB' % a.snr))
        print('  %-22s %6s %7s %6s %8s %5s %6s %6s'
              % ('file', 'bursts', 'on-grid', 'uplink', 'downlink', 'both',
                 'unid', 'short'))
        sub = np.zeros(7, int)
        allrows = []
        for f in files:
            sigma = 0.0
            if a.snr is not None:
                x = np.fromfile(f, dtype=np.complex64, count=2_000_000)
                pt = float(np.mean(np.abs(x) ** 2))
                sigma = np.sqrt(max(pt * 10 ** (-a.snr / 10) - pt, 0.0))
            rows = scan_file(f, fc, fs, sigma, rng, ul, dl)
            sub += np.array(report(os.path.basename(f), rows))
            allrows += rows
        print('  ' + '-' * 66)
        print('  %-22s %6d %7d %6d %8d %5d %6d %6d' % ('TOTAL', *sub))
        grand += sub
        roots = {}
        for f in files:
            pass
        if allrows:
            print('  channels seen (on-grid):   bursts  offset   width  duration')
            byc = {}
            for r in allrows:
                if r['kind'] == 'OFF-GRID':
                    continue
                byc.setdefault(r['chan'], []).append(r)
            # Sort by identified bursts first, then by count. The parked
            # uplink channel carries only tens of bursts against thousands of
            # downlink and hopping traffic, so ranking by raw count hides the
            # one channel a detection was actually made on.
            def rank(c):
                g = byc[c]
                ident = sum(r['kind'] in ('UPLINK', 'DOWNLINK', 'BOTH') for r in g)
                return (-ident, -len(g))
            for ch in sorted(byc, key=rank)[:12]:
                g = byc[ch]
                kinds = {}
                for r in g:
                    kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
                zc = [r['ul'] for r in g if r['ul']]
                # ZC correlation strength says whether the burst really fills
                # the 9 MHz the template spans: a 4.4 MHz signal correlated
                # against it keeps half the energy and reads ~3 dB down.
                ztxt = ('  zc %.0f dB %s' %
                        (float(np.median([z['snr'] for z in zc])),
                         '/'.join(str(x) for x in
                                  sorted({z['root'] for z in zc})))) if zc else ''
                print('     ch %d (%.1f MHz) %5d bursts %6.0f kHz %5.1f MHz %5.0f us  %s%s'
                      % (ch, ch + 0.5, len(g),
                         1e-3 * float(np.median([r['res'] for r in g])),
                         float(np.median([r['bw'] for r in g])) / 1e6,
                         1e6 * float(np.median([r['dur'] for r in g])),
                         ', '.join('%s %d' % (k.lower(), v)
                                   for k, v in sorted(kinds.items())), ztxt))
            off = [r for r in allrows if r['kind'] == 'OFF-GRID']
            if off:
                print('  off-grid (not a DJI channel, so not tested):')
                bym = {}
                for r in off:
                    bym.setdefault(round(r['centre'] / 1e6, 1), []).append(r)
                for mhz in sorted(bym, key=lambda m: -len(bym[m]))[:8]:
                    g = bym[mhz]
                    print('     %9.1f MHz  %5d bursts  %5.2f MHz wide  %5.0f us median'
                          % (mhz, len(g), float(np.median([r['bw'] for r in g])) / 1e6,
                             1e6 * float(np.median([r['dur'] for r in g]))))
    if len(dirs) > 1:
        print('\n  %-22s %6d %7d %6d %8d %5d %6d %6d' % ('ALL CAPTURES', *grand))
    return 0


if __name__ == '__main__':
    sys.exit(main())

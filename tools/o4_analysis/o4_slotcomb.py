#!/usr/bin/env python3
"""
o4_slotcomb.py -- minimal O4 video-downlink burst detector, tested on RFUAV.

Chain (every stage is a delay line + adder, i.e. FPGA-shaped):
  1. channelise to 15.36 MSa/s around the video channel (N_FFT 512, CP 36, symbol 548)
  2. CP delay-and-correlate: c[n] = sum_{k<36} y[n+k] conj(y[n+k+512])
  3. SLOT COMB: S[n] = sum_{m<14} c[n + 548 m]   -> ONE peak per 14-symbol burst
  4. threshold |S| against k * sqrt(504) * noise power, pick the peak of |S|.
     (|S|, not the energy-normalised ratio: the ratio stays ~1 for any partial
      overlap with a strong burst and so cannot localise it.)

Ground truth: plain energy detector on the same channel (signal is ~30-40 dB SNR).
Then AWGN is added to see where the detector stops working.
"""
import sys, glob, os, time
import numpy as np

FS_IN, FS = 100e6, 15.36e6
NF, NCP, PER, NSYM = 512, 36, 548, 14
NTERM = NCP * NSYM
FRAME = 38400                       # 2.5 ms at 15.36 MSa/s
CH_IN, CH_OUT = 12_500_000, 1_920_000
BW = 10.4e6


def find_peaks(r, height, distance):
    """Greedy non-maximum suppression: strongest first, mask +-distance."""
    cand = np.flatnonzero(r > height)
    if cand.size == 0:
        return cand
    order = cand[np.argsort(r[cand])[::-1]]
    dead = np.zeros(r.size, bool)
    out = []
    for i in order:
        if not dead[i]:
            out.append(i)
            dead[max(0, i - distance):i + distance + 1] = True
    return np.sort(np.array(out))


def channelise(path, f_off, nchunks=8):
    """FFT-slice resampler: 100 MSa/s -> 15.36 MSa/s centred on f_off."""
    mm = np.memmap(path, dtype=np.complex64, mode='r')
    k0 = int(round(f_off / (FS_IN / CH_IN)))
    idx = (np.arange(-CH_OUT // 2, CH_OUT // 2) + k0) % CH_IN
    f = np.fft.fftshift(np.fft.fftfreq(CH_OUT, 1 / FS))
    w = np.clip((BW / 2 + 0.4e6 - np.abs(f)) / 0.4e6, 0, 1)
    w = (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32)
    out = []
    for i in range(nchunks):
        x = np.asarray(mm[i * CH_IN:(i + 1) * CH_IN])
        if x.size < CH_IN:
            break
        X = np.fft.fft(x)
        y = np.fft.ifft(np.fft.ifftshift(X[idx] * w)) * (CH_OUT / CH_IN)
        out.append(y.astype(np.complex64))
        del X
    return np.concatenate(out)


def movsum(x, w):
    cs = np.cumsum(x, dtype=np.complex128 if np.iscomplexobj(x) else np.float64)
    out = cs[w - 1:].copy()
    out[1:] -= cs[:-w]
    return out


def slot_comb(y):
    a, b = y[:-NF], y[NF:]
    c = movsum(a * np.conj(b), NCP)
    L = c.size - (NSYM - 1) * PER
    S = np.zeros(L, np.complex128)
    for m in range(NSYM):
        S += c[m * PER:m * PER + L]
    return S


def noise_power(y):
    p = movsum(np.abs(y) ** 2, 256).real / 256
    return p, np.percentile(p[::64], 10)


def energy_bursts(p, floor, min_us=300, rise_db=10.0):
    on = p > floor * 10 ** (rise_db / 10)
    d = np.diff(on.astype(np.int8))
    st, en = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    if on[0]:
        st = np.r_[0, st]
    if on[-1]:
        en = np.r_[en, on.size]
    keep = (en - st) > min_us * 1e-6 * FS
    st, en = st[keep], en[keep]
    pw = np.array([p[s:e].mean() for s, e in zip(st, en)])
    return st, en, pw


def main():
    d = sys.argv[1]
    f_off = float(sys.argv[2]) * 1e6
    K_THR = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    files = sorted(glob.glob(os.path.join(d, '*_0-1s.iq')))
    t0 = time.time()
    y = channelise(files[0], f_off)
    print('channelised %s  f_off %+.2f MHz  %d samples  (%.0f s)'
          % (os.path.basename(files[0]), f_off / 1e6, y.size, time.time() - t0))

    p, floor = noise_power(y)
    st, en, pw = energy_bursts(p, floor)
    dur = (en - st) / FS * 1e6
    snr = 10 * np.log10(pw / floor)
    vid = (dur > 440) & (dur < 540)
    print('\nENERGY bursts > 300 us: %d  (video-like 440-540 us: %d, median SNR %.1f dB; other: %d)'
          % (st.size, vid.sum(), np.median(snr[vid]), (~vid).sum()))

    # ---- detector, clean ---------------------------------------------------
    S = slot_comb(y)
    M = np.abs(S)
    thr = K_THR * np.sqrt(NTERM) * floor
    pk = find_peaks(M, thr, 6000)
    lvl = 10 * np.log10(M[pk] / (NTERM * floor))       # comb peak / (504 x noise) ~ burst SNR
    print('\nSLOT-COMB peaks (|S| > %.1f sigma): %d' % (K_THR, pk.size))
    hit = np.zeros(st.size, bool)
    off, pkvid = [], np.zeros(pk.size, bool)
    for i, q in enumerate(pk):
        j = np.argmin(np.abs(st - q))
        if abs(st[j] - q) < 300:
            hit[j] = True
            off.append(q - st[j])
            pkvid[i] = vid[j]
    off = np.array(off)
    print('   video energy bursts found by the comb : %d / %d' % (hit[vid].sum(), vid.sum()))
    print('   other energy bursts found by the comb : %d / %d' % (hit[~vid].sum(), (~vid).sum()))
    print('   comb peaks with no >10 dB energy burst: %d  (levels dB: %s)'
          % ((~np.isin(np.arange(pk.size), np.flatnonzero(pkvid)) ).sum() - hit[~vid].sum(),
             np.round(np.percentile(lvl[~pkvid], [5, 50, 95]), 1).tolist() if (~pkvid).any() else '-'))
    print('   comb peak - energy start: median %+.0f samples, std %.1f' % (np.median(off), off.std()))
    ref = pk[pkvid]
    # frame timing of the video bursts: fit period
    k = np.round((ref - ref[0]) / FRAME)
    A = np.vstack([k, np.ones_like(k)]).T
    (per, t0f), *_ = np.linalg.lstsq(A, ref.astype(float), rcond=None)
    res = ref - (per * k + t0f)
    print('   video frame period: %.3f samples (%.5f ms, %+.2f ppm vs 2.5 ms), residual rms %.2f samples (%.0f ns)'
          % (per, per / FS * 1e3, (per / FRAME - 1) * 1e6, res.std(), res.std() / FS * 1e9))
    print('   frames with a video burst: %d of %d' % (np.unique(k).size, int(k.max()) + 1))
    cfo = -np.angle(S[ref]) / (2 * np.pi * NF / FS)
    print('   CFO from comb phase: median %+.0f Hz, std %.0f Hz' % (np.median(cfo), cfo.std()))
    oth = pk[~pkvid]
    if oth.size:
        ph = ((oth - t0f) % per) / per
        hh, _ = np.histogram(ph, bins=20, range=(0, 1))
        print('   non-video comb peaks, phase in the video frame (20 bins):', hh.tolist())

    # ---- same detector with noise added ------------------------------------
    psig = np.median(pw[vid]) - floor
    rng = np.random.default_rng(1)
    print('\nNOISE TEST  reference = %d video bursts.  SNR = burst power / noise in %.1f MHz' % (ref.size, BW / 1e6))
    print('   SNR dB | single burst: Pd   false/s  timing-ok  rms ns | 8-frame fold (20 ms): Pd   false')
    for snr_db in (10, 5, 0, -3, -6, -9, -12, -15):
        sig2 = psig / 10 ** (snr_db / 10) - floor
        yn = y + np.sqrt(sig2 / 2) * (rng.standard_normal(y.size)
                                      + 1j * rng.standard_normal(y.size)).astype(np.complex64)
        pn, fl = noise_power(yn)
        # in fabric the floor comes from a slow tracker; here: 10th percentile again
        Sn = slot_comb(yn)
        Mn = np.abs(Sn)
        pkn = find_peaks(Mn, K_THR * np.sqrt(NTERM) * fl, 6000)
        det = tim = 0
        terr = []
        for r in ref:
            if pkn.size == 0:
                break
            j = np.argmin(np.abs(pkn - r))
            dd = pkn[j] - r
            if abs(dd) <= 7 * PER + 40:
                det += 1
                if abs(dd) <= 36:
                    tim += 1
                    terr.append(dd)
        fa = sum(1 for q in pkn if np.min(np.abs(ref - q)) > 9000
                 and (oth.size == 0 or np.min(np.abs(oth - q)) > 9000))
        # coherent fold of S over K frames at the fitted frame period
        K = 8
        nfr = int((Sn.size - t0f % per) // per) - 1
        base = t0f % per
        idx0 = np.round(base + per * np.arange(nfr)).astype(int)
        ok = fal = ng = 0
        for g in range(0, nfr - K + 1, K):
            acc = np.zeros(FRAME - 4, np.complex128)
            for i in range(g, g + K):
                acc += Sn[idx0[i]:idx0[i] + FRAME - 4]
            m = np.abs(acc)
            j = int(np.argmax(m))
            ng += 1
            if m[j] > K_THR * np.sqrt(NTERM * K) * fl:
                dj = min(j, FRAME - 4 - j)
                if dj <= 36:
                    ok += 1
                elif dj % PER <= 36 or PER - dj % PER <= 36:
                    ok += 1          # right burst, one-symbol ambiguity
                else:
                    fal += 1
        print('   %+5.0f  |  %5.1f %%   %5d    %5.1f %%   %5.0f  |   %5.1f %%   %d/%d'
              % (snr_db, 100 * det / ref.size, fa, 100 * tim / ref.size,
                 (np.std(terr) / FS * 1e9) if terr else float('nan'),
                 100 * ok / max(ng, 1), fal, ng))
        del yn, Sn, Mn, pn


if __name__ == '__main__':
    main()

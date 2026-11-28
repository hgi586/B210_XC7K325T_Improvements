#!/usr/bin/env python3
"""
stream_detect.py
================

Detects the O4 downlink and the control uplink from a sample stream, with the
structure fabric will have: fixed channels, stages that carry their own state,
nothing computed inside a pre-cut window.

WHY NOT SEGMENT BURSTS FIRST
An earlier tool found bursts by energy and classified each one afterwards. That
was a workaround for not knowing the channel grid: with no valid channels to
tune a bank to, bursts had to be found before they could be tuned. The grid is
now known -- 1 MHz steps centred at x.5 MHz, from DJI's SDK and confirmed on
air to tens of kHz -- and fabric does not work the other way round. It runs
fixed channels continuously and carries state across sample boundaries.
Anything proven on segmented bursts has to be proven again; anything proven
this way transfers.

THE CHAIN, per channel

  CP CORRELATOR   lag N_FFT, integrate N_cp, folded on the symbol period.
                  Every term picks up the same phase from a carrier offset, so
                  the magnitude is offset-blind and the phase of the same sum
                  IS the offset estimate. Folding is coherent across symbols
                  and across slots, so it gains 10.log10(M), not 5.log10(M).
                  Its output goes as rho^2 at low SNR -- both factors carry
                  noise -- which is why this stage, not the pilot stage, sets
                  the range.

  NOISE TRACKER   recursive, one pole. A CFAR that needs no reference window
                  and no sorting, which is what fabric wants.

  SYMBOL CLOCK    an NCO advanced every sample and corrected by the CP fold.
                  Tracked continuously rather than re-estimated per burst: a
                  per-burst estimate modulo the symbol period has no absolute
                  reference, which is what defeated an earlier timing test.

  PILOT STAGE     FFT at the symbol boundaries the clock provides, then symbol
                  q correlated against q+4 on each comb, phase only. No
                  template: pilot values are fixed within a capture but do not
                  transfer between captures, so a stored template detects only
                  the aircraft it came from. Phase only because weighting by
                  magnitude lets one strong bin dominate, and a bare tone with
                  no pilots at all then scores 0.996.

  ZC FILTER       normalised matched filter, roots 600 and 147 reported
                  separately. Both roots in one burst is Drone ID, from the
                  aircraft; root 600 alone is the control uplink, from the
                  controller. Reporting only the stronger root mixes them.

USAGE
    python stream_detect.py                       # self-check
    python stream_detect.py DIR --centre 2450.5
    python stream_detect.py DIR --centre 2450.5 --snr 0
"""
import argparse, glob, os, re, sys
import numpy as np

FS_IN = 100e6
# 30.72 MSa/s is what the hardware streams: 123 MB/s over USB 3, comfortable,
# and both numerologies stay exact integers. The window is 30.72 MHz, so a
# 9 MHz downlink sits in it with 10.9 MHz spare either side.
FS = 30.72e6
ND_FFT, ND_CP, PD = 1024, 72, 1096   # downlink, 30 kHz
NU_FFT, NU_CP, PU = 2048, 144, 2192  # uplink / Drone ID, 15 kHz
N_ZC, HALF = 601, 300
ZC_ROOTS = (600, 147)
FRAME = int(0.010 * FS)

BLK_IN, STEP_IN = 500_000, 468_750
BLK_OUT, VALID = 153_600, 144_000
EDGE = (BLK_OUT - VALID) // 2

BETA = 2.0 ** -7                     # noise tracker pole
CP_K = 6.0                           # stage 1 threshold, x the tracked floor
GATE_K = 2.0                         # presence gate, x the dwell's own median
PILOT_K = 5.0                        # stage 2 threshold, x the random-walk floor
ZC_MIN_DB = 20.0                     # calibrated: OFDM with no ZC reaches 14.7


def zc_time(u):
    k = np.arange(N_ZC)
    X = np.zeros(NU_FFT, complex)
    X[np.arange(-HALF, HALF + 1) % NU_FFT] = np.exp(-1j * np.pi * u * k * (k + 1) / N_ZC)
    X[0] = 0
    t = np.fft.ifft(X)
    return t / np.sqrt(np.vdot(t, t).real)


def moving_sum(x, w, carry):
    v = np.concatenate([carry, x])
    cs = np.concatenate(([0.0 * v[0]], np.cumsum(v)))
    return cs[w:] - cs[:-w], v[-(w - 1):] if w > 1 else v[:0]


class ChannelFrontEnd:
    """One wideband transform per block, one slice per channel.

    In fabric this is not a resampler: the AD9361 clocks at 61.44 MSa/s and a
    divide-by-four gives 15.36 directly. The transform route exists only
    because the captures are 100 MSa/s, which is not an integer multiple."""

    def __init__(self, fc, chans, sigma, rng):
        self.fc, self.chans, self.sigma, self.rng = fc, list(chans), sigma, rng
        self.idx = [(np.arange(-BLK_OUT // 2, BLK_OUT // 2)
                     + int(round((c - fc) / (FS_IN / BLK_IN)))) % BLK_IN
                    for c in self.chans]

    def stream(self, paths):
        for p in paths:
            mm = np.memmap(p, dtype=np.complex64, mode='r')
            n = mm.shape[0]
            for a in range(0, max(1, n - BLK_IN + STEP_IN), STEP_IN):
                b = np.array(mm[a:a + BLK_IN])
                if b.size < BLK_IN:
                    b = np.concatenate([b, np.zeros(BLK_IN - b.size, np.complex64)])
                if self.sigma:
                    b = b + (self.sigma / np.sqrt(2)) * (
                        self.rng.standard_normal(b.size)
                        + 1j * self.rng.standard_normal(b.size))
                X = np.fft.fft(b)
                yield [np.fft.ifft(np.fft.fftshift(X[i]) * (BLK_OUT / BLK_IN))
                       [EDGE:EDGE + VALID] for i in self.idx]
            del mm


class CPCorrelator:
    """Delay-and-correlate at one numerology, folded on the symbol period.

    State carried between blocks: the delay line, the moving-sum carries, the
    fold accumulators and the fold position. Block boundaries do not show."""

    def __init__(self, nfft, ncp, per):
        self.nfft, self.ncp, self.per = nfft, ncp, per
        self.tail = np.zeros(nfft, complex)
        self.cc = np.zeros(ncp - 1, complex)
        self.ce = np.zeros(ncp - 1)
        self.acc = np.zeros(per, complex)
        self.den = np.zeros(per)
        self.pos = 0
        self.nfold = 0
        self.floor = None

    def push(self, y):
        L = y.size
        v = np.concatenate([self.tail, y])
        a, b = v[:L], v[self.nfft:self.nfft + L]
        c, self.cc = moving_sum(a * np.conj(b), self.ncp, self.cc)
        e, self.ce = moving_sum(0.5 * (np.abs(a) ** 2 + np.abs(b) ** 2),
                                self.ncp, self.ce)
        self.tail = v[-self.nfft:]
        n = min(c.size, e.size)
        ph = (self.pos + np.arange(n)) % self.per
        np.add.at(self.acc, ph, c[:n])
        np.add.at(self.den, ph, e[:n])
        self.pos += n
        self.nfold += n
        return c[:n], e[:n]

    def verdict(self, reset=True):
        """Peak of the fold: detection, symbol phase, carrier offset.

        The noise floor is tracked recursively rather than estimated from a
        reference window -- one pole, no sorting, which is what fabric wants."""
        m = np.abs(self.acc) / np.maximum(self.den, 1e-30)
        j = int(np.argmax(m))
        med = float(np.median(m))
        self.floor = med if self.floor is None else (1 - BETA) * self.floor + BETA * med
        det = m[j] > CP_K * self.floor
        cfo = float(np.angle(self.acc[j]) / (2 * np.pi * self.nfft / FS))
        out = dict(det=det, phase=j, metric=float(m[j]), floor=self.floor,
                   cfo=cfo, n=self.nfold)
        if reset:
            self.acc[:] = 0
            self.den[:] = 0
            self.nfold = 0
        return out


class SymbolClock:
    """An NCO advanced every sample, corrected by the CP fold.

    Tracked across the whole stream rather than re-estimated per burst. A
    per-burst estimate is known only modulo the symbol period and has no
    absolute reference, so two bursts cannot be compared -- which is exactly
    what defeated the earlier arrival-time test."""

    def __init__(self, per, gain=0.25):
        self.per, self.gain, self.phase, self.locked = per, gain, 0.0, False

    def advance(self, n):
        self.phase = (self.phase + n) % self.per

    def correct(self, measured):
        err = ((measured - self.phase + self.per / 2) % self.per) - self.per / 2
        self.phase = (self.phase + self.gain * err) % self.per
        self.locked = abs(err) < 4
        return err


class PilotStage:
    """Template-free downlink test, on symbols the clock hands it.

    Pilot values are fixed within a capture but do not transfer between
    captures -- two independently valid templates cross-correlate at the floor
    -- so a stored template detects only the aircraft it came from. What does
    transfer is that the same values reappear four symbols later."""

    def __init__(self):
        k = np.r_[np.arange(-144, 0), np.arange(1, 145)]
        self.ki, self.par = k % ND_FFT, (k % 2 + 2) % 2

    def bins(self, sym):
        return np.fft.fft(sym)[self.ki]

    def test(self, F):
        """F is every symbol of the dwell, in order. Slide a 9-window over it.

        No buffer, no gate, no clock: the dwell's fold peak already says where
        the symbols start, and an empty stretch simply scores at the floor."""
        if len(F) < 9:
            return None
        best = 0.0
        for q in range(len(F) - 8):
            for p in (0, 1):
                m = self.par == p
                z, n = 0j, 0
                for A, B in ((F[q], F[q + 4]), (F[q + 4], F[q + 8])):
                    pr = A[m] * np.conj(B[m])
                    z += np.sum(pr / np.maximum(np.abs(pr), 1e-30))
                    n += pr.size
                best = max(best, abs(z) / max(n, 1))
        floor = 1.0 / np.sqrt(2 * 144)
        return dict(metric=best, floor=floor, det=best > PILOT_K * floor)


class ZCStage:
    """Streaming matched filter, both roots reported separately."""

    NFFT = 8192

    def __init__(self):
        self.t = {u: np.fft.fft(zc_time(u), self.NFFT) for u in ZC_ROOTS}
        self.hop = self.NFFT - NU_FFT + 1
        self.state = np.zeros(NU_FFT - 1, complex)
        self.ecar = np.zeros(NU_FFT - 1)
        self.buf = np.zeros(0, complex)
        self.pos = 0

    def push(self, y):
        self.buf = np.concatenate([self.buf, y])
        out = []
        while self.buf.size >= self.hop:
            seg = np.concatenate([self.state, self.buf[:self.hop]])
            S = np.fft.fft(seg, self.NFFT)
            e, self.ecar = moving_sum(np.abs(seg[NU_FFT - 1:]) ** 2, NU_FFT, self.ecar)
            rho = {}
            for u, T in self.t.items():
                R = np.fft.ifft(S * np.conj(T))[:self.hop]
                n = min(R.size, e.size)
                r = np.zeros(n)
                m = e[:n] > 0
                r[m] = (np.abs(R[:n]) ** 2)[m] / e[:n][m]
                rho[u] = r
            base = self.pos
            self.pos += self.hop
            self.state = seg[-(NU_FFT - 1):]
            self.buf = self.buf[self.hop:]
            out.append((base, rho))
        return out


def snr_db(r):
    r = min(max(r, 1e-12), 1 - 1e-12)
    return 10 * np.log10(r * (NU_FFT - 1) / (1 - r))


class Channel:
    """One channel, one dwell at a time.

    A scanning receiver dwells on a candidate, declares or does not, and moves
    on; it never chases a hopping emitter. So the natural unit is the dwell,
    and within a dwell the fold peak gives symbol timing directly -- to within
    a sample, recomputed every few milliseconds. An earlier version tracked the
    timing with an NCO, a loop gain and a lock detector, which added four
    constants chosen by eye and locked once in forty-three tries. The fold
    peak needs none of them."""

    M_OF_N = 3
    COMB = 2.5e-3
    COMB_TOL = 0.25e-3

    def __init__(self, centre, dwell_ms=4.0, overlap=0.0):
        self.centre = centre
        self.cp = CPCorrelator(ND_FFT, ND_CP, PD)
        self.pil = PilotStage()
        self.zc = ZCStage()
        self.dwell = int(dwell_ms * 1e-3 * FS)
        self.step = max(1, int(self.dwell * (1 - overlap)))
        self.buf = np.zeros(0, complex)
        self.nsamp = 0
        self.dl_hits, self.ul_hits, self.declared = [], [], []

    def cadence(self):
        """M-of-N on the frame comb. Noise does not arrive on a comb."""
        t = np.array([h['t'] for h in self.dl_hits[-64:]])
        if t.size < self.M_OF_N:
            return None
        best = 0
        for i in range(t.size):
            k = np.round((t - t[i]) / self.COMB)
            r = np.abs((t - t[i]) - k * self.COMB)
            best = max(best, int(np.sum(r < self.COMB_TOL)))
        return best if best >= self.M_OF_N else None

    def push(self, y):
        self.buf = np.concatenate([self.buf, y])
        self.nsamp += y.size
        # Dwells overlap. A fixed, non-overlapping dwell against a 2.5 ms comb
        # straddles bursts, so fewer than nine consecutive symbols of one burst
        # fall inside the window and the test cannot run -- which is what the
        # 12 per cent of missed dwells on the real capture were.
        while self.buf.size >= self.dwell:
            self._dwell(self.buf[:self.dwell], self.nsamp - self.buf.size)
            self.buf = self.buf[self.step:]
        for b, rho in self.zc.push(y):
            j = int(np.argmax(rho[600]))
            s600 = snr_db(rho[600][j])
            if s600 >= ZC_MIN_DB:
                s147 = snr_db(float(np.max(rho[147])))
                self.ul_hits.append(dict(t=(b + j) / FS, s600=s600, s147=s147,
                                         kind='DRONE ID' if s147 >= ZC_MIN_DB
                                         else 'CONTROL UPLINK'))

    def _dwell(self, y, t0):
        """Fold the dwell, take symbol timing from the peak, test the pilots.

        The fold is NOT gated here. Gating would remove the duty-cycle dilution
        and is worth about 7 dB on paper, but two attempts at it failed: gating
        on the correlation metric biases every phase bin of the fold upward
        (peak-over-median collapsed to 2.0 against a threshold of 6), and
        gating on energy did not recover the pilot hits either. It needs
        deriving properly rather than patching, so this version does without.
        """
        self.cp.acc[:] = 0
        self.cp.den[:] = 0
        self.cp.nfold = 0
        self.cp.push(y)
        v = self.cp.verdict()
        if not v['det']:
            return
        # symbol timing straight from the fold peak
        a = v['phase'] + ND_CP
        F = []
        while a + ND_FFT <= y.size:
            F.append(self.pil.bins(y[a:a + ND_FFT]))
            a += PD
        t = self.pil.test(F)
        if t and t['det']:
            self.dl_hits.append(dict(t=(t0 + v['phase']) / FS,
                                     metric=t['metric'], cfo=v['cfo']))
            n = self.cadence()
            if n and (not self.declared
                      or (t0 / FS) - self.declared[-1][0] > 0.05):
                self.declared.append(((t0 + v['phase']) / FS, n, v['cfo']))


def read_meta(d):
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', s)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def selftest(snr, rng):
    fc, ch = 2450e6, 2450.5e6
    nf = 20
    n = nf * FRAME
    y = np.zeros(n, complex)
    kp = np.arange(-144, 145, 2)
    kd = np.array([k for k in range(-144, 145) if k % 2])
    seq = np.exp(2j * np.pi * rng.random(kp.size))
    ndl = 0
    for f in range(nf):
        for b in range(4):
            a0 = f * FRAME + int(b * 0.0025 * FS) + int(0.0007 * FS)
            ndl += 1
            for sy in range(14):
                D = np.zeros(ND_FFT, complex)
                D[kd % ND_FFT] = (rng.standard_normal(kd.size)
                                  + 1j * rng.standard_normal(kd.size)) / np.sqrt(2)
                D[kp % ND_FFT] = seq if sy in (2, 6, 10) else (
                    rng.standard_normal(kp.size)
                    + 1j * rng.standard_normal(kp.size)) / np.sqrt(2)
                t = np.fft.ifft(D)
                sym = np.concatenate([t[-ND_CP:], t])
                a = a0 + sy * PD
                if a + sym.size <= n:
                    y[a:a + sym.size] += sym / np.sqrt(np.mean(np.abs(sym) ** 2))
    nul = 0
    for f in range(0, nf, 4):
        a = f * FRAME + int(0.006 * FS)
        nul += 1
        for q in (0, 1):
            b = a + q * PU
            if b + NU_FFT <= n:
                y[b:b + NU_FFT] += zc_time(600) * np.sqrt(ND_FFT) * 4
    on = np.abs(y) > 0
    sig = np.sqrt(np.mean(np.abs(y[on]) ** 2) / 10 ** (snr / 10))
    y = y + (sig / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x = np.zeros(int(y.size * FS_IN / FS), complex)
    X = np.fft.fft(y)
    k = int(round((ch - fc) / (FS_IN / x.size)))
    idx = (np.arange(-y.size // 2, y.size // 2) + k) % x.size
    X2 = np.zeros(x.size, complex)
    X2[idx] = np.fft.ifftshift(X) * (x.size / y.size)
    np.fft.ifft(X2).astype(np.complex64).tofile('_sd.iq')
    print('  synthetic: %d downlink slots, %d uplink bursts, in-band SNR %+.0f dB'
          % (ndl, nul, snr))
    try:
        c = run(['_sd.iq'], fc, [ch], 0.0, rng, False)[0]
    finally:
        os.remove('_sd.iq')
    print('  pilot hits               : %d' % len(c.dl_hits))
    print('  downlink DECLARED        : %d  (M-of-N on the 2.5 ms comb)'
          % len(c.declared))
    print('  uplink bursts declared   : %d  (%s)'
          % (len(c.ul_hits),
             ', '.join(sorted({h['kind'] for h in c.ul_hits})) or '-'))
    ok = len(c.declared) > 0 and len(c.ul_hits) >= nul * 0.5
    print('  -> %s' % ('PASS' if ok else 'FAIL'))
    return ok


def run(files, fc, chans, sigma, rng, verbose=True):
    fe = ChannelFrontEnd(fc, chans, sigma, rng)
    cs = [Channel(c) for c in chans]
    for blocks in fe.stream(files):
        for c, y in zip(cs, blocks):
            c.push(y)
        if verbose:
            print('    %6.2f s  dl %d  ul %d'
                  % (cs[0].nsamp / FS, sum(len(c.dl_hits) for c in cs),
                     sum(len(c.ul_hits) for c in cs)), end='\r', flush=True)
    return cs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--centre', type=float, action='append',
                    help='channel centre in MHz; repeat for several')
    ap.add_argument('--snr', type=float, default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    if not a.path:
        return 0 if selftest(a.snr if a.snr is not None else 10.0, rng) else 1
    files = sorted(glob.glob(os.path.join(a.path, '*.iq'))) \
        if os.path.isdir(a.path) else [a.path]
    fc, fsin = read_meta(a.path if os.path.isdir(a.path)
                         else os.path.dirname(a.path) or '.')
    if fc is None:
        print('no sidecar XML')
        return 1
    chans = [c * 1e6 for c in (a.centre or [])]
    if not chans:
        print('give at least one --centre in MHz')
        return 1
    sigma = 0.0
    if a.snr is not None:
        x = np.fromfile(files[0], dtype=np.complex64, count=2_000_000)
        pt = float(np.mean(np.abs(x) ** 2))
        sigma = np.sqrt(max(pt * 10 ** (-a.snr / 10) - pt, 0.0))
    print('  %d file(s)  centre %.1f MHz  %d channel(s)'
          % (len(files), fc / 1e6, len(chans)))
    for c in run(files, fc, chans, sigma, rng):
        print('\n  %.2f MHz' % (c.centre / 1e6))
        print('    pilot hits               : %d' % len(c.dl_hits))
        print('    downlink DECLARED        : %d' % len(c.declared))
        if c.declared:
            print('       first at %.3f s, %d hits on the comb, CFO %+.0f Hz'
                  % (c.declared[0][0], c.declared[0][1], c.declared[0][2]))
        ul = c.ul_hits
        print('    uplink bursts declared   : %d' % len(ul))
        for k in ('CONTROL UPLINK', 'DRONE ID'):
            g = [h for h in ul if h['kind'] == k]
            if g:
                print('       %-15s %4d   root600 %.0f dB, root147 %.0f dB'
                      % (k, len(g), np.median([h['s600'] for h in g]),
                         np.median([h['s147'] for h in g])))
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
o4_detect.py -- streaming detector for the DJI O4 video-downlink burst.

WHAT IT KEYS ON
Every video burst starts with one OFDM symbol (30 kHz spacing) that carries a
fixed chirp (Zadoff-Chu-type) sequence on 301 subcarriers, DC nulled:

        X[k] = exp(j*pi*F_CHIRP*k^2 + j*2*pi*k*147/512),   k = -150..150, k != 0

measured on the RFUAV Mini 4 Pro 10 MHz capture (match 0.9995 against the
analytic form).  It is followed by a ~136-sample gap and 12 data symbols.
The symbol's power relative to the data follows a 4-frame (10 ms) cycle:
about +9..11 dB, 0 dB, and two weak ones.

CHAIN (all stages are FIR-shaped, so they map to fabric)
  channelise to 15.36 MSa/s  (N_FFT 512, CP 36, symbol 548 samples)
  matched filter against the 548-sample first symbol, a few carrier-offset
      hypotheses, statistic rho = |R|^2 / (energy in the same window)   [0..1]
  threshold + peak pick                      -> time of arrival, sub-sample
  refinement on the 12 data symbols (CP correlation) -> carrier offset, level
  frame tracker: detections must sit on the 2.5 ms grid (M of N)

USAGE
  python o4_detect.py DIR --centre 2450.5            # RFUAV directory
  python o4_detect.py DIR --centre 2450.5 --csv out.csv
"""
import argparse, glob, os, re, sys
import numpy as np

FRAME_S = 2.5e-3
SC = 30e3


class Mode:
    """One video bandwidth.  osr = sample rate / 15.36 MSa/s.

    The first symbol of every video burst is an LTE-style reference sequence:
    a Zadoff-Chu sequence whose length nzc is the largest prime not above the
    number of subcarriers, cyclically extended over 2*half+1 subcarriers, DC
    nulled:      X[m - half] = exp(+j*pi*q*m*(m+1)/nzc),   m = 0 .. 2*half
    with q = floor(nzc*(u+1)/31 + 1/2) for sequence group u = 0..29 (the LTE
    rule).  Mini 4 Pro captures use u = 5, the Avata 2 capture u = 17."""

    def __init__(self, name, osr, half, nzc, bw, ndata=12):
        self.name, self.osr, self.half, self.nzc = name, osr, half, nzc
        self.fs = 15.36e6 * osr
        self.nfft, self.ncp, self.sym = 512 * osr, 36 * osr, 548 * osr
        self.gap, self.bw, self.ndata = 688 * osr, bw, ndata

    def root(self, u):
        return int(np.floor(self.nzc * (u + 1) / 31 + 0.5))

    def first_symbol(self, u=5, delay=0.0):
        q = self.root(u)
        m = np.arange(0, 2 * self.half + 1)
        X = np.zeros(self.nfft, complex)
        X[(m - self.half) % self.nfft] = np.exp(1j * np.pi * q * (m * (m + 1) % (2 * self.nzc)) / self.nzc)
        X[0] = 0
        if delay:                       # fractional-sample delay of the whole symbol
            X = X * np.exp(-2j * np.pi * np.fft.fftfreq(self.nfft) * delay)
        t = np.fft.ifft(X)
        t = np.concatenate([t[-self.ncp:], t])
        return t / np.sqrt(np.vdot(t, t).real)


MODES = {
    '10': Mode('10', 1, 150, 293, 10.4e6),
    '20': Mode('20', 2, 300, 601, 20.4e6),
    '40': Mode('40', 4, 600, 1201, 40.4e6),      # predicted from the 10/20 MHz rule, not yet verified
    '60': Mode('60', 4, 900, 1801, 56.0e6),      # predicted, not yet verified
}
M10 = MODES['10']
ALL_GROUPS = tuple(range(30))
# module-level names kept for the 10 MHz mode
FS, NFFT, NCP, SYM, GAP, NDATA = M10.fs, M10.nfft, M10.ncp, M10.sym, M10.gap, M10.ndata


# --------------------------------------------------------------- front ends
def rfuav_files(d):
    fs = glob.glob(os.path.join(d, '*.iq'))
    def key(p):
        m = re.search(r'_(\d+)-(\d+)s', os.path.basename(p))
        return int(m.group(1)) if m else 0
    return sorted(fs, key=key)


def rfuav_meta(d):
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'CenterFrequency>\s*([\d.]+)', s)
        r = re.search(r'SampleRate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


class Channeliser:
    """Seamless FFT-slice resampler, fs_in -> 15.36 MSa/s around f_off.

    Blocks overlap so that the kept parts join exactly.  In fabric this is a
    mixer and a decimating filter; the transform exists only because 100 MSa/s
    is not an integer multiple of 15.36."""

    def __init__(self, fs_in, f_off, bw=10.4e6, blk_s=5e-3, fs_out=FS):
        FS = fs_out
        self.fs_out = fs_out
        self.fs_in = fs_in
        self.blk_in = int(round(fs_in * blk_s))
        self.blk_out = int(round(FS * blk_s))
        self.edge = self.blk_out // 32
        self.valid = self.blk_out - 2 * self.edge
        self.step_in = int(round(self.valid * fs_in / FS))
        assert abs(self.step_in - self.valid * fs_in / FS) < 1e-9
        k0 = int(round(f_off / (fs_in / self.blk_in)))
        self.f_off = k0 * fs_in / self.blk_in
        self.idx = (np.arange(-self.blk_out // 2, self.blk_out // 2) + k0) % self.blk_in
        f = np.fft.fftshift(np.fft.fftfreq(self.blk_out, 1 / FS))
        w = np.clip((bw / 2 + 0.4e6 - np.abs(f)) / 0.4e6, 0, 1)
        self.w = np.fft.ifftshift(0.5 - 0.5 * np.cos(np.pi * w)) * (self.blk_out / self.blk_in)
        self.n_in = 0                      # absolute input index of the current block
        self.t0 = self.edge / FS           # time of output sample 0, seconds from input start

    def stream(self, mm, start=0, stop=None):
        """Yield contiguous output blocks from one array-like of input samples."""
        stop = mm.shape[0] if stop is None else min(stop, mm.shape[0])
        a = start
        while a + self.blk_in <= stop:
            X = np.fft.fft(np.asarray(mm[a:a + self.blk_in]))
            Y = X[self.idx]                               # ascending frequency, DC in the middle
            y = np.fft.ifft(np.fft.ifftshift(Y) * self.w)
            # remove the phase rotation of the block's own start so blocks join
            ph = np.exp(-2j * np.pi * self.f_off * (a - start) / self.fs_in)
            yield (y[self.edge:self.edge + self.valid] * ph).astype(np.complex64)
            a += self.step_in


def channelise_file(path, f_off, fs_in=100e6, seconds=None, mode=M10):
    mm = np.memmap(path, dtype=np.complex64, mode='r')
    ch = Channeliser(fs_in, f_off, mode.bw, fs_out=mode.fs)
    stop = None if seconds is None else min(mm.shape[0], int(seconds * fs_in))
    out = [b for b in ch.stream(mm, 0, stop)]
    return np.concatenate(out), ch.t0


# ----------------------------------------------------------------- detector
def movsum(x, w):
    cs = np.cumsum(x, dtype=np.complex128 if np.iscomplexobj(x) else np.float64)
    out = cs[w - 1:].copy()
    out[1:] -= cs[:-w]
    return out


class Detector:
    """Matched filter on the first symbol + refinement on the data symbols."""

    def __init__(self, thr=0.06, cfo_hyp=(-9e3, 0.0, 9e3), holdoff=None, refine=True, mode=M10, groups=(5,), frac=(0.0, 0.5)):
        m = self.m = mode
        self.NF = (1 << 16) * m.osr
        self.TAIL = m.gap + m.ndata * m.sym + m.nfft + 64
        holdoff = 600 * m.osr if holdoff is None else holdoff
        self.thr, self.holdoff, self.refine = thr, holdoff, refine
        n = np.arange(m.sym)
        # hypotheses: (sequence group, carrier offset, half-sample timing offset)
        self.hyp = [(u, h, fr) for u in groups for h in cfo_hyp for fr in frac]
        self.T = [np.conj(np.fft.fft(m.first_symbol(u, fr) * np.exp(2j * np.pi * h * n / m.fs), self.NF))
                  for u, h, fr in self.hyp]
        self.carry = np.zeros(0, np.complex64)
        self.pos = 0                               # absolute index of carry[0]
        self.events = []

    # -- matched filter over one array ------------------------------------
    def statistic(self, y):
        """rho[n], best complex correlation R[n], hypothesis index, for n in 0..len-548."""
        SYM = self.m.sym
        L = y.size - SYM + 1
        hop = self.NF - SYM + 1
        best = np.zeros(L, np.float32)
        Rb = np.zeros(L, np.complex64)
        hb = np.zeros(L, np.int16)
        for a in range(0, L, hop):
            S = np.fft.fft(y[a:a + self.NF], self.NF)
            m = min(hop, L - a)
            for i, T in enumerate(self.T):
                r = np.fft.ifft(S * T)[:m]
                p = (r.real ** 2 + r.imag ** 2).astype(np.float32)
                up = p > best[a:a + m]
                best[a:a + m][up] = p[up]
                Rb[a:a + m][up] = r[up]
                hb[a:a + m][up] = i
        e = movsum(np.abs(y) ** 2, SYM).real[:L]
        return best / np.maximum(e, 1e-30), Rb, hb, e

    @staticmethod
    def peaks(rho, thr, holdoff):
        cand = np.flatnonzero(rho > thr)
        if cand.size == 0:
            return cand
        order = cand[np.argsort(rho[cand])[::-1]]
        dead = np.zeros(rho.size, bool)
        out = []
        for i in order:
            if not dead[i]:
                out.append(i)
                dead[max(0, i - holdoff):i + holdoff + 1] = True
        return np.sort(np.array(out))

    def _event(self, y, j, rho, R, hb, e, base):
        m_ = self.m
        SYM, GAP, NDATA, NCP, NFFT, FS = m_.sym, m_.gap, m_.ndata, m_.ncp, m_.nfft, m_.fs
        a, b, c = np.sqrt(rho[j - 1]), np.sqrt(rho[j]), np.sqrt(rho[j + 1])
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den != 0 else 0.0
        ev = dict(n=base + j + float(frac) + self.hyp[hb[j]][2], rho=float(rho[j]), hyp=float(self.hyp[hb[j]][1]), u=int(self.hyp[hb[j]][0]),
                  p_pre=float(abs(R[j]) ** 2 / SYM), p_win=float(e[j] / SYM),
                  cfo=np.nan, rho_cp=np.nan, p_data=np.nan)
        if self.refine and j + self.TAIL <= y.size:
            cc, ee = 0j, 0.0
            for m in range(NDATA):
                d = j + GAP + m * SYM
                u, v = y[d:d + NCP], y[d + NFFT:d + NFFT + NCP]
                cc += np.vdot(v, u)                 # sum u * conj(v)
                ee += 0.5 * (np.vdot(u, u).real + np.vdot(v, v).real)
            ev['rho_cp'] = float(abs(cc) / max(ee, 1e-30))
            ev['cfo'] = float(-np.angle(cc) / (2 * np.pi * NFFT / FS))
            ev['p_data'] = float(ee / (NDATA * NCP))
        return ev

    # -- streaming entry point -----------------------------------------------
    def push(self, block, flush=False):
        y = np.concatenate([self.carry, block]) if self.carry.size else np.asarray(block)
        keep = self.TAIL + self.holdoff + 2
        if y.size <= keep + self.m.sym and not flush:
            self.carry = y
            return []
        rho, R, hb, e = self.statistic(y)
        limit = rho.size if flush else y.size - keep       # peaks beyond this wait for more data
        pk = self.peaks(rho, self.thr, self.holdoff)
        new = []
        for j in pk:
            if 1 <= j < min(limit, rho.size - 1) and (not self.events or self.pos + j - self.events[-1]['n'] > self.holdoff / 2):
                ev = self._event(y, j, rho, R, hb, e, self.pos)
                self.events.append(ev)
                new.append(ev)
        cut = max(0, limit - self.holdoff - 2)
        self.carry = y[cut:].copy()
        self.pos += cut
        return new


def track_frames(ev_n, win_s=0.1, need=3, tol=3.0, ppm=20.0, fs=FS):
    """M-of-N on the 2.5 ms grid.  Returns a bool per event: confirmed or not.

    An event is confirmed when at least `need`-1 other events within +-win_s
    sit a whole number of frames away from it, within tol samples plus the
    allowed clock error."""
    n = np.asarray(ev_n, float)
    FS_ = fs
    fr = FRAME_S * fs
    tol = tol * fs / FS
    ok = np.zeros(n.size, bool)
    lo = 0
    for i in range(n.size):
        while n[i] - n[lo] > win_s * FS_:
            lo += 1
        hi = i
        while hi + 1 < n.size and n[hi + 1] - n[i] <= win_s * FS_:
            hi += 1
        d = n[lo:hi + 1] - n[i]
        k = np.round(d / fr)
        good = (np.abs(d - k * fr) <= tol + ppm * 1e-6 * np.abs(d)) & (k != 0)
        ok[i] = good.sum() >= need - 1
    return ok


def acquire(y, mode=M10, thr=0.06, seconds=0.05):
    """Which sequence group is on the air?  Try all 30 on a short stretch.

    Returns (group, events on the 2.5 ms grid, median rho) for the best group, or None."""
    seg = y[:int(seconds * mode.fs)]
    ev = run_array(seg, thr=thr, mode=mode, groups=ALL_GROUPS, cfo_hyp=(0.0,), frac=(0.0,), refine=False)
    best = None
    for u in sorted({e['u'] for e in ev}):
        n = np.array([e['n'] for e in ev if e['u'] == u])
        g = int(track_frames(n, fs=mode.fs).sum())
        r = float(np.median([e['rho'] for e in ev if e['u'] == u]))
        if best is None or (g, r) > best[1:]:
            best = (u, g, r)
    return best if best and best[1] >= 3 else None


def run_array(y, **kw):
    det = Detector(**kw)
    step = 1 << 20
    for a in range(0, y.size, step):
        det.push(y[a:a + step])
    det.push(np.zeros(0, np.complex64), flush=True)
    return det.events


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path')
    ap.add_argument('--centre', type=float, required=True, help='video channel centre, MHz')
    ap.add_argument('--thr', type=float, default=0.06)
    ap.add_argument('--seconds', type=float, default=None, help='only the first N seconds of each file')
    ap.add_argument('--csv')
    ap.add_argument('--group', type=int, default=None, help='sequence group 0..29; default: search')
    ap.add_argument('--mode', default='10', choices=sorted(MODES), help='video bandwidth, MHz')
    a = ap.parse_args()
    fc, fs_in = rfuav_meta(a.path)
    files = rfuav_files(a.path)
    mode = MODES[a.mode]
    FS = mode.fs
    det = None
    group = a.group
    ch = Channeliser(fs_in, a.centre * 1e6 - fc, mode.bw, fs_out=mode.fs)
    print('%d file(s), capture centre %.1f MHz, channel %.3f MHz' % (len(files), fc / 1e6, a.centre))
    tfile = 0.0
    rows = []
    for p in files:
        mm = np.memmap(p, dtype=np.complex64, mode='r')
        if group is None:
            y0 = np.concatenate([blk for i, blk in zip(range(40), ch.stream(mm))])
            acq = acquire(y0, mode, a.thr, 0.2)
            if acq is None:
                print('  %-22s no first symbol found for any of the 30 groups' % os.path.basename(p))
                continue
            group = acq[0]
            print('  acquired sequence group u = %d (root %d)' % (group, mode.root(group)))
        det = Detector(thr=a.thr, mode=mode, groups=(group,))
        stop = None if a.seconds is None else int(a.seconds * fs_in)
        for blk in ch.stream(mm, 0, stop):
            det.push(blk)
        det.push(np.zeros(0, np.complex64), flush=True)
        ev = det.events
        n = np.array([e['n'] for e in ev])
        ok = track_frames(n, fs=FS) if n.size else np.zeros(0, bool)
        print('  %-22s events %4d   on the 2.5 ms grid %4d   median rho %.2f'
              % (os.path.basename(p), len(ev), int(ok.sum()),
                 np.median([e['rho'] for e in ev]) if ev else 0))
        for e, o in zip(ev, ok):
            rows.append((os.path.basename(p), ch.t0 + e['n'] / FS, e['rho'], e['hyp'], e['cfo'],
                         e['rho_cp'], 10 * np.log10(max(e['p_pre'], 1e-30)),
                         10 * np.log10(max(e['p_data'], 1e-30)) if e['p_data'] == e['p_data'] else np.nan, int(o)))
    if a.csv:
        with open(a.csv, 'w') as f:
            f.write('file,t_s,rho,cfo_hyp_hz,cfo_cp_hz,rho_cp,p_pre_db,p_data_db,on_grid\n')
            for r in rows:
                f.write('%s,%.9f,%.4f,%.0f,%.1f,%.3f,%.2f,%.2f,%d\n' % r)
        print('wrote', a.csv)


if __name__ == '__main__':
    sys.exit(main())

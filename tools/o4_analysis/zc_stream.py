#!/usr/bin/env python3
"""
zc_stream.py
============

The same detection as zc_detect.py, arranged the way it would go into the
FPGA: a continuous sample stream through fixed-latency stages, each holding
its own state, with no block boundaries visible in the result.

    NCO            phase accumulator, table-driven, tunes one raster channel
    DECIMATOR      polyphase FIR, /8, 100 MSa/s -> 12.5 MSa/s
    CORRELATOR     overlap-save against the ZC symbol, fixed FFT, fixed hop
    CA-CFAR        sliding cell-averaging threshold, guard cells
    PEAKS          local maximum inside the guard window
    PAIRING        second peak one symbol period later -> TYPE A
    CFO            phase between the two peaks -> frequency error
    DEROTATE       baseband rotation by the measured CFO, then re-correlate
    INTERPOLATE    parabolic fit on |R|^2 -> sub-sample time of arrival

Everything runs in floating point. --bits quantises the sample stream and the
template so the same pipeline can be re-run toward a fixed-point design.

The result must match zc_detect.py; the difference is that this version has a
latency, a state, and no per-block noise estimate anywhere.

USAGE
    python zc_stream.py                          # synthetic self-check
    python zc_stream.py --snr -12                # synthetic at -12 dB
    python zc_stream.py DIR                      # every raster channel
    python zc_stream.py DIR --channel 2419.5     # one channel, much faster
    python zc_stream.py DIR --bits 12            # 12-bit sample path
"""
import argparse, glob, os, re, sys
from multiprocessing import Pool
import numpy as np
from scipy.signal import firwin, upfirdn

# ------------------------------------------------------------- constants ---
FS_IN     = 100e6
DECIM     = 8
FS_W      = FS_IN / DECIM                 # 12.5 MSa/s working rate
SCS       = 15000.0
N_ZC      = 601
HALF      = (N_ZC - 1) // 2
L_SYM     = int(round(FS_W / SCS))        # 833 samples per ZC symbol
T_SYM     = 1096 / 15.36e6                # 71.354 us, symbol period
P_SYM     = T_SYM * FS_W                  # 891.93 samples
PAIR_TOL  = 2
BLANK     = 850      # hold-off after a detection: wider than the sidelobes
                     # at +/-805, narrower than the 892-sample pair spacing
T_OFF     = (833 - 1) + (128 - 1) / (2 * 8)   # correlator + FIR group delay
RASTER    = 5.0e6
ANCHORS   = ((2.30e9, 2.55e9, 2414.5e6), (5.60e9, 5.95e9, 5736.5e6))

NFFT_OS   = 2048                          # overlap-save transform
HOP       = NFFT_OS - L_SYM + 1           # 1216 valid outputs per transform
CHUNK     = 1_000_000                     # input samples per pipeline push

CFAR_GUARD = 64                           # cells each side of the cell under test
CFAR_REF   = 128                          # reference cells each side
PFA        = 1e-9
ALPHA      = 2 * CFAR_REF * (PFA ** (-1.0 / (2 * CFAR_REF)) - 1.0)

FIR_TAPS  = 128


def q(x, bits):
    """Quantise to `bits` signed bits, full scale at the peak magnitude."""
    if not bits:
        return x
    s = np.max(np.abs(x)) or 1.0
    n = 2 ** (bits - 1) - 1
    return (np.round(x.real / s * n) + 1j * np.round(x.imag / s * n)) * (s / n)


def set_cpu(cores, low):
    """Pin this process (children inherit) and optionally drop its priority."""
    if cores:
        try:
            if os.name == 'nt':
                import ctypes
                m = 0
                for c in cores:
                    m |= 1 << c
                ctypes.windll.kernel32.SetProcessAffinityMask(
                    ctypes.windll.kernel32.GetCurrentProcess(), m)
            else:
                os.sched_setaffinity(0, set(cores))
            print(f'  cores: {sorted(cores)}')
        except Exception as e:
            print('  could not set affinity:', e)
    if low:
        try:
            if os.name == 'nt':
                import ctypes
                ctypes.windll.kernel32.SetPriorityClass(
                    ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
            else:
                os.nice(10)
            print('  priority: below normal')
        except Exception as e:
            print('  could not set priority:', e)


def cpu_args(ap):
    ap.add_argument('--cores', default=None,
                    help='pin to these cores, e.g. 2,3  (children inherit)')
    ap.add_argument('--jobs', type=int, default=1, help='parallel worker processes')
    ap.add_argument('--low', action='store_true', help='below-normal priority')


def cpu_apply(a):
    set_cpu([int(c) for c in a.cores.split(',')] if a.cores else None, a.low)


# -------------------------------------------------------------- template ---
def zc_template(u, bits=0):
    k = np.arange(N_ZC)
    X = np.exp(-1j * np.pi * u * k * (k + 1) / N_ZC)
    X[HALF] = 0                                        # DC punctured
    n = np.arange(L_SYM)
    f = (np.arange(-HALF, HALF + 1) * SCS)[:, None] / FS_W
    t = (X[:, None] * np.exp(2j * np.pi * f * n[None, :])).sum(axis=0)
    t = q(t, bits)
    return t / np.sqrt(np.vdot(t, t).real)


# ------------------------------------------------------------- stages ------
class NCO:
    """Table-driven phase accumulator. The 0.5 MHz raster makes the table short."""
    def __init__(self, df):
        den = int(round(FS_IN / np.gcd(int(round(abs(df))), int(FS_IN)))) if df else 1
        den = min(max(den, 1), 4000)
        self.tab = np.exp(-2j * np.pi * df * np.arange(den) / FS_IN).astype(np.complex64)
        self.n = 0

    def __call__(self, x):
        d = self.tab.size
        idx = (self.n + np.arange(x.size)) % d
        self.n = (self.n + x.size) % d
        return x * self.tab[idx]


class Decimator:
    """Polyphase FIR decimate-by-DECIM, carrying its own tail between pushes."""
    def __init__(self):
        self.h = firwin(FIR_TAPS, 0.9 / DECIM).astype(np.float64)
        self.tail = np.zeros(FIR_TAPS - 1, complex)
        self.skip = (FIR_TAPS - 1) // DECIM + 1

    def __call__(self, x):
        y = upfirdn(self.h, np.concatenate([self.tail, x]), 1, DECIM)
        self.tail = np.concatenate([self.tail, x])[-(FIR_TAPS - 1):]
        return y[self.skip:self.skip + x.size // DECIM] * DECIM


class Correlator:
    """Fixed-latency overlap-save: L-1 samples of state, HOP outputs per FFT."""
    def __init__(self, t):
        self.T = np.fft.fft(t, NFFT_OS)
        self.state = np.zeros(L_SYM - 1, complex)
        self.buf = np.zeros(0, complex)

    def __call__(self, x):
        self.buf = np.concatenate([self.buf, x])
        out = []
        while self.buf.size >= HOP:
            seg = np.concatenate([self.state, self.buf[:HOP]])
            out.append(np.fft.ifft(np.fft.fft(seg, NFFT_OS) * np.conj(self.T))[:HOP])
            self.state = seg[-(L_SYM - 1):]
            self.buf = self.buf[HOP:]
        return np.concatenate(out) if out else np.zeros(0, complex)


def cfar(p):
    """Cell-averaging CFAR with guard cells. Returns indices into p and the
    ratio of the cell to its local noise estimate. Cells within SPAN of either
    end are not evaluated; the caller carries a tail so none is lost."""
    span = CFAR_REF + CFAR_GUARD
    if p.size <= 2 * span + 1:
        return np.zeros(0, int), np.zeros(0)
    cs = np.concatenate(([0.0], np.cumsum(p)))
    i = np.arange(span, p.size - span)
    lead = cs[i - CFAR_GUARD] - cs[i - span]
    lag = cs[i + span + 1] - cs[i + CFAR_GUARD + 1]
    noise = (lead + lag) / (2 * CFAR_REF)
    hit = np.flatnonzero(p[i] > ALPHA * noise)
    return i[hit], p[i[hit]] / np.maximum(noise[hit], 1e-300)


# ---------------------------------------------------------------- engine ---
class Channel:
    """One raster channel: the whole chain plus detection bookkeeping."""
    def __init__(self, df, u, bits):
        self.nco, self.dec = NCO(df), Decimator()
        self.t = zc_template(u, bits)
        self.cor = Correlator(self.t)
        self.rtail = np.zeros(0, complex)
        self.bits = bits
        self.n_out = 0                      # working-rate samples emitted
        self.n_corr = 0                     # correlator outputs emitted
        self.ring = np.zeros(0, complex)    # recent channel samples, for derotation
        self.ring0 = 0
        self.pending = []                   # peaks awaiting a pair partner
        self.dets = []

    def push(self, x):
        y = self.dec(self.nco(x))
        y = q(y, self.bits)
        self.ring = np.concatenate([self.ring, y])[-8 * L_SYM:]
        self.ring0 = self.n_out + y.size - self.ring.size
        R = self.cor(y)
        self.n_out += y.size
        if R.size == 0:
            return
        span = CFAR_REF + CFAR_GUARD
        Rall = np.concatenate([self.rtail, R])
        base = self.n_corr - self.rtail.size
        self.n_corr += R.size
        self.rtail = Rall[-(2 * span + 1):]
        p = np.abs(Rall) ** 2
        idx, sn = cfar(p)
        for j, s_ in zip(idx, sn):
            lo = max(0, j - CFAR_GUARD)
            if p[j] >= p[lo:j + CFAR_GUARD + 1].max():
                self._peak(base + j, Rall[j], p, j, s_)

    def _peak(self, n, r, p, j, snr):
        # sub-sample time from a parabolic fit on |R|^2
        d = 0.0
        if 0 < j < p.size - 1:
            a, b, c = p[j - 1], p[j], p[j + 1]
            den = a - 2 * b + c
            if den != 0:
                d = float(np.clip(0.5 * (a - c) / den, -1, 1))
        for b in self.pending:
            if abs(b['n'] - n) < BLANK:          # sidelobe of an earlier peak
                if snr > b['snr']:
                    b.update(n=n, frac=d, r=r, snr=snr)
                return
        self.pending.append(dict(n=n, frac=d, r=r, snr=snr))
        self._reap(n)

    def _reap(self, now, flush=False):
        ready = [a for a in self.pending
                 if flush or now - a['n'] >= P_SYM + PAIR_TOL + 8]
        done, out = set(), []
        for a in ready:
            if id(a) in done:
                continue
            mate = next((b for b in self.pending
                         if b is not a and id(b) not in done
                         and abs((b['n'] - a['n']) - P_SYM) <= PAIR_TOL), None)
            done.add(id(a))
            if mate is not None:
                done.add(id(mate))
                dn = mate['n'] - a['n']
                dphi = np.angle(mate['r'] * np.conj(a['r']))
                cfo = dphi / (2 * np.pi * dn / FS_W)
                comb = abs(a['r']) + abs(mate['r'])
                gain = 20 * np.log10(comb / max(abs(a['r']), 1e-30))
                out.append(dict(kind='A', n=a['n'] + a['frac'] - T_OFF,
                                snr=10 * np.log10(max(a['snr'], 1e-30)) + gain,
                                cfo=cfo))
            else:
                out.append(dict(kind='B', n=a['n'] + a['frac'] - T_OFF,
                                snr=10 * np.log10(max(a['snr'], 1e-30)),
                                cfo=float('nan')))
        self.pending = [x for x in self.pending if id(x) not in done]
        self.dets += out

    def finish(self):
        self._reap(self.n_corr + 10 * L_SYM, flush=True)
        return self.dets


def refine(ch, det):
    """Baseband-rotate the stored samples by the measured CFO and re-correlate."""
    if not np.isfinite(det.get('cfo', float('nan'))):
        return det
    n0 = int(det['n']) - ch.ring0
    if n0 < 0 or n0 + L_SYM + 4 > ch.ring.size:
        return det
    w = ch.ring[n0 - 4:n0 + L_SYM + 4]
    if w.size < L_SYM + 8:
        return det
    rot = np.exp(-2j * np.pi * det['cfo'] * np.arange(w.size) / FS_W)
    w = w * rot
    c = np.array([abs(np.vdot(ch.t, w[k:k + L_SYM])) ** 2 for k in range(9)])
    j = int(np.argmax(c))
    if 0 < j < 8:
        den = c[j - 1] - 2 * c[j] + c[j + 1]
        if den:
            det['n'] = det['n'] - 4 + j + float(np.clip(0.5 * (c[j - 1] - c[j + 1]) / den, -1, 1))
    return det


# ------------------------------------------------------------------- I/O ---
def read_meta(path):
    d = path if os.path.isdir(path) else os.path.dirname(path) or '.'
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', s)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def iq_files(p):
    if os.path.isfile(p):
        return [p]
    return sorted(glob.glob(os.path.join(p, '*.iq')),
                  key=lambda q_: [int(s) if s.isdigit() else s
                                  for s in re.split(r'(\d+)', os.path.basename(q_))])


def raster(fc, fs):
    for lo, hi, a in ANCHORS:
        if lo <= fc <= hi:
            k0 = int(np.ceil((fc - fs / 2 + 4.6e6 - a) / RASTER))
            k1 = int(np.floor((fc + fs / 2 - 4.6e6 - a) / RASTER))
            return [a + k * RASTER for k in range(k0, k1 + 1)]
    return [fc]


def stream(files, sigma, rng):
    for f in files:
        x = np.memmap(f, dtype=np.complex64, mode='r')
        for a in range(0, x.shape[0], CHUNK):
            b = np.array(x[a:a + CHUNK])
            if sigma:
                b = b + (sigma / np.sqrt(2)) * (rng.standard_normal(b.size)
                                                + 1j * rng.standard_normal(b.size))
            yield b


def _one_channel(a):
    files, fc, ch_f, bits, sigma, seed = a
    rng = np.random.default_rng(seed)
    best = None
    for u in (1, N_ZC - 1):
        c = Channel(ch_f - fc, u, bits)
        for blk in stream(files, sigma, rng):
            c.push(blk)
        d = [refine(c, x) for x in c.finish()]
        if d and (best is None or max(x['snr'] for x in d) > best[1]):
            best = (u, max(x['snr'] for x in d), d)
    return ch_f, best


def run(files, fc, chans, bits, sigma, rng, jobs=1, verbose=True):
    tasks = [(files, fc, ch, bits, sigma, 100 + i) for i, ch in enumerate(chans)]
    if jobs > 1 and len(tasks) > 1:
        if verbose:
            print(f'    {len(tasks)} channel(s) over {jobs} worker(s)')
        with Pool(jobs) as pool:
            outs = pool.map(_one_channel, tasks)
    else:
        outs = []
        for i, t in enumerate(tasks):
            if verbose:
                print(f'    channel {i+1}/{len(tasks)}: {t[2]/1e6:.1f} MHz',
                      end='\r', flush=True)
            outs.append(_one_channel(t))
    return {ch: b for ch, b in outs if b}


def report(res, fs_note=''):
    if not res:
        print('\n  no ZC detections')
        return 0, 0
    print(f"\n  {'channel':>11} {'root':>5} {'TYPE A':>7} {'TYPE B':>7}"
          f" {'median SNR':>11} {'median CFO':>11}")
    tA = tB = 0
    for ch in sorted(res, key=lambda k: -len(res[k][2])):
        u, _, d = res[ch]
        A = [x for x in d if x['kind'] == 'A']
        B = [x for x in d if x['kind'] == 'B']
        tA += len(A); tB += len(B)
        cf = np.nanmedian([x['cfo'] for x in A]) if A else float('nan')
        sn = np.median([x['snr'] for x in d])
        print(f"  {ch/1e6:>8.1f} MHz {('+1' if u == 1 else '-1'):>5} {len(A):>7}"
              f" {len(B):>7} {sn:>8.1f} dB {cf/1e3 if A else float('nan'):>8.2f} kHz")
    print(f"\n  TYPE A (two consecutive ZC symbols) : {tA}")
    print(f"  TYPE B (single ZC symbol)          : {tB}{fs_note}")
    return tA, tB


# ------------------------------------------------------------- synthetic ---
def synth(fc, ch, n_a, n_b, snr_db, rng, dur=0.30):
    n = int(dur * FS_IN)
    t = zc_template(1)
    m = n // DECIM
    z = np.zeros(m, complex)
    slots = sorted(rng.choice(int(dur / 0.010) - 1, n_a + n_b, replace=False))
    for i, k in enumerate(slots):
        p = int(round((k * 0.010 + 0.002077) * FS_W))
        for s in ((0, 1) if i < n_a else (0,)):
            a = p + int(round(s * P_SYM))
            z[a:a + L_SYM] += t
    x = np.zeros(n, complex)
    x[::DECIM] = z
    h = firwin(FIR_TAPS, 0.9 / DECIM)
    x = np.convolve(x, h, 'same') * DECIM
    x = x * np.exp(2j * np.pi * (ch - fc) * np.arange(n) / FS_IN)
    n_on = (2 * n_a + n_b) * L_SYM * DECIM
    p_s = np.sum(np.abs(x) ** 2) / n_on
    sigma = np.sqrt(p_s * (FS_IN / 9.0e6) / 10 ** (snr_db / 10))
    x = x + (sigma / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return x.astype(np.complex64)


def selftest(snr_db, bits, rng):
    fc, ch, n_a, n_b = 2450e6, 2419.5e6, 9, 4
    print(f'  synthetic: {n_a} Type A + {n_b} Type B at {ch/1e6:.1f} MHz, '
          f'in-band SNR {snr_db:+.1f} dB' + (f', {bits}-bit path' if bits else ''))
    p = '_zs_tmp.iq'
    synth(fc, ch, n_a, n_b, snr_db, rng).tofile(p)
    try:
        res = run([p], fc, [ch], bits, 0.0, rng, jobs=1, verbose=False)
    finally:
        os.remove(p)
    gA, gB = report(res)
    ok = gA == n_a and gB == n_b
    print(f"\n  expected A={n_a} B={n_b}   detected A={gA} B={gB}   "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--snr', type=float, default=None)
    ap.add_argument('--channel', type=float, default=None, help='one channel, in MHz')
    ap.add_argument('--bits', type=int, default=0, help='quantise the sample path')
    cpu_args(ap)
    a = ap.parse_args()
    cpu_apply(a)
    rng = np.random.default_rng(0)
    if not a.path:
        return 0 if selftest(a.snr if a.snr is not None else 0.0, a.bits, rng) else 1
    files = iq_files(a.path)
    if not files:
        print(f'  no .iq under {a.path}'); return 1
    fc, fs = read_meta(a.path)
    if fc is None:
        fc, fs = 2450e6, FS_IN
        print('  no sidecar XML; assuming 2450 MHz, 100 MSa/s')
    chans = [a.channel * 1e6] if a.channel else raster(fc, fs)
    print(f'  {len(files)} file(s)  centre {fc/1e6:.1f} MHz  '
          f'{len(chans)} channel(s)  {FS_W/1e6:.2f} MSa/s working rate')
    sigma = 0.0
    if a.snr is not None:
        x = np.fromfile(files[0], dtype=np.complex64, count=4_000_000)
        pt = np.mean(np.abs(x) ** 2)
        sigma = np.sqrt(max(pt * 10 ** (-a.snr / 10) - pt, 0.0))
        print(f'  adding noise for --snr {a.snr:+.1f} dB')
    report(run(files, fc, chans, a.bits, sigma, rng, jobs=a.jobs))
    return 0


if __name__ == '__main__':
    sys.exit(main())

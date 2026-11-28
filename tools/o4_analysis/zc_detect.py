#!/usr/bin/env python3
"""
zc_detect.py
============

Detects the DJI O4 control uplink from the Zadoff-Chu sequence alone and
reports how many of each message form it found.

    TYPE A   two ZC symbols one symbol period apart   (7-symbol message)
    TYPE B   a single ZC symbol                       (8-symbol message)

No energy gating, no burst finder, no symbol indices, no thresholds to set.
A matched filter slides continuously over every raster channel; a detection
is a correlation peak, and the classification comes from whether a second
peak sits exactly one symbol period later.

The only parameter is --snr, which adds noise so the detector can be checked
against a known degradation.

SIGNAL CONSTANTS (compiled in, from the uplink characterisation)
    subcarrier spacing  15.000 kHz, LTE normal CP
    occupied            601 subcarriers, DC punctured, 9.000 MHz
    reference           Zadoff-Chu, N_zc = 601, root +-1
    symbol period       1096 samples at 15.36 MSa/s (71.35 us)
    channel raster      5 MHz, anchored x4.5 MHz at 2.4 GHz, x1.5 MHz at 5.8 GHz

USAGE
    python zc_detect.py                         # synthetic self-check
    python zc_detect.py --snr 5                 # synthetic at 5 dB in-band SNR
    python zc_detect.py DIR_OR_FILE             # real capture
    python zc_detect.py DIR_OR_FILE --snr -5    # real capture, noise added
"""
import argparse, glob, os, re, sys
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import maximum_filter1d

# ------------------------------------------------------------- constants ---
FS_CH      = 15.36e6          # per-channel rate
NFFT_SYM   = 1024             # N_FFT at FS_CH  (15.36e6 / 15000)
PERIOD     = 1096             # symbol period, N_FFT + N_cp
N_ZC       = 601
HALF       = (N_ZC - 1) // 2  # 300 subcarriers each side of DC
RASTER     = 5.0e6
ANCHORS    = ((2.30e9, 2.55e9, 2414.5e6), (5.60e9, 5.95e9, 5736.5e6))
ISM        = ((2400e6, 2483.5e6), (5725e6, 5850e6))   # the link has to be in band
PFA        = 1e-9             # per correlation cell
RHO_THR    = -np.log(PFA) / (NFFT_SYM - 1)   # normalised-MF threshold, level-independent
PAIR_TOL   = 3                # samples, tolerance on the 1096-sample spacing
SUPPRESS   = 700              # samples; ghost from an adjacent channel or the wrong root
B_SLOT     = 2.0703e-3        # Type B sits this far after Type A in the frame
B_TOL      = 200e-6           # slot window for accepting a single ZC
BLANK      = PERIOD - 56      # hold-off after a peak: covers the ZC autocorrelation
                              # sidelobes at ~+/-990, narrower than the 1096 pair spacing
BLK_IN     = 500_000          # input samples per block (multiple of 625 and 200)
OVERLAP    = 2048             # channel-rate samples discarded per block
DEC_NUM, DEC_DEN = 96, 625    # FS_CH / FS_IN for FS_IN = 100 MSa/s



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
def zc_symbol(u):
    """One ZC OFDM symbol, time domain, NFFT_SYM samples at FS_CH."""
    k = np.arange(N_ZC)
    z = np.exp(-1j * np.pi * u * k * (k + 1) / N_ZC)
    X = np.zeros(NFFT_SYM, complex)
    X[np.arange(-HALF, HALF + 1) % NFFT_SYM] = z
    X[0] = 0                                        # DC punctured
    x = np.fft.ifft(X)
    return x / np.sqrt(np.vdot(x, x).real)


# --------------------------------------------------------------- channels ---
def raster_channels(fc, fs):
    """Raster channels inside the capture whose 9 MHz occupancy also fits in the
    ISM band. A channel the link cannot legally use only contributes false
    alarms -- at 2.4 GHz that removes the capture edge above 2483.5 MHz."""
    for lo, hi, anchor in ANCHORS:
        if lo <= fc <= hi:
            k0 = int(np.ceil((fc - fs / 2 + FS_CH / 2 - anchor) / RASTER))
            k1 = int(np.floor((fc + fs / 2 - FS_CH / 2 - anchor) / RASTER))
            ch = [anchor + k * RASTER for k in range(k0, k1 + 1)]
            for blo, bhi in ISM:
                if blo <= fc <= bhi or blo <= ch[0] <= bhi:
                    ch = [c for c in ch if c - 4.5e6 >= blo and c + 4.5e6 <= bhi]
                    break
            return ch
    return [fc]


# ------------------------------------------------------------------- I/O ---
def read_meta(path):
    d = path if os.path.isdir(path) else os.path.dirname(path) or '.'
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        t = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', t)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', t)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def iq_files(path):
    if os.path.isfile(path):
        return [path]
    f = sorted(glob.glob(os.path.join(path, '*.iq')),
               key=lambda p: [int(s) if s.isdigit() else s
                              for s in re.split(r'(\d+)', os.path.basename(p))])
    return f


def blocks(paths, base0, noise_sigma, rng):
    """Yield (absolute_start_sample, block). Files are memory-mapped, so a
    worker never holds a whole capture in RAM."""
    ov_in = OVERLAP * DEC_DEN // DEC_NUM
    step = BLK_IN - 3 * ov_in          # guard at BOTH ends (the spectral slice is
    step -= step % DEC_DEN             # circular) plus an overlap, so a peak and
                                       # its adjacent-channel ghost share a block
    base = base0
    for p in paths:
        mm = np.memmap(p, dtype=np.complex64, mode='r')
        n = mm.shape[0]
        for a in range(0, max(1, n - ov_in), step):
            b = np.array(mm[a:a + BLK_IN])
            if b.size < BLK_IN // 4:
                break
            if noise_sigma:
                b = b + (noise_sigma / np.sqrt(2)) * (
                    rng.standard_normal(b.size) + 1j * rng.standard_normal(b.size)
                ).astype(np.complex64)
            yield base + a, b
        base += n
        del mm


# ------------------------------------------------------------- correlate ---
def channel_spectrum(Xf, fs, fc, ch):
    """Slice one raster channel out of a full-rate spectrum, resampled to FS_CH."""
    n_in = Xf.size
    n_out = int(round(n_in * DEC_NUM / DEC_DEN))
    if n_out < 4 * NFFT_SYM:
        return None
    k = int(round((ch - fc) / (fs / n_in)))
    idx = (np.arange(-n_out // 2, n_out // 2) + k) % n_in
    return np.fft.fftshift(Xf[idx]) * (n_out / n_in)


def peaks_of(rho, first_valid, cap=128):
    """Local maxima of the normalised matched filter above a fixed threshold."""
    mx = maximum_filter1d(rho, size=2 * BLANK + 1, mode='nearest')
    idx = np.flatnonzero((rho >= mx) & (rho > RHO_THR))
    idx = idx[(idx >= first_valid) & (idx < rho.size - first_valid)]
    if idx.size > cap:
        idx = idx[np.argsort(rho[idx])[-cap:]]
    return np.sort(idx)


def suppress(t, s, grp):
    """Drop any peak that a stronger one on another channel or root covers."""
    o = np.argsort(t, kind='stable')
    t, s, grp = t[o], s[o], grp[o]
    lo = np.searchsorted(t, t - SUPPRESS, 'left')
    hi = np.searchsorted(t, t + SUPPRESS, 'right')
    keep = np.ones(t.size, bool)
    for i in range(t.size):
        sl = slice(lo[i], hi[i])
        if np.any((grp[sl] != grp[i]) & (s[sl] > s[i])):
            keep[i] = False
    return t[keep], s[keep], grp[keep]


def frame_phase(t):
    """Modal 10 ms frame phase and how tightly the detections cluster on it.
    Near 1 means a real, frame-locked transmitter; near 1/sqrt(n) means noise."""
    if len(t) == 0:
        return float('nan'), float('nan')
    ph = (np.asarray(t, float) / FS_CH) % 0.010
    v = np.exp(2j * np.pi * ph / 0.010)
    return float(np.angle(v.mean()) / (2 * np.pi) * 10.0 % 10.0), float(abs(v.mean()))


def classify(times, snrs):
    """Pair peaks one symbol period apart. Returns (n_A, n_B, A_snr, B_snr)."""
    used, nA, nB, sA, sB = set(), 0, 0, [], []
    tA, tB = [], []
    t = np.asarray(times)
    for i, ti in enumerate(t):
        if i in used:
            continue
        j = np.flatnonzero((np.abs(t - (ti + PERIOD)) <= PAIR_TOL))
        j = [x for x in j if x not in used]
        if j:
            used.add(i); used.add(j[0]); nA += 1
            sA.append(0.5 * (snrs[i] + snrs[j[0]])); tA.append(ti)
        else:
            used.add(i); nB += 1; sB.append(snrs[i]); tB.append(ti)
    return nA, nB, sA, sB, tA, tB


# ---------------------------------------------------------------- engine ---
def scan(paths, base0, fc, fs, noise_sigma, seed, verbose=True):
    """Peak-pick and cross-channel suppress one slice of the capture."""
    rng = np.random.default_rng(seed)
    channels = raster_channels(fc, fs)
    T = {u: zc_symbol(u) for u in (1, N_ZC - 1)}
    keys = [(c, u) for c in channels for u in T]
    kidx = {k: i for i, k in enumerate(keys)}
    found = {k: {'t': [], 's': []} for k in keys}
    first_valid, nblk = OVERLAP, 0
    for base, blk in blocks(paths, base0, noise_sigma, rng):
        Xf = np.fft.fft(blk)
        bt, bs, bg = [], [], []
        for c in channels:
            Y = channel_spectrum(Xf, fs, fc, c)
            if Y is None:
                continue
            y = np.fft.ifft(Y)
            cs = np.concatenate(([0.0], np.cumsum(np.abs(y) ** 2)))
            en = cs[NFFT_SYM:] - cs[:-NFFT_SYM]
            for u, t in T.items():
                R = np.fft.ifft(Y * np.conj(np.fft.fft(t, Y.size)))
                rho = np.zeros(R.size)
                m = en > 0
                rho[:en.size][m] = (np.abs(R[:en.size]) ** 2)[m] / en[m]
                idx = peaks_of(rho, first_valid)
                if not idx.size:
                    continue
                r = np.clip(rho[idx], 0, 1 - 1e-12)
                bt.append(int(round(base * DEC_NUM / DEC_DEN)) + idx)
                bs.append(10 * np.log10(r * (NFFT_SYM - 1) / (1 - r)))
                bg.append(np.full(idx.size, kidx[(c, u)]))
        if bt:
            t, sn, g = suppress(np.concatenate(bt), np.concatenate(bs),
                                np.concatenate(bg))
            for tt, ss, gg in zip(t, sn, g):
                found[keys[gg]]['t'].append(int(tt))
                found[keys[gg]]['s'].append(float(ss))
        nblk += 1
        if verbose and nblk % 20 == 0:
            n = sum(len(d['t']) for d in found.values())
            print(f'    ... {nblk} blocks, {n} peaks kept', end='\r', flush=True)
    return found


def _scan_one(a):
    return scan(*a, verbose=False)


def run(paths, fc, fs, noise_sigma, rng, jobs=1, verbose=True):
    sizes = [os.path.getsize(p) // 8 for p in paths]
    base = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    if jobs > 1 and len(paths) > 1:
        # one task per file; each carries its own absolute sample offset
        parts = [([p], int(b), fc, fs, noise_sigma, 1000 + k)
                 for k, (p, b) in enumerate(zip(paths, base))]
        if verbose:
            print(f'    {len(parts)} file task(s) over {jobs} worker(s)')
        with Pool(jobs) as pool:
            outs = pool.map(_scan_one, parts)
        found = outs[0]
        for o in outs[1:]:
            for k, d in o.items():
                found[k]['t'] += d['t']
                found[k]['s'] += d['s']
    else:
        found = scan(paths, 0, fc, fs, noise_sigma, 7, verbose)

    res = []
    for (c, u), d in found.items():
        if not d['t']:
            continue
        o = np.argsort(d['t'])
        t = np.array(d['t'])[o]
        keep = np.r_[True, np.diff(t) > PERIOD // 3]
        t, sn = t[keep], np.array(d['s'])[o][keep]
        res.append((c, u, t, sn))
    strongest = {}
    for c, u, t, sn in res:
        if sn.size and sn.max() > strongest.get(c, (-1e9, None))[0]:
            strongest[c] = (sn.max(), u)
    out = []
    for c, u, t, sn in res:
        if strongest.get(c, (0, None))[1] != u:
            continue
        nA, nB, sA, sB, tA, tB = classify(t, sn)
        pA, kA = frame_phase(tA)
        out.append(dict(ch=c, u=u, nA=nA, n=len(t), tB=tB, sB=sB,
                        snrA=float(np.median(sA)) if sA else float('nan'),
                        phA=pA, kA=kA))
    return gate_type_b(out)


def gate_type_b(out):
    """A single ZC counts as Type B only if it lands in the Type B frame slot,
    B_SLOT after the Type A slot.  Without that test every false alarm is
    labelled Type B, because Type B is the default when pairing fails."""
    ref = max((r for r in out if r['nA']), key=lambda r: r['nA'], default=None)
    for r in out:
        keep_t, keep_s = [], []
        if ref is None:
            keep_t, keep_s = list(r['tB']), list(r['sB'])
        else:
            want = (ref['phA'] + B_SLOT * 1e3) % 10.0
            for t, sn in zip(r['tB'], r['sB']):
                ph = (t / FS_CH) % 0.010 * 1e3
                if abs((ph - want + 5.0) % 10.0 - 5.0) <= B_TOL * 1e3:
                    keep_t.append(t); keep_s.append(sn)
        r['rej'] = len(r['tB']) - len(keep_t)
        r['nB'] = len(keep_t)
        r['snrB'] = float(np.median(keep_s)) if keep_s else float('nan')
        r['phB'], r['kB'] = frame_phase(keep_t)
        r['ungated'] = ref is None
    return sorted(out, key=lambda x: -(x['nA'] * 2 + x['nB']))


def report(res):
    if not res:
        print('\n  no ZC detections')
        return
    print(f"\n  {'channel':>12}  {'root':>5}  {'TYPE A':>7}  {'TYPE B':>7}"
          f"  {'peaks':>6}  {'SNR A':>9}  {'SNR B':>9}  {'frame phase':>12}  {'lock':>5}")
    for r in res:
        u = '+1' if r['u'] == 1 else '-1'
        sa = f"{r['snrA']:.1f} dB" if r['nA'] else '-'
        sb = f"{r['snrB']:.1f} dB" if r['nB'] else '-'
        ph, k = (r['phA'], r['kA']) if r['nA'] else (r['phB'], r['kB'])
        print(f"  {r['ch']/1e6:>9.1f} MHz  {u:>5}  {r['nA']:>7}  {r['nB']:>7}"
              f"  {r['n']:>6}  {sa:>9}  {sb:>9}  {ph:>9.3f} ms  {k:>5.2f}")
    tA = sum(r['nA'] for r in res); tB = sum(r['nB'] for r in res)
    rej = sum(r.get('rej', 0) for r in res)
    ref = max((r for r in res if r['nA']), key=lambda r: r['nA'], default=None)
    if ref is not None:
        print(f"\n  Type A slot {ref['phA']:.3f} ms  ->  Type B accepted only at "
              f"{(ref['phA'] + B_SLOT*1e3) % 10:.3f} ms +/- {B_TOL*1e6:.0f} us")
    print(f"\n  TYPE A (two consecutive ZC symbols) : {tA}")
    print(f"  TYPE B (single ZC symbol)          : {tB}"
          + (f"   ({rej} single ZC rejected: outside the Type B slot)" if rej else "")
          + ("   [ungated: no Type A found]" if res and res[0].get('ungated') else ""))


# ------------------------------------------------------------- synthetic ---
def synth(fs, fc, ch, n_a, n_b, snr_db, rng, dur=0.30):
    """Capture with known Type A / Type B counts at a known in-band SNR."""
    n = int(dur * fs)
    sym = zc_symbol(1)
    m = int(round(n * DEC_NUM / DEC_DEN))
    up = np.zeros(m, complex)
    slots = sorted(rng.choice(int(dur / 0.010) - 1, n_a + n_b, replace=False))
    for i, k in enumerate(slots):
        ph = 0.002077 + (0.0 if i < n_a else B_SLOT)   # Type B has its own slot
        p = int(round((k * 0.010 + ph) * FS_CH))
        for q in ((0, 1) if i < n_a else (0,)):
            up[p + q * PERIOD:p + q * PERIOD + NFFT_SYM] += sym
    X = np.zeros(n, complex)
    kshift = int(round((ch - fc) / (fs / n)))
    X[(np.arange(-m // 2, m // 2) + kshift) % n] = np.fft.ifftshift(np.fft.fft(up)) * (n / m)
    x = np.fft.ifft(X)

    n_on = (2 * n_a + n_b) * NFFT_SYM * fs / FS_CH       # full-rate samples carrying a ZC
    p_s = np.sum(np.abs(x) ** 2) / n_on                  # mean power while a ZC is on
    sigma = np.sqrt(p_s * (fs / 9.0e6) / 10 ** (snr_db / 10))
    x = x + (sigma / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return x.astype(np.complex64)


def selftest(snr_db, rng):
    fs, fc, ch, n_a, n_b = 100e6, 2450e6, 2419.5e6, 9, 4
    print(f'  synthetic capture: {n_a} Type A + {n_b} Type B at '
          f'{ch/1e6:.1f} MHz, in-band SNR {snr_db:+.1f} dB')
    x = synth(fs, fc, ch, n_a, n_b, snr_db, rng)
    tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_zc_tmp.iq')
    x.tofile(tmp)
    try:
        res = run([tmp], fc, fs, 0.0, rng, jobs=1, verbose=False)
    finally:
        os.remove(tmp)
    report(res)
    gotA = sum(r['nA'] for r in res); gotB = sum(r['nB'] for r in res)
    ok = gotA == n_a and gotB == n_b
    print(f'\n  expected  A={n_a}  B={n_b}   detected  A={gotA}  B={gotB}   '
          f'{"PASS" if ok else "FAIL"}')
    return ok


# ------------------------------------------------------------------ main ---
def main():
    p = argparse.ArgumentParser(description=__doc__.split('SIGNAL')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('path', nargs='?', help='IQ file or directory (omit for self-check)')
    p.add_argument('--snr', type=float, default=None,
                   help='in-band SNR in dB: synthetic level, or noise added to a capture')
    cpu_args(p)
    a = p.parse_args()
    cpu_apply(a)
    rng = np.random.default_rng(0)

    if not a.path:
        return 0 if selftest(a.snr if a.snr is not None else 10.0, rng) else 1

    files = iq_files(a.path)
    if not files:
        print(f'  no .iq files under {a.path}'); return 1
    fc, fs = read_meta(a.path)
    if fc is None:
        fc, fs = 2450e6, 100e6
        print('  no sidecar XML found; assuming 2450 MHz, 100 MSa/s')
    print(f'  {len(files)} file(s)   centre {fc/1e6:.1f} MHz   {fs/1e6:.1f} MSa/s')
    print(f'  raster channels: '
          f'{", ".join(f"{c/1e6:.1f}" for c in raster_channels(fc, fs))} MHz')

    sigma = 0.0
    if a.snr is not None:
        x = np.fromfile(files[0], dtype=np.complex64, count=4_000_000)
        p_tot = np.mean(np.abs(x) ** 2)
        sigma = np.sqrt(max(p_tot * 10 ** (-a.snr / 10) - p_tot, 0.0))
        print(f'  adding noise for --snr {a.snr:+.1f} dB '
              f'(sigma {sigma:.3g} against capture rms {np.sqrt(p_tot):.3g})')
    report(run(files, fc, fs, sigma, rng, jobs=a.jobs))
    return 0


if __name__ == '__main__':
    sys.exit(main())

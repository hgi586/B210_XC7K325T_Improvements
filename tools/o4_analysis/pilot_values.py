#!/usr/bin/env python3
"""
pilot_values.py
===============

Decide whether the comb-2 pilot VALUES are fixed from burst to burst, and
recover them if they are.

BACKGROUND
----------
A separate scan located the pilots by amplitude stability: even subcarriers,
in symbols 2, 6 and 10 of each 14-symbol slot.  That test is phase-blind, so
it found WHERE the pilots are and nothing about what they carry.

The values matter because of what they would buy.  If they are static, they
form a matched-filter template present in three symbols of every burst -
roughly a thousand pilot symbols per second - and the detector gains the full
coherent processing gain.  If instead they are scrambled per slot, as LTE and
NR do by seeding a Gold generator from the slot number, they remain perfectly
good for channel estimation but are useless as a fixed template.

WHY A DIFFERENTIAL IS NEEDED
----------------------------
The receiver sees Y[k] = H[k].X[k] with H unknown, and every burst carries its
own arbitrary phase, so averaging Y[k] across bursts converges to zero
whatever the pilots are.  Differencing along the comb fixes both:

    D[k] = Y[k].conj(Y[k-2]) = H[k].conj(H[k-2]) . X[k].conj(X[k-2])

Two subcarriers apart is 60 kHz at 30 kHz spacing, over which any realistic
channel is smooth, so the H term is nearly constant and contributes a fixed
phase that the magnitude discards.  The burst's own phase cancels in the same
product.  What survives is the pilot differential, which averages coherently
across bursts if - and only if - the pilot values repeat.

THE TEST
--------
    coherence = | mean over bursts of D[k]/|D[k]| |   averaged over k

        near 1          -> pilot values are FIXED
        near 1/sqrt(N)  -> pilot values change every burst

Data subcarriers (the odd ones) and non-pilot symbols are measured the same
way as controls: they must sit at the floor.  If they do not, the burst
alignment is wrong rather than the pilots being interesting.

USAGE
    python3 pilot_values.py --selftest
    python3 pilot_values.py DIR --fs 100e6 --nfft 3334 --ncp 234 \\
        --select-bw 15 25 --pilot-syms 2 6 10 --comb 2 --max-files 3 \\
        --out pilots.npz
"""

import argparse, glob, os, re, sys
import numpy as np


def centre_trim(arrs, w):
    """
    Trim each occupied-subcarrier array to width w, aligning ABSOLUTE bins.

    Bins are extracted centred on DC, so an array of size n spans absolute
    bins c-n//2 .. c-n//2+n-1, and element j sits at absolute bin
    c - n//2 + j.  Different bursts have different widths, so taking the
    first w elements of each (arr[:w]) lines up element INDEX rather than
    FREQUENCY - comparing unrelated subcarriers and inverting comb parity
    between bursts.

    To make absolute bins coincide, start the window at c - w//2, which is
    element (n//2 - w//2).  No parity adjustment is needed or wanted: forcing
    that offset even shifts the window by one bin and flips the comb.
    """
    out = []
    for a in arrs:
        lo = a.size//2 - w//2
        lo = max(0, min(lo, a.size - w))
        out.append(a[lo:lo+w])
    return out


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
        b = min(a+blk*chunk_blocks, n); nb=(b-a)//blk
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
        elif on and v < lo: on=False; out.append((st*blk, i*blk))
    if on: out.append((st*blk, bp.size*blk))
    ml, gp = int(min_us*1e-6*fs), int(merge_us*1e-6*fs); mg=[]
    for s, t in out:
        if mg and s-mg[-1][1] < gp: mg[-1]=(mg[-1][0], t)
        else: mg.append((s, t))
    return [(int(a), int(b)) for a, b in mg if b-a >= ml]


def read_slice(path, dtype, a, b):
    mm = np.memmap(path, dtype=dtype, mode='r')
    seg = np.asarray(mm[2*a:2*b], np.float32); del mm
    return seg.view(np.complex64)


def estimate_band(x, fs, nfft=2048, frac=0.45):
    if x.size < nfft*2:
        nfft = max(256, 1 << int(np.log2(max(256, x.size//2))))
    w = np.hanning(nfft).astype(np.float32); acc=np.zeros(nfft); n=0
    for i in range(0, x.size-nfft, nfft//2):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i:i+nfft]*w)))**2; n+=1
    if n == 0: return 0.0, fs
    psd = 10*np.log10(acc/n+1e-30)
    f0, pk = np.percentile(psd, 20), np.percentile(psd, 95)
    if pk-f0 < 3: return 0.0, fs
    m = np.r_[psd > f0+frac*(pk-f0)]*1; m=np.r_[m,m]
    best=(0,0,0); run=0
    for i,v in enumerate(m):
        run = run+1 if v else 0
        if run > best[0]: best=(run, i-run+1, i)
    L,a,b = best
    if L == 0 or L >= nfft: return 0.0, fs
    return float((((a+b)/2.)%nfft - nfft/2)*fs/nfft), float(L*fs/nfft)


def shift_dc(x, fs, f0):
    if not f0: return x
    n = np.arange(x.size, dtype=np.float64)
    return (x*np.exp(-2j*np.pi*f0*n/fs)).astype(np.complex64)


def symbol_starts(x, nfft, ncp):
    N, W = nfft, max(16, ncp//2)
    if x.size <= N+W+4: return []
    p = x[:-N]*np.conj(x[N:])
    cs = np.cumsum(np.insert(p,0,0)); R = cs[W:]-cs[:-W]
    e = np.cumsum(np.insert(np.abs(x[:-N])**2+np.abs(x[N:])**2,0,0))
    E = (e[W:]-e[:-W])/2
    M = np.abs(R)/np.maximum(E, 0.05*np.median(E)+1e-20)
    period = N+ncp; nf = M.size//period
    d0 = int(np.argmax(M[:min(M.size,2*period)])) if nf < 2 else \
         int(np.argmax(M[:nf*period].reshape(nf,period).sum(axis=0)))
    out, i = [], 0
    while d0+ncp+i*period+N <= x.size:
        out.append(d0+ncp+i*period); i += 1
    return out


def _finetune(x, nfft, ncp, enabled=True):
    if not enabled:
        return x
    return apply_cfo(x, fine_cfo(x, nfft, ncp), nfft)


def fine_cfo(x, nfft, ncp):
    """
    Residual carrier offset from the cyclic prefix, in subcarriers.

    The coarse centre from estimate_band comes off a 2048-point PSD, so at
    100 MSa/s its resolution is ~49 kHz - about +/-0.8 subcarriers of error at
    30 kHz spacing.  For a parked channel that is a fixed offset and harmless.
    For a HOPPING one each burst is estimated independently, so the bin grid
    shifts randomly between bursts and any comb structure is scrambled before
    it can be measured.  The CP correlation phase pins it down far better:
    arg(R) = -2.pi.eps, unambiguous over +/-0.5 subcarriers.
    """
    N, W = nfft, max(16, ncp//2)
    if x.size <= N + W + 4:
        return 0.0
    p = x[:-N]*np.conj(x[N:])
    cs = np.cumsum(np.insert(p, 0, 0)); R = cs[W:]-cs[:-W]
    e = np.cumsum(np.insert(np.abs(x[:-N])**2+np.abs(x[N:])**2, 0, 0))
    E = (e[W:]-e[:-W])/2
    M = np.abs(R)/np.maximum(E, 0.05*np.median(E)+1e-20)
    period = N+ncp; nf = M.size//period
    if nf < 1:
        return 0.0
    # sum the correlation at every CP position, then take its phase
    d0 = int(np.argmax(M[:min(M.size, 2*period)])) if nf < 2 else \
         int(np.argmax(M[:nf*period].reshape(nf, period).sum(axis=0)))
    acc = 0j
    for i in range(nf):
        a = d0 + i*period
        if a+W <= R.size:
            acc += R[a]
    if acc == 0:
        return 0.0
    return float(-np.angle(acc)/(2*np.pi))


def apply_cfo(x, eps, nfft):
    if not eps:
        return x
    n = np.arange(x.size, dtype=np.float64)
    return (x*np.exp(-2j*np.pi*eps*n/nfft)).astype(np.complex64)


def burst_symbols(x, nfft, ncp, nocc, max_sym=20):
    st = symbol_starts(x, nfft, ncp)[:max_sym]
    c = nfft//2; h = nocc//2
    bins = np.arange(c-h, c-h+nocc); out=[]
    for s in st:
        if s+nfft > x.size: break
        out.append(np.fft.fftshift(np.fft.fft(x[s:s+nfft]))[bins])
    return out


# ------------------------------------------------------------------ test ----
def comb_diff(Y, offset, comb):
    """
    Differential along the comb: D[j] = Y[k_j] . conj(Y[k_{j-1}]) where the
    k_j are the comb subcarriers starting at `offset`, spaced `comb` apart.
    Unit modulus, so only phase structure remains.
    """
    idx = np.arange(offset, Y.size, comb)
    if idx.size < 8:
        return None
    v = Y[idx]
    d = v[1:]*np.conj(v[:-1])
    return (d/(np.abs(d)+1e-30)).astype(np.complex128)


def coherence(Ds, derotate=True, iters=3):
    """|mean over bursts| per element, then averaged.  Floor is 1/sqrt(n).

    Each burst is derotated by its own common phase before averaging.

    A per-burst timing offset or residual carrier error rotates the WHOLE
    differential by one angle. Averaging without removing it discards most of
    the coherence in every burst equally, which is why the measured values sat
    near 0.12-0.23 with an implied per-burst error of 99-117 degrees even in a
    30 dB capture -- far too large for thermal noise, and flat across the band
    where an SNR limit would taper toward the edges.

    The common phase is estimated from each burst's correlation with the
    running mean, over 144-391 elements, so it is well determined even when
    the raw coherence looks poor: what looks poor IS the phase.  Two or three
    passes converge.  Set derotate=False for the unaligned figure."""
    if len(Ds) < 4:
        return None
    M = np.array(Ds)
    n, m = M.shape
    A = np.mean(M, axis=0)
    if not derotate:
        return float(np.mean(np.abs(A))), float(1 / np.sqrt(n)), A
    for _ in range(iters):
        ref = A / (np.abs(A) + 1e-30)
        ph = np.sum(M * np.conj(ref), axis=1)
        ph /= (np.abs(ph) + 1e-30)
        A = np.mean(M * np.conj(ph)[:, None], axis=0)
    # Derotating aligns NOISE as well as signal: each burst's phase estimate
    # carries an error of about 1/sqrt(m), so on pure noise the derotated
    # coherence settles near 1/sqrt(m) rather than 1/sqrt(n). Measured on
    # random phases: m=144,n=1500 gives 0.084 against sqrt(1/n+1/m)=0.087;
    # m=391,n=1500 gives 0.057 against 0.057. Without this correction the
    # alignment manufactures a 3x "significant" result from noise.
    floor = float(np.sqrt(1.0 / n + 1.0 / m))
    return float(np.mean(np.abs(A))), floor, A


def coherent_average(Ys, iters=4):
    """Average each subcarrier across bursts FIRST, then take the differential.

    The alternative -- the differential per burst, then averaged -- forms a
    product of two noisy values and pays squaring loss before any averaging
    happens. Averaging while the noise is still additive and differencing clean
    values afterwards is worth nothing at 0 dB per subcarrier and a great deal
    below it: measured against a known template at 300 bursts, quality goes
    0.61 -> 0.99 at -10 dB/sc and 0.25 -> 0.95 at -15 dB/sc.

    The per-burst common phase must come off before averaging, which is
    circular at the first step, so it iterates: rough mean, estimate each
    burst's phase against it, re-average. Four passes converge.

    Returns the averaged per-subcarrier values (still p[k].H[k])."""
    Y = np.array(Ys)
    n, m = Y.shape
    nz = 1 << int(np.ceil(np.log2(max(64, 8 * m))))
    A = np.mean(Y, axis=0)
    for _ in range(iters):
        ref = A / (np.abs(A) + 1e-30)
        P = Y * np.conj(ref)
        # Per-burst alignment must remove a DELAY, not just a phase: a timing
        # offset is a linear phase across subcarriers. Differencing first
        # converts that ramp to a constant, which is why the per-burst
        # differential is robust to it and a plain coherent average is not --
        # measured on a synthetic with real burst timing, averaging with only a
        # constant phase removed scored 0.76 against the true sequence where
        # the differential scored 0.99. The ramp is the DFT peak of P.
        F = np.fft.fft(P, nz, axis=1)
        j = np.argmax(np.abs(F), axis=1)
        k = np.arange(m)
        corr = np.exp(-2j * np.pi * j[:, None] * k[None, :] / nz)
        ph = np.sum(P * corr, axis=1)
        ph /= (np.abs(ph) + 1e-30)
        A = np.mean(Y * corr * np.conj(ph)[:, None], axis=0)
    return A


def coherence_avgfirst(Ys, offset, comb):
    """Method B coherence: coherent per-subcarrier average, then differential.

    The figure of merit is the consistency of the averaged estimate, so it is
    computed by splitting the bursts in two and correlating the two halves --
    that is a genuine measure of repeatability, with the same 1/sqrt(n) style
    floor, rather than a per-burst statistic."""
    if len(Ys) < 8:
        return None
    n = len(Ys)
    h = n // 2
    def dif(A):
        idx = np.arange(offset, A.size, comb)
        if idx.size < 8:
            return None
        v = A[idx]
        d = v[1:] * np.conj(v[:-1])
        return d / (np.abs(d) + 1e-30)
    d1, d2 = dif(coherent_average(Ys[:h])), dif(coherent_average(Ys[h:]))
    if d1 is None or d2 is None:
        return None
    m = d1.size
    full = dif(coherent_average(Ys))
    coh = float(abs(np.mean(d1 * np.conj(d2))))
    return coh, float(np.sqrt(1.0 / m)), full


def run_test(bursts, pilot_syms, comb, max_sym, method='A'):
    """Coherence for pilot comb, the other comb phase, and non-pilot symbols."""
    res = {}
    for si in range(max_sym):
        for off in range(comb):
            if method == 'B':
                Ys = [b[si] for b in bursts if len(b) > si]
                c = coherence_avgfirst(Ys, off, comb)
                if c is None: continue
                res[(si, off)] = dict(coh=c[0], floor=c[1], mean=c[2],
                                      n=len(Ys), raw=float('nan'),
                                      avg=coherent_average(Ys))
                continue
            Ds = [comb_diff(b[si], off, comb) for b in bursts if len(b) > si]
            Ds = [d for d in Ds if d is not None]
            c = coherence(Ds)
            if c is None: continue
            c0 = coherence(Ds, derotate=False)
            res[(si, off)] = dict(coh=c[0], floor=c[1], mean=c[2], n=len(Ds),
                                  raw=c0[0] if c0 else float('nan'))
    return res


# -------------------------------------------------------------- self-test ---
def selftest():
    print("SELF-TEST - are the pilot values fixed or per-burst?\n")
    rng = np.random.default_rng(0)
    N, NCP, OCC = 3334, 234, 613
    PSYMS, COMB, NSYM = (2, 6, 10), 2, 14
    occ = np.arange(N//2-OCC//2, N//2-OCC//2+OCC)
    qam16 = (np.array([-3,-1,1,3])[:,None]+1j*np.array([-3,-1,1,3])[None,:]).ravel()
    qam16 = qam16/np.sqrt((np.abs(qam16)**2).mean())
    npil = len(range(0, OCC, COMB))
    FIXED = (rng.choice([1,-1], npil)+1j*rng.choice([1,-1], npil))/np.sqrt(2)

    def make(nb, fixed_pilots, snr):
        out = []
        for _ in range(nb):
            syms = []
            for i in range(NSYM):
                v = rng.choice(qam16, OCC)
                if i in PSYMS:
                    p = FIXED if fixed_pilots else \
                        (rng.choice([1,-1], npil)+1j*rng.choice([1,-1], npil))/np.sqrt(2)
                    v[0::COMB] = p
                X = np.zeros(N, complex); X[occ] = v
                t = np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(N)
                syms.append(np.r_[t[-NCP:], t])
            s = np.concatenate(syms)
            h = np.zeros(40, complex); h[0]=1
            h[11]=.45*np.exp(1j*rng.uniform(0,6.3)); h[29]=.25*np.exp(1j*rng.uniform(0,6.3))
            s = np.convolve(s, h)[:s.size]
            s = s*np.exp(2j*np.pi*rng.uniform(-3e3,3e3)*np.arange(s.size)/100e6
                         + 1j*rng.uniform(0,6.3))
            p = np.mean(np.abs(s)**2)
            s = s+np.sqrt(p/(2*10**(snr/10)))*(rng.normal(size=s.size)+1j*rng.normal(size=s.size))
            out.append(burst_symbols(s.astype(np.complex64), N, NCP, OCC, NSYM))
        return [b for b in out if len(b) >= max(PSYMS)+1]

    ok = True
    for fixed, snr, lab in [(True, 20, 'pilots FIXED, 20 dB'),
                            (True, 5, 'pilots FIXED,  5 dB'),
                            (False, 20, 'pilots PER-BURST, 20 dB')]:
        B = make(80, fixed, snr)
        R = run_test(B, PSYMS, COMB, NSYM)
        pil = [R[(s,0)]['coh']/R[(s,0)]['floor'] for s in PSYMS if (s,0) in R]
        oth = [R[(s,1)]['coh']/R[(s,1)]['floor'] for s in PSYMS if (s,1) in R]
        dat = [R[(s,o)]['coh']/R[(s,o)]['floor'] for s in range(NSYM)
               for o in range(COMB) if s not in PSYMS and (s,o) in R]
        print(f"  {lab}")
        print(f"    pilot comb (even, pilot symbols) : {np.median(pil):6.1f} x floor")
        print(f"    other comb (odd,  pilot symbols) : {np.median(oth):6.1f} x floor")
        print(f"    non-pilot symbols                : {np.median(dat):6.1f} x floor")
        want = np.median(pil) > 4 if fixed else np.median(pil) < 3
        good = want and np.median(dat) < 3
        ok &= good
        print(f"    -> {'FIXED values' if np.median(pil)>4 else 'values vary per burst'}"
              f"   {'OK' if good else 'FAIL'}\n")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32','i16','i8','f64'])
    ap.add_argument('--nfft', type=int); ap.add_argument('--ncp', type=int)
    ap.add_argument('--nocc', type=int, default=None)
    ap.add_argument('--pilot-syms', nargs='+', type=int, default=None,
                    help='pilot symbol indices. Omit to SCAN for them: the '
                         'triple start within the slot depends on where the '
                         'burst gate cut, not on the waveform, so naming a '
                         'fixed set reports the wrong symbols when the cut '
                         'differs (Avata came out at 0,4,8 where Mini 4 gave '
                         '2,6,10 for the same spacing-4 structure)')
    ap.add_argument('--pilot-spacing', type=int, default=4,
                    help='symbols between pilot symbols when scanning')
    ap.add_argument('--pilot-count', type=int, default=3,
                    help='pilot symbols per slot when scanning')
    ap.add_argument('--comb', type=int, default=2)
    ap.add_argument('--method', choices=['A', 'B'], default='A',
                    help="A: differential per burst then averaged (original). "
                         "B: coherently average each subcarrier across bursts "
                         "first, then differentiate -- avoids squaring loss, "
                         "worth little at 0 dB/subcarrier and a factor of 4 "
                         "below -15 dB. B also saves the averaged per-subcarrier "
                         "values, which the differential discards")
    ap.add_argument('--select-f', nargs=2, type=float, default=None)
    ap.add_argument('--select-bw', nargs=2, type=float, default=None)
    ap.add_argument('--dur-us', nargs=2, type=float, default=None)
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=100.0)
    ap.add_argument('--merge-us', type=float, default=50.0)
    ap.add_argument('--max-bursts', type=int, default=1500)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--skip-files', type=int, default=0,
                    help='drop the first N files before reading. With '
                         '--max-files this cuts a capture into disjoint halves, '
                         'so two templates can be compared without one being a '
                         'superset of the other')
    ap.add_argument('--max-sym', type=int, default=14)
    ap.add_argument('--no-fine', dest='fine', action='store_false',
                    help='skip the CP-based fine frequency correction. '
                         'Leave it ON for a hopping transmitter: the '
                         'coarse band-centre estimate is only good to '
                         'about +/-0.8 subcarriers, which scrambles a '
                         'comb across bursts.')
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    if not a.path: ap.error('need a path, or --selftest')
    if not a.nfft or not a.ncp: ap.error('--nfft and --ncp required')

    # when scanning, a burst must be long enough to hold the widest triple
    need_sym = (max(a.pilot_syms) if a.pilot_syms
                else a.pilot_spacing * (a.pilot_count - 1))
    files = natural_files(a.path)
    if a.skip_files:
        if a.skip_files >= len(files):
            print(f'  --skip-files {a.skip_files} leaves nothing of '
                  f'{len(files)} file(s)')
            return 1
        files = files[a.skip_files:]
    if a.max_files: files = files[:a.max_files]
    dt = {'f32':np.float32,'i16':np.int16,'i8':np.int8,'f64':np.float64}[a.fmt]
    print(f"{len(files)} file(s)  N_FFT={a.nfft} N_cp={a.ncp} "
          f"spacing={a.fs/a.nfft/1e3:.2f} kHz")
    print(f"testing comb-{a.comb} pilots in symbols "
          f"{a.pilot_syms if a.pilot_syms else '(scanning)'}\n")

    B = []
    for path in files:
        blk = 1024
        bp, ns = block_power(path, dt, blk)
        for (s0, s1) in bursts_from_blocks(bp, blk, a.fs, a.on_db, a.min_us, a.merge_us):
            if len(B) >= a.max_bursts: break
            seg = read_slice(path, dt, s0, s1)
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off/1e6, bw/1e6
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]): continue
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]): continue
            du = (s1-s0)/a.fs*1e6
            if a.dur_us and not (a.dur_us[0] <= du <= a.dur_us[1]): continue
            nocc = a.nocc or int(round(bw/(a.fs/a.nfft)))
            nocc = max(32, min(nocc, a.nfft-2))
            if nocc % 2 == 0: nocc -= 1
            sy = burst_symbols(_finetune(shift_dc(seg, a.fs, f_off), a.nfft, a.ncp, a.fine), a.nfft, a.ncp, nocc, a.max_sym)
            if len(sy) > need_sym: B.append(sy)
        print(f"{os.path.basename(path)}: {len(B)} burst(s) so far")

    if len(B) < 12:
        print("\nnot enough bursts"); return 1
    w = min(s.size for b in B for s in b)
    wmax = max(s.size for b in B for s in b)
    if wmax > 1.15*w:
        print(f"\n  NOTE: occupied width varies {w}..{wmax}; trimming to {w}"
              f" about the centre.")
    B = [centre_trim(b, w) for b in B]
    # Scan the triple start unless told where to look. Cost is a wider search,
    # not sensitivity: over the six placements that fit a 14-symbol slot the
    # threshold rises 0.43 dB, against the ~20 dB the pilots are worth.
    R = run_test(B, a.pilot_syms or [], a.comb, a.max_sym, a.method)
    print(f"  method {a.method}: "
          + ("differential per burst, then averaged" if a.method == 'A'
             else "per-subcarrier coherent average, then differential"))
    scanned = a.pilot_syms is None
    if scanned:
        cand = []
        for q in range(a.max_sym - a.pilot_spacing * (a.pilot_count - 1)):
            syms = [q + i * a.pilot_spacing for i in range(a.pilot_count)]
            rr = [R[(t, o)] for t in syms for o in range(a.comb) if (t, o) in R]
            if len(rr) < len(syms):
                continue
            cand.append((float(np.median([x['coh'] / x['floor'] for x in rr])),
                         syms))
        if cand:
            cand.sort(reverse=True)
            a.pilot_syms = cand[0][1]
            print(f"\n  SCANNED for the pilot triple (spacing {a.pilot_spacing}, "
                  f"{a.pilot_count} symbols):")
            for r, syms in cand[:4]:
                mark = '  <-- best' if syms == a.pilot_syms else ''
                print('     %-18s %5.1f x floor%s'
                      % (','.join(map(str, syms)), r, mark))
        else:
            a.pilot_syms = [2, 6, 10]

    span = f'{os.path.basename(files[0])} .. {os.path.basename(files[-1])}' \
        if files else ''
    print(f"\n{'='*70}\n  PILOT VALUE COHERENCE  ({len(B)} bursts, {w} subcarriers)"
          f"\n  files: {span}\n{'='*70}")
    print("  ratio = coherence / floor.  ~1 means the values change every burst;")
    print("  well above ~4 means they are fixed.")
    print("  coh is after per-burst derotation, raw is without it. The derotated")
    print("  floor is sqrt(1/N + 1/M), M = elements per burst, because aligning")
    print("  bursts aligns noise too.")
    print("  fidelity = quality of the AVERAGED template, exp(-1/(2.c^2.N)). It")
    print("  depends on c.sqrt(N), not on the ratio: a low per-burst coherence")
    print("  still yields a usable template given enough bursts.\n")
    print(f"  {'sym':>4} {'comb':>5} {'n':>6} {'raw':>7} {'coh':>8} {'floor':>8} "
          f"{'ratio':>7} {'fidel':>7} {'loss':>7}  ")
    for (si, off) in sorted(R):
        r = R[(si, off)]
        ratio = r['coh']/r['floor']
        mark = ''
        if si in a.pilot_syms and off == 0: mark = '  <-- pilot comb'
        elif si in a.pilot_syms: mark = '  (other comb phase)'
        fid = np.exp(-1.0 / (2 * max(r['coh'], 1e-6) ** 2 * r['n']))
        loss = -20 * np.log10(max(fid, 1e-9))
        print(f"  {si:4d} {off:5d} {r['n']:6d} {r['raw']:7.3f} {r['coh']:8.3f} "
              f"{r['floor']:8.3f} {ratio:7.1f} {fid:7.3f} {loss:6.1f}dB{mark}")

    pil = [R[(s,0)]['coh']/R[(s,0)]['floor'] for s in a.pilot_syms if (s,0) in R]
    dat = [R[(s,o)]['coh']/R[(s,o)]['floor'] for s in range(a.max_sym)
           for o in range(a.comb) if s not in a.pilot_syms and (s,o) in R]
    bf = max((np.exp(-1.0 / (2 * max(R[(t, o)]['coh'], 1e-6) ** 2 * R[(t, o)]['n']))
              for t in a.pilot_syms for o in range(a.comb) if (t, o) in R),
             default=0.0)
    print(f"\n  pilot comb        : median {np.median(pil):.1f} x floor"
          f"   (best template fidelity {bf:.3f}, {-20*np.log10(max(bf,1e-9)):.1f} dB loss)")
    print(f"  non-pilot symbols : median {np.median(dat):.1f} x floor  (control)")
    if np.median(dat) > 3:
        print("\n  WARNING: the control is also elevated.  Bursts are probably not")
        print("  aligned consistently - check N_FFT and N_cp before reading more.")
    elif np.median(pil) > 2.5:
        # 4x was too strict once the floor is the derotated sqrt(1/N + 1/M).
        # Measured on pure random phases across M in {144,195,391} and N in
        # {138..1500}, the ratio stays between 0.96 and 1.08, so 2.5 is far
        # from noise while admitting the weak-but-real captures that the old
        # threshold discarded.
        print("\n  PILOT VALUES ARE FIXED across bursts.")
        print("  They form a usable matched-filter template: present in "
              f"{len(a.pilot_syms)} symbols")
        print("  of every burst, so far more integration is available than a")
        print("  once-per-burst preamble would give.")
    else:
        print("\n  Pilot values CHANGE from burst to burst.")
        print("  Consistent with a scrambling sequence seeded per slot, as LTE")
        print("  and NR both do.  Still fine for channel estimation, but not")
        print("  usable as a fixed template - detection stays with the cyclic")
        print("  prefix correlator.")

    # Save whatever was measured, on BOTH comb phases, whatever the verdict.
    # The ratio test asks whether the structure is visible in one pass; the
    # template's usability is a different question, answered by fidelity. A
    # 254-burst capture at 2.0x floor still gives a template 1.1 dB from
    # perfect, and gating the save behind the verdict threw those away.
    if a.out:
        out = {}
        for s in a.pilot_syms:
            for o in range(a.comb):
                if (s, o) in R:
                    out[f'pilotdiff_sym{s}_comb{o}'] = R[(s, o)]['mean']
                    if o == 0:
                        out[f'pilotdiff_sym{s}'] = R[(s, o)]['mean']
                        if 'avg' in R[(s, o)]:
                            # p[k].H[k] per subcarrier: what the constellation
                            # test needs, and the better template
                            out[f'pilotavg_sym{s}'] = R[(s, o)]['avg']
        if out:
            np.savez(a.out, **out)
            fids = [np.exp(-1.0 / (2 * max(R[(s, o)]['coh'], 1e-6) ** 2
                                   * R[(s, o)]['n']))
                    for s in a.pilot_syms for o in range(a.comb) if (s, o) in R]
            print(f"\n  templates -> {a.out}  ({len(out)} arrays, both comb "
                  f"phases; best fidelity {max(fids):.3f})")
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
papr_check.py
=============

Test whether a capture suffers receiver compression, by measuring peak-to-
average power ratio and the amplitude distribution of the bursts.

THE HYPOTHESIS
--------------
An OFDM signal is the sum of hundreds of independent subcarriers, so by the
central limit theorem its complex baseband is very nearly Gaussian and its
instantaneous power is exponentially distributed.  A burst of N samples then
has a predictable PAPR - about 10.5 dB for N = 50000 - and a predictable
amplitude CCDF.

If the receive chain compresses, the tail of that distribution is truncated.
The measured PAPR falls BELOW the theoretical value, the CCDF bends away
from the exponential at high amplitude, and samples pile up near a maximum.
Crucially, the resulting distortion is broadband and self-interfering: it
raises the apparent noise floor of the very signal that caused it, so a
strong clipped signal can masquerade as a weak clean one.

That is the failure this tool looks for.  A transmitter close to the receive
antenna is the usual cause.

WHAT IS MEASURED
----------------
Per burst:
    PAPR                peak / mean power, in dB
    PAPR deficit        theoretical minus measured; positive means compression
    peak, RMS           absolute amplitude in the file's units
    SNR                 burst power over the surrounding noise floor

Over the whole capture:
    amplitude CCDF vs the exponential prediction
    fraction of samples within 0.5 dB of the observed maximum (pile-up)
    the global maximum, and whether many samples sit on it

Bursts are split into a PARKED class (wide, fixed frequency) and a HOPPING
class (narrow, moving), so the two links can be compared directly.

USAGE
    python3 papr_check.py --selftest
    python3 papr_check.py DIR --fs 100e6 --max-files 2
    python3 papr_check.py DIR --fs 100e6 --park-bw 15 25 --hop-bw 4 8
"""

import argparse, glob, os, re, sys
import numpy as np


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
    return [(int(a), int(b)) for a, b in mg if b-a >= ml], fl


def read_slice(path, dtype, a, b):
    mm = np.memmap(path, dtype=dtype, mode='r')
    seg = np.asarray(mm[2*max(0,a):2*b], np.float32); del mm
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


# ------------------------------------------------------------- statistics ---
def theoretical_papr_db(N):
    """
    Expected PAPR of N samples of a complex-Gaussian (OFDM) signal.
    Instantaneous power is exponential, so the median of the maximum solves
    (1 - exp(-x))^N = 0.5.
    """
    if N < 2: return 0.0
    q = 0.5**(1.0/N)
    return float(10*np.log10(-np.log(1.0-q)))


def burst_stats(x, noise_pw):
    p = (x.real.astype(np.float64)**2 + x.imag.astype(np.float64)**2)
    mean = p.mean(); peak = p.max()
    papr = 10*np.log10(peak/mean) if mean > 0 else 0.0
    theo = theoretical_papr_db(p.size)
    # how many samples sit within 0.5 dB of this burst's own peak?
    near = float(np.mean(p > peak/10**0.05))
    snr = 10*np.log10(max(mean-noise_pw, 1e-30)/max(noise_pw, 1e-30))
    return dict(papr=papr, theo=theo, deficit=theo-papr, peak=np.sqrt(peak),
                rms=np.sqrt(mean), near_peak=near, snr=snr, n=p.size)


def ccdf_deviation(x, npts=9):
    """
    Power CCDF of a signal, compared against the exponential prediction.

    x MUST contain signal only.  Run over a whole capture - mostly silence
    with occasional bursts - this returns nonsense: the mixture of a low-power
    noise population and a high-power burst population has a far heavier tail
    than either alone, so the measured CCDF sits ABOVE theory and looks like
    the opposite of clipping.  Feed it concatenated burst samples instead.
    """
    p = (x.real.astype(np.float64)**2 + x.imag.astype(np.float64)**2)
    p = p/p.mean()
    lv = np.linspace(2, 12, npts)
    meas = np.array([np.mean(p > 10**(v/10)) for v in lv])
    theo = np.exp(-10**(lv/10))
    return lv, meas, theo


# --------------------------------------------------------------- selftest ---
def make_ofdm(nsym, N=1024, NCP=72, OCC=613, rng=None):
    rng = rng or np.random.default_rng(0)
    occ = np.arange(N//2-OCC//2, N//2-OCC//2+OCC)
    sy=[]
    for _ in range(nsym):
        X=np.zeros(N,complex)
        X[occ]=(rng.choice([1,-1],OCC)+1j*rng.choice([1,-1],OCC))/np.sqrt(2)
        t=np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(N)
        sy.append(np.r_[t[-NCP:],t])
    return np.concatenate(sy).astype(np.complex64)


def selftest():
    print("SELF-TEST - does the PAPR deficit reveal clipping?\n")
    rng=np.random.default_rng(0)
    s = make_ofdm(45, rng=rng)                 # ~49000 samples
    noise = 1e-6
    print(f"  burst of {s.size} samples, theoretical PAPR "
          f"{theoretical_papr_db(s.size):.2f} dB\n")
    print(f"  {'clip level':>14} {'PAPR':>8} {'deficit':>9} {'near-peak':>11}")
    ok=True
    base=None
    for clip_db in (None, 12, 10, 8, 6):
        y = s.copy()
        if clip_db is not None:
            lim = np.sqrt(np.mean(np.abs(s)**2))*10**(clip_db/20)
            a = np.abs(y); m = a > lim
            y[m] = y[m]/a[m]*lim
        st = burst_stats(y, noise)
        lab = 'none (clean)' if clip_db is None else f'{clip_db} dB'
        print(f"  {lab:>14} {st['papr']:6.2f}dB {st['deficit']:+8.2f}dB "
              f"{100*st['near_peak']:9.3f}%")
        if clip_db is None:
            base = st['deficit']
            ok &= abs(st['deficit']) < 1.0
        elif clip_db <= 8:
            ok &= st['deficit'] > 1.5
    print("\n  a clean OFDM burst sits within ~1 dB of theory;")
    print("  clipping drives the deficit up and piles samples at the peak.")
    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--fs', type=float, default=100e6)
    ap.add_argument('--fmt', default='f32', choices=['f32','i16','i8','f64'])
    ap.add_argument('--park-bw', nargs=2, type=float, default=[8.0, 25.0],
                    help='bandwidth range (MHz) of the parked downlink')
    ap.add_argument('--hop-bw', nargs=2, type=float, default=[3.0, 8.0],
                    help='bandwidth range (MHz) of the hopping uplink')
    ap.add_argument('--park-f', nargs=2, type=float, default=[-3.0, 4.0],
                    help='centre-frequency window (MHz) of the parked channel')
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=100.0)
    ap.add_argument('--merge-us', type=float, default=50.0)
    ap.add_argument('--max-bursts', type=int, default=600)
    ap.add_argument('--max-files', type=int, default=2)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    if not a.path: ap.error('need a path, or --selftest')

    files = natural_files(a.path)
    if a.max_files: files = files[:a.max_files]
    dt = {'f32':np.float32,'i16':np.int16,'i8':np.int8,'f64':np.float64}[a.fmt]
    print(f"{len(files)} file(s) @ {a.fs/1e6:g} MSa/s\n")

    park, hop = [], []
    park_s, hop_s = [], []          # concatenated SIGNAL samples, per class
    gmax = 0.0; gnear = 0; gtot = 0
    for path in files:
        blk=1024
        bp, ns = block_power(path, dt, blk)
        bl, floor = bursts_from_blocks(bp, blk, a.fs, a.on_db, a.min_us, a.merge_us)
        for (s0,s1) in bl:
            if len(park)+len(hop) >= a.max_bursts: break
            seg = read_slice(path, dt, s0, s1)
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off/1e6, bw/1e6
            st = burst_stats(seg, floor)
            st['f']=fm; st['bw']=bm
            am = np.abs(seg)
            gmax = max(gmax, float(am.max()))
            gnear += int(np.sum(am > am.max()/10**0.025)); gtot += am.size
            if a.park_bw[0]<=bm<=a.park_bw[1] and a.park_f[0]<=fm<=a.park_f[1]:
                park.append(st)
                if len(park_s) < 400: park_s.append(seg)
            elif a.hop_bw[0]<=bm<=a.hop_bw[1]:
                hop.append(st)
                if len(hop_s) < 400: hop_s.append(seg)
        print(f"{os.path.basename(path)}: {len(bl)} burst(s)")

    print(f"\n{'='*72}\n  PER-BURST STATISTICS\n{'='*72}")
    print(f"  {'class':>22} {'n':>5} {'PAPR':>8} {'theory':>8} {'deficit':>9} "
          f"{'SNR':>8} {'peak':>9}")
    for lab, L in (('parked (downlink)', park), ('hopping (uplink)', hop)):
        if not L:
            print(f"  {lab:>22} {'--- none found ---':>40}")
            continue
        f=lambda k: np.median([s[k] for s in L])
        print(f"  {lab:>22} {len(L):5d} {f('papr'):6.2f}dB {f('theo'):6.2f}dB "
              f"{f('deficit'):+8.2f}dB {f('snr'):6.1f}dB {f('peak'):9.4f}")
    for lab, L in (('parked (downlink)', park), ('hopping (uplink)', hop)):
        if L:
            print(f"    {lab}: near-peak pile-up "
                  f"{100*np.median([s['near_peak'] for s in L]):.4f}% of samples")

    print(f"\n{'='*72}\n  AMPLITUDE DISTRIBUTION - SIGNAL SAMPLES ONLY\n{'='*72}")
    print(f"  peak |x| over all burst samples : {gmax:.5f}")
    print(f"  samples within 0.5 dB of it     : {100*gnear/max(gtot,1):.5f}%")
    if gnear/max(gtot,1) > 1e-3:
        print("    -> a pile-up this large indicates a hard limit was reached")
    for lab, S in (('PARKED (downlink)', park_s), ('HOPPING (uplink)', hop_s)):
        if not S:
            continue
        # each burst normalised to its own mean power before pooling, so
        # level differences between bursts do not create a false heavy tail
        norm = [b/np.sqrt(np.mean(np.abs(b)**2)+1e-30) for b in S]
        x = np.concatenate(norm)
        lv, meas, theo = ccdf_deviation(x)
        print(f"\n  {lab}   ({len(S)} bursts, {x.size:,} samples)")
        print(f"    {'level':>8} {'measured':>11} {'theory':>11} {'ratio':>9}")
        for v, m, t in zip(lv, meas, theo):
            r = m/t if t > 0 else 0
            flag = ''
            if t > 1e-6:
                if r < 0.5: flag = '  <-- TRUNCATED'
                elif r > 2.0: flag = '  (heavy)'
            print(f"    {v:6.1f}dB {m:11.2e} {t:11.2e} {r:9.2f}{flag}")
    print("\n  ratio well below 1 at high level = the tail is being clipped.")
    print("  ratio near 1 across the range = the chain is linear.")
    return 0


if __name__ == '__main__':
    sys.exit(main())

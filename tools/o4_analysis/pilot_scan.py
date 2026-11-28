#!/usr/bin/env python3
"""
pilot_scan.py
=============

Find reference signals (pilots) by looking at PER-SUBCARRIER statistics,
rather than averaging across the whole occupied band.

WHY THE EARLIER SEARCHES MISSED THEM
------------------------------------
Coherent OFDM demodulation needs a channel estimate H[k] for every occupied
subcarrier.  The cyclic prefix supplies timing and coarse frequency and
nothing else, so a link carrying QAM must transmit reference signals often
enough to track a channel that changes as the aircraft moves.

Pilots normally occupy a SUBSET of subcarriers - LTE cell-specific reference
signals sit on every 6th, NR DMRS type 1 on every 2nd.  Any statistic
averaged over the full band is therefore diluted by the pilot density: a
comb-4 pattern shows up as a coherence of about 0.25, which is easily
mistaken for noise or an edge artifact.

TESTS USED HERE (both phase-free, so no alignment is needed)
------------------------------------------------------------
  1. MEAN POWER per subcarrier, averaged over many symbols and bursts.
     Reference signals are commonly power-boosted, and a boosted comb shows
     as a regular ripple in the averaged spectrum.

  2. MODULUS STABILITY per subcarrier: std(|Y|)/mean(|Y|) over symbols.
     A pilot is drawn from a fixed constellation (usually QPSK), so its
     magnitude is steady; QAM data varies.  A pilot comb therefore appears
     as a regular dip in this statistic even when it is NOT boosted.

  3. COMB DETECTION: the DFT of each per-subcarrier statistic.  A pilot
     spacing of every Nth subcarrier produces a peak at bin (occupied/N).

USAGE
    python3 pilot_scan.py --selftest
    python3 pilot_scan.py DIR --fs 100e6 --nfft 3334 --ncp 234 \
        --select-bw 15 25 --max-files 1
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
        elif on and v < lo: on = False; out.append((st*blk, i*blk))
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
    m = np.r_[psd > f0+frac*(pk-f0)]*1; m=np.r_[m, m]
    best=(0,0,0); run=0
    for i, v in enumerate(m):
        run = run+1 if v else 0
        if run > best[0]: best=(run, i-run+1, i)
    L, a, b = best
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
    cs = np.cumsum(np.insert(p, 0, 0)); R = cs[W:]-cs[:-W]
    e = np.cumsum(np.insert(np.abs(x[:-N])**2+np.abs(x[N:])**2, 0, 0))
    E = (e[W:]-e[:-W])/2
    M = np.abs(R)/np.maximum(E, 0.05*np.median(E)+1e-20)
    period = N+ncp; nf = M.size//period
    d0 = int(np.argmax(M[:min(M.size, 2*period)])) if nf < 2 else \
         int(np.argmax(M[:nf*period].reshape(nf, period).sum(axis=0)))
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


def burst_symbols(x, nfft, ncp, nocc, max_sym=24):
    st = symbol_starts(x, nfft, ncp)[:max_sym]
    c = nfft//2; h = nocc//2
    bins = np.arange(c-h, c-h+nocc); out=[]
    for s in st:
        if s+nfft > x.size: break
        out.append(np.fft.fftshift(np.fft.fft(x[s:s+nfft]))[bins])
    return out


# ------------------------------------------------------------------ tests ---
def comb_peak(v, min_sp=2.0, max_sp=24.0):
    """
    Strongest PLAUSIBLE periodic component of a per-subcarrier statistic.

    Only spacings between min_sp and max_sp subcarriers are considered.  A
    slow trend across the band (spacing of hundreds) is a channel or filter
    shape, not a pilot comb, and it scores highly if left in the search.
    """
    z = v - v.mean()
    if np.allclose(z, 0): return 0, 0.0, 0.0
    D = np.abs(np.fft.rfft(z)); D[0] = 0
    n = v.size
    klo = max(1, int(np.ceil(n/max_sp)))
    khi = min(D.size-1, int(np.floor(n/min_sp)))
    if khi <= klo: return 0, 0.0, 0.0
    band = D[klo:khi+1]
    k = klo + int(np.argmax(band))
    return k, float(n/k), float(D[k]/(np.median(D)+1e-30))


def analyse_grouped(symbols_by_index, bin_mhz, min_per_group=15):
    """
    Same statistics, but computed WITHIN groups of bursts that share a hop
    channel, then combined across groups.

    For a parked transmitter the channel is stable and pooling every burst is
    fine.  For a hopping one it is not: each burst sits on a different
    frequency and therefore a different channel, so std(|Y|)/mean(|Y|) across
    the pooled set is dominated by channel variation and buries a pilot effect
    of a few percent.  Grouping by frequency restores the comparison.

    Groups are combined by AVERAGING THE STATISTIC, not by pooling samples,
    so channel differences between groups never enter.
    """
    res = {}
    for si, L in symbols_by_index.items():
        groups = {}
        for f, y in L:
            groups.setdefault(round(f/bin_mhz), []).append(y)
        usable = [g for g in groups.values() if len(g) >= min_per_group]
        if len(usable) < 2:
            continue
        pw_acc, cv_acc, n = None, None, 0
        for g in usable:
            A = np.abs(np.array(g))
            pw = (A**2).mean(axis=0); pw = pw/pw.mean()
            cv = A.std(axis=0)/(A.mean(axis=0)+1e-30)
            pw_acc = pw if pw_acc is None else pw_acc+pw
            cv_acc = cv if cv_acc is None else cv_acc+cv
            n += 1
        pw, cv = pw_acc/n, cv_acc/n
        kp, sp_p, sc_p = comb_peak(pw)
        kc, sp_c, sc_c = comb_peak(cv)
        res[si] = dict(n=sum(len(g) for g in usable), ngroups=n, pw=pw, cv=cv,
                       pw_spacing=sp_p, pw_score=sc_p,
                       cv_spacing=sp_c, cv_score=sc_c,
                       cv_med=float(np.median(cv)))
    return res


def analyse(symbols_by_index, min_sym=20):
    """symbols_by_index[i] = list of complex arrays (one per burst)."""
    res = {}
    for si, L in symbols_by_index.items():
        if len(L) < min_sym: continue
        L = [y for (_f, y) in L]
        A = np.abs(np.array(L))                     # |Y| : bursts x subcarriers
        pw = (A**2).mean(axis=0)
        pw = pw/pw.mean()
        cv = A.std(axis=0)/(A.mean(axis=0)+1e-30)   # modulus stability
        kp, sp_p, sc_p = comb_peak(pw)
        kc, sp_c, sc_c = comb_peak(cv)
        res[si] = dict(n=len(L), pw=pw, cv=cv,
                       pw_spacing=sp_p, pw_score=sc_p,
                       cv_spacing=sp_c, cv_score=sc_c,
                       cv_med=float(np.median(cv)))
    return res


# -------------------------------------------------------------- self-test ---
def selftest():
    print("SELF-TEST - detect a pilot comb hidden among QAM data\n")
    rng = np.random.default_rng(0)
    N, NCP, OCC = 1024, 72, 601
    occ = np.arange(N//2-OCC//2, N//2-OCC//2+OCC)
    qam16 = (np.array([-3,-1,1,3])[:,None]+1j*np.array([-3,-1,1,3])[None,:]).ravel()
    qam16 = qam16/np.sqrt((np.abs(qam16)**2).mean())

    def make(nb, comb, boost_db, snr):
        # three symbols per burst: the timing estimate needs slack, and a
        # one-symbol burst leaves none once multipath shifts it
        out = []
        for _ in range(nb):
            syms = []
            for j in range(3):
                v = rng.choice(qam16, OCC)
                if comb:
                    idx = np.arange(0, OCC, comb)
                    v[idx] = (rng.choice([1,-1], idx.size)
                              + 1j*rng.choice([1,-1], idx.size))/np.sqrt(2)
                    v[idx] *= 10**(boost_db/20)
                X = np.zeros(N, complex); X[occ] = v
                t = np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(N)
                syms.append(np.r_[t[-NCP:], t])
            s = np.concatenate(syms)
            h = np.zeros(16, complex); h[0]=1; h[6]=.4*np.exp(1j*rng.uniform(0,6.3))
            s = np.convolve(s, h)[:s.size]
            p = np.mean(np.abs(s)**2)
            s = s+np.sqrt(p/(2*10**(snr/10)))*(rng.normal(size=s.size)+1j*rng.normal(size=s.size))
            sy = burst_symbols(s.astype(np.complex64), N, NCP, OCC, 3)
            if len(sy) >= 2: out.append((0.0, sy[1]))
        return {0: out}

    ok = True
    for comb, boost, lab in [(4, 3.0, 'comb-4, +3 dB boosted'),
                             (4, 0.0, 'comb-4, NOT boosted'),
                             (6, 0.0, 'comb-6, NOT boosted'),
                             (0, 0.0, 'no pilots (control)')]:
        R = analyse(make(200, comb, boost, 20))
        r = R[0]
        det_p = r['pw_score'] > 6 and (abs(r['pw_spacing']-comb) < 0.6 if comb else False)
        det_c = r['cv_score'] > 6 and (abs(r['cv_spacing']-comb) < 0.6 if comb else False)
        good = (det_p or det_c) if comb else not (r['pw_score'] > 6 or r['cv_score'] > 6)
        ok &= good
        print(f"  {lab:26s} power: every {r['pw_spacing']:5.2f} (score {r['pw_score']:5.1f})"
              f"   modulus: every {r['cv_spacing']:5.2f} (score {r['cv_score']:5.1f})"
              f"   {'OK' if good else 'FAIL'}")
    # --- hopping transmitter: does grouping rescue the detection? ---
    print("\n  hopping transmitter (a different channel every burst):")
    def make_hop(nb, comb, snr, nchan=6):
        out = []
        for b in range(nb):
            ch = b % nchan
            r2 = np.random.default_rng(1000+ch)          # channel per hop
            h = np.zeros(24, complex); h[0]=1
            h[5]=.6*np.exp(1j*r2.uniform(0,6.3)); h[15]=.4*np.exp(1j*r2.uniform(0,6.3))
            syms=[]
            for j in range(3):
                v = rng.choice(qam16, OCC)
                if comb:
                    idx=np.arange(0,OCC,comb)
                    v[idx]=(rng.choice([1,-1],idx.size)
                            +1j*rng.choice([1,-1],idx.size))/np.sqrt(2)
                X=np.zeros(N,complex); X[occ]=v
                t=np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(N)
                syms.append(np.r_[t[-NCP:],t])
            s_=np.concatenate(syms)
            s_=np.convolve(s_,h)[:s_.size]
            p=np.mean(np.abs(s_)**2)
            s_=s_+np.sqrt(p/(2*10**(snr/10)))*(rng.normal(size=s_.size)
                                               +1j*rng.normal(size=s_.size))
            sy=burst_symbols(s_.astype(np.complex64), N, NCP, OCC, 3)
            if len(sy)>=2: out.append((ch*10.0, sy[1]))
        return {0: out}

    D = make_hop(300, 4, 20)
    Rp = analyse(D)[0]
    Rg = analyse_grouped(D, 5.0, 15)[0]
    print(f"    pooled  : comb every {Rp['cv_spacing']:5.2f}, score {Rp['cv_score']:5.1f}")
    print(f"    grouped : comb every {Rg['cv_spacing']:5.2f}, score {Rg['cv_score']:5.1f}"
          f"   ({Rg['ngroups']} channels)")
    hop_ok = Rg['cv_score'] > Rp['cv_score'] and abs(Rg['cv_spacing']-4) < 0.6
    ok &= hop_ok
    print(f"    -> grouping {'recovers the comb   OK' if hop_ok else 'did not help   FAIL'}")

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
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
    ap.add_argument('--select-f', nargs=2, type=float, default=None)
    ap.add_argument('--select-bw', nargs=2, type=float, default=None)
    ap.add_argument('--on-db', type=float, default=8.0)
    ap.add_argument('--min-us', type=float, default=100.0)
    ap.add_argument('--merge-us', type=float, default=50.0)
    ap.add_argument('--dur-us', nargs=2, type=float, default=None,
                    metavar=('LO','HI'),
                    help='only analyse bursts whose duration (us) is in '
                         '[LO,HI]. Selecting a homogeneous population avoids '
                         'averaging cleanly-timed bursts together with '
                         'marginal ones.')
    ap.add_argument('--max-bursts', type=int, default=1500)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--max-sym', type=int, default=16)
    ap.add_argument('--group-mhz', type=float, default=None,
                    help='group bursts into frequency bins of this width and '
                         'compute the statistics WITHIN each group before '
                         'combining. Essential for a hopping transmitter: '
                         'pooling bursts from different hops lets channel '
                         'variation swamp the pilot effect.')
    ap.add_argument('--min-per-group', type=int, default=15,
                    help='groups with fewer bursts than this are skipped')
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

    files = natural_files(a.path)
    if a.max_files: files = files[:a.max_files]
    dt = {'f32':np.float32,'i16':np.int16,'i8':np.int8,'f64':np.float64}[a.fmt]
    print(f"{len(files)} file(s)  N_FFT={a.nfft} N_cp={a.ncp} "
          f"spacing={a.fs/a.nfft/1e3:.2f} kHz\n")

    bysym = {}
    nb = 0
    # count why bursts are dropped: a null from over-filtering looks exactly
    # like a null from no signal unless the attrition is visible
    rej = dict(total=0, sel_f=0, sel_bw=0, dur=0, short=0, kept=0)
    for path in files:
        blk = 1024
        bp, ns = block_power(path, dt, blk)
        for (s0, s1) in bursts_from_blocks(bp, blk, a.fs, a.on_db, a.min_us, a.merge_us):
            if nb >= a.max_bursts: break
            rej['total'] += 1
            seg = read_slice(path, dt, s0, s1)
            f_off, bw = estimate_band(seg, a.fs)
            fm, bm = f_off/1e6, bw/1e6
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]):
                rej['sel_f'] += 1; continue
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]):
                rej['sel_bw'] += 1; continue
            if a.dur_us:
                _d = (s1-s0)/a.fs*1e6
                if not (a.dur_us[0] <= _d <= a.dur_us[1]):
                    rej['dur'] += 1; continue
            nocc = a.nocc or int(round(bw/(a.fs/a.nfft)))
            nocc = max(32, min(nocc, a.nfft-2))
            if nocc % 2 == 0: nocc -= 1
            sy = burst_symbols(_finetune(shift_dc(seg, a.fs, f_off), a.nfft, a.ncp, a.fine), a.nfft, a.ncp, nocc, a.max_sym)
            for i, s in enumerate(sy):
                bysym.setdefault(i, []).append((f_off/1e6, s))
            if sy: nb += 1; rej['kept'] += 1
            else: rej['short'] += 1
        print(f"{os.path.basename(path)}: {nb} burst(s) used so far")

    print(f"\n  burst attrition:")
    print(f"    examined                 {rej['total']:6d}")
    if a.select_f:  print(f"    dropped by --select-f    {rej['sel_f']:6d}")
    if a.select_bw: print(f"    dropped by --select-bw   {rej['sel_bw']:6d}")
    if a.dur_us:    print(f"    dropped by --dur-us      {rej['dur']:6d}")
    print(f"    too short for symbols    {rej['short']:6d}")
    print(f"    KEPT                     {rej['kept']:6d}")
    if nb < 20:
        print("\nnot enough bursts (need 20). Widen the filter that is dropping")
        print("the most above, or add files with --max-files.")
        return 1
    w = min(y.size for L in bysym.values() for (_f, y) in L)
    wmax = max(y.size for L in bysym.values() for (_f, y) in L)
    if wmax > 1.15*w:
        print(f"\n  NOTE: occupied width varies {w}..{wmax} subcarriers across")
        print(f"  bursts; trimming to {w} about the CENTRE. A wide spread wastes")
        print(f"  most of the band - narrow --select-bw, or force --nocc.")
    bysym = {k: list(zip([f for (f, _y) in L],
                         centre_trim([y for (_f, y) in L], w)))
             for k, L in bysym.items()}
    if a.group_mhz:
        fs_all = [f for L in bysym.values() for (f, _y) in L]
        R = analyse_grouped(bysym, a.group_mhz, a.min_per_group)
        if not R:
            print(f"\n  no frequency group reached {a.min_per_group} bursts - "
                  f"widen --group-mhz or lower --min-per-group")
            return 1
        ng = R[sorted(R)[0]]['ngroups']
        print(f"\n  grouped by hop channel: {ng} group(s) of >= "
              f"{a.min_per_group} bursts, bins {a.group_mhz} MHz wide")
        print(f"  centres span {min(fs_all):+.1f} to {max(fs_all):+.1f} MHz")
    else:
        R = analyse(bysym)

    print(f"\n{'='*72}\n  PER-SUBCARRIER STATISTICS  ({nb} bursts, {w} subcarriers)\n{'='*72}")
    print("  power comb  : boosted pilots -> regular ripple in mean |Y|^2")
    print("  modulus comb: constant-modulus pilots among QAM -> regular dip in CV\n")
    print(f"  {'sym':>4} {'n':>6} {'CVmed':>7} | {'pwr every':>10} {'score':>7} "
          f"| {'mod every':>10} {'score':>7}")
    hits = []
    for si in sorted(R):
        r = R[si]
        f1 = '*' if r['pw_score'] > 6 else ' '
        f2 = '*' if r['cv_score'] > 6 else ' '
        print(f"  {si:4d} {r['n']:6d} {r['cv_med']:7.3f} | {r['pw_spacing']:10.2f}"
              f" {r['pw_score']:7.1f}{f1} | {r['cv_spacing']:10.2f} {r['cv_score']:7.1f}{f2}")
        if r['pw_score'] > 6 or r['cv_score'] > 6:
            hits.append(si)
    if hits:
        print(f"\n  candidate pilot-bearing symbols: {hits}")
        for si in hits:
            r = R[si]
            sp = r['pw_spacing'] if r['pw_score'] > r['cv_score'] else r['cv_spacing']
            print(f"    symbol {si}: comb spacing ~{sp:.2f} subcarriers"
                  f"  -> {w/sp:.0f} pilots across the band")
    else:
        print("\n  no regular comb found.  Pilots may be scattered rather than")
        print("  combed, staggered symbol to symbol, or the symbol alignment")
        print("  is wrong - check N_FFT and N_cp first.")
    if a.out:
        np.savez(a.out, **{f'pw{si}': R[si]['pw'] for si in R},
                        **{f'cv{si}': R[si]['cv'] for si in R})
        print(f"\n  per-subcarrier arrays -> {a.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

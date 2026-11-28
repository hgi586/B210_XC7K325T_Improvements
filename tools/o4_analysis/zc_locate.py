#!/usr/bin/env python3
"""
zc_locate.py
============

Find which OFDM symbol of a burst carries the KNOWN Zadoff-Chu template.

Why not pilot_values.py
-----------------------
That script discovers an unknown sequence, so it must average the channel
away across many bursts and needs >=12 of them.  The sequence is now known,
so a single burst is enough: correlate its comb-1 differential against the
stored template and read off which symbol index lights up.

The comparison is done on the differential D[k] = Y[k].conj(Y[k-1]) for the
same reason as before - it cancels the burst's arbitrary phase and turns the
FFT-window timing offset into a constant, so no channel estimate is needed.

USAGE
    python zc_locate.py DIR --template uplink_tmpl.npz --fs 100e6 \
        --nfft 6667 --ncp 468 --nocc 601 --dur-us 560 610 \
        --select-bw 8 11 --max-sym 10
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_values as pv


def diff1(Y):
    """comb-1 differential, unit modulus."""
    d = Y[1:] * np.conj(Y[:-1])
    return d / (np.abs(d) + 1e-30)


def match(D, T, guard=3):
    """|<D, T>| with the DC-null pair and band edges masked out."""
    n = min(D.size, T.size)
    D, T = D[:n], T[:n]
    m = np.ones(n, bool)
    m[:guard] = m[-guard:] = False
    c = n // 2
    m[max(0, c - 1):c + 1] = False          # DC null straddles two diffs
    v = (D * np.conj(T))[m]
    return np.abs(np.mean(v / (np.abs(v) + 1e-30)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--template', required=True,
                   help='npz from pilot_values.py --out')
    p.add_argument('--key', default='pilotdiff_sym4')
    p.add_argument('--fs', type=float, default=100e6)
    p.add_argument('--fmt', default='f32',
                   choices=['f32', 'i16', 'i8', 'f64'])
    p.add_argument('--nfft', type=int, default=6667)
    p.add_argument('--ncp', type=int, default=468)
    p.add_argument('--nocc', type=int, default=601)
    p.add_argument('--max-sym', type=int, default=10)
    p.add_argument('--select-bw', type=float, nargs=2, default=[8., 11.])
    p.add_argument('--select-f', type=float, nargs=2, default=None)
    p.add_argument('--dur-us', type=float, nargs=2, default=None)
    p.add_argument('--on-db', type=float, default=8.)
    p.add_argument('--min-us', type=float, default=100.)
    p.add_argument('--merge-us', type=float, default=5.)
    p.add_argument('--max-files', type=int, default=10)
    p.add_argument('--thresh', type=float, default=0.7,
                   help='call a symbol a match above this')
    a = p.parse_args()

    T = np.load(a.template)[a.key]
    T = T / (np.abs(T) + 1e-30)
    print(f"template {a.template}:{a.key}  {T.size} elements")

    files = pv.natural_files(a.path)[:a.max_files]
    dt = {'f32': np.float32, 'i16': np.int16,
          'i8': np.int8, 'f64': np.float64}[a.fmt]
    print(f"{len(files)} file(s)  N_FFT={a.nfft} N_cp={a.ncp}  "
          f"period={a.nfft + a.ncp} smp\n")

    hdr = f"  {'file':<18} {'t_ms':>9} {'dur_us':>7} {'f_MHz':>8} {'bw':>6} | "
    hdr += ' '.join(f'{i:>5}' for i in range(a.max_sym))
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))

    nb = 0
    for path in files:
        blk = 1024
        bp, _ = pv.block_power(path, dt, blk)
        for (s0, s1) in pv.bursts_from_blocks(bp, blk, a.fs, a.on_db,
                                              a.min_us, a.merge_us):
            seg = pv.read_slice(path, dt, s0, s1)
            f_off, bw = pv.estimate_band(seg, a.fs)
            fm, bm = f_off / 1e6, bw / 1e6
            du = (s1 - s0) / a.fs * 1e6
            if a.select_bw and not (a.select_bw[0] <= bm <= a.select_bw[1]):
                continue
            if a.select_f and not (a.select_f[0] <= fm <= a.select_f[1]):
                continue
            if a.dur_us and not (a.dur_us[0] <= du <= a.dur_us[1]):
                continue

            x = pv._finetune(pv.shift_dc(seg, a.fs, f_off),
                             a.nfft, a.ncp, True)
            sy = pv.burst_symbols(x, a.nfft, a.ncp, a.nocc, a.max_sym)
            if not sy:
                continue
            sc = [match(diff1(Y), T) for Y in sy]
            row = f"  {os.path.basename(path):<18} {s0 / a.fs * 1e3:9.3f} "
            row += f"{du:7.0f} {fm:8.2f} {bm:6.2f} | "
            row += ' '.join(('*' if v >= a.thresh else ' ') + f'{v:4.2f}'
                            for v in sc)
            print(row)
            nb += 1

    print(f"\n  {nb} burst(s).  '*' marks >= {a.thresh}.")
    print("  A fixed template gives ~0.99 on the ZC symbols and ~0.04 "
          "(=1/sqrt(600)) on the rest.")
    return 0


if __name__ == '__main__':
    sys.exit(main())

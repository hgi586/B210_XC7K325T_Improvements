#!/usr/bin/env python3
"""
o4_validate.py -- noise / interference validation of o4_detect on one channelised record.

  python o4_validate.py RECORD.npy [INTERFERER.npy] --out results.json

RECORD is a 15.36 MSa/s complex64 stream of the video channel at high SNR
(made with o4_detect.channelise_file).  The clean run gives the reference
arrival times; everything else is measured against them.

Tests
  1 false alarms   : detector on pure noise (white, band-limited like the channel filter)
  2 detection      : Pd vs SNR, several noise draws, split by first-symbol power class
  3 unknown offset : same, with a random carrier offset of +-12 kHz applied per run
  4 interference   : a real recorded interferer added at a given level over the signal
  5 timing         : arrival-time error vs SNR (raw, and after the chirp/offset correction)

SNR definition everywhere: mean power of the burst's DATA symbols divided by
noise power in the 9.03 MHz occupied bandwidth.
"""
import sys, os, json, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o4_detect as d

OCC_BW = 301 * 30e3
CH_BW = 10.4e6            # noise bandwidth of the channel filter used by channelise_file


def band_noise(n, rng, sigma2_occ):
    """Complex noise shaped like the channel filter; sigma2_occ = power inside OCC_BW."""
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    N = 1 << 20
    f = np.fft.fftfreq(N, 1 / d.FS)
    g = np.clip((CH_BW / 2 + 0.4e6 - np.abs(f)) / 0.4e6, 0, 1)
    g = (0.5 - 0.5 * np.cos(np.pi * g)).astype(np.float32)
    out = np.empty(n, np.complex64)
    for a in range(0, n, N):
        seg = w[a:a + N]
        if seg.size < N:
            seg = np.concatenate([seg, np.zeros(N - seg.size, np.complex64)])
        out[a:a + N] = np.fft.ifft(np.fft.fft(seg) * g)[:min(N, n - a)]
    # white unit-variance complex noise has PSD 2/FS per Hz -> power in OCC_BW:
    p_occ = 2.0 * OCC_BW / d.FS
    return out * np.sqrt(sigma2_occ / p_occ)


def reference(y, thr=0.3):
    ev = d.run_array(y, thr=thr)
    ev = [e for e in ev if e['rho_cp'] == e['rho_cp'] and e['rho_cp'] > 0.5]
    n = np.array([e['n'] for e in ev])
    ratio = 10 * np.log10(np.array([e['p_pre'] / e['p_data'] for e in ev]))
    pdata = np.array([e['p_data'] for e in ev])
    cfo = np.array([e['cfo'] for e in ev])
    return n, ratio, pdata, cfo


def classes(ratio):
    return {'boost (+6..+12 dB)': ratio > 5, 'equal (-3..+3 dB)': (ratio > -3.5) & (ratio <= 5),
            'low (-12..-3 dB)': (ratio > -12) & (ratio <= -3.5), 'weak (< -12 dB)': ratio <= -12}


def match(ref_n, ev, tol=40):
    """For each reference burst: index of the event within tol samples, or -1."""
    n = np.array([e['n'] for e in ev]) if ev else np.zeros(0)
    idx = -np.ones(ref_n.size, int)
    used = np.zeros(n.size, bool)
    if n.size:
        j = np.searchsorted(n, ref_n)
        for i, r in enumerate(ref_n):
            best, bj = tol + 1, -1
            for q in (j[i] - 1, j[i]):
                if 0 <= q < n.size and abs(n[q] - r) < best:
                    best, bj = abs(n[q] - r), q
            if bj >= 0:
                idx[i] = bj
                used[bj] = True
    return idx, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('record')
    ap.add_argument('interferer', nargs='?')
    ap.add_argument('--out', default='validation.json')
    ap.add_argument('--thr', type=float, default=0.06)
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--fa-seconds', type=float, default=20.0)
    ap.add_argument('--seconds', type=float, default=1.0)
    ap.add_argument('--only-interf', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(12345)
    y = np.load(a.record)[:int(a.seconds * d.FS)]
    res = dict(thr=a.thr, record=os.path.basename(a.record))
    T = y.size / d.FS

    ref_n, ratio, pdata, cfo0 = reference(y)
    cls = classes(ratio)
    psig = float(np.median(pdata))
    print('reference: %d video bursts in %.2f s; classes: %s; carrier offset %.0f Hz'
          % (ref_n.size, T, {k: int(v.sum()) for k, v in cls.items()}, np.median(cfo0)), flush=True)
    res['reference'] = dict(n=int(ref_n.size), classes={k: int(v.sum()) for k, v in cls.items()})

    # ---- 1. false alarms on pure noise ------------------------------------
    print('\n1. FALSE ALARMS on noise only (%.0f s)' % a.fa_seconds, flush=True)
    thr_list = [0.03, 0.035, 0.04, 0.045, 0.05, 0.06]
    counts = {t: 0 for t in thr_list}
    grid = {t: 0 for t in thr_list}
    rmax, done = 0.0, 0.0
    while done < a.fa_seconds and not a.only_interf:
        w = band_noise(int(d.FS), rng, 1.0)
        ev = d.run_array(w, thr=thr_list[0], refine=False)
        r = np.array([e['rho'] for e in ev]); n = np.array([e['n'] for e in ev])
        for t in thr_list:
            m = r > t
            counts[t] += int(m.sum())
            grid[t] += int(d.track_frames(n[m]).sum()) if m.sum() else 0
        rmax = max(rmax, r.max() if r.size else 0)
        done += 1.0
    for t in thr_list:
        print('   thr %.3f : %6.2f false events/s   after the 2.5 ms grid test: %.2f /s'
              % (t, counts[t] / max(done, 1), grid[t] / max(done, 1)))
    print('   largest rho seen in noise: %.4f' % rmax, flush=True)
    res['false_alarm'] = dict(seconds=done, per_s={str(t): counts[t] / max(done, 1) for t in thr_list},
                              per_s_grid={str(t): grid[t] / max(done, 1) for t in thr_list}, rho_max=float(rmax))

    def trial(snr_db, cfo_shift=0.0, interf=None):
        sig2 = psig / 10 ** (snr_db / 10)
        z = y
        if cfo_shift:
            z = y * np.exp(2j * np.pi * cfo_shift * np.arange(y.size) / d.FS).astype(np.complex64)
        z = z + band_noise(y.size, rng, sig2)
        if interf is not None:
            z = z + interf
        ev = d.run_array(z, thr=a.thr)
        idx, used = match(ref_n, ev)
        n = np.array([e['n'] for e in ev]) if ev else np.zeros(0)
        ok_grid = d.track_frames(n) if n.size else np.zeros(0, bool)
        det = idx >= 0
        det_grid = det & np.array([ok_grid[i] if i >= 0 else False for i in idx])
        err = np.array([n[i] - r for i, r in zip(idx, ref_n) if i >= 0])
        # chirp correction: a carrier offset moves the peak; use the CP estimate when present
        cfo_e = np.array([ev[i]['cfo'] for i in idx if i >= 0])
        fa = int((~used).sum()) if n.size else 0
        fa_grid = int((~used & ok_grid).sum()) if n.size else 0
        return det, det_grid, err, cfo_e, fa, fa_grid

    def sweep(title, key, snrs, **kw):
        print('\n' + title, flush=True)
        names = list(cls)
        print('   SNR dB | ' + ' | '.join('%-18s' % k for k in names) + ' | any     | extra ev/s (on grid) | timing rms ns (boost)')
        rows = []
        for s in snrs:
            acc = {k: [] for k in names}
            accg, fa, fag, terr = [], 0, 0, []
            for _ in range(a.draws):
                cf = rng.uniform(-12e3, 12e3) if kw.get('rand_cfo') else 0.0
                det, detg, err, cfo_e, f1, f2 = trial(s, cf, kw.get('interf'))
                for k in names:
                    acc[k].append(det[cls[k]].mean())
                accg.append(detg.mean())
                fa += f1; fag += f2
                e2 = err[cls[names[0]][det]] if det.any() else np.zeros(0)
                terr.extend((e2 - np.median(e2)).tolist() if e2.size else [])
            row = dict(snr=s, pd={k: float(np.mean(acc[k])) for k in names}, pd_any_grid=float(np.mean(accg)),
                       extra_per_s=fa / (a.draws * T), extra_grid_per_s=fag / (a.draws * T),
                       t_rms_ns=float(np.std(terr) / d.FS * 1e9) if len(terr) > 3 else None)
            rows.append(row)
            print('   %+5.0f  | ' % s + ' | '.join('%6.1f %%          ' % (100 * row['pd'][k]) for k in names)
                  + ' | %5.1f %% | %6.1f (%5.1f)       | %s'
                  % (100 * row['pd_any_grid'], row['extra_per_s'], row['extra_grid_per_s'],
                     '%.0f' % row['t_rms_ns'] if row['t_rms_ns'] is not None else '-'), flush=True)
        res[key] = rows

    snrs = [10, 0, -5, -10, -13, -16, -19, -22, -25]
    if not a.only_interf:
      sweep('2. DETECTION vs SNR, carrier offset as recorded (Pd per first-symbol class)', 'pd', snrs)
      sweep('3. DETECTION vs SNR, random extra carrier offset +-12 kHz per run', 'pd_cfo', snrs, rand_cfo=True)

    if a.interferer:
        z = np.load(a.interferer)[:y.size]
        if z.size < y.size:
            z = np.concatenate([z, np.zeros(y.size - z.size, np.complex64)])
        pz = np.mean(np.abs(z) ** 2)
        act = np.mean(np.abs(z) ** 2 > 4 * np.median(np.abs(z) ** 2) / 0.693)
        # level reference: interferer's mean power while it is active
        pact = np.mean(np.abs(z[np.abs(z) ** 2 > 4 * np.median(np.abs(z) ** 2) / 0.693]) ** 2)
        print('\n   interferer: active %.0f %% of the time' % (100 * act))
        for rel in (0, 10, 20):
            g = np.sqrt(psig * 10 ** (rel / 10) / pact)
            sweep('4. INTERFERENCE at %+d dB over the data symbols (while active), plus noise' % rel,
                  'interf_%+d' % rel, [10, 0, -10, -16], interf=(z * g).astype(np.complex64))
        # false alarms on the interferer alone
        ev = d.run_array((z / np.sqrt(pz)).astype(np.complex64) + band_noise(z.size, rng, 0.01), thr=a.thr)
        n = np.array([e['n'] for e in ev]) if ev else np.zeros(0)
        print('   interferer alone: %d events in %.1f s, %d on the 2.5 ms grid'
              % (n.size, T, int(d.track_frames(n).sum()) if n.size else 0))
        res['interferer_alone'] = dict(events=int(n.size), grid=int(d.track_frames(n).sum()) if n.size else 0)

    # ---- 5. does a carrier offset move the arrival time? ------------------
    print('\n5. TIMING shift vs carrier offset at +10 dB')
    rows = []
    for cf in (() if a.only_interf else (-10e3, -5e3, -2e3, 0, 2e3, 5e3, 10e3)):
        det, detg, err, cfo_e, _, _ = trial(10, cf)
        b = cls[list(cls)[0]][det]
        sh = float(np.median(err[b]))
        ce = float(np.nanmedian(cfo_e[b]) - np.median(cfo0))
        rows.append(dict(cfo=cf, shift_samples=sh, cfo_est=ce))
        print('   %+6.0f Hz : peak moves %+7.2f samples ; offset estimated from data symbols %+7.0f Hz ; Pd boost %.0f %%'
              % (cf, sh, ce, 100 * det[cls[list(cls)[0]]].mean()), flush=True)
    res['timing_vs_cfo'] = rows
    json.dump(res, open(a.out, 'w'), indent=1)
    print('\nwrote', a.out)



if __name__ == '__main__':
    t0 = time.time()
    main()
    print('%.0f s' % (time.time() - t0))

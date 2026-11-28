#!/usr/bin/env python3
"""
dl_channel_scan.py
==================

Measures the occupied band centre over time in every capture, to test one
hypothesis and catch one event.

THE HYPOTHESIS
DJI's Mobile SDK documents the OcuSync channel grid as 1 MHz steps anchored at
x.5 MHz: for 10 MHz bandwidth the centres run 2405.5, 2406.5 ... 2477.5, and
Channel Number is the integer 0.5 MHz below the centre. That documentation
covers OcuSync 1/2 era aircraft, NOT O4. The Mini 4 Pro downlink measured at
2450.49 MHz sits on channel 2450 to within 10 kHz, which is suggestive but is
one point. This scan collects the rest.

THE EVENT
O4 is advertised as adapting to terrestrial interference, and the obvious
mechanism is moving the video downlink. If a capture contains a hop, the step
between the two centres measures the grid directly and settles the question
without inference.

METHOD
Per time slice, average the periodogram, find every contiguous run above the
noise floor wider than a minimum, and report each band's power-weighted centre
and width. Slices are short enough to localise a hop in time and long enough to
average the burst structure out.

Nothing here is a detector: it is a measurement, and it assumes the signal is
strong, which it is in these captures.

USAGE
    python dl_channel_scan.py "C:\\DroneDatasets\\dji_mini4_pro\\VTSBW=10"
    python dl_channel_scan.py C:\\DroneDatasets --recurse
    python dl_channel_scan.py DIR --slice-ms 200 --min-bw 4
"""
import argparse, glob, os, re, sys
import numpy as np

NFFT = 8192


def read_meta(path):
    d = path if os.path.isdir(path) else os.path.dirname(path) or '.'
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', s)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def noise_floor(psd, pct=None, k=2.0, iters=30, deg=2):
    """Noise level as a SHAPED function of frequency, not a scalar.

    Three estimators failed here in three different ways. A percentile assumes
    how much of the span is empty, and at the 80% occupancy of the 60 MHz mode
    even the 20th percentile sits inside the signal. The mode of the log
    spectrum assumes the empty part is the majority -- above 50% occupancy the
    signal is the most common level and the floor lands on the signal. And a
    single clipped scalar ignores that the floor is not flat: a 100 MHz capture
    has anti-alias rolloff and gain shape, so one threshold either misses a 5 dB
    signal or swallows the pedestal and calls the whole span one 93 MHz band.

    Iterative clipping identifies the noise bins; a low-order polynomial fitted
    to those in the log domain carries the shape across the occupied part.
    Returns an array the same length as psd."""
    if pct is not None:
        return np.full_like(psd, float(np.percentile(psd, pct)))
    nf = float(np.percentile(psd, 5)) or float(psd.mean())
    sel = psd < k * nf
    for _ in range(iters):
        if sel.sum() < max(8, psd.size // 50):
            break
        new = float(psd[sel].mean())
        if new <= 0 or abs(new - nf) / nf < 0.005:
            nf = new or nf
            break
        nf = new
        sel = psd < k * nf
    if sel.sum() < max(16, psd.size // 25):
        return np.full_like(psd, nf)
    x = np.linspace(-1.0, 1.0, psd.size)
    c = np.polyfit(x[sel], np.log10(psd[sel] + 1e-30), deg)
    return 10 ** np.polyval(c, x)


def bands(psd, freqs, floor_db=6.0, min_bw=4e6, noise_pct=None, bridge=1.5e6):
    """Contiguous runs above the noise floor, as (centre, width, peak_dB).

    Two things the first version got wrong, both visible in the Avata captures:

    The noise floor was the MEDIAN of the spectrum. A 40 MHz signal fills 40% of
    a 100 MHz span and a 60 MHz signal fills 60%, so the median is pulled into
    the signal itself and the threshold rises above the very band being looked
    for. A low percentile is the floor whatever the occupancy.

    Runs were not bridged. An OFDM channel has a DC notch and guard structure,
    so a single wide channel breaks into several narrow pieces -- which is how a
    40 MHz mode reported 4.4 MHz bands. Gaps below `bridge` are closed first.

    Results are ordered by total power, not peak: a narrow strong emitter
    otherwise outranks the wide channel that is actually being measured."""
    nf = noise_floor(psd, noise_pct)
    on = psd > nf * 10 ** (floor_db / 10)
    df = freqs[1] - freqs[0]
    nb = max(1, int(round(bridge / df)))
    d = np.diff(on.astype(np.int8))
    st = list(np.flatnonzero(d == 1) + 1)
    en = list(np.flatnonzero(d == -1) + 1)
    if on.size and on[0]:
        st = [0] + st
    if len(en) < len(st):
        en.append(on.size)
    # Absolute gap width. The relative rule this replaces was self-defeating:
    # guard notches fragment a channel into small pieces, which makes the
    # relative limit small, which prevents the pieces reassembling -- a 9 MHz
    # channel broke into 0.8 MHz fragments and disappeared below min_bw.
    runs = []
    for a, b in zip(st, en):
        if runs and a - runs[-1][1] <= nb:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    out = []
    for a, b in runs:
        w = (b - a) * df
        if w < min_bw:
            continue
        p = psd[a:b]
        c = float(np.sum(freqs[a:b] * p) / np.sum(p))
        out.append((c, w, 10 * np.log10(p.max() / nf[a:b].mean()), float(p.sum())))
    out.sort(key=lambda x: -x[3])
    return [(c, w, s) for c, w, s, _ in out]


def scan_file(path, fc, fs, slice_ms, min_bw, noise_pct=None, bridge=1.5e6,
              floor_db=6.0):
    n_slice = int(fs * slice_ms / 1000)
    mm = np.memmap(path, dtype=np.complex64, mode='r')
    total = mm.shape[0]
    freqs = fc + np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / fs))
    rows = []
    for k, a in enumerate(range(0, total - n_slice + 1, n_slice)):
        seg = np.array(mm[a:a + n_slice])
        nw = seg.size // NFFT
        if nw < 1:
            continue
        w = np.hanning(NFFT)
        acc = np.zeros(NFFT)
        for i in range(nw):
            acc += np.abs(np.fft.fftshift(np.fft.fft(seg[i * NFFT:(i + 1) * NFFT] * w))) ** 2
        rows.append((k * slice_ms / 1000.0, bands(acc / nw, freqs, min_bw=min_bw)))
    del mm
    return rows


CLUSTER_TOL = 400e3      # centres within this are one channel, not a hop
MOVE_MIN = 750e3         # a real move must exceed the estimator's own scatter


def cluster(vals, tol):
    """Group centres that are the same channel seen repeatedly. The first
    version rounded to 100 kHz and called every rounding boundary a hop, which
    manufactured a string of spurious 0.1 MHz steps."""
    v = np.sort(np.asarray(vals, float))
    out, grp = [], [v[0]]
    for x in v[1:]:
        if x - grp[-1] <= tol:
            grp.append(x)
        else:
            out.append(grp)
            grp = [x]
    out.append(grp)
    return [(float(np.mean(g)), len(g), float(np.std(g))) for g in out]


def show_spectrum(psd, freqs, cols=96, rows=16):
    """Coarse ASCII spectrum. Whether a 40 MHz mode is one contiguous channel or
    several narrow ones is a question about the data, not about the band-finder,
    and it should be answered by looking."""
    n = psd.size // cols * cols
    p = 10 * np.log10(psd[:n].reshape(cols, -1).mean(axis=1) + 1e-30)
    p -= 10 * np.log10(noise_floor(psd)[:n].reshape(cols, -1).mean(axis=1))
    top = max(p.max(), 1.0)
    for r in range(rows, 0, -1):
        lo = top * (r - 1) / rows
        print('   %5.0f dB |' % (top * r / rows) +
              ''.join('#' if v >= lo else ' ' for v in p))
    f0, f1 = freqs[0] / 1e6, freqs[n - 1] / 1e6
    print('   ' + ' ' * 9 + '+' + '-' * cols)
    print('   ' + ' ' * 10 + '%-*.1f%*.1f' % (cols // 2, f0, cols // 2, f1) + '  MHz')


def channel_of(centre_hz):
    """Nearest OcuSync channel number and the residual from its x.5 MHz centre."""
    mhz = centre_hz / 1e6
    ch = int(round(mhz - 0.5))
    return ch, (mhz - (ch + 0.5)) * 1000.0          # residual in kHz


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path')
    ap.add_argument('--recurse', action='store_true',
                    help='walk subdirectories, one report per capture set')
    ap.add_argument('--slice-ms', type=float, default=250.0)
    ap.add_argument('--min-bw', type=float, default=4.0, help='MHz')
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--max-bands', type=int, default=3,
                    help='bands reported per slice, strongest total power first')
    ap.add_argument('--noise-pct', type=float, default=None,
                    help='force a percentile as the noise floor; default is the '
                         'mode of the log spectrum, which does not assume how '
                         'much of the span is empty')
    ap.add_argument('--floor-db', type=float, default=6.0,
                    help='dB above the noise floor for a bin to count as occupied')
    ap.add_argument('--show-spectrum', action='store_true',
                    help='print the averaged spectrum of the first slice of each '
                         'capture, so the band structure can be seen rather than '
                         'inferred from the band-finder')
    ap.add_argument('--bridge', type=float, default=1.0,
                    help='MHz; close gaps narrower than this before measuring')
    a = ap.parse_args()

    dirs = []
    if a.recurse:
        for root, _, fn in os.walk(a.path):
            if any(f.endswith('.iq') for f in fn):
                dirs.append(root)
    else:
        dirs = [a.path] if os.path.isdir(a.path) else [os.path.dirname(a.path) or '.']

    grid = {}
    for d in sorted(dirs):
        files = sorted(glob.glob(os.path.join(d, '*.iq')))
        if a.max_files:
            files = files[:a.max_files]
        if not files:
            continue
        fc, fs = read_meta(d)
        if fc is None:
            print(f'\n{d}\n  no sidecar XML, skipped')
            continue
        print(f'\n{d}')
        print(f'  centre {fc/1e6:.1f} MHz   {fs/1e6:.1f} MSa/s   {len(files)} file(s)')
        if a.show_spectrum:
            fcs, fss = fc, fs
            mm = np.memmap(files[0], dtype=np.complex64, mode='r')
            seg = np.array(mm[:min(mm.shape[0], int(fss * a.slice_ms / 1000))])
            del mm
            nw = max(1, seg.size // NFFT)
            w = np.hanning(NFFT)
            acc = np.zeros(NFFT)
            for i in range(nw):
                acc += np.abs(np.fft.fftshift(
                    np.fft.fft(seg[i * NFFT:(i + 1) * NFFT] * w))) ** 2
            show_spectrum(acc / nw,
                          fcs + np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / fss)))
        print('  %-22s %7s %10s %8s %7s %6s' %
              ('file', 't (s)', 'centre MHz', 'BW MHz', 'chan', 'dkHz'))
        seen = []
        for f in files:
            for t, bs in scan_file(f, fc, fs, a.slice_ms, a.min_bw * 1e6,
                                   a.noise_pct, a.bridge * 1e6, a.floor_db):
                for c, w, snr in bs[:a.max_bands]:
                    ch, res = channel_of(c)
                    seen.append((os.path.basename(f), t, c, w, ch, res))
                    print('  %-22s %7.2f %10.3f %8.2f %7d %+6.0f' %
                          (os.path.basename(f)[:22], t, c / 1e6, w / 1e6, ch, res))
        if seen:
            cl = cluster([s[2] for s in seen], CLUSTER_TOL)
            when = []
            print('  distinct centres:')
            for c, n, sd in cl:
                ch, res = channel_of(c)
                w = {(s[0], s[1]) for s in seen if abs(s[2] - c) <= CLUSTER_TOL}
                when.append(w)
                print('     %9.3f MHz  n=%3d  sd %5.0f kHz  -> channel %d, %+4.0f kHz'
                      % (c / 1e6, n, sd / 1e3, ch, res))
            # Two centres present in the SAME slice are two emitters, not a hop.
            # Only centres whose occupancy never overlaps in time can be a move.
            moved = []
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    if abs(cl[j][0] - cl[i][0]) <= MOVE_MIN:
                        continue
                    if when[i] & when[j]:
                        continue
                    moved.append((cl[i][0], cl[j][0]))
            if moved:
                print('  *** CENTRE MOVED (no time overlap) *** steps: ' +
                      ', '.join('%.3f MHz' % (abs(b - a) / 1e6) for a, b in moved))
            elif len(cl) > 1:
                print('  centres co-occur in time: simultaneous emitters, not a hop')
            r = np.array([s[5] for s in seen])
            print('  residual from the x.5 MHz grid: median %+.0f kHz, spread %.0f kHz'
                  % (np.median(r), r.std()))
            grid[d] = np.array([c for c, _, _ in cl])

    if len(grid) > 1:
        print('\n' + '=' * 74)
        print('  ALL CAPTURES: measured centres against the documented 1 MHz x.5 grid')
        allc = np.concatenate([v for v in grid.values()])
        for c in np.unique(np.round(allc / 1e4) * 1e4):
            ch, res = channel_of(c)
            print('   %10.3f MHz -> channel %d (%.1f MHz), residual %+.0f kHz'
                  % (c / 1e6, ch, ch + 0.5, res))
        if allc.size > 1:
            st = np.diff(np.sort(np.unique(np.round(allc / 1e5) * 1e5))) / 1e6
            print('   steps between distinct centres: ' +
                  ', '.join('%.3f' % s for s in st) + ' MHz')
    return 0


if __name__ == '__main__':
    sys.exit(main())

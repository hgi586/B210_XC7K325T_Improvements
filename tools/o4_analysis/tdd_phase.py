#!/usr/bin/env python3
"""
tdd_phase.py
============

Decides which end of the link transmits each family of bursts, from timing
alone.

THE ARGUMENT
A time-division link never lets both ends transmit at once. So bursts from the
AIRCRAFT fall in the aircraft's slots and bursts from the CONTROLLER fall in the
controller's, and the two sets occupy disjoint phases of the frame. Take the
video downlink as the reference -- it is unambiguously from the aircraft, being
the video -- and measure every other family's phase relative to it.

  phase clusters, never overlaps the downlink   -> same end, the aircraft
  phase clusters in the gaps between downlinks  -> the other end, the controller
  phase uniform                                 -> unrelated to this link

The uplink Zadoff-Chu bursts give a second reference: whatever end transmits
those, a family sharing their phase shares their transmitter.

WHY IT MATTERS
For time-difference geolocation the question is not how well a signal is
detected but where it comes from. The 4.4 MHz family runs at ~250 bursts/s
against the parked uplink's ~4/s, so if it comes from the controller it is
sixty times the material for locating the operator; if it comes from the
aircraft it locates the aircraft instead, which the video downlink already
does.

METHOD
Bursts are grouped into families by centre frequency and duration, the same way
burst_inventory.py reports them. The downlink's burst period is measured from
its own inter-arrival times rather than assumed. Every family's start times are
folded on that period and tested for clustering with a Rayleigh test, which is
the right statistic for a phase and needs no binning.

USAGE
    python tdd_phase.py DIR
    python tdd_phase.py DIR --max-files 2
"""
import argparse, glob, os, re, sys
import numpy as np

NFFT, HOP = 512, 2048
BANDS = ((2400e6, 2483.5e6), (5725e6, 5875e6))   # where the link may legally be


def in_band(f):
    return any(lo <= f <= hi for lo, hi in BANDS)
MIN_US = 100.0


def read_meta(d):
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', s)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def load_inventory():
    """Use burst_inventory's segmenter and band refinement rather than a second
    copy. A simpler one merged the downlink and two other families into a
    single 38 MHz band, because the per-burst refinement is what separates
    emitters that share a band."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, 'burst_inventory.py')
    if not os.path.exists(p):
        print('burst_inventory.py must sit beside this script')
        sys.exit(1)
    spec = importlib.util.spec_from_file_location('burst_inventory', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def find_bursts(x, fc, fs, BI, ul=None):
    """Bursts, each tested for the uplink Zadoff-Chu.

    The ZC bursts must be grouped by DETECTION, not by frequency. They run at
    only a few per second and sit 1 MHz from a busier neighbour, so grouping by
    centre either buries them below the display cut or folds them into that
    neighbour -- and their phase is the one measurement that says which end of
    the link a slot belongs to."""
    seg = BI.Segmenter(fs)
    df = fs / BI.Segmenter.NFFT
    out = []
    for a, b, f0, f1, pk in seg.bursts(x):
        if b - a < 4096:
            continue
        centre, bw = BI.refine_band(x[a:b], fc, fs, f0, f1, df)
        r = dict(t=a / fs, dur=(b - a) / fs, centre=centre, bw=bw, zc=None)
        if ul is not None:
            n = b - a
            sub = x[a:b] * np.exp(-2j * np.pi * (centre - fc) * np.arange(n) / fs)
            y = BI.to_baseband(sub, centre, fs, centre, 0)
            r['zc'] = ul(y)
        out.append(r)
    return out


def families(bursts, f_tol=0.7e6, d_tol=0.30):
    """Group bursts by centre frequency and duration."""
    fam = []
    for b in sorted(bursts, key=lambda r: (-r['bw'], r['centre'])):
        for g in fam:
            if (abs(b['centre'] - g['centre']) < f_tol
                    and abs(b['dur'] - g['dur']) < d_tol * g['dur']):
                g['n'] += 1
                g['t'].append(b['t'])
                g['centre'] += (b['centre'] - g['centre']) / g['n']
                break
        else:
            fam.append(dict(centre=b['centre'], dur=b['dur'], bw=b['bw'],
                            n=1, t=[b['t']]))
    return [g for g in fam if g['n'] >= 8]


def rayleigh(phases):
    """Clustering of angles. R near 1 is a tight phase, near 0 is uniform.
    p is exact for the uniform null, so no binning and no free parameters."""
    n = len(phases)
    if n < 4:
        return 0.0, 1.0, 0.0
    z = np.exp(2j * np.pi * np.asarray(phases))
    R = abs(np.mean(z))
    return R, float(np.exp(-n * R * R)), float(np.angle(np.mean(z)) / (2 * np.pi))


def burst_period(t, lo=1e-3, hi=5e-3):
    # lo/hi bound the inter-arrival times a train may have. A family whose
    # bursts are hundreds of ms apart -- the parked uplink at ~4/s -- has no
    # inter-arrival in this window and cannot fit its own period. It is still
    # tested against the reference period, which is what matters.
    """Period of a burst train, from its own inter-arrival times."""
    d = np.diff(np.sort(t))
    d = d[(d > lo) & (d < hi)]
    if d.size < 8:
        return None
    # The period must be good enough that drift over the WHOLE span stays
    # small: span/period periods accumulate, so an error d costs d.span/period
    # of phase. Over 7 s of 2.5 ms frames that is 2800 periods, and a 0.6 us
    # error -- one step of a 401-point grid -- drifts 1.7 ms, more than a whole
    # period. The reference's own R then falls from 0.99 to 0.72 and every
    # phase below it is scrambled. Refine iteratively to ~1 ns.
    t = np.asarray(sorted(t))
    p0 = float(np.median(d))
    bp, half = p0, 0.05 * p0
    for _ in range(8):
        grid = np.linspace(bp - half, bp + half, 401)
        R = np.abs(np.mean(np.exp(2j * np.pi * t[None, :] / grid[:, None]), axis=1))
        bp = float(grid[int(np.argmax(R))])
        half /= 20.0
    return bp


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path')
    ap.add_argument('--max-files', type=int, default=2)
    a = ap.parse_args()

    d = a.path if os.path.isdir(a.path) else os.path.dirname(a.path) or '.'
    files = sorted(glob.glob(os.path.join(d, '*.iq')))[:a.max_files]
    if not files:
        print('no .iq found')
        return 1
    fc, fs = read_meta(d)
    if fc is None:
        print('no sidecar XML')
        return 1
    print('%s\n  centre %.1f MHz  %.1f MSa/s  %d file(s)'
          % (d, fc / 1e6, fs / 1e6, len(files)))

    BI = load_inventory()
    ul = BI.UplinkTest()
    allb = []
    t0 = 0.0
    for f in files:
        x = np.fromfile(f, dtype=np.complex64)
        for b in find_bursts(x, fc, fs, BI, ul):
            b['t'] += t0
            allb.append(b)
        t0 += x.size / fs

    fam = sorted(families(allb), key=lambda g: -g['n'])
    # Drop anything outside the band the link may use. A family at 2495.87 MHz
    # -- outside ISM and 370 kHz off the channel grid -- was scoring R=0.998
    # and being chosen as the timing reference, at the same phase as two
    # in-band families. Three frequencies at one phase is one emission plus
    # spurious copies, not three emitters.
    out = [g for g in fam if not in_band(g['centre'])]
    fam = [g for g in fam if in_band(g['centre'])][:60]
    if out:
        print('\n  %d famil%s outside %s excluded: %s'
              % (len(out), 'y' if len(out) == 1 else 'ies',
                 ' / '.join('%.0f-%.0f MHz' % (a / 1e6, b / 1e6) for a, b in BANDS),
                 ', '.join('%.1f' % (g['centre'] / 1e6) for g in out[:6])))
    if not fam:
        print('  no families with enough bursts')
        return 1
    print('\n  families found (the 12 busiest of %d)' % len(fam))
    print('  %-12s %6s %8s %8s %10s' % ('centre', 'n', 'width', 'duration', 'rate'))
    for g in fam[:12]:
        print('  %9.2f MHz %6d %6.1f MHz %6.0f us %7.0f /s'
              % (g['centre'] / 1e6, g['n'], g['bw'] / 1e6, g['dur'] * 1e6,
                 g['n'] / max(t0, 1e-9)))

    # Each family declares its own period first. The video downlink is the
    # family whose origin is certain, but video is data-driven and its bursts
    # need not start on a rigid frame phase: measured over 7 s it locked to
    # its own period at only R=0.75 while four other families reached 0.83 to
    # 0.97. Referencing everything to the loosest clock in the set smears every
    # phase below it, so the reference is the best-locked family instead.
    for g in fam:
        g['per'] = burst_period(g['t'])
        if g['per']:
            g['R'] = rayleigh([t / g['per'] for t in g['t']])[0]
        else:
            g['R'] = 0.0
    print('\n  each family on its OWN period (only those that lock)')
    print('  %-12s %6s %11s %7s  %s' % ('centre', 'n', 'period ms', 'R', ''))
    for g in [x for x in fam if x['R'] > 0.6]:
        print('  %9.2f MHz %6d %11s %7.3f  %s'
              % (g['centre'] / 1e6, g['n'],
                 '%.5f' % (g['per'] * 1e3) if g['per'] else '-', g['R'],
                 'locked' if g['R'] > 0.6 else ''))

    locked = [g for g in fam if g['per'] and g['R'] > 0.6]
    if not locked:
        print('\n  no family is phase-locked to a period; nothing to compare')
        return 1
    ref = max(locked, key=lambda g: g['R'])
    per = ref['per']
    phr = rayleigh([t / per for t in ref['t']])[2]
    print('\n  reference: the best-locked family, %.2f MHz, %d bursts, '
          'period %.5f ms, R=%.3f' % (ref['centre'] / 1e6, ref['n'],
                                      per * 1e3, ref['R']))
    dl = max(fam, key=lambda g: g['n'] * (g['bw'] > 7e6))
    print('  the video downlink (certainly the AIRCRAFT) is %.2f MHz'
          % (dl['centre'] / 1e6))

    # Sort the phase table by how well each family locks, not by burst count.
    # A sparse but perfectly scheduled channel -- the parked uplink runs at
    # only a few bursts a second -- is exactly what this test is for, and
    # ranking by count buried it below two dozen busier families.
    # The video's phase must be known BEFORE any family is judged against it.
    # Sorting the table by lock quality moved the video late in the loop, so
    # families printed before it were compared against a default of zero --
    # two channels 0.004 of a frame apart got opposite verdicts.
    # the ZC bursts, wherever they were found, as one family
    zt = [b['t'] for b in allb if b['zc']]
    if len(zt) >= 8:
        zc_f = [b['centre'] for b in allb if b['zc']]
        fam.append(dict(centre=float(np.median(zc_f)), n=len(zt), t=zt,
                        dur=0.0, bw=0.0, per=None, R=0.0, zc=True))
        print('\n  %d bursts carry the uplink Zadoff-Chu, on %d distinct '
              'channels\n  (%s MHz) -- grouped as one family by detection'
              % (len(zt), len({round(f / 1e6) for f in zc_f}),
                 ', '.join('%.1f' % m for m in
                           sorted({round(f / 1e6, 1) for f in zc_f})[:8])))
    for g in fam:
        R, p, mu = rayleigh([(t / per) % 1.0 for t in g['t']])
        g['_R'], g['_p'], g['_mu'] = R, p, mu % 1.0
    dl_phase = dl['_mu']
    print('\n  phase on the reference period (sorted by lock, 30 shown)')
    print('  %-12s %6s %7s %10s %9s %s'
          % ('centre', 'n', 'R', 'p', 'phase', 'reading'))
    shown = sorted(fam, key=lambda x: -x['_R'])[:30]
    shown += [g for g in fam if g.get('zc') and g not in shown]
    for g in shown:
        R, p, mu = g['_R'], g['_p'], g['_mu']
        if R < 0.5 or p > 1e-6:
            read = 'not on this frame'
        else:
            sep = abs(((mu - dl_phase + 0.5) % 1.0) - 0.5)
            read = ('same slot as the video -> AIRCRAFT' if sep < 0.04
                    else 'slot %+.0f us from the video'
                    % (((mu - dl_phase + 0.5) % 1.0 - 0.5) * per * 1e6))
        tag = '  <== ZADOFF-CHU' if g.get('zc') else ''
        print('  %9.2f MHz %6d %7.3f %10.1e %8.3f  %s%s'
              % (g['centre'] / 1e6, g['n'], R, p, mu, read, tag))

    print('\n  A family that clusters in its own slot and never overlaps the')
    print('  downlink is transmitted by the other end of the link. At a high')
    print('  burst rate that is far better material for locating the operator')
    print('  than the parked uplink, which runs at only a few bursts a second.')
    return 0


if __name__ == '__main__':
    sys.exit(main())

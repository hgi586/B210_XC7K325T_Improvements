#!/usr/bin/env python3
"""o4_scan.py DIR MODE F_LO F_HI -- on every x.5 MHz raster centre, search all 30 sequence groups.
Env: O4_SEC (seconds analysed, default 0.15), O4_FILE (file index), O4_STEP (MHz, default 1)."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o4_detect as d
dd = sys.argv[1]; m = d.MODES[sys.argv[2]]; fc, fs = d.rfuav_meta(dd)
f0 = d.rfuav_files(dd)[int(os.environ.get('O4_FILE', '0'))]
lo, hi = float(sys.argv[3]), float(sys.argv[4])
sec = float(os.environ.get('O4_SEC', '0.15')); step = float(os.environ.get('O4_STEP', '1'))
print(dd, os.path.basename(f0), 'capture centre %.1f, mode %s MHz' % (fc/1e6, m.name), flush=True)
for c in np.arange(lo, hi+0.01, step):
    y, t0 = d.channelise_file(f0, c*1e6-fc, fs, seconds=sec, mode=m)
    acq = d.acquire(y, m, 0.06, sec)
    if acq is None:
        print('  %.1f MHz: nothing' % c, flush=True); continue
    ev = d.run_array(y, thr=0.06, mode=m, groups=(acq[0],))
    n = np.array([e['n'] for e in ev]); ok = d.track_frames(n, fs=m.fs)
    print('  %.1f MHz: group %2d  events %3d  on grid %3d (of %d frames)  rho med %.2f  data rho_cp med %.2f  cfo %+6.0f'
          % (c, acq[0], len(ev), ok.sum(), round(sec/2.5e-3), np.median([e['rho'] for e in ev]),
             np.nanmedian([e['rho_cp'] for e in ev]), np.nanmedian([e['cfo'] for e in ev])), flush=True)

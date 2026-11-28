#!/usr/bin/env python3
"""o4_discover.py FILE F_OFF_MHZ [mode] -- blind look at the first symbol of video-like bursts:
finds 12-symbol OFDM blocks by CP comb, steps back to the symbol before, and fits its chirp rate."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o4_detect as d
F = sys.argv[1]; foff = float(sys.argv[2])*1e6; m = d.MODES[sys.argv[3] if len(sys.argv) > 3 else '10']
sec = float(os.environ.get('O4_SEC', '0.5'))
y, _ = d.channelise_file(F, foff, seconds=sec, mode=m)
N, CP, SYM = m.nfft, m.ncp, m.sym
a, b = y[:-N], y[N:]; c = d.movsum(a*np.conj(b), CP); e = d.movsum(0.5*(abs(a)**2+abs(b)**2), CP).real
L = c.size - 11*SYM
S = sum(c[k*SYM:k*SYM+L] for k in range(12)); E = sum(e[k*SYM:k*SYM+L] for k in range(12))
p = d.movsum(np.abs(y)**2, 256).real/256; fl = np.percentile(p[::64], 10)
M = np.abs(S)
pk = d.Detector.peaks(M.astype(np.float32), 8*np.sqrt(12*CP)*fl, 13*SYM)
rho = M[pk]/E[pk]; lvl = 10*np.log10(E[pk]/(12*CP)/fl)
pk = pk[(rho > 0.7)]; print('12-symbol OFDM blocks found: %d in %.2f s ; level over floor median %.1f dB' % (pk.size, sec, np.median(lvl[rho > 0.7]) if pk.size else 0))
if pk.size > 3:
    dn = np.diff(pk)/(2.5e-3*m.fs); print('spacing in frames (most common):', dict(zip(*[x[:6].tolist() for x in np.unique(np.round(dn, 2), return_counts=True)])))
# refine block start: 13th-symbol check, then analyse symbols before the block
res = []
for j in pk[:300]:
    j0 = j
    if j0 - 3*SYM < 0: continue
    for back in (m.gap,):
        s0 = j0 - back
        x = y[s0+CP:s0+CP+N]
        X = np.fft.fftshift(np.fft.fft(x))[N//2-m.half:N//2+m.half+1]
        pw = np.mean(np.abs(x)**2)/ (E[j0]/(12*CP))
        cv = np.std(np.abs(np.delete(X, m.half)))/np.mean(np.abs(np.delete(X, m.half)))
        D = X[1:]*np.conj(X[:-1]); D = np.delete(D, [m.half-1, m.half]); D /= np.maximum(np.abs(D), 1e-30)
        sp = np.abs(np.fft.fft(D, 1 << 16)); res.append((10*np.log10(pw), cv, sp.max()/D.size, np.argmax(sp)/(1 << 16)))
res = np.array(res)
if res.size:
    good = res[:, 2] > 0.7
    print('symbol before the block: power vs data dB pct 10/50/90 %s ; |X| CV median %.2f ; chirp purity median %.2f ; pure in %d of %d'
          % (np.round(np.percentile(res[:, 0], [10, 50, 90]), 1).tolist(), np.median(res[:, 1]), np.median(res[:, 2]), good.sum(), len(res)))
    if good.any():
        f = res[good, 3]; u, cnt = np.unique(np.round(f, 4), return_counts=True); top = np.argsort(cnt)[::-1][:4]
        print('chirp rate f (cycles/bin^2):', u[top].tolist(), cnt[top].tolist(), ' -> q = f*nzc = %s (nzc %d)' % (np.round(u[top]*m.nzc, 2).tolist(), m.nzc))
        print('LTE rule q for group u: ', {u_: int(np.floor(m.nzc*(u_+1)/31+0.5)) for u_ in range(30)})

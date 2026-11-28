import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o4_slotcomb as o
y = np.load('y8.npy'); cps = np.load('cps.npy'); lab = np.load('lab.npy')
FS = o.FS; CFO = 9069.0
n = np.arange(y.size); yc = y*np.exp(-2j*np.pi*CFO*n/FS).astype(np.complex64)
j0 = cps[np.flatnonzero(lab == 1)[0]]
t = yc[j0:j0+548].astype(np.complex128); t /= np.sqrt(np.vdot(t, t).real)
p, floor = o.noise_power(y)
rows = []
for j in cps:
    seg = yc[j-400:j+400+548].astype(np.complex128)
    r = np.array([abs(np.vdot(t, seg[d:d+548]))**2 for d in range(0, 801)])
    e = np.array([np.vdot(seg[d:d+548], seg[d:d+548]).real for d in range(0, 801)])
    d = int(np.argmax(r/e)); q = j-400+d
    ppre = e[d]/548; pmf = r[d]/548          # power in window, and power explained by the template
    pdat = np.mean(np.abs(y[q+700:q+7000])**2)
    pbefore = np.mean(np.abs(y[q-300:q-20])**2)
    rows.append((q, r[d]/e[d], 10*np.log10(pmf/pdat), 10*np.log10(pdat/floor), 10*np.log10(pbefore/floor)))
rows = np.array(rows)
q, rho, ratio, dsnr, before = rows.T
print('template-explained preamble power / data-symbol power (dB): percentiles 5/25/50/75/95 = %s' % np.round(np.percentile(ratio, [5, 25, 50, 75, 95]), 1).tolist())
print('data-symbol SNR (dB): 5/50/95 = %s' % np.round(np.percentile(dsnr, [5, 50, 95]), 1).tolist())
print('power just before the preamble, dB over floor: 5/50/95 = %s' % np.round(np.percentile(before, [5, 50, 95]), 1).tolist())
h, ed = np.histogram(ratio, bins=[-40, -20, -10, -5, 0, 3, 5, 6, 7, 8, 10, 20])
print('histogram of that ratio:', list(zip(ed[:-1].tolist(), h.tolist())))
fr = np.round((q - q[0]) / 38399.98).astype(int)
print('ratio by burst, first 40 (dB):', np.round(ratio[:40], 0).astype(int).tolist())
print('frame idx,        first 40    :', fr[:40].tolist())
k = np.round((q-q[0])/38399.98); A = np.vstack([k, np.ones_like(k)]).T
(per, t0), *_ = np.linalg.lstsq(A, q, rcond=None); res = q-(per*k+t0)
print('preamble arrival vs 2.5 ms grid: period %.3f samples, residual rms %.2f samples, max |res| %.0f' % (per, res.std(), np.abs(res).max()))
u, c = np.unique(np.round(res).astype(int), return_counts=True)
print('residual histogram (samples: count):', dict(zip(u.tolist(), c.tolist())))

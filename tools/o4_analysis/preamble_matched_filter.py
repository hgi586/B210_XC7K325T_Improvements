import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o4_slotcomb as o
y = np.load('y8.npy'); cps = np.load('cps.npy'); lab = np.load('lab.npy')
FS = o.FS; CFO = 9069.0
n = np.arange(y.size); yc = y*np.exp(-2j*np.pi*CFO*n/FS).astype(np.complex64)
members = np.flatnonzero(lab == 1)
def mf(sig, t):
    N = 1 << 16; hop = N - t.size + 1; T = np.conj(np.fft.fft(t, N))
    out = np.zeros(sig.size - t.size + 1, np.complex64)
    for a in range(0, out.size, hop):
        r = np.fft.ifft(np.fft.fft(sig[a:a+N], N)*T)[:min(hop, out.size-a)]
        out[a:a+r.size] = r
    return out
j0 = cps[members[0]]
t = yc[j0:j0+548].astype(np.complex128); t /= np.sqrt(np.vdot(t, t).real)
R = mf(yc, t); E = o.movsum(np.abs(yc)**2, 548).real[:R.size]; rho = np.abs(R)**2/np.maximum(E, 1e-30)
loc = np.array([int(np.argmax(rho[j-400:j+401]))-400 for j in cps])
val = np.array([rho[j-400:j+401].max() for j in cps])
fr = np.round((cps - cps[0]) / 38399.98).astype(int)
print('per video burst: lag of best template match rel. to burst start, and rho')
for par in (0, 1):
    m = fr % 2 == par
    u, c = np.unique(loc[m], return_counts=True); top = np.argsort(c)[::-1][:4]
    print('  frame parity %d: %d bursts; rho median %.2f; most common lags %s (counts %s)'
          % (par, m.sum(), np.median(val[m]), u[top].tolist(), c[top].tolist()))
# ZC fit on the template symbol
X = np.fft.fftshift(np.fft.fft(t[36:548]))[256-150:256+151]
D = X[1:]*np.conj(X[:-1]); D /= np.abs(D)
sp = np.abs(np.fft.fft(D, 1 << 16)); f = np.argmax(sp)/(1 << 16)
print('ZC-type chirp: differential tone at %.5f cycles/bin, peak %.0f of 300 -> 1/f = %.2f ; f*N for N=301: %.2f, 307: %.2f, 311: %.2f, 313: %.2f, 317: %.2f, 331: %.2f, 337: %.2f, 349: %.2f, 353: %.2f, 599: %.2f, 601: %.2f'
      % ((f, sp.max(), 1/min(f, 1-f)) + tuple(f*N for N in (301, 307, 311, 313, 317, 331, 337, 349, 353, 599, 601))))
# noise test, evaluated directly at the true positions (no peak-picker)
p, floor = o.noise_power(y); st, en, pw = o.energy_bursts(p, floor)
dur = (en-st)/FS*1e6; vid = (dur > 440) & (dur < 540)
# per-burst data power, to see the spread
pv = pw[vid]
print('video burst power spread (dB rel. median): 5%% %.1f  25%% %.1f  75%% %.1f  95%% %.1f'
      % tuple(10*np.log10(np.percentile(pv, [5, 25, 75, 95])/np.median(pv))))
psig = np.median(pv); good = val > 0.25
print('bursts matching the template somewhere within +-400: %d / %d' % (good.sum(), cps.size))
tru = cps[good] + loc[good]
rng = np.random.default_rng(3)
thr = -np.log(1e-9)/548            # Pfa 1e-9 per sample on rho (exponential, mean 1/548)
print('threshold rho > %.4f (Pfa 1e-9 per sample)' % thr)
print('  data-symbol SNR in 10.4 MHz | Pd at true position | max rho over 1 s away from bursts | timing rms (ns)')
far = np.ones(R.size, bool)
for j in cps: far[max(0, j-9000):j+9000] = False
for snr in (0, -5, -10, -15, -18, -21):
    sig2 = psig/10**(snr/10)
    yn = yc + np.sqrt(sig2/2)*(rng.standard_normal(y.size)+1j*rng.standard_normal(y.size)).astype(np.complex64)
    Rn = mf(yn, t); En = o.movsum(np.abs(yn)**2, 548).real[:Rn.size]; rn = np.abs(Rn)**2/np.maximum(En, 1e-30)
    w = np.array([rn[q-3:q+4] for q in tru]); best = w.max(1); dl = w.argmax(1)-3
    ok = best > thr
    print('        %+4d               |      %5.1f %%        |        %.4f                   |  %.0f'
          % (snr, 100*ok.mean(), rn[far].max(), np.std(dl[ok])/FS*1e9 if ok.sum() > 2 else float('nan')))

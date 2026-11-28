import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o4_slotcomb as o
F = r"C:/DroneDatasets/DJI_MINI4_PRO/VTSBW=10/pack1_0-1s.iq"
if os.path.exists('y8.npy'): y = np.load('y8.npy')
else:
    y = o.channelise(F, 0.49e6); np.save('y8.npy', y)
p, floor = o.noise_power(y)
st, en, pw = o.energy_bursts(p, floor)
dur = (en-st)/o.FS*1e6
a, b = y[:-o.NF], y[o.NF:]
c = o.movsum(a*np.conj(b), o.NCP)
heads, cps = [], []
for i in range(st.size):
    if not (440 < dur[i] < 540) or st[i] < 1000: continue
    s = st[i]
    # first CP-correlation peak of the burst = CP start of the boosted first symbol
    j = s + int(np.argmax(np.abs(c[s:s+420])))
    cps.append(j)
cps = np.array(cps)
CFO = 9069.0
def useful(j):
    n = np.arange(j+36, j+36+512)
    return y[j+36:j+36+512] * np.exp(-2j*np.pi*CFO*n/o.FS)
H = np.array([useful(j) for j in cps])
Hf = np.fft.fftshift(np.fft.fft(H, axis=1), axes=1)
print('video bursts:', cps.size)
# occupied bins / flatness of the first symbol
mag = np.mean(np.abs(Hf)**2, 0); mag /= mag.max()
occ = np.flatnonzero(mag > 0.05)
print('first symbol occupied bins: %d..%d (%d bins, DC=256); magnitude spread inside (std/mean of |X|): %.2f'
      % (occ[0]-256, occ[-1]-256, occ.size, np.std(np.abs(Hf[:, occ]))/np.mean(np.abs(Hf[:, occ]))))
# is each bin constant modulus? per-burst CV of |X[k]| over occupied bins
cv = np.std(np.abs(Hf[:, occ]), axis=1)/np.mean(np.abs(Hf[:, occ]), axis=1)
print('per-burst |X| coefficient of variation over bins: median %.2f (Rayleigh data = 0.52, constant modulus -> 0)' % np.median(cv))
# comb structure? power on even vs odd bins
ev = mag[occ[occ % 2 == 0]].mean(); od = mag[occ[occ % 2 == 1]].mean()
print('mean power even bins / odd bins: %.2f' % (ev/od))
# pairwise correlation of first symbols in the frequency domain, timing-invariant:
# use differential across adjacent occupied bins D[k] = X[k] conj(X[k-1]) (removes timing ramp & common phase)
X = Hf[:, occ]
D = X[:, 1:] * np.conj(X[:, :-1]); D /= np.maximum(np.abs(D), 1e-30)
G = np.abs(D @ D.conj().T) / D.shape[1]
np.fill_diagonal(G, 0)
print('pairwise differential-phase similarity: fraction of pairs > 0.6: %.3f ; floor ~ %.3f'
      % ((G > 0.6).mean(), 1/np.sqrt(D.shape[1])))
# cluster greedily
lab = -np.ones(cps.size, int); k = 0
for i in range(cps.size):
    if lab[i] >= 0: continue
    lab[i] = k
    lab[(G[i] > 0.6) & (lab < 0)] = k
    k += 1
cnt = np.bincount(lab)
print('clusters:', k, ' sizes (sorted):', sorted(cnt.tolist(), reverse=True)[:30])
fr = np.round((cps - cps[0]) / 38399.774).astype(int)
print('label sequence by burst (first 80):', lab[:80].tolist())
print('frame index (first 80):', fr[:80].tolist())
# same test for a data symbol (symbol 5) as a control
def useful_at(j, m): 
    q = j + 684 + (m-1)*548
    n = np.arange(q+36, q+36+512); return y[q+36:q+36+512] * np.exp(-2j*np.pi*CFO*n/o.FS)
for m in (1, 2, 3, 5, 6, 9, 12):
    Hm = np.fft.fftshift(np.fft.fft(np.array([useful_at(j, m) for j in cps]), axis=1), axes=1)[:, occ]
    Dm = Hm[:, 1:]*np.conj(Hm[:, :-1]); Dm /= np.maximum(np.abs(Dm), 1e-30)
    Gm = np.abs(Dm @ Dm.conj().T)/Dm.shape[1]; np.fill_diagonal(Gm, 0)
    # comb-2 version: differential across k and k-2
    D2 = Hm[:, 2:]*np.conj(Hm[:, :-2]); D2 /= np.maximum(np.abs(D2), 1e-30)
    De, Do = D2[:, 0::2], D2[:, 1::2]
    Ge = np.abs(De @ De.conj().T)/De.shape[1]; np.fill_diagonal(Ge, 0)
    Go = np.abs(Do @ Do.conj().T)/Do.shape[1]; np.fill_diagonal(Go, 0)
    print('data symbol %2d: pairs>0.6 (adjacent-bin diff) %.3f | comb-2 diff: even %.3f (median %.2f)  odd %.3f (median %.2f)'
          % (m, (Gm > 0.6).mean(), (Ge > 0.6).mean(), np.median(Ge), (Go > 0.6).mean(), np.median(Go)))
np.save('cps.npy', cps); np.save('lab.npy', lab)

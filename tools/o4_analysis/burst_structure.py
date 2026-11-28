import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ['x']
import o4_slotcomb as o
mm = np.memmap(r"C:/DroneDatasets/DJI_MINI4_PRO/VTSBW=10/pack1_0-1s.iq", dtype=np.complex64, mode='r')
y = o.channelise(r"C:/DroneDatasets/DJI_MINI4_PRO/VTSBW=10/pack1_0-1s.iq", 0.49e6, nchunks=2)
np.save('y2.npy', y)
p, floor = o.noise_power(y)
st, en, pw = o.energy_bursts(p, floor)
dur = (en-st)/o.FS*1e6
print('n bursts', st.size)
a, b = y[:-o.NF], y[o.NF:]
c = o.movsum(a*np.conj(b), o.NCP)
e = o.movsum(0.5*(abs(a)**2+abs(b)**2), o.NCP).real
# precise edges: 16-sample power
p16 = o.movsum(np.abs(y)**2, 16).real/16
for i in (3, 10, 40, 77):
    s, t = st[i], en[i]
    seg = slice(s-800, t+800)
    # precise start/end: first/last sample where p16 > burst power/4
    lv = pw[i]/4
    w = np.flatnonzero(p16[s-800:t+800] > lv)
    s0, e0 = s-800+w[0], s-800+w[-1]+16
    m = np.abs(c[s-800:t+800]); r = m/np.maximum(e[s-800:t+800],1e-30)
    pk = o.find_peaks(m, 0.3*m.max(), 300) + s-800
    print('\nburst %d: energy dur %.0f us; sharp start %d end %d -> %d samples (%.1f us)  = %.2f symbols of 548'
          % (i, dur[i], s0, e0, e0-s0, (e0-s0)/o.FS*1e6, (e0-s0)/548))
    print('  CP-corr peaks rel. to sharp start:', (pk - s0).tolist())
    print('  spacings:', np.diff(pk).tolist())
    print('  rho at peaks:', np.round(np.abs(c[pk])/e[pk], 2).tolist())
    print('  rel height  :', np.round(np.abs(c[pk])/np.abs(c[pk]).max(), 2).tolist())

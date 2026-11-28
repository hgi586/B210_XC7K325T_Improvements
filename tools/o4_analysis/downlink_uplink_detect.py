#!/usr/bin/env python3
"""
downlink_uplink_detect.py
=========================

Detects the aircraft from the O4 downlink and the ground transmitter from the
uplink Zadoff-Chu, in one streaming chain, with the downlink cueing the uplink.

Arranged the way it would go into fabric: a continuous sample stream through
stages that each carry their own state. Chunk boundaries are invisible in the
result. Floating point throughout, so a fixed-point study can follow.

    FRONT END        tune, resample to 15.36 MSa/s, one raster channel
  --- CRAFT --------------------------------------------------------------
    CP CORRELATOR    lag 512, integrate 36, normalised (level-independent)
    SYMBOL FOLD      coherent over the 548-sample symbol period
    BURST GATE       burst epochs from the folded metric envelope
    CADENCE M-of-N   inter-burst period must sit in 2.00-2.86 ms
    STAGE 2          comb-2 pilot structure, 8 hypotheses   [switchable]
  --- TRANSMITTER --------------------------------------------------------
    ZC MATCHED FILTER   length-601 Zadoff-Chu, root 600, normalised
    TDD VETO            reject any ZC inside a detected downlink burst
    PAIRING             partner 1096 samples later -> TYPE A, else TYPE B
    FRAME M-of-N        same 10 ms frame phase across >= 3 frames

WHY THE DOWNLINK COMES FIRST
The aircraft is horizon-limited; the ground transmitter is at 1.5 m and falls
into a d^-4 regime past ~230 m, so the downlink is detectable far beyond the
uplink. It is the natural cue, it is frame-locked to the uplink (TDD), and its
burst windows are where the uplink correlator's false alarms come from.

THE STAGE 2 SWITCH
--stage2 on   the downlink pilots are assumed stable burst to burst, so a
              comb-2 structure test over 8 placements runs and carries the
              specificity against Wi-Fi and 5G NR mu=1.
--stage2 off  pilots assumed unusable. The downlink is declared on the CP
              correlator plus burst cadence alone, which cannot separate O4
              from NR mu=1, so specificity falls entirely on the uplink ZC.

USAGE
    python downlink_uplink_detect.py                          # self-check
    python downlink_uplink_detect.py --snr -8 --stage2 off
    python downlink_uplink_detect.py DIR --channel 2419.5
"""
import argparse, glob, os, re, sys
import numpy as np

# ------------------------------------------------------- rates, numerology ---
FS_IN     = 100e6
FS        = 15.36e6                 # working rate; both numerologies exact here
FRAME     = int(0.010 * FS)         # 153600

NU_FFT, NU_CP, PU = 1024, 72, 1096  # uplink  15 kHz
ND_FFT, ND_CP, PD = 512, 36, 548    # downlink 30 kHz
SCS_D     = FS / ND_FFT             # 30 kHz
SLOT_D    = 14 * PD                 # 7672 = 499.48 us

N_ZC, U_ROOT = 601, 600             # root 600 = -1 mod 601, measured
HALF      = (N_ZC - 1) // 2

RASTER    = 5.0e6
ANCHORS   = ((2.30e9, 2.55e9, 2414.5e6), (5.60e9, 5.95e9, 5736.5e6))
ISM       = ((2400e6, 2483.5e6), (5725e6, 5850e6))

# front end: overlap-save slicing, contiguous output
BLK_IN, STEP_IN = 500_000, 468_750
BLK_OUT, VALID  = 76_800, 72_000
EDGE            = (BLK_OUT - VALID) // 2

# downlink detection
FOLD_SLOTS  = 8                     # slots folded coherently -> ~20 ms dwell
PFA_D       = 1e-6
def s2_lin_thr(nb, ncell):
    """Threshold for the block-coherent statistic. Noise gives 1.0 with spread
    1/sqrt(nb); the statistic is a max over ncell hypotheses, so the per-cell
    false-alarm probability carries that factor."""
    from math import sqrt, log
    pfa = PFA_D / max(ncell, 1)
    k = sqrt(2.0) * 2.0                       # placeholder, refined below
    k = abs(np.sqrt(2) * _erfcinv(2 * pfa))
    return 1.0 + k / np.sqrt(max(nb, 1))


def _erfcinv(x):
    from scipy.special import erfcinv
    return float(erfcinv(x))


S2_TMPL_THR = 5.0 / np.sqrt(144)       # differential matched-filter threshold
S2_FRAC     = 0.25                     # fraction of dwells that must clear S2_THR
ACQ_DWELLS  = 8                        # dwells of timing acquisition before the
                                       # symbol phase is frozen
S2_THR      = 5.0 / np.sqrt(2 * 144)   # 5x the self-referential random-walk
                                       # floor of 1/sqrt(288) = 0.059
BURST_MIN   = int(0.7 * SLOT_D)   # smoothing costs ~K symbols of ramp, so the
                                  # 'on' run is shorter than the 14-symbol slot
CAD_LO, CAD_HI = int(0.00190 * FS), int(0.00300 * FS)
M_CAD, N_CAD   = 2, 3               # M-of-N on burst cadence

# uplink detection
PFA_U       = 1e-9
RHO_U       = -np.log(PFA_U) / (NU_FFT - 1)
BLANK       = PU - 56
PAIR_TOL    = 3
FRAME_TOL   = int(50e-6 * FS)       # frame-phase agreement for M-of-N
M_FRAME     = 3


# ---------------------------------------------------------------- helpers ---
def zc_time(u=U_ROOT):
    """One ZC OFDM symbol, time domain, NU_FFT samples, unit energy."""
    k = np.arange(N_ZC)
    X = np.zeros(NU_FFT, complex)
    X[np.arange(-HALF, HALF + 1) % NU_FFT] = np.exp(-1j * np.pi * u * k * (k + 1) / N_ZC)
    X[0] = 0                                        # DC punctured
    t = np.fft.ifft(X)
    return t / np.sqrt(np.vdot(t, t).real)


def raster_channels(fc, fs):
    for lo, hi, a in ANCHORS:
        if lo <= fc <= hi:
            k0 = int(np.ceil((fc - fs / 2 + FS / 2 - a) / RASTER))
            k1 = int(np.floor((fc + fs / 2 - FS / 2 - a) / RASTER))
            ch = [a + k * RASTER for k in range(k0, k1 + 1)]
            for blo, bhi in ISM:
                if blo <= fc <= bhi:
                    ch = [c for c in ch if c - 4.5e6 >= blo and c + 4.5e6 <= bhi]
                    break
            return ch
    return [fc]


def moving_sum(x, w, carry):
    """Streaming moving sum of width w. Returns (out, new_carry)."""
    v = np.concatenate([carry, x])
    cs = np.concatenate(([0.0 * v[0]], np.cumsum(v)))
    out = cs[w:] - cs[:-w]
    return out, v[-(w - 1):] if w > 1 else v[:0]


# -------------------------------------------------------------- front end ---
class WidebandFrontEnd:
    """One wideband stream in, N channel streams out.

    The forward FFT is computed ONCE per block and every channel takes its own
    slice: 16.6 ms for the transform against 1.4 ms for a slice and inverse, so
    repeating it per channel wasted thirteen fourteenths of the most expensive
    stage, and re-read the capture fourteen times.

    This is also the hardware topology. The AD9361 produces one wideband stream
    and the fabric fans it out to per-channel decimators; a shared front end
    feeding N channel workers is the same arrangement, so the model stays
    faithful to the target instead of diverging for convenience."""

    def __init__(self, fc, chans, sigma, rng):
        self.fc, self.chans, self.sigma, self.rng = fc, list(chans), sigma, rng
        self.idx = []
        for ch in self.chans:
            k = int(round((ch - fc) / (FS_IN / BLK_IN)))
            self.idx.append((np.arange(-BLK_OUT // 2, BLK_OUT // 2) + k) % BLK_IN)

    def stream(self, paths):
        for p in paths:
            mm = np.memmap(p, dtype=np.complex64, mode='r')
            n = mm.shape[0]
            for a in range(0, max(1, n - BLK_IN + STEP_IN), STEP_IN):
                b = np.array(mm[a:a + BLK_IN])
                if b.size < BLK_IN:
                    b = np.concatenate([b, np.zeros(BLK_IN - b.size, np.complex64)])
                if self.sigma:
                    b = b + (self.sigma / np.sqrt(2)) * (
                        self.rng.standard_normal(b.size)
                        + 1j * self.rng.standard_normal(b.size))
                X = np.fft.fft(b)                       # once, for all channels
                out = []
                for idx in self.idx:
                    y = np.fft.ifft(np.fft.fftshift(X[idx]) * (BLK_OUT / BLK_IN))
                    out.append(y[EDGE:EDGE + VALID])
                yield out
            del mm


# ------------------------------------------------------- downlink stage 1 ---
class CPStage:
    """Delay-and-correlate at the downlink FFT lag, folded coherently over the
    symbol period. Level-independent: the metric is |sum r.conj(r_lag)| over
    the energy in the same window, so no noise estimate is needed."""

    def __init__(self):
        self.tail = np.zeros(ND_FFT, complex)   # exactly the lag: one product
                                                #  per new sample, no re-emission
        self.cs_c = np.zeros(ND_CP - 1, complex)
        self.cs_e = np.zeros(ND_CP - 1)
        self.acc_c = np.zeros(PD, complex)          # coherent fold
        self.acc_e = np.zeros(PD)
        self.pos = 0                                 # absolute output index
        self.fold_n = 0
        self.thr = np.sqrt(-np.log(PFA_D) / (ND_CP * 14 * FOLD_SLOTS))
        self.width = ND_CP

    def push(self, y):
        L = y.size
        v = np.concatenate([self.tail, y])
        a, b = v[:L], v[ND_FFT:ND_FFT + L]      # exactly L products
        prod = a * np.conj(b)
        ener = 0.5 * (np.abs(a) ** 2 + np.abs(b) ** 2)
        c, self.cs_c = moving_sum(prod, ND_CP, self.cs_c)
        e, self.cs_e = moving_sum(ener, ND_CP, self.cs_e)
        self.tail = v[-ND_FFT:]
        n = min(c.size, e.size)
        c, e = c[:n], e[:n]
        base = self.pos
        self.pos += n
        ph = (base + np.arange(n)) % PD
        np.add.at(self.acc_c, ph, c)
        np.add.at(self.acc_e, ph, e)
        self.fold_n += n
        return base, c, e

    def ready(self):
        return self.fold_n >= FOLD_SLOTS * SLOT_D

    def verdict(self):
        """Return (detected, symbol_phase, metric, cfo_hz) and reset the fold."""
        m = np.abs(self.acc_c) / np.maximum(self.acc_e, 1e-30)
        j = int(np.argmax(m))
        # half-max width of the CP plateau. The plateau is N_cp wide plus the
        # multipath delay spread, so the excess gives tau and hence the
        # coherence bandwidth that sets the stage-2 block size.
        half = m[j] / 2
        lo = hi = j
        while m[(lo - 1) % PD] > half and (j - lo) < PD // 2:
            lo -= 1
        while m[(hi + 1) % PD] > half and (hi - j) < PD // 2:
            hi += 1
        self.width = hi - lo + 1
        cfo = np.angle(self.acc_c[j]) / (2 * np.pi * ND_FFT / FS)
        out = (True, j, float(m[j]), float(cfo))     # timing only; the gated
        #                                              fold below decides detection
        self.acc_c[:] = 0
        self.acc_e[:] = 0
        self.fold_n = 0
        return out


class BurstGate:
    """Two-pass, as the downlink analysis prescribes: the blind fold gives the
    symbol phase only, then the per-symbol metric at that phase gates the fold
    onto the bursts. Folding through the gaps dilutes by the duty cycle and
    costs about 7 dB."""

    K_SMOOTH = 4                                  # symbols averaged before gating
    PFA_SYM  = 3e-3

    def __init__(self):
        self.thr_on = np.sqrt(-np.log(self.PFA_SYM) / (self.K_SMOOTH * ND_CP))
        self.thr_off = 0.7 * self.thr_on
        self.on, self.start = False, 0
        self.bursts = []
        self.sc, self.se = 0j, 0.0                # gated fold accumulators
        self.n_sym = 0
        self.mbuf, self.cbuf, self.ebuf, self.tbuf = [], [], [], []

    def push(self, base, c, e, phase):
        idx = np.arange(base, base + min(c.size, e.size))
        sel = (idx % PD) == phase
        if not sel.any():
            return
        cc, ee, tt = c[:idx.size][sel], e[:idx.size][sel], idx[sel]
        self.cbuf += list(cc); self.ebuf += list(ee); self.tbuf += list(tt)
        self.mbuf += list(np.abs(cc) / np.maximum(ee, 1e-30))
        K = self.K_SMOOTH
        while len(self.mbuf) >= K:
            m = float(np.mean(self.mbuf[:K]))
            t = self.tbuf[0]
            if not self.on and m > self.thr_on:
                self.on, self.start = True, t
            elif self.on and m < self.thr_off:
                if t - self.start >= BURST_MIN:
                    self.bursts.append((self.start, t))
                self.on = False
            if self.on:                            # gated fold, one symbol per step
                self.sc += self.cbuf[K - 1]; self.se += self.ebuf[K - 1]
                self.n_sym += 1
            del self.mbuf[:1], self.cbuf[:1], self.ebuf[:1], self.tbuf[:1]

    def metric(self):
        if self.n_sym < 14:
            return 0.0, 0.0
        m = abs(self.sc) / max(self.se, 1e-30)
        thr = np.sqrt(-np.log(PFA_D) / (ND_CP * self.n_sym))
        return float(m), float(thr)

    def cadence_ok(self):
        if len(self.bursts) < N_CAD:
            return False, 0
        d = np.diff(np.array([b[0] for b in self.bursts]))
        good = int(np.sum((d >= CAD_LO) & (d <= CAD_HI)))
        return good >= M_CAD, good

    def inside(self, t):
        for a, b in self.bursts:
            if a - PD <= t <= b + PD:
                return True
        return False


# ------------------------------------------------------- downlink stage 2 ---
def load_dl_template(path):
    """Burst-averaged pilot differential recovered by pilot_values.py.
    144 elements = comb-2 differential over 289 subcarriers centred on DC."""
    z = np.load(path)
    T = {}
    for k in z.files:
        m = re.search(r'sym(\d+)', k)
        if m:
            v = z[k]
            T[int(m.group(1))] = v / np.maximum(np.abs(v), 1e-30)
    return T


def pilots_from_diff(T):
    """Integrate the differential to absolute pilot values. p[0] is arbitrary
    and an unknown linear ramp remains; the constant is absorbed in the block
    magnitude and the ramp is a timing offset, so neither affects |Z_b|."""
    out = {}
    for sym, D in T.items():
        p = np.empty(D.size + 1, complex)
        p[0] = 1.0
        p[1:] = np.cumprod(D)
        out[sym] = p / np.abs(p)
    return out


def block_size_from_cp(width):
    """Pilots per coherence block implied by the CP plateau width.

    INFORMATIONAL ONLY. The blind fold is diluted by the burst duty cycle and
    sits on a pedestal, so its half-max width overstates the delay spread and
    drives the block size to 1 -- which throws away all coherent gain. The
    operating block size is set by --pilot-block instead; too small costs gain
    gracefully, too large destroys the sum as the channel rotates within it."""
    tau = max(width - ND_CP, 1) / FS
    return int(np.clip(round((1.0 / (5.0 * tau)) / (2 * SCS_D)), 1, 145))


def band_centre(S, width=289):
    """Occupied-band centre in subcarriers: the position of a width-wide window
    holding the most energy. A centroid of the occupied bins lands between
    emitters when a 15.36 MHz slice holds more than one, which puts the pilot
    window outside the FFT and makes stage 2 return nothing at all."""
    p = np.mean(np.abs(np.stack(S)) ** 2, axis=0)
    c = np.concatenate(([0.0], np.cumsum(p)))
    e = c[width:] - c[:-width]
    return int(np.argmax(e)) + width // 2


NZ_DELAY, N_TAP = 256, 3


def s2_delay_thr(ncell, ntap=N_TAP):
    """Max over ncell cells of a Gamma(ntap,1) statistic."""
    from scipy.stats import gamma
    return float(gamma.isf(PFA_D / max(ncell, 1), ntap))


def stage2_delay(y, start, cfo, P, span=20, search=6):
    """Pilot matched filter evaluated in the DELAY domain.

        z_k = sum over the 3 pilot symbols of conj(p_k).Y_k
        S   = max over delay of |DFT_k(z)|^2 / sum|z|^2,  summed over N_TAP taps

    A sub-symbol timing error puts a phase ramp 2.pi.k.delta/N_FFT across the
    pilots. Summing z directly requires that ramp to be zero -- 12 samples of
    error collapses the statistic from 15.9 to 2.5, and the burst gate cannot
    deliver timing that good. Transforming across k turns the ramp into a peak
    position instead, so timing is found rather than assumed: 36 samples of
    error costs 7%, 200 samples costs 38%.

    It also recovers the full coherent gain. Block-coherent combining was
    limited to the coherence bandwidth because the channel rotates across the
    band; in the delay domain that rotation IS the impulse response, so
    multipath lands in adjacent taps and is summed rather than destroying the
    sum. S is 1 per tap under noise and approaches 3.N_P when locked.

    Returns (statistic, (q, offset), n_pilots, n_taps)."""
    NP = 145
    need = 2 * NP - 1
    if start < 0 or start + span * PD + ND_FFT > y.size:
        return None
    seg = y[start:start + span * PD + ND_FFT]
    if cfo:
        seg = seg * np.exp(-2j * np.pi * cfo * np.arange(seg.size) / FS)
    F = [np.fft.fftshift(np.fft.fft(seg[i * PD:i * PD + ND_FFT])) for i in range(span)]
    c0 = band_centre(F, need)
    p = next(iter(P.values()))
    best = (0.0, None, 0, 0)
    for q in range(span - 8):
        for off in range(-search, search + 1):
            a = c0 + off - NP + 1
            if a < 0 or a + need > ND_FFT:
                continue
            z = np.zeros(NP, complex)
            ok = True
            for sy in (q, q + 4, q + 8):
                Y = F[sy][a:a + need:2]
                if Y.size != NP:
                    ok = False
                    break
                z += np.conj(p) * Y
            den = np.sum(np.abs(z) ** 2)
            if not ok or den <= 0:
                continue
            Pw = np.abs(np.fft.fft(z, NZ_DELAY)) ** 2 / den
            m = int(np.argmax(Pw))
            v = float(np.sum(np.take(Pw, range(m - N_TAP // 2, m + N_TAP // 2 + 1),
                                     mode='wrap')))
            if v > best[0]:
                best = (v, (q, off), NP, N_TAP)
    return best


def stage2_pilots(y, start, cfo=0.0, span=20):
    """Self-referential matched filter on the comb-2 pilots.

    The pilots repeat on symbols {q, q+4, q+8} with the SAME values, so a slot
    can be correlated against itself:

        Z = sum over comb-p subcarriers of  Y_q[k] . conj(Y_q+4[k])

    On pilot subcarriers X_q[k] = X_q+4[k], so each term has zero phase and the
    unit-modulus sum is coherent over all 144 subcarriers. On data subcarriers
    the two symbols are independent, so the phases are random and the sum is a
    random walk with floor 1/sqrt(288) = 0.059.

    Two properties matter. The channel cancels in magnitude, so frequency
    selectivity costs almost nothing (0.96 -> 0.92 on a 6-tap channel). And the
    statistic tests REPETITION, which is the thing stage 2 depends on: when the
    pilots are seeded per slot it falls to 0.20 while a modulus-variance test
    rises to 2.6, i.e. that test would declare on exactly the case that
    invalidates stage 2.

    It needs no template, at the cost of squaring loss -- useful to about -5 dB
    on a single slot, against -16.3 dB for a true matched filter against known
    pilot values. Returns (statistic, (q, parity))."""
    k = np.r_[np.arange(-144, 0), np.arange(1, 145)]
    ki, par = k % ND_FFT, (k % 2 + 2) % 2
    if start < 0 or start + span * PD + ND_FFT > y.size:
        return None
    # Apply the CFO the CP fold already measured. A whole-subcarrier offset is
    # harmless and a constant phase between symbols cancels in the product, but
    # a FRACTIONAL offset leaks each subcarrier into its neighbours -- and the
    # neighbour is the other comb, which is exactly what this test separates.
    # Half a subcarrier takes the statistic from 1.00 to 0.47.
    seg = y[start:start + span * PD + ND_FFT]
    if cfo:
        seg = seg * np.exp(-2j * np.pi * cfo * np.arange(seg.size) / FS)
    S = []
    for i in range(span):
        a = i * PD
        S.append(np.fft.fft(seg[a:a + ND_FFT])[ki])
    best = (0.0, None)
    for q in range(span - 8):
        for p in (0, 1):
            m = par == p
            z, n = 0j, 0
            for A, B in ((S[q], S[q + 4]), (S[q + 4], S[q + 8])):
                pr = A[m] * np.conj(B[m])
                # PHASE ONLY: every bin contributes equally. Weighting by
                # magnitude lets a single strong bin dominate both the sum and
                # its normaliser, so a bare CW tone with no pilots at all scores
                # 0.996 -- which is what declared the craft on nine channels.
                # Unit modulus drops that to 0.109 and leaves real pilots at 1.0.
                z += np.sum(pr / np.maximum(np.abs(pr), 1e-30))
                n += pr.size
            v = abs(z) / max(n, 1)
            if v > best[0]:
                best = (v, (q, p))
    return best


# --------------------------------------------------------- uplink stage ----
class ZCStage:
    """Normalised matched filter for the uplink ZC, streaming overlap-save."""

    NFFT = 4096

    def __init__(self):
        self.t = zc_time()
        self.T = np.fft.fft(self.t, self.NFFT)
        self.hop = self.NFFT - NU_FFT + 1
        self.state = np.zeros(NU_FFT - 1, complex)
        self.buf = np.zeros(0, complex)
        self.pos = 0
        self.ecar = np.zeros(NU_FFT - 1)

    def push(self, y):
        self.buf = np.concatenate([self.buf, y])
        out = []
        while self.buf.size >= self.hop:
            seg = np.concatenate([self.state, self.buf[:self.hop]])
            R = np.fft.ifft(np.fft.fft(seg, self.NFFT) * np.conj(self.T))[:self.hop]
            e, self.ecar = moving_sum(np.abs(seg[NU_FFT - 1:]) ** 2, NU_FFT, self.ecar)
            n = min(R.size, e.size)
            rho = np.zeros(n)
            m = e[:n] > 0
            rho[m] = (np.abs(R[:n]) ** 2)[m] / e[:n][m]
            base = self.pos
            self.pos += self.hop
            self.state = seg[-(NU_FFT - 1):]
            self.buf = self.buf[self.hop:]
            out.append((base, rho, R[:n]))
        return out


# ---------------------------------------------------------------- engine ---
class ChannelState:
    """Everything one channel carries between blocks. Chunk boundaries stay
    invisible because every stage below keeps its own state."""

    def __init__(self, ch, stage2, dl_tmpl, pilot_block):
        self.ch, self.stage2 = ch, stage2
        self.dl_tmpl, self.pilot_block = dl_tmpl, pilot_block
        self.cp, self.bg, self.zc = CPStage(), BurstGate(), ZCStage()
        self.dl_hits, self.zc_peaks = [], []
        self.sym_phase, self.y_hist, self.y0, self.nsamp = None, np.zeros(0, complex), 0, 0
        self.best_met, self.n_dwell, self.lost = 0.0, 0, 0

    def push(self, y):
        cp, bg, zc = self.cp, self.bg, self.zc
        self.nsamp += y.size
        self.y_hist = np.concatenate([self.y_hist, y])[-3 * FRAME:]
        self.y0 = self.nsamp - self.y_hist.size
        base, c, e = cp.push(y)
        if self.sym_phase is not None:
            bg.push(base, c, e, self.sym_phase)
        if cp.ready():
            _, ph, met, cfo = cp.verdict()
            # Acquire, then hold. Locking on the first fold -- which includes
            # the front-end warm-up -- freezes a sub-symbol error into every
            # later window, and half a symbol costs stage 2 a factor of three.
            # Re-locking every dwell is the opposite failure: the gated fold
            # sums coherently at one phase only, so a moving phase cancels it.
            self.n_dwell += 1
            if self.n_dwell <= ACQ_DWELLS:
                if met > self.best_met:
                    if self.sym_phase is not None and ph != self.sym_phase:
                        bg.sc, bg.se, bg.n_sym = 0j, 0.0, 0
                    self.sym_phase, self.best_met = ph, met
            else:
                self.lost = self.lost + 1 if met < 0.3 * self.best_met else 0
                if self.lost >= ACQ_DWELLS:
                    bg.sc, bg.se, bg.n_sym = 0j, 0.0, 0
                    self.sym_phase, self.best_met, self.lost = ph, met, 0
            s2 = None
            if self.stage2 and bg.bursts:
                for b0, b1 in reversed(bg.bursts[-32:]):
                    # centre of the on-region, snapped to the symbol grid: b0
                    # and b1 both sit on the phase grid, so their midpoint can
                    # land half a symbol off and misalign every FFT window.
                    mid = b0 + ((b1 - b0) // (2 * PD)) * PD
                    a0 = mid - ND_FFT - self.y0 - 10 * PD
                    if 0 <= a0 and a0 + 20 * PD < self.y_hist.size:
                        if self.dl_tmpl:
                            s2 = stage2_delay(self.y_hist, a0, cfo, self.dl_tmpl)
                            if s2:
                                s2 = (s2[0], s2[1], s2[2], s2[3], 0)
                        else:
                            s2 = stage2_pilots(self.y_hist, a0, cfo)
                        break
            self.dl_hits.append(dict(t=cp.pos, m=met, cfo=cfo,
                                     ph=self.sym_phase, s2=s2))
        for b, rho, R in zc.push(y):
            idx = np.flatnonzero(rho > RHO_U)
            if not idx.size:
                continue
            keep = [j for j in idx
                    if rho[j] >= rho[max(0, j - BLANK):j + BLANK + 1].max()]
            for j in keep:
                r = min(rho[j], 1 - 1e-12)
                self.zc_peaks.append((b + j,
                                      10 * np.log10(r * (NU_FFT - 1) / (1 - r))))

    def result(self):
        cad, ncad = self.bg.cadence_ok()
        fm, fthr = self.bg.metric()
        return dict(ch=self.ch, tmpl=self.dl_tmpl is not None,
                    dl=self.dl_hits, bursts=self.bg.bursts, cad=cad, ncad=ncad,
                    fold=fm, fold_thr=fthr, nsym=self.bg.n_sym,
                    zc=self.zc_peaks, gate=self.bg)


def run_all(paths, fc, chans, sigma, rng, stage2, dl_tmpl=None,
            pilot_block=16, verbose=True):
    """Drive every channel from one shared wideband front end."""
    fe = WidebandFrontEnd(fc, chans, sigma, rng)
    st = [ChannelState(c, stage2, dl_tmpl, pilot_block) for c in chans]
    for blocks in fe.stream(paths):
        for s, y in zip(st, blocks):
            s.push(y)
        if verbose:
            a = st[0]
            print(f'    {a.nsamp/FS:6.2f} s  {len(chans)} ch  '
                  f'dl {sum(len(x.dl_hits) for x in st)}  '
                  f'zc {sum(len(x.zc_peaks) for x in st)}', end='\r', flush=True)
    return [s.result() for s in st]


def run_channel(paths, fc, ch, sigma, rng, stage2, dl_tmpl=None,
                pilot_block=16, verbose=True):
    return run_all(paths, fc, [ch], sigma, rng, stage2, dl_tmpl,
                   pilot_block, verbose)[0]


def declare(res, stage2):
    """Turn raw stage outputs into two declarations."""
    ch, dl, gate = res['ch'], res['dl'], res['gate']
    craft = dict(declared=False, why='')
    if dl:
        met = float(np.median([d['m'] for d in dl]))
        s2ok = True
        s2v, s2hi, s2frac, s2h = float('nan'), float('nan'), 0.0, None
        npil = nc = nb = 0
        if stage2:
            v = [d['s2'][0] for d in dl if d['s2'] and d['s2'][1] is not None]
            # Decide on the FRACTION of dwells above threshold, not the median.
            # Burst-gate alignment varies dwell to dwell, so a median mixes
            # well-aligned windows with badly-aligned ones and understates a
            # signal that is unambiguous whenever the window lands right.
            s2v = float(np.median(v)) if v else float('nan')
            s2hi = float(np.percentile(v, 90)) if v else float('nan')
            if res.get('tmpl'):
                nbs = [d['s2'][3] for d in dl if d['s2'] and d['s2'][1] is not None]
                nb = int(np.median(nbs)) if nbs else 1
                thr = s2_delay_thr(12 * 13 * NZ_DELAY)   # q x offset x delay bins
                gs = [d['s2'] for d in dl if d['s2'] and d['s2'][1] is not None]
                npil = int(np.median([g[2] for g in gs])) if gs else 0
                nc = int(np.median([g[4] for g in gs])) if gs else 0
            else:
                thr, npil, nc, nb = S2_THR, 0, 0, 0
            s2frac = float(np.mean(np.array(v) > thr)) if v else 0.0
            hh = [d['s2'][1] for d in dl if d['s2'] and d['s2'][1] is not None]
            if hh:
                from collections import Counter
                s2h = Counter(hh).most_common(1)[0]
            s2ok = bool(v) and s2frac >= S2_FRAC
        fold_ok = res['fold'] > res['fold_thr']
        ok = fold_ok and res['cad'] and s2ok
        why = '' if ok else ('stage 1' if not fold_ok else
                             'cadence' if not res['cad'] else 'stage 2')
        craft = dict(declared=bool(ok), n=len(dl), m=met,
                     cfo=float(np.median([d['cfo'] for d in dl])),
                     cad=res['ncad'], s2=s2ok, s2v=s2v, s2hi=s2hi,
                     s2frac=s2frac, s2h=s2h, s2thr=thr,
                     npil=npil, nc=nc, nb=nb, fold=res['fold'],
                     fthr=res['fold_thr'], nsym=res['nsym'], why=why)

    # uplink: TDD veto, then pair, then frame-phase M-of-N.
    # The veto is only applied when the craft is declared. An unconfirmed burst
    # map is not evidence of downlink occupancy, and vetoing against it removes
    # real uplink detections -- worse than not vetoing at all.
    if craft.get('declared'):
        kept = [(t, s) for t, s in res['zc'] if not gate.inside(t)]
    else:
        kept = list(res['zc'])
    vetoed = len(res['zc']) - len(kept)
    kept.sort()
    tt = np.array([t for t, _ in kept], float)
    ss = np.array([s for _, s in kept])
    used, A, B = set(), [], []
    for i, ti in enumerate(tt):
        if i in used:
            continue
        j = np.flatnonzero(np.abs(tt - (ti + PU)) <= PAIR_TOL)
        j = [x for x in j if x not in used and x != i]
        used.add(i)
        if j:
            used.add(j[0]); A.append((ti, 0.5 * (ss[i] + ss[j[0]])))
        else:
            B.append((ti, ss[i]))
    conf = []
    from math import lgamma, exp, log
    for lab, lst in (('A', A), ('B', B)):
        if len(lst) < 3:
            continue
        ph = np.array([t % FRAME for t, _ in lst])
        n_best, p_best = 0, None
        for p in ph:
            n = int(np.sum(np.abs(((ph - p + FRAME / 2) % FRAME) - FRAME / 2) <= FRAME_TOL))
            if n > n_best:
                n_best, p_best = n, p
        # chance model: candidates uniform in the frame, window is 2*tol wide
        mu = len(lst) * (2.0 * FRAME_TOL / FRAME)
        # Poisson upper tail at n_best, Bonferroni over the candidates tested
        tail = sum(exp(-mu + i * log(mu + 1e-300) - lgamma(i + 1))
                   for i in range(n_best, n_best + 60))
        pval = min(1.0, tail * len(lst))
        if pval < 1e-6 and n_best >= M_FRAME:
            conf.append((lab, len(lst), float(np.median([s for _, s in lst])),
                         float(p_best / FS * 1e3), n_best, mu, pval))
    tx = dict(declared=bool(conf), vetoed=vetoed, nA=len(A), nB=len(B), conf=conf)
    return craft, tx


def suppress_ghosts(results, win=700):
    """A signal 5 MHz off still correlates at about -7 dB with its peak shifted
    37 us, so a neighbouring raster channel echoes every real detection. Keep
    only the strongest peak in each +/-win window across channels."""
    allp = sorted(((s, t, i) for i, r in enumerate(results) for t, s in r['zc']),
                  reverse=True)
    keep, out = [], [[] for _ in results]
    for s_, t, i in allp:
        if any(abs(t - t2) <= win and i2 != i for _, t2, i2 in keep):
            continue
        keep.append((s_, t, i))
        out[i].append((t, s_))
    for r, o in zip(results, out):
        r['ghost'] = len(r['zc']) - len(o)
        r['zc'] = sorted(o)


def report(res, stage2):
    craft, tx = declare(res, stage2)
    print(f"\n  channel {res['ch']/1e6:.1f} MHz     stage 2 {'ON' if stage2 else 'OFF'}")
    print('  ' + '-' * 62)
    if craft.get('n'):
        print(f"  CRAFT      {'DECLARED' if craft['declared'] else 'not declared'}"
              f"   gated fold {craft['fold']:.4f} vs {craft['fthr']:.4f}"
              f" over {craft['nsym']} symbols   CFO {craft['cfo']:+.0f} Hz")
        print(f"             bursts {len(res['bursts'])}   cadence hits {craft['cad']}"
              + (f"   stage2 p90 {craft['s2hi']:.3f} vs {craft['s2thr']:.3f},"
                 f" {100*craft['s2frac']:.0f}% of dwells"
                 + (f" at {craft['s2h'][0]}" if craft['s2h'] else '')
                 + (f", {craft['npil']} pilots in {craft['nb']} blocks of {craft['nc']}"
                    if craft.get('npil') else '')
                 if stage2 else '')
              + (f"   [failed: {craft['why']}]" if craft['why'] else ''))
    else:
        print('  CRAFT      not declared   no downlink dwell passed stage 1')
    print(f"  TRANSMITTER {'DECLARED' if tx['declared'] else 'not declared'}"
          f"   TYPE A {tx['nA']}   TYPE B {tx['nB']}"
          f"   ({tx['vetoed']} vetoed in downlink bursts"
          + (f", {res['ghost']} ghosts" if 'ghost' in res else '') + ')')
    for lab, n, snr, ph, m, mu, pv in tx['conf']:
        print(f"             TYPE {lab}: {n} peaks, {snr:.1f} dB, phase {ph:.3f} ms, "
              f"{m} in the slot vs {mu:.1f} by chance (p={pv:.1e})")
    return craft, tx


# ------------------------------------------------------------- synthetic ---
def synth(fc, ch, n_frames, snr_db, rng, dl_on=True, ul_A=6, ul_B=2):
    """One channel containing a downlink (30 kHz, 2.5 ms comb) and an uplink
    (ZC Type A and Type B) at a fixed offset, both on the 10 ms frame."""
    n = n_frames * FRAME
    y = np.zeros(n, complex)
    kk = np.r_[np.arange(-144, 0), np.arange(1, 145)]
    pmask = (kk % 2) == 0
    pilot_seq = np.exp(2j * np.pi * rng.random(int(pmask.sum())))   # FIXED, reused
    if dl_on:
        for f in range(n_frames):
            for k in range(4):
                a = f * FRAME + int(k * 0.0025 * FS) + int(0.00067 * FS)
                for sy in range(14):
                    k = np.r_[np.arange(-144, 0), np.arange(1, 145)]
                    v = (rng.standard_normal(k.size) + 1j * rng.standard_normal(k.size))
                    if sy in (0, 4, 8):                   # comb-2 pilots, even k:
                        v[pmask] = pilot_seq              # same values every time
                    dd = np.zeros(ND_FFT, complex)
                    dd[k % ND_FFT] = v
                    t = np.fft.ifft(dd)
                    sym = np.concatenate([t[-ND_CP:], t])
                    b = a + sy * PD
                    if b + sym.size <= n:
                        y[b:b + sym.size] += sym / np.sqrt(np.mean(np.abs(sym) ** 2))
    zt = zc_time()
    slots = rng.choice(n_frames, min(ul_A + ul_B, n_frames), replace=False)
    for i, f in enumerate(sorted(slots)):
        a = f * FRAME + int(0.00208 * FS) + (0 if i < ul_A else int(0.00207 * FS))
        for q in ((0, 1) if i < ul_A else (0,)):
            b = a + q * PU
            if b + NU_FFT <= n:
                y[b:b + NU_FFT] += zt * np.sqrt(ND_FFT)
    on = np.abs(y) > 0
    p_s = np.mean(np.abs(y[on]) ** 2) if on.any() else 1.0
    sigma = np.sqrt(p_s / 10 ** (snr_db / 10))
    y = y + (sigma / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return y.astype(np.complex64), sigma


def selftest(snr_db, stage2, rng):
    fc, ch, nf, nA, nB = 2450e6, 2419.5e6, 40, 6, 2
    print(f'  synthetic: downlink + {nA} Type A + {nB} Type B, '
          f'{nf} frames ({nf*10} ms), in-band SNR {snr_db:+.1f} dB')
    y, _ = synth(fc, ch, nf, snr_db, rng)
    x = np.zeros(int(y.size * FS_IN / FS), complex)
    X = np.fft.fft(y)
    k = int(round((ch - fc) / (FS_IN / x.size)))
    idx = (np.arange(-y.size // 2, y.size // 2) + k) % x.size
    X2 = np.zeros(x.size, complex)
    X2[idx] = np.fft.ifftshift(X) * (x.size / y.size)
    x = np.fft.ifft(X2).astype(np.complex64)
    p = '_dud.iq'
    x.tofile(p)
    try:
        res = run_channel([p], fc, ch, 0.0, rng, stage2, verbose=False)
    finally:
        os.remove(p)
    craft, tx = report(res, stage2)
    ok = craft.get('declared') and tx['declared']
    print(f"\n  expected: craft DECLARED, transmitter DECLARED   -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def read_meta(path):
    d = path if os.path.isdir(path) else os.path.dirname(path) or '.'
    for x in sorted(glob.glob(os.path.join(d, '*.xml'))):
        s = open(x, encoding='utf-8', errors='ignore').read()
        f = re.search(r'[Cc]enter[Ff]requency>\s*([\d.]+)', s)
        r = re.search(r'[Ss]ample[Rr]ate>\s*([\d.]+)', s)
        if f and r:
            return float(f.group(1)), float(r.group(1))
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('USAGE')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--snr', type=float, default=None, help='in-band SNR, dB')
    ap.add_argument('--stage2', choices=('on', 'off'), default='on',
                    help='on: downlink pilots usable.  off: CP correlator only')
    ap.add_argument('--channel', type=float, default=None, help='one channel, MHz')
    ap.add_argument('--pilot-block', type=int, default=16,
                    help='pilots combined coherently per block (default 16). '
                         'Set from the coherence bandwidth: ~22 for elevated LOS, '
                         '~7 for moderate multipath, ~2 for urban clutter')
    ap.add_argument('--dl-template', default=None,
                    help='pilot differential npz from pilot_values.py; turns stage 2 '
                         'into a matched filter specific to this waveform')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    s2 = a.stage2 == 'on'
    if not a.path:
        return 0 if selftest(a.snr if a.snr is not None else 0.0, s2, rng) else 1
    files = sorted(glob.glob(os.path.join(a.path, '*.iq'))) if os.path.isdir(a.path) else [a.path]
    if not files:
        print('  no .iq found'); return 1
    fc, fs = read_meta(a.path)
    if fc is None:
        fc, fs = 2450e6, FS_IN
        print('  no sidecar XML; assuming 2450 MHz, 100 MSa/s')
    chans = [a.channel * 1e6] if a.channel else raster_channels(fc, fs)
    print(f'  {len(files)} file(s)  centre {fc/1e6:.1f} MHz  {len(chans)} channel(s)'
          f'  stage 2 {"ON" if s2 else "OFF"}')
    sigma = 0.0
    if a.snr is not None:
        x = np.fromfile(files[0], dtype=np.complex64, count=4_000_000)
        pt = np.mean(np.abs(x) ** 2)
        sigma = np.sqrt(max(pt * 10 ** (-a.snr / 10) - pt, 0.0))
    T = None
    if a.dl_template:
        T = pilots_from_diff(load_dl_template(a.dl_template))
        print(f'  downlink template: {a.dl_template}  symbols {sorted(T)}  '
              f'{len(next(iter(T.values())))} pilot values  '
              f'-> delay-domain matched filter')
    results = run_all(files, fc, chans, sigma, rng, s2, T, a.pilot_block)
    suppress_ghosts(results)
    for r in results:
        report(r, s2)
    return 0


if __name__ == '__main__':
    sys.exit(main())

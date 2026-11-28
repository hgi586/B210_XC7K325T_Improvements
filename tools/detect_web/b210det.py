#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Host driver for the signal detectors of the K7 B210 image (detect_monitor.v,
docs/registers.md): ofdmdet (synchronous average of the cyclic-prefix correlation in a frame profile) and
pwrdet, plus the ADC overload monitor.

The radio only receives. Each dwell tunes the LO, runs ofdmdet for a number of
frames on the raw samples of the chosen channel, reads the profile back over
USB (about 2.6 s for 9600 entries) and runs the host chain of rfnoc-ofdmdet
(sim/host_chain.py: sum over the symbols, CFAR, detection grouping) on it.

    from b210det import Radio, PRESETS
    r = Radio(fpga="/path/to/image.bin")
    r.setup(PRESETS["o4_10"], port="RX2", gain=40)
    res = r.dwell(5839.5e6, frames=400, ppm=-3.75)

The image is loaded into the FPGA's RAM only (fpga= device argument); nothing
is flashed.
"""
import math
import os
import threading
import time

import numpy as np

os.environ.setdefault("UHD_LOG_FASTPATH_DISABLE", "1")

# Numerologies. N, L in samples at `rate`; frame = period averaged by the FPGA
# (one entry per `step` samples over `frame_s`); symbols = K, summed on the host.
# step = 4 x rate / 15.36 MSa/s keeps 9600 entries per 2.5 ms frame.
#
# The DJI O4 video has two forms (Mini 5, park test of 2026-11-20). In flight
# it is LTE-like: 15 kHz spacing, normal CP, 0.5 ms slots of 7 symbols, one
# long burst (1.75-3.7 ms) every 5 ms. On the ground (and in every capture the
# o4_* presets were designed on) it sends short 30 kHz bursts, 12 symbols, one
# per 2.5 ms frame. Each preset sees only its own form.
PRESETS = {
    "o4_vol": dict(occupied_mhz=9.0, label="DJI O4 in flight 10 MHz (15 kHz, LTE-like)", rate=15.36e6, n=1024, l=72,
                   frame_s=0.5e-3, step=4, symbols=7, spacing_mhz=5.0, tested="Mini 5 in flight (park captures)"),
    "o4_vol_20": dict(occupied_mhz=18.0, label="DJI O4 in flight 20 MHz (15 kHz, LTE-like)", rate=30.72e6, n=2048, l=144,
                      frame_s=0.5e-3, step=8, symbols=7, spacing_mhz=9.0, tested="assumed: 20 MHz flight mode not captured"),
    "o4_10": dict(occupied_mhz=9.03, label="DJI O4 on the ground 10 MHz (30 kHz)", rate=15.36e6, n=512, l=36, frame_s=2.5e-3, step=4,
                  symbols=12, spacing_mhz=5.0, tested="Mini 5 captures, RF loop"),
    "o4_20": dict(occupied_mhz=18.03, label="DJI O4 on the ground 20 MHz (30 kHz)", rate=30.72e6, n=1024, l=72, frame_s=2.5e-3, step=8,
                  symbols=12, spacing_mhz=9.0, tested="Mini 5 captures (host model)"),
    "o4_40": dict(occupied_mhz=36.03, label="DJI O4 on the ground 40 MHz (30 kHz)", rate=61.44e6, n=2048, l=144, frame_s=2.5e-3, step=16,
                  symbols=12, spacing_mhz=18.0, tested="not captured yet"),
    # LTE: 15 kHz spacing, normal CP (the first symbol of each slot has 8
    # (10 MHz) samples more: the sum over the 7 symbols of a 0.5 ms slot
    # is off by 2 entries on that one), slot period averaged.
    "lte_5": dict(occupied_mhz=4.5, label="LTE 5 MHz", rate=7.68e6, n=512, l=36, frame_s=0.5e-3, step=4,
                  symbols=7, spacing_mhz=2.0, tested="not tested"),
    "lte_10": dict(occupied_mhz=9.0, label="LTE 10 MHz", rate=15.36e6, n=1024, l=72, frame_s=0.5e-3, step=4,
                   symbols=7, spacing_mhz=4.0, tested="not tested"),
    "lte_20": dict(occupied_mhz=18.0, label="LTE 20 MHz", rate=30.72e6, n=2048, l=144, frame_s=0.5e-3, step=8,
                   symbols=7, spacing_mhz=9.0, tested="not tested"),
}

# Several numerologies run one after the other at each frequency (same
# sample rate, so no master clock change between them). The DJI O4 may pick
# either subcarrier spacing (flight / ground, perhaps link adaptation): sweep
# both. The frame count of a combination is for its first preset; the others
# average for the same time.
COMBOS = {
    "o4_both": dict(label="DJI O4 in flight + on the ground 10 MHz (15 and 30 kHz)", presets=["o4_vol", "o4_10"]),
}


def members(key):
    """preset names of a preset or a combination"""
    if key in COMBOS:
        return list(COMBOS[key]["presets"])
    if key in PRESETS:
        return [key]
    raise ValueError(f"unknown preset {key!r}")


def frames_for(key, frames, name):
    """frames for member `name` so it averages as long as `frames` of the first"""
    first = PRESETS[members(key)[0]]
    return max(1, round(frames * first["frame_s"] / PRESETS[name]["frame_s"]))


# Bands the DJI O4 uses (channel centres on the x.5 MHz raster).
BANDS_MHZ = {"2.4": (2400.0, 2483.5), "5.8": (5725.0, 5850.0), "5.2": (5170.0, 5250.0)}

# Front-panel ports of the clone -> (UHD channel, UHD antenna). The RF loop
# TRX2 -> 10 dB -> RX2 is UHD channel 1.
PORTS = {"RX1": (0, "RX2"), "TRX1": (0, "TX/RX"), "RX2": (1, "RX2"), "TRX2": (1, "TX/RX")}

PROFILE_MAX = 16384                 # 2^POS_LOG2
U32 = 0xFFFFFFFF


def band_centres(band, spacing_mhz, occupied_mhz):
    """x.5 MHz centres, `spacing_mhz` apart, covering every channel of
    `occupied_mhz` inside the band."""
    lo, hi = BANDS_MHZ[band]
    first = math.floor(lo + occupied_mhz / 2) + 0.5
    out = []
    f = first
    while f <= hi - occupied_mhz / 2 + spacing_mhz / 2:
        out.append(round(f, 3))
        f += spacing_mhz
    return out


def parse_freqs(text):
    """'2402.5-2482.5:5, 5839.5' (MHz) -> sorted list of Hz."""
    out = []
    for tok in text.replace(";", ",").replace("\n", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok[1:]:
            rng, _, step = tok.partition(":")
            a, b = (float(x) for x in rng.split("-", 1))
            step = float(step) if step else 5.0
            if step <= 0 or b < a or (b - a) / step > 2000:
                raise ValueError(f"bad range {tok!r}")
            k = 0
            while a + k * step <= b + 1e-9:
                out.append(round(a + k * step, 6))
                k += 1
        else:
            out.append(float(tok))
    for f in out:
        if not 70.0 <= f <= 6000.0:
            raise ValueError(f"{f} MHz is outside the B210's 70-6000 MHz")
    return [f * 1e6 for f in sorted(set(out))]


# --- host chain (rfnoc-ofdmdet sim/host_chain.py, the same steps) ---------

def stationary(prof):
    """complex median of C over the frame: the part of the lag-N correlation
    that is the same at every position. A tone or a DC residue gives
    y[n] conj(y[n + N]) = |a|^2 exp(-j 2 pi f N / fs) at every n, which adds
    up over the frames like a signal and, being far from zero-mean, inflates
    the CFAR threshold; bursts cover less than half the frame, so the median
    does not see them."""
    return complex(np.median(prof[:, 0]), np.median(prof[:, 1]))


def symbol_sum(prof, sym_entries, num_symbols, c0=0j):
    """sum the profile over K symbols: complex C (less c0 per entry) and E
    sums per position"""
    n = prof.shape[0]
    idx = (np.arange(n)[:, None] + np.arange(num_symbols)[None, :] * sym_entries) % n
    c = (prof[:, 0].astype(np.float64) + 1j * prof[:, 1].astype(np.float64) - c0)[idx].sum(1)
    e = prof[:, 2].astype(np.float64)[idx].sum(1)
    return c, e


def cfar_threshold(rho, pfa):
    q = rho.size // 4
    s = np.partition(rho, q)[q] / np.sqrt(-2.0 * np.log(0.75))
    return s * np.sqrt(-2.0 * np.log(pfa))


SOLID = 1.25                        # least ratio to the thresholds for a detection to count


def local_threshold(rho, pfa, sym_entries, l_entries, span=3):
    """threshold per position: the mean of rho^2 over the neighbours within
    `span` symbols, leaving out everything within 2 L of the position or of
    a whole number of symbols from it (the comb a burst leaves). Interference
    that stands out where it falls raises its own neighbours, hence its own
    threshold; a burst peak is narrower than 2 L and leaves them alone. rho
    is Rayleigh in noise: P(rho^2 > t) = exp(-t / mean)."""
    n, g = rho.size, 2 * l_entries
    off = np.array([(m * sym_entries + d) % n for m in range(-span, span + 1) for d in range(g, sym_entries - g)])
    off = np.unique(off)
    near = np.array([_circ(o, (m * sym_entries) % n, n) for o in off for m in range(-span, span + 1)]).reshape(off.size, -1)
    off = off[near.min(1) >= g]
    ker = np.zeros(n)
    ker[off] = 1.0
    p = np.fft.ifft(np.fft.fft(rho * rho) * np.conj(np.fft.fft(ker))).real / max(off.size, 1)
    return np.sqrt(np.maximum(p, 1e-30) * np.log(1.0 / pfa))


def _circ(a, b, n):
    d = abs(a - b)
    return min(d, n - d)


def find_detections(rho, threshold, sym_entries, num_symbols, tol_entries):
    """spikes over the threshold, grouped when they are whole symbols apart
    (the comb a burst of K symbols leaves in the profile summed over the symbols)"""
    n = rho.size
    cand = list(np.flatnonzero(rho > threshold))
    if len(cand) > 2000:                     # noise far over the threshold: keep the strongest
        cand = list(np.array(cand)[np.argsort(rho[cand])[::-1][:2000]])
    half = max(1, int(0.3 * sym_entries))
    spikes = []
    while cand:
        i = max(cand, key=lambda q: rho[q])
        spikes.append(i)
        cand = [q for q in cand if _circ(q, i, n) > half]
    parent = list(range(len(spikes)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(spikes)):
        for j in range(i + 1, len(spikes)):
            d = float(_circ(spikes[i], spikes[j], n))
            k = np.round(d / sym_entries)
            if 1 <= k <= num_symbols and abs(d - k * sym_entries) < tol_entries:
                parent[root(i)] = root(j)
    groups = {}
    for i, s in enumerate(spikes):
        groups.setdefault(root(i), []).append(s)
    out = [(max(m, key=lambda q: rho[q]), len(m)) for m in groups.values()]
    out.sort(key=lambda t: -rho[t[0]])
    return out


def analyse(prof, meta, pfa=1e-6, max_dets=8):
    """detections and signal estimates from one profile"""
    p = meta["preset"]
    rate, n, l, step, k = p["rate"], p["n"], p["l"], p["step"], p["symbols"]
    sym = (n + l) / step
    c0 = stationary(prof)
    e_med_raw = float(np.median(prof[:, 2])) or 1.0
    c, e = symbol_sum(prof, int(round(sym)), k, c0)
    rho = np.where(e > 0, np.abs(c) / np.where(e > 0, e / 2, 1), 0.0)
    # two thresholds, both must be passed: one level for the whole frame, and
    # one per position from its neighbours (interference, see local_threshold)
    thr = cfar_threshold(rho, pfa)
    thr_pos = np.maximum(thr, local_threshold(rho, pfa, int(round(sym)), int(round(l / step))))
    ratio = rho / thr_pos
    tol = 1.5e-6 * rate / step
    # mean power per sample (sc16^2) of an entry: E = sum over L of
    # |y[n]|^2 + |y[n + N]|^2 (hence rho = |C| / (E / 2)), rounded and
    # shifted right by SHIFT, summed over the frames
    scale = 2.0 ** meta["shift"] / (max(meta["frames"], 1) * 2 * l)
    # normalized samples (meta["power"]): E says nothing of the input level,
    # the levels come from pwrdet readings during the run
    power = meta.get("power")
    # noise: 10th percentile, not the median: a drone in flight transmits
    # two thirds of the time, so the median entry is inside its bursts
    e_med = float(np.percentile(prof[:, 2], 10)) * scale
    fs2 = 32768.0 ** 2
    if power is not None:
        e_med = float(np.percentile(power, 10))
    noise_dbfs = 10 * math.log10(max(e_med, 1e-3) / fs2)
    e_sum_med = float(np.percentile(e, 10)) or 1.0
    frame_us = p["frame_s"] * 1e6
    # a strong burst also leaves partial-sum peaks inside its own K symbols:
    # mask anything weaker that starts within K symbols of a stronger one
    # (the DJI controller burst is 492 us or more from the video, outside)
    mask_us = k * (n + l) / rate * 1e6 + 10.0
    dets = []
    for idx, comb in find_detections(ratio, 1.0, sym, k, tol):
        start = ((idx * step - (n + l - 1)) / rate * 1e6) % frame_us
        if any(min(abs(start - d["start_us"]), frame_us - abs(start - d["start_us"])) < mask_us for d in dets):
            continue
        if len(dets) == max_dets:
            break
        excess = e[idx] / e_sum_med - 1.0
        r = float(rho[idx])
        # SNR in the sampled band. rho of a burst present at this position in
        # every averaged frame is S / (S + N): smooth on weak bursts, but it
        # levels off near 0.95 (receiver impairments). The energy excess over
        # the median is noisy on weak bursts and right on strong ones.
        snr_rho = 10 * math.log10(r / (1 - r)) if 0 < r < 0.999 else None
        snr_e = 10 * math.log10(excess) if excess > 1e-3 and power is None else None
        snr = snr_e if snr_e is not None and (snr_e > 3.0 or snr_rho is None) else snr_rho
        sig_dbfs = noise_dbfs + snr if snr is not None else None
        # solid: at least SOLID x the thresholds (margin set on a no-drone run,
        # docs/detect-web.md) and still over the global one without its
        # strongest symbol. One
        # outlier entry (an interference burst) passes the global threshold
        # and, through the sum over the symbols alone, even shows K spikes a symbol apart
        # ("comb" proves nothing), but it does not survive this.
        ks = (idx + np.arange(k) * int(round(sym))) % prof.shape[0]
        ck = prof[ks, 0] + 1j * prof[ks, 1] - c0
        keep = np.arange(k) != int(np.argmax((ck * np.exp(-1j * np.angle(ck.sum()))).real))
        rho_loo = float(abs(ck[keep].sum()) / max(prof[ks, 2][keep].sum() / 2, 1.0))
        # phase of C: carrier offset modulo the subcarrier spacing
        cfo = -float(np.angle(c[idx])) * rate / (2 * math.pi * n)
        dets.append(dict(index=int(idx), rho=r, over=float(ratio[idx]), over_global=float(r / thr) if thr > 0 else 0.0, comb=int(comb),
                         rho_loo=rho_loo, solid=bool(rho_loo > thr and ratio[idx] >= SOLID),
                         pos_us=idx * step / rate * 1e6, start_us=start, snr_db=snr,
                         snr_rho_db=snr_rho, snr_e_db=snr_e, sig_dbfs=sig_dbfs, cfo_hz=cfo))
    # label the DJI pair: controller burst 2007.6 us after the video burst
    if p.get("symbols") == 12 and p["frame_s"] == 2.5e-3:
        for a in dets:
            for b in dets:
                d = (b["start_us"] - a["start_us"]) % 2500.0
                if abs(d - 2007.6) < 6.0:
                    a.setdefault("role", "video (drone)")
                    b.setdefault("role", "controller")
    # downsampled rho for the plot (max over bins keeps the peaks)
    nb = 600
    edges = np.linspace(0, rho.size, nb + 1).astype(int)
    plot = [float(rho[edges[i]:edges[i + 1]].max()) for i in range(nb)]
    plot_thr = [float(thr_pos[edges[i] + int(np.argmax(ratio[edges[i]:edges[i + 1]]))]) for i in range(nb)]
    # mean power over the whole run (signal + noise): with the 0.5 ms slot
    # as averaging period a drone in flight fills every position two thirds of the time, so
    # the profile has no noise-only part; compare this with the noise floor
    # measured with the drone off
    mean = float(prof[:, 2].mean()) * scale if power is None else float(np.mean(power))
    mean_dbfs = 10 * math.log10(max(mean, 1e-3) / fs2)
    return dict(threshold=float(thr), rho_median=float(np.median(rho)), noise_dbfs=noise_dbfs, mean_dbfs=mean_dbfs,
                rho_stationary=abs(c0) / (e_med_raw / 2),
                detections=dets, plot=plot, plot_thr=plot_thr, plot_us=p["frame_s"] * 1e6)


# --- the radio ---------------------------------------------------------------

class Radio:
    """One B210 with the detector image. Not thread-safe: one thread drives it."""

    def __init__(self, fpga, args=""):
        import uhd
        self.uhd = uhd
        self.fpga = fpga
        dev = f"type=b200,fpga={fpga},enable_user_regs"
        if args:
            dev += "," + args
        self.usrp = uhd.usrp.MultiUSRP(dev)
        self.regs = self.usrp.get_user_settings_iface(0)
        self.preset = None
        self.chan = None
        self.port = None
        self.streamer = None
        self.mcr = self.usrp.get_master_clock_rate()
        magic = self.peek(96) >> 32
        if magic != 0x4445544D:
            raise RuntimeError(f"no detect_monitor in this image (readback 96 = {self.peek(96):#x}); "
                               "load the detector image with --fpga")
        caps = self.peek(97) >> 40
        self.nmax_log2, self.lmax_log2, self.pos_log2 = (caps >> 16) & 0xFF, (caps >> 8) & 0xFF, caps & 0xFF
        # block normalizer in front of ofdmdet (detect_monitor v1.1): window in
        # samples, 0 in older images
        w = (self.peek(97) >> 32) & 0xFF
        self.norm_w = (1 << w) if w else 0
        self.norm = False
        # Zadoff-Chu correlator (zc_monitor.v), absent from older images
        self.has_zc = (self.peek(128) >> 32) == 0x5A434454
        # template: dict(template, rate, freq, group); freq None (generated): the
        # video is taken at the LO; a learned one is re-centred from where it was learned
        self.zc = None
        self.zc_loaded = None               # (frequency, slot, ppm) the FPGA template was shifted for
        self.zc_generate()
        try:
            self.serial = dict(self.usrp.get_usrp_rx_info(0)).get("mboard_serial", "")
        except Exception:
            self.serial = ""

    def poke(self, n, v):
        self.regs.poke32(n * 4, int(v) & U32)

    def peek(self, n):
        return self.regs.peek64(n * 8)

    def setup(self, preset, port="RX2", gain=40.0, norm=False):
        """master clock rate, channel, antenna and gain. A rate change stops
        radio_clk and resets the detectors: each dwell reprograms them.
        norm: block normalizer in front of ofdmdet."""
        if norm and not self.norm_w:
            raise ValueError("this FPGA image has no block normalizer")
        if port not in PORTS:
            raise ValueError(f"port {port!r}: one of {', '.join(PORTS)}")
        chan, ant = PORTS[port]
        rate = preset["rate"]
        if abs(self.mcr - rate) > 1:
            self.streamer = None
            self.usrp.set_master_clock_rate(rate)
            self.mcr = self.usrp.get_master_clock_rate()
            self.zc_loaded = None           # radio_rst cleared the template
        if self.streamer is None or chan != self.chan or abs(self.usrp.get_rx_rate(chan) - rate) > 1:
            self.usrp.set_rx_rate(rate, chan)
            # an RX streamer (never started) makes UHD enable this channel only
            self.streamer = None
            sa = self.uhd.usrp.StreamArgs("sc16", "sc16")
            sa.channels = [chan]
            self.streamer = self.usrp.get_rx_stream(sa)
        self.usrp.set_rx_antenna(ant, chan)
        self.usrp.set_rx_gain(float(gain), chan)
        # the FPGA has no DC/IQ correction: keep the AD9361's tracking on
        self.usrp.set_rx_dc_offset(True, chan)
        self.usrp.set_rx_iq_balance(True, chan)
        self.preset, self.chan, self.port = preset, chan, port
        self.gain = self.usrp.get_rx_gain(chan)
        self.norm = bool(norm)
        self.poke(97, chan | (self.norm << 6))                # slot n = UHD channel n

    def tune(self, freq):
        tr = self.usrp.set_rx_freq(self.uhd.types.TuneRequest(freq), self.chan)
        return tr.actual_rf_freq

    def levels(self, seconds=0.05):
        """pwrdet average / peak power (sc16^2) and the ADC monitor over `seconds`"""
        self.poke(112, 10)
        self.poke(96, 0x0C)                                  # clear pwrdet stats + average
        self.poke(64, 1)                                     # clear the ADC monitor
        time.sleep(seconds)
        pw = self.peek(112)
        adc = self.peek(65 + self.chan)
        return dict(avg=pw & U32, peak=pw >> 32, adc_peak=(adc >> 16) & 0xFFF, adc_over=adc >> 32,
                    clip=(self.peek(113) & U32))

    def run(self, frames, ppm, shift, stop_event=None):
        """one ofdmdet run; returns the status word fields. With the normalizer
        on, also pwrdet averages (over 16384 samples) read during the run"""
        p = self.preset
        rate = self.mcr
        period = p["frame_s"] * rate * (1 + ppm * 1e-6)
        pint = int(math.floor(period))
        pfrac = int(round((period - pint) * 65536))
        if pfrac == 65536:
            pint, pfrac = pint + 1, 0
        plen = int(round(p["frame_s"] * rate / p["step"]))
        if plen > PROFILE_MAX:
            raise ValueError(f"profile of {plen} entries > {PROFILE_MAX}")
        self.poke(96, 2)                                     # stop a leftover run
        for k, v in ((98, p["n"]), (99, p["l"]), (100, pint), (101, pfrac), (102, p["step"]),
                     (103, plen), (104, frames), (105, shift)):
            self.poke(k, v)
        power = []
        if self.norm:
            self.poke(112, 14)
        self.poke(96, 1)
        t_start = time.time()
        timeout = frames * p["frame_s"] * 1.5 + 1.0
        while True:
            s = self.peek(98)
            if s & 2:
                break
            if stop_event is not None and stop_event.is_set():
                self.poke(96, 2)
                return None
            if time.time() - t_start > timeout:
                raise RuntimeError(f"ofdmdet run did not finish in {timeout:.1f} s (status {s:#x})")
            if self.norm:
                power.append(self.peek(112) & U32)
                time.sleep(0.004)
            else:
                time.sleep(min(0.05, frames * p["frame_s"] / 10))
        return dict(frames=int(s >> 32), saturated=bool((s >> 2) & 1), t0=int(self.peek(99)), plen=plen,
                    period=pint + pfrac / 65536, power=power)

    def read_profile(self, plen, stop_event=None):
        """(plen, 3) int64: C.re, C.im, E"""
        prof = np.zeros((plen, 3), np.int64)
        bad = 0
        for a in range(plen):
            if stop_event is not None and a % 512 == 0 and stop_event.is_set():
                return None, bad
            self.poke(106, a)
            v = self.peek(101)
            if not (v >> 63) or ((v >> 32) & 0xFFFF) != a:
                v = self.peek(101)
                if not (v >> 63) or ((v >> 32) & 0xFFFF) != a:
                    bad += 1
            c = self.peek(100)
            re, im = c & U32, c >> 32
            prof[a] = (re - ((re >> 31) << 32), im - ((im >> 31) << 32), v & U32)
        return prof, bad

    # --- streaming and the Zadoff-Chu correlator --------------------------------

    def capture(self, seconds):
        """complex samples (full scale 1) of the set-up channel, streamed through UHD"""
        uhd = self.uhd
        n = int(seconds * self.mcr)
        out = np.zeros(n, np.int32)
        buf = np.zeros((1, self.streamer.get_max_num_samps()), np.int32)
        md = uhd.types.RXMetadata()
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        cmd.num_samps = n
        cmd.stream_now = True
        self.streamer.issue_stream_cmd(cmd)
        got = 0
        while got < n:
            k = self.streamer.recv(buf, md, 2.0)
            if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                break
            k = min(k, n - got)
            out[got:got + k] = buf[0, :k]
            got += k
        iq = out[:got].view(np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
        return (iq[:, 0] + 1j * iq[:, 1]).astype(np.complex64)

    def zc_generate(self, group=29):
        """template from the Zadoff-Chu group (zc.generate); None: correlator off"""
        import zc
        self.zc = None if group is None else dict(template=zc.generate(group), rate=zc.RATE, freq=None, group=int(group))
        self.zc_loaded = None

    def zc_identify(self, freq, ppm=-3.75, seconds=0.06, settle_s=0.05):
        """correlate samples at freq with the 30 groups: [(level, group)], best first"""
        import zc
        if abs(self.mcr - zc.RATE) > 1:
            raise ValueError("the Zadoff-Chu correlator needs 15.36 MSa/s")
        self.tune(freq)
        time.sleep(settle_s)
        return zc.identify(self.capture(seconds), -ppm * 1e-6 * freq)

    def zc_learn(self, freq, seconds=0.06, settle_s=0.05):
        """learn the flight-form Zadoff-Chu from samples at freq (zc.learn), for
        a drone whose sequence is not one of the 30 groups"""
        import zc
        self.tune(freq)
        time.sleep(settle_s)
        y = self.capture(seconds).astype(np.complex128)
        r = zc.learn(y, self.mcr)
        r.update(freq=freq, rate=self.mcr, time=time.time(), group=None)
        self.zc = r
        self.zc_loaded = None
        return r

    def zc_program(self, freq, thresh=24000, holdoff=256, ppm=-3.75):
        """load the template for an LO at freq: generated, with the carrier offset
        of the clock error ppm; learned, re-centred (False if the video channel
        would fall outside the sampled band)"""
        import zc
        if not self.has_zc or self.zc is None or abs(self.mcr - self.zc["rate"]) > 1:
            return False
        df = -ppm * 1e-6 * freq if self.zc["freq"] is None else self.zc["freq"] - freq
        if abs(df) > 0.4 * self.mcr:
            return False
        key = (freq, self.chan, ppm)
        if self.zc_loaded != key:
            self.poke(128, 0)                                  # disable while writing
            self.poke(129, self.chan)                          # slot n = UHD channel n
            self.poke(130, thresh)
            self.poke(131, holdoff)
            self.poke(132, 0)
            for w in zc.words(zc.shift(self.zc["template"], df, self.mcr)):
                self.poke(133, w)
            self.zc_loaded = key
        self.poke(128, 0x3)                                    # enable + clear
        return True

    def zc_read(self, max_events=8):
        """count, overflow, max (normalised: 1 = perfect match) and the first
        events since the last clear"""
        st = self.peek(130)
        mx = self.peek(131) >> 32
        ev = []
        for _ in range(min(max_events, st & 0xFF)):
            t = self.peek(133)
            d = self.peek(134)
            re = ((d >> 48) & 0xFFFF) - (((d >> 63) & 1) << 16)
            im = ((d >> 32) & 0xFFFF) - (((d >> 47) & 1) << 16)
            ev.append(dict(time=t, re=re, im=im, level=math.sqrt(d & U32) / 1024))
            self.poke(128, 0x5)                                # enable + pop
        return dict(count=int(st >> 32), overflow=bool((st >> 16) & 1), max_level=math.sqrt(mx) / 1024,
                    events=ev)

    def dwell(self, freq, frames=400, ppm=-3.75, pfa=1e-6, settle_s=0.03, stop_event=None):
        """tune, run, read, analyse. Returns a result dict, or None if stopped.
        With the flight numerology, the Zadoff-Chu correlator counts its events
        over the run (result key "zc")."""
        p = self.preset
        t = time.time()
        actual = self.tune(freq)
        time.sleep(settle_s)                                # LO lock, DC tracking (about 5 ms)
        zc_on = p["n"] * 15e3 == p["rate"] and self.zc_program(freq, ppm=ppm)
        lv = self.levels()
        # SHIFT: keep a burst at the instantaneous peak power over all frames
        # below 2^30 per entry (32-bit saturation), about 10 dB of headroom
        # over the burst's average power
        # (normalized: fixed mean power 2^28 / W, 6 dB above it)
        peak = 2.0 ** 28 / self.norm_w * 4 if self.norm else max(lv["peak"], 1)
        worst = peak * p["l"] * frames
        shift = max(0, min(63, math.ceil(math.log2(worst / 2.0 ** 30))))
        if zc_on:
            self.poke(128, 0x3)                              # clear at the start of the run
        st = self.run(frames, ppm, shift, stop_event)
        if st is None:
            return None
        zc_res = dict(self.zc_read(), group=self.zc.get("group")) if zc_on else None
        if st["saturated"] and shift < 60:
            shift += 3
            st = self.run(frames, ppm, shift, stop_event)
            if st is None:
                return None
        t_run = time.time() - t
        prof, bad = self.read_profile(st["plen"], stop_event)
        if prof is None:
            return None
        meta = dict(preset=p, frames=st["frames"], shift=shift,
                    power=np.array(st["power"] or [lv["avg"]], float) if self.norm else None)
        a = analyse(prof, meta, pfa)
        adc_dbfs = 20 * math.log10(max(lv["adc_peak"], 1) / 2048.0)
        return dict(freq=freq, actual=actual, time=time.time(), port=self.port, gain=self.gain, norm=self.norm,
                    frames=st["frames"], ppm=ppm, shift=shift, saturated=st["saturated"], t0=st["t0"],
                    bad_entries=bad, adc_peak_dbfs=adc_dbfs, adc_over=lv["adc_over"],
                    avg_dbfs=10 * math.log10(max(lv["avg"], 1) / 32768.0 ** 2),
                    run_s=t_run, read_s=time.time() - t - t_run, zc=zc_res, **a), prof


class Scanner:
    """Runs dwells in a thread; the web server reads `state()`."""

    def __init__(self, radio, log_path=None):
        self.radio = radio
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.changed = threading.Event()    # new settings: abort the dwell in progress
        # what a dwell polls to stop early: stop pressed or settings changed
        self.abort = type("Abort", (), {"is_set": lambda _: self.stop_event.is_set() or self.changed.is_set()})()
        self.thread = None
        self.cfg = dict(preset="o4_both", port="RX2", gain=40.0, frames=2000, ppm=-3.75, pfa=1e-6, norm=False, zc_group=29,
                        freqs="2402.5-2482.5:5, 5727.5-5847.5:5")
        self.mode = "idle"
        self.start_at = None                # delayed start: device time.time() it begins
        self.dwell_freq = None
        self.current = None
        self.results = {}                   # (freq, preset) -> latest result (no plot)
        self.last = None                    # latest full result (with plot)
        self.events = []                    # detections, newest first
        self.error = None
        self.sweeps = 0
        self.dwells = 0
        self.log_path = log_path
        self.last_profile = None

    def set_config(self, new):
        cfg = dict(self.cfg)
        for k, v in new.items():
            if k not in cfg:
                raise ValueError(f"unknown setting {k!r}")
            cfg[k] = v
        members(cfg["preset"])
        if cfg["port"] not in PORTS:
            raise ValueError(f"unknown port {cfg['port']!r}")
        cfg["gain"] = float(cfg["gain"])
        if not 0 <= cfg["gain"] <= 76:
            raise ValueError("gain 0..76 dB")
        cfg["frames"] = int(cfg["frames"])
        if not 1 <= cfg["frames"] <= 100000:
            raise ValueError("frames 1..100000")
        cfg["ppm"] = float(cfg["ppm"])
        if abs(cfg["ppm"]) > 100:
            raise ValueError("ppm within +-100")
        cfg["pfa"] = float(cfg["pfa"])
        if not 1e-12 <= cfg["pfa"] <= 0.1:
            raise ValueError("pfa 1e-12..0.1")
        parse_freqs(cfg["freqs"])
        cfg["norm"] = bool(cfg["norm"])
        if cfg["norm"] and not getattr(self.radio, "norm_w", 0):
            raise ValueError("this FPGA image has no block normalizer")
        if cfg["zc_group"] is not None:
            cfg["zc_group"] = int(cfg["zc_group"])
            if not 0 <= cfg["zc_group"] <= 29:
                raise ValueError("zc_group 0..29")
        with self.lock:
            if cfg == self.cfg:
                return
            if any(cfg[k] != self.cfg[k] for k in ("preset", "port", "norm")):
                self.results.clear()        # other signal, input or processing: old rows no longer comparable
                self.last = None
            self.cfg = cfg
            self.changed.set()

    def start(self, mode, freq=None, delay=0.0):
        """sweep or dwell, after `delay` seconds (time to walk to the drone)"""
        delay = float(delay or 0)
        if not 0 <= delay <= 3600:
            raise ValueError("delay 0..3600 s")
        self.stop()
        with self.lock:
            if mode == "dwell":
                if freq is None:
                    raise ValueError("dwell needs a frequency")
                self.dwell_freq = float(freq)
            elif mode != "sweep":
                raise ValueError(f"mode {mode!r}")
            self.mode = mode
            self.error = None
            self.start_at = time.time() + delay if delay > 0 else None
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(10)
            self.thread = None
        with self.lock:
            self.mode = "idle"
            self.current = None
            self.start_at = None

    def _loop(self):
        try:
            if self.start_at is not None:
                if self.stop_event.wait(max(0.0, self.start_at - time.time())):
                    return                          # stopped during the countdown
                with self.lock:
                    self.start_at = None
            while not self.stop_event.is_set():
                with self.lock:
                    cfg = dict(self.cfg)
                    mode, dwell_freq = self.mode, self.dwell_freq
                    self.changed.clear()
                freqs = [dwell_freq] if mode == "dwell" else parse_freqs(cfg["freqs"])
                names = members(cfg["preset"])
                if len(names) == 1:
                    self.radio.setup(PRESETS[names[0]], cfg["port"], cfg["gain"], cfg["norm"])
                if getattr(self.radio, "has_zc", False) and cfg["zc_group"] != (self.radio.zc or {}).get("group"):
                    self.radio.zc_generate(cfg["zc_group"])
                for i, f in enumerate(freqs):
                    if self.stop_event.is_set() or self.changed.is_set():
                        break
                    for name in names:
                        if len(names) > 1:
                            self.radio.setup(PRESETS[name], cfg["port"], cfg["gain"], cfg["norm"])
                        with self.lock:
                            self.current = dict(freq=f, index=i, count=len(freqs), since=time.time(), preset=name)
                        out = self.radio.dwell(f, frames_for(cfg["preset"], cfg["frames"], name), cfg["ppm"],
                                               cfg["pfa"], stop_event=self.abort)
                        if out is None:
                            break                   # stopped, or new settings: restart with them
                        res, prof = out
                        res["preset"] = name
                        self._store(res, prof)
                        if self.changed.is_set():
                            break
                    else:
                        continue
                    break
                with self.lock:
                    if not self.changed.is_set() and not self.stop_event.is_set():
                        self.sweeps += 1
        except Exception as e:                      # shown in the page
            with self.lock:
                self.error = f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                self.mode = "idle"
                self.current = None

    def _store(self, res, prof):
        short = {k: v for k, v in res.items() if k != "plot"}
        with self.lock:
            self.dwells += 1
            self.results[(res["freq"], res["preset"])] = short
            self.last = res
            self.last_profile = prof
            for d in res["detections"]:
                self.events.insert(0, dict(time=res["time"], freq=res["freq"], port=res["port"],
                                           preset=res["preset"], **d))
            del self.events[500:]
        if self.log_path:
            import json
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(short) + "\n")

    def clear(self):
        with self.lock:
            self.results.clear()
            self.events.clear()
            self.last = None

    def state(self):
        with self.lock:
            # rows for the frequencies of the present list (and the watched one)
            want = set(parse_freqs(self.cfg["freqs"]))
            if self.dwell_freq is not None and self.mode == "dwell":
                want.add(self.dwell_freq)
            order = members(self.cfg["preset"])
            rows = [r for (f, p), r in self.results.items() if f in want and p in order]
            return dict(cfg=self.cfg, mode=self.mode, dwell_freq=self.dwell_freq, current=self.current,
                        start_at=self.start_at,
                        error=self.error, sweeps=self.sweeps, dwells=self.dwells,
                        results=sorted(rows, key=lambda r: (r["freq"], order.index(r["preset"]))),
                        events=self.events[:100], last=self.last, serial=self.radio.serial,
                        fpga=os.path.basename(self.radio.fpga), has_norm=bool(getattr(self.radio, "norm_w", 0)), has_zc=bool(getattr(self.radio, "has_zc", False)), now=time.time())

# SPDX-License-Identifier: GPL-3.0-or-later
"""Stand-in for b210det.Radio with no hardware (server.py / field.py --fake):
plausible levels and random detections, for testing the page and the field
script. A burst is "seen" around 2440 and 2467 MHz, in flight form by the
o4_vol preset and in ground form by o4_10, about one dwell in two."""
import random
import time


class FakeRadio:
    serial = "fake"
    chan = 0
    norm_w = 64
    norm = False
    has_zc = True
    zc = None

    def zc_generate(self, group=29):
        self.zc = None if group is None else dict(group=int(group))

    def __init__(self, fpga="fake.bin", args=""):
        self.fpga = fpga
        self.f = 2.44e9
        self.preset = None
        self.port = "RX2"
        self.gain = 40.0
        self.mcr = 15.36e6

    def setup(self, preset, port="RX2", gain=40.0, norm=False):
        self.preset, self.port, self.gain = preset, port, float(gain)
        self.norm = bool(norm)
        self.mcr = preset["rate"]
        self.chan = 0 if port in ("RX1", "TRX1") else 1

    def tune(self, freq):
        self.f = freq
        return freq

    def poke(self, n, v):
        pass

    def peek(self, n):
        if n == 112:                                 # pwrdet average: busier near 2437 MHz
            busy = 2427e6 < self.f < 2447e6 and random.random() < 0.3
            return int(800 * (30 if busy else 1) * random.uniform(0.8, 1.2))
        if n in (65, 66):
            return 40 << 16                          # ADC peak 40 of 2048
        return 0

    def dwell(self, freq, frames=400, ppm=-3.75, pfa=1e-6, settle_s=0.03, stop_event=None):
        p = self.preset
        t0 = time.time()
        read_s = p["frame_s"] * p["rate"] / p["step"] / 3700
        while time.time() - t0 < 0.3:
            if stop_event is not None and stop_event.is_set():
                return None
            time.sleep(0.01)
        flight = abs(p["rate"] / p["n"] - 15e3) < 1
        near = min(abs(freq - 2440e6), abs(freq - 2467e6)) < 6e6
        dets = []
        if near and random.random() < 0.5:
            dets.append(dict(index=100, rho=0.96 if flight else 0.4, over=20.0 if flight else 6.0,
                             comb=7 if flight else 20, rho_loo=0.9, solid=True, over_global=20.0 if flight else 6.0, pos_us=26.0, start_us=120.0,
                             snr_db=14.5 if flight else -1.5, snr_rho_db=None, snr_e_db=None,
                             sig_dbfs=-45.0, cfo_hz=-1.0e3))
        zc_res = None
        if flight and self.zc is not None:
            n = 1675 if dets and self.zc["group"] == 29 else 0
            zc_res = dict(count=n, overflow=n > 0, max_level=0.93 if n else 0.14, events=[], group=self.zc["group"])
        res = dict(freq=freq, actual=freq, time=time.time(), port=self.port, gain=self.gain, norm=self.norm, frames=frames,
                   ppm=ppm, shift=0, saturated=False, t0=0, bad_entries=0, adc_peak_dbfs=-34.0, adc_over=0,
                   avg_dbfs=-60.0, zc=zc_res, run_s=frames * p["frame_s"], read_s=read_s, threshold=0.004 if flight else 0.01,
                   rho_median=0.002, noise_dbfs=-62.0, mean_dbfs=-45.0 if dets else -62.0,
                   rho_stationary=0.01, detections=dets,
                   plot=[0.002 + (0.9 if dets and k == 20 else 0.0) for k in range(600)],
                   plot_thr=[0.004 if flight else 0.01] * 600,
                   plot_us=p["frame_s"] * 1e6)
        return res, None

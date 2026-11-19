#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end test of the detector driver on an RF loop. TRANSMITS: cable the
TX port to the RX port through an attenuator (10 dB or more) first.

    tools/detect_web/loop_selftest.py --fpga IMG [--rx RX2] [--tx TRX2] [--freq 2440e6]

TX sends DJI-O4-like video bursts (12 QPSK symbols, 301 subcarriers, N 512,
L 36, one burst per 2.5 ms frame, 40 different frames repeated, as
rfnoc-ofdmdet sim/synthetic_pd.py) at 15.36 MSa/s, at several TX gains, and
the detector driver (b210det.Radio.dwell) looks for them on the RX port. TX
and RX share the clock, so the period correction is 0 ppm. Then one dwell
with the TX sending zeros gives the false-alarm case.
"""
import argparse
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b210det  # noqa: E402

N, L, P, F, K, NSC = 512, 36, 548, 38400, 12, 301
POS = 8000


def bursts(rms_dbfs, nbuf=40, seed=7):
    rng = np.random.default_rng(seed)
    k = np.r_[1:NSC // 2 + 1, N - NSC // 2:N]
    out = np.zeros(nbuf * F, complex)
    for f in range(nbuf):
        X = np.zeros((K, N), complex)
        X[:, k] = (rng.choice([-1, 1], (K, k.size)) + 1j * rng.choice([-1, 1], (K, k.size))) / np.sqrt(2)
        t = np.fft.ifft(X, axis=1) * np.sqrt(N)
        b = np.concatenate([t[:, -L:], t], axis=1).ravel()
        out[f * F + POS:f * F + POS + b.size] = b
    amp = 10 ** (rms_dbfs / 20) / np.sqrt(np.mean(np.abs(out[POS:POS + K * P]) ** 2))
    return (out * amp).astype(np.complex64)


class TxLoop:
    """TX thread repeating a sample buffer on one channel; `buf` can be
    swapped while it runs. Create it after the RX streamer (B210 rule)."""

    def __init__(self, radio, tx_chan, freq, gain, buf):
        uhd = radio.uhd
        u = radio.usrp
        self.u, self.chan, self.buf = u, tx_chan, buf
        u.set_tx_rate(radio.mcr, tx_chan)
        u.set_tx_freq(uhd.types.TuneRequest(freq), tx_chan)
        u.set_tx_antenna("TX/RX", tx_chan)
        u.set_tx_gain(gain, tx_chan)
        tsa = uhd.usrp.StreamArgs("fc32", "sc16")
        tsa.channels = [tx_chan]
        self.txs = u.get_tx_stream(tsa)
        self.spb = self.txs.get_max_num_samps() * 8
        self.stop_event = threading.Event()
        self.md = uhd.types.TXMetadata
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        md = self.md()
        md.start_of_burst = True
        i = 0
        while not self.stop_event.is_set():
            s = self.buf
            chunk = s[i % s.size:i % s.size + self.spb]
            if chunk.size < self.spb:
                chunk = np.concatenate([chunk, s[:self.spb - chunk.size]])
            self.txs.send(chunk.reshape(1, -1), md)
            md.start_of_burst = False
            i = (i + self.spb) % s.size
        md.end_of_burst = True
        self.txs.send(np.zeros((1, 0), np.complex64), md)

    def set_gain(self, gain):
        self.u.set_tx_gain(gain, self.chan)

    def stop(self):
        self.stop_event.set()
        self.thread.join(2)


def start_tx(radio, freq, gain, rms_dbfs=-30.0, tx_port="TRX2"):
    """bursts on TRX2 (UHD channel 1) or TRX1, for the web server's loop test"""
    return TxLoop(radio, 0 if tx_port == "TRX1" else 1, freq, gain, bursts(rms_dbfs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fpga", required=True)
    ap.add_argument("--rx", default="RX2", choices=list(b210det.PORTS))
    ap.add_argument("--tx", default="TRX2", choices=["TRX1", "TRX2"])
    ap.add_argument("--freq", type=float, default=2440e6)
    ap.add_argument("--rx-gain", type=float, default=17)
    ap.add_argument("--rms", type=float, default=-30, help="burst RMS at the DAC, dBFS")
    ap.add_argument("--tx-gains", default="60,40,30,24,20,16,12")
    ap.add_argument("--frames", type=int, default=400)
    a = ap.parse_args()

    r = b210det.Radio(a.fpga)
    r.setup(b210det.PRESETS["o4_10"], a.rx, a.rx_gain)     # RX streamer before the TX one
    sig = bursts(a.rms)
    zeros = np.zeros_like(sig)
    tx = TxLoop(r, 0 if a.tx == "TRX1" else 1, a.freq, 0.0, sig)
    time.sleep(0.5)
    print(f"loop {a.tx} -> {a.rx} at {a.freq/1e6:.1f} MHz, RX gain {r.gain:.0f} dB, burst RMS {a.rms} dBFS, "
          f"{a.frames} frames, 0 ppm", flush=True)
    ok = True
    cases = [(float(g), True) for g in a.tx_gains.split(",")] + [(20.0, False)]
    for g, on in cases:
        tx.set_gain(g)
        tx.buf = sig if on else zeros
        time.sleep(0.2)
        res, _ = r.dwell(a.freq, frames=a.frames, ppm=0.0)
        d = res["detections"]
        best = d[0] if d else None
        line = (f"TX {'bursts' if on else 'zeros '} gain {g:4.0f}: noise {res['noise_dbfs']:6.1f} dBFS, ADC peak "
                f"{res['adc_peak_dbfs']:5.1f} dBFS, threshold {res['threshold']:.4f}, {len(d)} detection(s)")
        if best:
            snr = f"{best['snr_db']:6.1f}" if best["snr_db"] is not None else "   -  "
            sig_dbfs = "-" if best["sig_dbfs"] is None else f"{best['sig_dbfs']:.1f}"
            # TX and RX start at different times: the burst position is arbitrary
            line += (f"; best rho {best['rho']:.4f} ({best['over']:.1f} x thr), SNR {snr} dB, "
                     f"signal {sig_dbfs} dBFS, start {best['start_us']:7.1f} us, comb {best['comb']}")
        line += f"; run {res['run_s']:.2f} s, read {res['read_s']:.2f} s, shift {res['shift']}, bad {res['bad_entries']}"
        print(line, flush=True)
        if not on and d:
            ok = False
    tx.stop()
    print("PASS (no detection on zeros)" if ok else "FAIL: detection with TX zeros", flush=True)
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()

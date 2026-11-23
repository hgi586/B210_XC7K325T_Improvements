#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""zc_monitor: run zc_monitor_tb.v on synthetic Zadoff-Chu bursts (and, if the
file is there, a stretch of a real DJI O4 flight capture) and compare the
events, counters and FIFO read back through the user bus with the bit-exact
model (sw/dsp_models/zcdet_model.py). Prints PASS when every case matches.

The logic is checked on a 64-tap core (TAPS_LOG2 = 6: fast under Icarus) with
all cases, and the 1024-tap core of the image on a short stretch (Icarus runs
it at a few hundred samples per second).

usage: zc_monitor.py VVP_64 VVP_1024 WORKDIR
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sw", "dsp_models"))
import zcdet_model  # noqa: E402

T, CP = 1024, 72                      # set per run by use_taps()


def use_taps(t):
    global T, CP
    T, CP = t, max(4, t * 72 // 1024)
CAPTURE = "/media/ubuntu/capture/parc_20261121_1301/cap_calme_2465.5.sigmf-data"


def zc_body(u, nzc=None):
    nzc = nzc or {64: 37, 1024: 601}[T]
    n = np.arange(nzc)
    X = np.zeros(T, complex)
    X[(n - nzc // 2) % T] = np.exp(-1j * np.pi * u * n * (n + 1) / nzc)
    return np.fft.ifft(X) * np.sqrt(T)


def bursts(rng, n_samp, body, gap, snr_db, noise, cfo=0.0):
    """CP + body every `gap` (+- 20 %) samples in complex noise, 12-bit"""
    x = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) * noise / np.sqrt(2)
    amp = noise * 10 ** (snr_db / 20)
    sym = np.r_[body[-CP:], body] * amp
    s = int(rng.integers(500, 1500))
    while s + sym.size < n_samp - T:
        x[s:s + sym.size] += sym
        s += int(gap * rng.uniform(0.8, 1.2))
    if cfo:
        x *= np.exp(2j * np.pi * cfo * np.arange(n_samp))
    return quant(x)


def quant(x):
    i = np.clip(np.round(x.real), -2048, 2047).astype(np.int64)
    q = np.clip(np.round(x.imag), -2048, 2047).astype(np.int64)
    return i, q


def tmpl_bits(body):
    return (body.real < 0).astype(np.int64), (body.imag < 0).astype(np.int64)


def run_case(vvp, wd, name, i12, q12, ti, tq, slot=0, thresh=24000, holdoff=256, nopop=0):
    stim = os.path.join(wd, f"zc_{name}.hex")
    tmpl = os.path.join(wd, f"zc_{name}_tmpl.hex")
    out = os.path.join(wd, f"zc_{name}.txt")
    with open(stim, "w") as f:
        f.write("\n".join(f"{(a & 0xFFF) << 12 | (b & 0xFFF):06x}" for a, b in zip(i12, q12)) + "\n")
    assert len(ti) == T
    with open(tmpl, "w") as f:
        f.write("\n".join(f"{w:08x}" for w in zcdet_model.template_words(ti, tq)) + "\n")
    args = [f"+STIM={stim}", f"+TMPL={tmpl}", f"+OUT={out}", f"+NSAMP={len(i12)}", f"+SLOT={slot}",
            f"+THRESH={thresh}", f"+HOLDOFF={holdoff}", f"+NOPOP={nopop}"]
    log = subprocess.run(["vvp", "-n", vvp] + args, check=True, capture_output=True, text=True).stdout
    errs = [ln for ln in log.splitlines() if ln.startswith("FAIL")]
    if "TB_OK" not in log:
        errs.append("testbench did not finish cleanly")
    got, info = [], {}
    for ln in open(out):
        f = ln.split()
        if f[0] == "e":
            got.append(tuple(int(v) for v in f[1:]))
        elif f[0] == "count":
            info["count"], info["overflow"] = int(f[1]), int(f[3])
        elif f[0] in ("max", "max_time", "c0"):
            info[f[0]] = int(f[1])
        elif f[0] == "fifo":
            info["fifo"], info["fifo_overflow"] = int(f[1]), int(f[2])
    c0 = info["c0"]
    got = [(t - c0 - 1, re, im, m) for t, re, im, m in got]      # time -> sample index
    exp = zcdet_model.events(i12, q12, ti, tq, thresh, holdoff)
    if nopop:
        exp_list = exp[:32]
        if info.get("fifo") != min(32, len(exp)):
            errs.append(f"fifo count {info.get('fifo')} expected {min(32, len(exp))}")
        if info.get("fifo_overflow") != int(len(exp) > 32):
            errs.append(f"overflow {info.get('fifo_overflow')} expected {int(len(exp) > 32)}")
    else:
        exp_list = exp
    if got != exp_list:
        n_bad = sum(1 for a, b in zip(got, exp_list) if a != b) + abs(len(got) - len(exp_list))
        errs.append(f"events differ ({len(got)} read, {len(exp_list)} expected, {n_bad} mismatches); "
                    f"first read {got[:2]}, first expected {exp_list[:2]}")
    if info["count"] != len(exp):
        errs.append(f"event count {info['count']} expected {len(exp)}")
    if exp and (info["max"] != max(e[3] for e in exp)):
        errs.append(f"max {info['max']} expected {max(e[3] for e in exp)}")
    if exp:
        best = max(exp, key=lambda e: e[3])
        first_best = next(e for e in exp if e[3] == best[3])
        if info["max_time"] - c0 - 1 != first_best[0]:
            errs.append(f"max_time at sample {info['max_time'] - c0 - 1} expected {first_best[0]}")
    status = "ok  " if not errs else "FAIL"
    print(f"{status} {T}-tap {name}: {len(exp)} events, count {info['count']}, max {info.get('max')}"
          + (f", fifo {info.get('fifo')} overflow {info.get('fifo_overflow')}" if nopop else ""))
    for e in errs:
        print(f"     {e}")
    return not errs


def capture_case(rng):
    """15.36 MSa/s stretch of the flight capture, template learned from a burst"""
    from scipy import signal
    fs0 = 61.44e6
    n0 = int(0.006 * fs0) + 8192
    x = np.fromfile(CAPTURE, np.int16, count=2 * n0, offset=4 * int(0.2 * fs0)).astype(np.float32)
    x = x.view(np.complex64).astype(np.complex128)
    y = signal.upfirdn(signal.firwin(257, 6.5e6, fs=fs0, window=("kaiser", 8.0)), x, 1, 4)[64:]
    p = np.convolve(np.abs(y) ** 2, np.ones(16) / 16, "same")
    on = p > 10 * np.percentile(p, 5)
    edges = np.flatnonzero(np.diff(on.astype(int)) == 1)
    s = int(next(e for e in edges if 200 < e < y.size - 3 * (T + CP)))
    c = [abs(np.vdot(y[s + d + T:s + d + T + CP], y[s + d:s + d + CP])) for d in range(-100, 200)]
    cp0 = s - 100 + int(np.argmax(c))
    body = y[cp0 + CP:cp0 + CP + T]
    y = y / np.sqrt(np.percentile(p, 5)) * 60                          # noise at about 60 LSB
    return quant(y) + tmpl_bits(body)


def main():
    vvp64, vvp1024, wd = sys.argv[1], sys.argv[2], sys.argv[3]
    rng = np.random.default_rng(11)
    ok = True
    # 64 taps: a perfect match is 4096, noise alone has mean 64; 700 keeps
    # the bursts and lets some noise events through (both must match the model)
    use_taps(64)
    b, b2 = zc_body(5), zc_body(11)
    ti, tq = tmpl_bits(b)
    th = 700
    ok &= run_case(vvp64, wd, "snr0", *bursts(rng, 30000, b, 400, 0, 120), ti, tq, thresh=th, holdoff=40)
    ok &= run_case(vvp64, wd, "snr-6_slot1", *bursts(rng, 30000, b, 400, -6, 120), ti, tq, slot=1, thresh=th, holdoff=40)
    ok &= run_case(vvp64, wd, "cfo", *bursts(rng, 30000, b, 400, 0, 120, cfo=0.004), ti, tq, thresh=th, holdoff=40)
    ok &= run_case(vvp64, wd, "other_root", *bursts(rng, 30000, b2, 400, 3, 120), ti, tq, thresh=th, holdoff=40)
    ok &= run_case(vvp64, wd, "holdoff", *bursts(rng, 20000, b, 60, 3, 120), ti, tq, thresh=th, holdoff=150)
    ok &= run_case(vvp64, wd, "low_thresh", *bursts(rng, 20000, b, 300, -3, 120), ti, tq, thresh=300, holdoff=8)
    ok &= run_case(vvp64, wd, "overflow", *bursts(rng, 20000, b, 300, 0, 120), ti, tq, thresh=th, holdoff=20, nopop=1)
    ok &= run_case(vvp64, wd, "noise", *quant((rng.standard_normal(30000) + 1j * rng.standard_normal(30000)) * 300),
                   ti, tq, thresh=1500)
    # 1024 taps, the image's size: two bursts, and a stretch of the flight capture
    use_taps(1024)
    b = zc_body(25)
    ti, tq = tmpl_bits(b)
    ok &= run_case(vvp1024, wd, "snr-6", *bursts(rng, 5500, b, 2500, -6, 120), ti, tq)
    if os.path.exists(CAPTURE):
        i, q, cti, ctq = capture_case(rng)
        ok &= run_case(vvp1024, wd, "flight_capture", i[:6000], q[:6000], cti, ctq)
    else:
        print("skip flight_capture (capture file not here)")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()

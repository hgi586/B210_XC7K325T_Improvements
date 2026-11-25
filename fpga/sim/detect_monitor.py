#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""detect_monitor: run detect_monitor_tb.v on synthetic OFDM frames in 12-bit
raw samples and compare the profile, t0 and pwrdet results read back through
the user bus with the bit-exact models (sw/dsp_models/ofdmdet_model.py,
pwrdet_model.py). Prints PASS when every case matches.

usage: detect_monitor.py VVP WORKDIR
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sw", "dsp_models"))
import blocknorm_model  # noqa: E402
import ofdmdet_model  # noqa: E402
import pwrdet_model   # noqa: E402

X = -(1 << 40)        # unknown value read back


def frames(rng, n_samp, N, L, period, amp, noise):
    """OFDM bursts (one symbol of N + L every frame period, repeated 3 times)
    in complex noise, as 12-bit I/Q (clipped to the ADC range)."""
    x = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) * noise
    s = 0
    while s + 3 * (N + L) < n_samp:
        for k in range(3):
            t = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * amp
            x[s + k * (N + L):s + (k + 1) * (N + L)] += np.r_[t[-L:], t]
        s += period
    i = np.clip(np.round(x.real), -2048, 2047).astype(np.int64)
    q = np.clip(np.round(x.imag), -2048, 2047).astype(np.int64)
    return i, q


def run_case(vvp, wd, name, i12, q12, cfg):
    stim = os.path.join(wd, f"{name}.hex")
    out = os.path.join(wd, f"{name}.txt")
    with open(stim, "w") as f:
        f.write("\n".join(f"{(a & 0xFFF) << 12 | (b & 0xFFF):06x}" for a, b in zip(i12, q12)) + "\n")
    args = [f"+STIM={stim}", f"+OUT={out}", f"+NSAMP={len(i12)}"] + \
        [f"+{k}={v}" for k, v in cfg.items() if k != "CLIP_AT_0"]
    log = subprocess.run(["vvp", "-n", vvp] + args, check=True, capture_output=True, text=True).stdout
    errs = [ln for ln in log.splitlines() if ln.startswith("FAIL")]
    if "TB_OK" not in log:
        errs.append("testbench did not finish cleanly")
    clear_cyc = int(next(ln.split()[1] for ln in log.splitlines() if ln.startswith("CLEAR_CYC")))
    edges = int(next(ln.split()[1] for ln in log.splitlines() if ln.startswith("STROBE_EDGES")))

    hw = {}
    prof = []
    with open(out) as f:
        for ln in f:
            w = ln.split()
            if w[0] == "p":
                # entries never written read as X in simulation (0 in a BRAM)
                prof.append([int(v) if v.lstrip("-").isdigit() else X for v in w[1:]])
            else:
                hw[w[0]] = [int(v) for v in w[1:]]
    prof = np.array(prof, np.int64)
    frames_hw, sat_hw, done_hw, run_hw = hw["status"]

    # The tap sees sample k with vita_time c0 + k + 1 (see the testbench)
    k0 = hw["t0"][0] - hw["c0"][0] - 1
    iq16 = np.stack([i12 * 16, q12 * 16], 1)
    # Normalizer on: t0 is the time of the raw sample, so the same k0 picks the
    # normalized one; y[n] of the model holds z = x[n - W/2]
    src = iq16
    if cfg.get("NORM"):
        src = blocknorm_model.run(np.concatenate([iq16, np.zeros((32, 2), np.int64)]), 6, 3)[32:]
    if k0 < 0:                          # started on the zeros before the file
        src = np.concatenate([np.zeros((-k0, 2), np.int64), src])
    ref = ofdmdet_model.run(src[max(k0, 0):], cfg["N"], cfg["L"], cfg["PINT"], cfg["PFRAC"], cfg["STEP"],
                            cfg["PLEN"], cfg["NFR"], cfg["SHIFT"])
    v = ref["visited"]
    if (prof[v] == X).any():
        errs.append(f"{int((prof[v] == X).any(1).sum())} visited entries read back as X")
    for j, k in enumerate(("cre", "cim", "e")):
        bad = np.flatnonzero(prof[v, j] != ref["profile"][k][v])
        if bad.size:
            e = np.flatnonzero(v)[bad[0]]
            errs.append(f"{k}: {bad.size} entries differ, first {e}: hw {prof[e, j]} model {ref['profile'][k][e]}")
    if (frames_hw, done_hw, sat_hw) != (ref["frames"], int(ref["done"]), int(ref["saturated"])):
        errs.append(f"frames/done/sat hw {frames_hw}/{done_hw}/{sat_hw} model "
                    f"{ref['frames']}/{int(ref['done'])}/{int(ref['saturated'])}")
    if edges != frames_hw:
        errs.append(f"{edges} strobe pulses for {frames_hw} frames")

    # pwrdet: stats cleared at CLEAR_CYC; zeros follow the file until readback.
    # sample_count fixes the window length; the start is searched (+-12) and
    # reported, so a wiring slip shows as a mismatch or an unexpected offset.
    n_pw = hw["pwr_flags_count"][1]
    ext = np.concatenate([iq16, np.zeros((n_pw + 16, 2), np.int64)])
    want = {"peak_power": hw["pwr_peak_avg"][0], "avg_power": hw["pwr_peak_avg"][1],
            "over_events": hw["pwr_over_clip"][0], "clip_count": hw["pwr_over_clip"][1],
            "sample_count": n_pw}
    flags = hw["pwr_flags_count"][0]
    match = None
    hits = []
    cfg = dict(cfg)
    for off in range(-12, 13):
        s = off
        if s < 0:
            seg = np.concatenate([np.zeros((-s, 2), np.int64), ext[:n_pw + s]])
        else:
            seg = ext[s:s + n_pw]
        r = pwrdet_model.run(seg[:, 0], seg[:, 1], avg_shift=6, thresh=cfg["THRESH"], clip_level=32000,
                             trace=True)
        rf = r["clip_sticky"] << 2 | r["over_sticky"] << 1 | r["over_now"]
        # avg_power is read a few register reads before sample_count, while
        # zeros keep coming in: it must be one of the last averages
        avg_ok = want["avg_power"] in r["avg_trace"][-24:]
        if avg_ok and all(r[k] == want[k] for k in want if k != "avg_power") and rf == flags:
            match = off if match is None else match
            hits.append(off)
    # Zeros precede the file too, so the window start is only defined up to
    # those: a match must exist, and none past sample 0 (the clips at 0..15
    # of the first case would be missed)
    if hits and max(hits) > 0 and cfg.get("CLIP_AT_0"):
        errs.append(f"pwrdet window starts after the first sample: offsets {hits}")
    if match is None:
        errs.append(f"pwrdet registers {want} flags {flags} match no window start")
    if want["over_events"] and hw["over_time"][0] == 0:
        errs.append("over_time not latched")

    rho = np.abs(ref["profile"]["cre"] + 1j * ref["profile"]["cim"]) / np.maximum(ref["profile"]["e"] / 2, 1)
    print(f"{'PASS' if not errs else 'FAIL'}  {name:12s} slot={cfg['SLOT']} N={cfg['N']} L={cfg['L']} "
          f"k0=START_AT+{k0 - cfg['START_AT']} frames={frames_hw} entries={int(v.sum())} rho_max={rho[v].max():.3f} "
          f"pwr_window={hits[0] if hits else None}..{hits[-1] if hits else None} over_events={want['over_events']} clips={want['clip_count']}")
    for e in errs:
        print("      " + e)
    return not errs


def main():
    vvp, wd = sys.argv[1:3]
    rng = np.random.default_rng(7)
    ok = True

    # Small numerology, fractional period, slot 0, a few full-scale samples
    N, L, P = 64, 8, 1500
    i, q = frames(rng, 7000, N, L, P, 300, 40)
    i[2000:2005] = 2047
    i[0:16] = -2048                      # clips on the first 16 samples
    q[4000:4003] = -2048
    ok &= run_case(vvp, wd, "small", i, q, dict(SLOT=0, N=N, L=L, PINT=P, PFRAC=0x4000, STEP=2,
                                                PLEN=700, NFR=4, SHIFT=4, START_AT=123, THRESH=30_000_000,
                                                CLIP_AT_0=1))

    # 61.44 MSa/s numerology (40 MHz video): N 2048, L 144, step 16, on slot 1;
    # two frames of 38400 x 4 samples, profile 9600 entries
    N, L, P = 2048, 144, 153600
    i, q = frames(rng, 2 * P + 4000, N, L, P, 250, 60)
    ok &= run_case(vvp, wd, "rate61", i, q, dict(SLOT=1, N=N, L=L, PINT=P, PFRAC=0, STEP=16,
                                                 PLEN=9600, NFR=2, SHIFT=12, START_AT=1000, THRESH=0xFFFFFFFF))

    # Normalizer on, both slots: bursts 40 dB over the noise, and a start soon
    # after sample 0 (window still filling up)
    for slot, at in ((0, 123), (1, 2)):
        N, L, P = 64, 8, 1500
        i, q = frames(rng, 7000, N, L, P, 300, 3)
        i[900:1000] = rng.choice([-2048, 2047], 100)
        ok &= run_case(vvp, wd, f"norm{slot}", i, q, dict(SLOT=slot, N=N, L=L, PINT=P, PFRAC=0x4000, STEP=2,
                                                         PLEN=700, NFR=4, SHIFT=4, START_AT=at,
                                                         THRESH=30_000_000, NORM=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

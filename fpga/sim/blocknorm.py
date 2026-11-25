#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""blocknorm: run blocknorm_tb.v and compare every output sample with the
bit-exact model (sw/dsp_models/blocknorm_model.py): noise at several levels,
smallest and largest samples, impulses, level steps, zeros, and restarts in the
middle of the stream. Prints PASS when every sample matches.

usage: blocknorm.py WORKDIR WLOG2:VVP [WLOG2:VVP ...] [--iq FILE]
--iq adds a recording (raw little-endian int16 I, Q) as a case.
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sw", "dsp_models"))
import blocknorm_model  # noqa: E402

LAT = 10


def cases(rng, w, iq_file):
    n = 12000

    def c16(x):
        return np.clip(np.round(np.broadcast_to(x, (len(x), 2))), -32768, 32767).astype(np.int64)

    one = dict(
        noise12=c16(np.clip(np.round(rng.normal(0, 30, (n, 2))), -2048, 2047) * 16),
        tiny=c16(rng.integers(-1, 2, (n, 2))),
        sparse=c16(np.where(rng.random((n, 2)) < 0.01, rng.integers(-3, 4, (n, 2)), 0)),
        full=c16(rng.choice([-32768, 32767], (n, 2))),
        fullneg=np.full((n, 2), -32768, np.int64),       # S = W * 2^31, its largest value
        impulses=c16(np.where(rng.random((n, 1)) < 0.003, 32767, 0)),
        steps=c16(rng.normal(0, 1, (n, 2)) * (10.0 ** (np.arange(n) // 1500 % 5))[:, None]),
        bursts=c16(rng.normal(0, 40, (n, 2)) * np.where((np.arange(n) // 700) % 3 == 0, 200, 1)[:, None]),
        zeros=np.zeros((2000, 2), np.int64),
        # every power of two of S, up and down
        ramp=c16(np.repeat(2.0 ** (np.arange(60) / 4.0), 3 * w)[:, None] * rng.choice([-1, 1], (60 * 3 * w, 2))))
    out = [(k, [v]) for k, v in one.items()]
    # Restarts in the middle: gaps shorter than W and than the pipeline, at full
    # scale before and small after (stale delay lines would show)
    seg = []
    for length in (1, 2, 3, 9, w // 2 - 1, w // 2, w // 2 + 1, w - 1, w, w + 1, w + 13, 3 * w, 1000, 5, 400, 1, 1, 700):
        amp = 30000 if len(seg) % 2 == 0 else 20
        seg.append(c16(rng.normal(0, amp, (length, 2))))
    out.append(("restarts", seg))
    if iq_file:
        x = np.fromfile(iq_file, "<i2").reshape(-1, 2).astype(np.int64)
        out.append(("recording", [x]))
    return out


def run_case(vvp, wd, wlog2, name, segs):
    x = np.concatenate(segs)
    first = np.zeros(len(x), bool)
    first[np.cumsum([0] + [len(s) for s in segs[:-1]])] = True
    # a tail of zeros flushes the pipeline (it belongs to the last segment)
    tail = np.zeros((LAT + (1 << wlog2), 2), np.int64)
    segs = segs[:-1] + [np.concatenate([segs[-1], tail])]
    ref = np.concatenate([blocknorm_model.run(s, wlog2, 3) for s in segs])
    xx = np.concatenate([x, tail, np.zeros((LAT, 2), np.int64)])
    ff = np.concatenate([first, np.zeros(len(xx) - len(x), bool)])
    stim, out = os.path.join(wd, f"bn_{name}.hex"), os.path.join(wd, f"bn_{name}.txt")
    word = (ff.astype(np.int64) << 32) | (xx[:, 0] & 0xFFFF) << 16 | (xx[:, 1] & 0xFFFF)
    with open(stim, "w") as f:
        f.write("\n".join(f"{v:09x}" for v in word) + "\n")
    log = subprocess.run(["vvp", "-n", vvp, f"+STIM={stim}", f"+OUT={out}", f"+NSAMP={len(xx)}"],
                         check=True, capture_output=True, text=True).stdout
    errs = [] if "TB_OK" in log else ["testbench did not finish cleanly"]
    rows = open(out).read().split()
    unk = [i for i, r in enumerate(rows[LAT:LAT + len(ref)]) if "x" in r]
    if unk:
        errs.append(f"{len(unk)} X outputs, first {unk[0]}")
    v = np.array([0 if "x" in r else int(r, 16) for r in rows[LAT:LAT + len(ref)]], np.int64)
    hw = np.stack([(v >> 16) & 0xFFFF, v & 0xFFFF], 1)
    hw = np.where(hw > 32767, hw - 65536, hw)
    if len(hw) != len(ref):
        errs.append(f"{len(hw)} outputs for {len(ref)} samples")
    else:
        bad = np.flatnonzero((hw != ref).any(1))
        if bad.size:
            errs.append(f"{bad.size} samples differ, first {bad[0]}: hw {hw[bad[0]]} model {ref[bad[0]]}")
    print(f"{'PASS' if not errs else 'FAIL'}  W={1 << wlog2:<4d} {name:10s} {len(ref):8d} samples  "
          f"|y| max {int(np.abs(ref).max())}")
    for e in errs:
        print("      " + e)
    os.remove(stim)
    os.remove(out)
    return not errs


def main():
    args = sys.argv[1:]
    iq = None
    if "--iq" in args:
        i = args.index("--iq")
        iq = args[i + 1]
        del args[i:i + 2]
    ok = True
    for a in args[1:]:
        w, vvp = a.split(":")
        for name, segs in cases(np.random.default_rng(11), 1 << int(w), iq):
            ok &= run_case(vvp, args[0], int(w), name, segs)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

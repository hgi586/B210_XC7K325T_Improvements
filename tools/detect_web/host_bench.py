#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""How fast is this host for the detectors? Run it on a candidate computer
(Raspberry Pi 5, ...) and on the current one, and compare. Receive only.

    UHD_IMAGES_DIR=~/uhd_images python3 tools/detect_web/host_bench.py --fpga IMG [--port RX1]
        [--freq 2477.5] [--stream] [--disk /path/on/the/capture/disk] [--json out.json]

Measures, with the radio connected (nothing transmitted):
  1. opening the device (image loaded into the FPGA's RAM if it differs)
  2. register reads and writes per second over USB (peek64 / poke32)
  3. one dwell of each DJI O4 form (1 s averaged): acquisition, profile
     readout, host analysis, and the sweep time it implies
  4. host CPU: analyse() on both profile sizes, Zadoff-Chu learning on a
     synthetic 60 ms burst train
  0, 5. --stream: UHD streaming at 15.36, 30.72 and 61.44 MSa/s with UHD's
     benchmark_rate (C++, if installed; run first, before this script opens
     the device) for drops and overruns, and through pyuhd at 15.36 MSa/s
     (what the ZC learning uses)
  6. --disk: sequential write speed where the captures would go
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UHD_LOG_CONSOLE_LEVEL", "warning")
import b210det  # noqa: E402
import zc       # noqa: E402

RES = {}


def say(key, value, text):
    RES[key] = value
    print(f"  {text}", flush=True)


def cpu_model():
    """'model name' (x86), else the board 'Model' line (Raspberry Pi)"""
    info = {}
    try:
        for ln in open("/proc/cpuinfo"):
            if ":" in ln:
                k, v = ln.split(":", 1)
                info.setdefault(k.strip().lower(), v.strip())
    except OSError:
        pass
    return info.get("model name") or info.get("hardware") or info.get("model") or platform.machine()


def bench_registers(r):
    print("2. Register access over USB", flush=True)
    n = 2000
    t = time.perf_counter()
    for _ in range(n):
        r.peek(98)
    dt = (time.perf_counter() - t) / n
    say("peek_ms", dt * 1e3, f"peek64: {1/dt:7.0f} /s ({dt*1e3:.3f} ms each)")
    t = time.perf_counter()
    for _ in range(n):
        r.poke(106, 0)
    dt = (time.perf_counter() - t) / n
    say("poke_ms", dt * 1e3, f"poke32: {1/dt:7.0f} /s ({dt*1e3:.3f} ms each)")


def bench_dwells(r, a):
    print("3. One dwell per DJI O4 form (1 s averaged each), and the sweep time it implies", flush=True)
    per_freq = 0.0
    profiles = {}
    for name in ("o4_vol", "o4_10"):
        p = b210det.PRESETS[name]
        r.setup(p, a.port, a.gain)
        frames = round(1.0 / p["frame_s"])
        t = time.perf_counter()
        res, prof = r.dwell(a.freq * 1e6, frames, -3.75)
        total = time.perf_counter() - t
        t = time.perf_counter()
        b210det.analyse(prof, dict(preset=p, frames=res["frames"], shift=res["shift"]))
        ana = time.perf_counter() - t
        n = prof.shape[0]
        profiles[name] = (prof, p, res)
        per_freq += total
        RES[f"{name}_total_s"] = total
        RES[f"{name}_read_s"] = res["read_s"]
        RES[f"{name}_analyse_s"] = ana
        say(f"{name}_entries_per_s", n / res["read_s"],
            f"{name:6s}: total {total:5.2f} s = acquisition {res['run_s']:.2f} s + readout {res['read_s']:.2f} s "
            f"({n} entries, {n/res['read_s']:.0f}/s) ; analysis {ana*1e3:.0f} ms ; detections {len(res['detections'])}")
    say("both_forms_per_freq_s", per_freq,
        f"both forms: {per_freq:.1f} s per frequency -> 42 frequencies (2.4 + 5.8 GHz) in {42*per_freq/60:.1f} min; "
        f"flight form only: {42*RES['o4_vol_total_s']/60:.1f} min")
    return profiles


def bench_cpu(profiles):
    print("4. Host CPU", flush=True)
    for name, (prof, p, res) in profiles.items():
        t = time.perf_counter()
        for _ in range(5):
            b210det.analyse(prof, dict(preset=p, frames=res["frames"], shift=res["shift"]))
        say(f"cpu_analyse_{name}_ms", (time.perf_counter() - t) / 5 * 1e3,
            f"analyse() {name}: {(time.perf_counter() - t) / 5 * 1e3:.0f} ms")
    # synthetic flight bursts: a Zadoff-Chu first symbol and data symbols every 5 ms, 60 ms, in noise
    fs, rng = 15.36e6, np.random.default_rng(1)
    n = np.arange(601)
    X = np.zeros(1024, complex)
    X[(n - 300) % 1024] = np.exp(-1j * np.pi * 25 * n * (n + 1) / 601)
    zsym = np.fft.ifft(X) * 32
    y = (rng.standard_normal(int(0.06 * fs)) + 1j * rng.standard_normal(int(0.06 * fs))) * 0.01
    for s in range(3000, y.size - 60000, int(5e-3 * fs)):
        sym = [np.r_[zsym[-72:], zsym] * 3]
        for _ in range(30):
            d = np.fft.ifft(np.where(np.abs(X) > 0, rng.choice([-1, 1], 1024) + 1j * rng.choice([-1, 1], 1024), 0)) * 32
            sym.append(np.r_[d[-72:], d])
        b = np.concatenate(sym) * 0.05
        y[s:s + b.size] += b
    t = time.perf_counter()
    z = zc.learn(y, fs)
    say("cpu_zc_learn_s", time.perf_counter() - t,
        f"Zadoff-Chu learning (60 ms, {z['bursts']} bursts): {time.perf_counter() - t:.2f} s")


def find_benchmark_rate():
    for c in ("/usr/libexec/uhd/examples/benchmark_rate", "/usr/lib/uhd/examples/benchmark_rate",
              "/usr/local/lib/uhd/examples/benchmark_rate", shutil.which("benchmark_rate") or ""):
        if c and os.access(c, os.X_OK):
            return c
    return None


def bench_stream_cpp(a):
    """UHD's benchmark_rate, before this script opens the device (one process at a time)"""
    print("0. Streaming with UHD's benchmark_rate (C++)", flush=True)
    bench = find_benchmark_rate()
    if bench:
        for rate, ch in ((15.36e6, "0"), (30.72e6, "0"), (61.44e6, "0")):
            args = f"type=b200,fpga={a.fpga},num_recv_frames=128,recv_frame_size=16360"
            cmd = [bench, "--args", args, "--rx_rate", str(rate), "--duration", "10", "--channels", ch,
                   "--rx_subdev", "A:A", "--priority", "high"]
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
                drop = re.search(r"Num dropped samples:\s+(\d+)", out)
                ovr = re.search(r"Num overruns detected:\s+(\d+)", out)
                say(f"bench_{rate/1e6:g}", (drop and int(drop.group(1)), ovr and int(ovr.group(1))),
                    f"benchmark_rate {rate/1e6:5.2f} MSa/s, 10 s: dropped {drop.group(1) if drop else '?'}, "
                    f"overruns {ovr.group(1) if ovr else '?'}")
            except Exception as e:                              # keep going
                say(f"bench_{rate/1e6:g}", None, f"benchmark_rate {rate/1e6:g} MSa/s failed: {e}")
    else:
        print("  benchmark_rate not found (UHD examples not installed): C++ streaming not measured", flush=True)


def bench_stream_py(r, a):
    print("5. Streaming through pyuhd", flush=True)
    # pyuhd at 15.36 MSa/s, as the ZC learning and capture() use it (3 s)
    r.setup(b210det.PRESETS["o4_vol"], a.port, a.gain)
    t = time.perf_counter()
    y = r.capture(3.0)
    dt = time.perf_counter() - t
    say("pyuhd_15.36_ok", y.size == int(3.0 * r.mcr),
        f"pyuhd 15.36 MSa/s, 3 s: {y.size} of {int(3.0 * r.mcr)} samples in {dt:.2f} s"
        + ("" if y.size == int(3.0 * r.mcr) else "  <- samples missing"))


def bench_disk(path):
    print("6. Disk", flush=True)
    f = os.path.join(path, "host_bench_write.tmp")
    block = np.random.default_rng(0).integers(0, 255, 64 << 20, np.uint8).tobytes()
    t = time.perf_counter()
    with open(f, "wb") as fh:
        for _ in range(8):                                  # 512 MB
            fh.write(block)
        fh.flush()
        os.fsync(fh.fileno())
    dt = time.perf_counter() - t
    os.remove(f)
    mb_s = 512 / dt
    say("disk_mb_s", mb_s, f"{path}: {mb_s:.0f} MB/s sequential write (a capture at 61.44 MSa/s needs 246 MB/s, "
                           f"30.72: 123, 15.36: 61)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fpga", required=True)
    ap.add_argument("--port", default="RX1", choices=list(b210det.PORTS))
    ap.add_argument("--gain", type=float, default=40)
    ap.add_argument("--freq", type=float, default=2477.5, help="MHz, a quiet frequency")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--disk", help="directory on the disk the captures would go to")
    ap.add_argument("--json")
    a = ap.parse_args()
    import uhd
    print(f"Host: {platform.node()}, {cpu_model()}, {os.cpu_count()} CPUs, {platform.machine()}, "
          f"Python {platform.python_version()}, numpy {np.__version__}, UHD {uhd.get_version_string()}", flush=True)
    RES["host"] = dict(node=platform.node(), cpu=cpu_model(), ncpu=os.cpu_count(), machine=platform.machine(),
                       python=platform.python_version(), numpy=np.__version__, uhd=uhd.get_version_string())
    if a.stream:
        bench_stream_cpp(a)
    print("1. Opening the device", flush=True)
    t = time.perf_counter()
    r = b210det.Radio(a.fpga)
    say("open_s", time.perf_counter() - t, f"{time.perf_counter() - t:.1f} s (serial {r.serial}, ZC correlator {r.has_zc})")
    try:
        bench_registers(r)
        profiles = bench_dwells(r, a)
        bench_cpu(profiles)
        if a.stream:
            bench_stream_py(r, a)
        if a.disk:
            bench_disk(a.disk)
    finally:
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(RES, fh, indent=1, default=str)
            print(f"results: {a.json}", flush=True)
    sys.stdout.flush()
    os._exit(0)                                            # pyuhd crashes in interpreter teardown


if __name__ == "__main__":
    main()

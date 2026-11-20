#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Field measurements without the web page (receive only, terminal output,
for a laptop on battery). Same driver as the page (b210det.py).

    field.py scan  --fpga IMG [--port RX1] [--gain 40] [--band 2.4]
        noise per channel of the band, drone off: floor (median over 0.5 s),
        mean power and the share of time with bursts 10 dB over the floor
    field.py watch --fpga IMG --freq MHZ [--dwells 10] [--delay S] [--label TEXT]
        repeated dwells on one frequency, one line per dwell ("sym": symbol
        peaks grouped into the detection; 1-2 near the threshold is noise,
        a real burst gives 5 or more)
    field.py attn  --fpga IMG --freq MHZ [--steps 0,10,20,30,39] [--dwells 4]
        attenuator steps: asks for the total attenuation in place (any value:
        3, 6, 10, 20 dB pads and several 6 dB ones add up), Enter takes the
        next suggested step, then measures it

Every dwell is appended to --log (JSON lines) with the label and the
attenuation, for the analysis afterwards. The image is loaded into the
FPGA's RAM only.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b210det  # noqa: E402

FS2 = 32768.0 ** 2


def db(x):
    return 10 * math.log10(max(x, 1e-3) / FS2)


def ppm_from_cfo(cfo_hz, lo_hz, near, spacing_hz=30e3):
    """relative clock error from the carrier offset of a burst centred on the
    LO: d = -cfo / LO, known modulo the subcarrier spacing / LO; the value
    nearest `near`. Only meaningful if the channel centre is the LO to a
    multiple of the spacing: true for the 30 kHz ground mode on the x.5 MHz
    raster, not for the 15 kHz flight mode (its centre sits off the raster)."""
    step = spacing_hz / lo_hz * 1e6
    d = -cfo_hz / lo_hz * 1e6
    return d + step * round((near - d) / step)


def scan(r, a, log):
    p = b210det.PRESETS[a.preset]
    r.setup(p, a.port, a.gain)
    freqs = b210det.band_centres(a.band, p["spacing_mhz"], p["occupied_mhz"])
    print(f"Bruit par canal, bande {a.band} GHz, entrée {a.port}, gain {r.gain:.0f} dB (drone éteint)")
    print("   MHz   plancher  moyenne  occupé  crête ADC  (dBFS ; occupé = temps à +10 dB du plancher)")
    rows = []
    for f in freqs:
        r.tune(f * 1e6)
        time.sleep(0.03)
        r.poke(112, 14)                              # pwrdet average over about 1 ms
        r.poke(96, 0x0C)
        r.poke(64, 1)
        time.sleep(0.005)
        v = []
        t_end = time.time() + 0.5
        while time.time() < t_end:
            v.append(r.peek(112) & b210det.U32)
            time.sleep(0.002)
        v = np.array(v, float)
        floor = float(np.median(v))
        busy = float(np.mean(v > 10 * floor))
        adc = (r.peek(65 + r.chan) >> 16) & 0xFFF
        row = dict(kind="scan", time=time.time(), freq=f * 1e6, port=a.port, gain=r.gain,
                   floor_dbfs=db(floor), mean_dbfs=db(float(v.mean())), busy=busy,
                   adc_peak_dbfs=20 * math.log10(max(adc, 1) / 2048))
        rows.append(row)
        log(row)
        print(f"{f:7.1f}   {row['floor_dbfs']:6.1f}   {row['mean_dbfs']:6.1f}   {100*busy:4.0f} %   {row['adc_peak_dbfs']:6.1f}",
              flush=True)
    q = min(rows, key=lambda x: (x["mean_dbfs"], x["busy"]))
    b = max(rows, key=lambda x: x["mean_dbfs"])
    print(f"Le plus calme : {q['freq']/1e6:.1f} MHz ; le plus chargé : {b['freq']/1e6:.1f} MHz")


def countdown(seconds):
    t_end = time.time() + seconds
    while True:
        left = t_end - time.time()
        if left <= 0:
            break
        print(f"\r  début dans {left:4.0f} s ", end="", flush=True)
        time.sleep(min(1.0, left))
    print("\r  mesure en cours          ", flush=True)


def measure(r, a, n, label, attn, log):
    """n dwells on a.freq; returns (detections, n)"""
    hits = 0
    for i in range(n):
        res, _ = r.dwell(a.freq * 1e6, a.frames, a.ppm, a.pfa)
        res.pop("plot", None)
        res.update(kind="dwell", label=label, attn_db=attn, preset=a.preset)
        log(res)
        v = [d for d in res["detections"] if d.get("role", "").startswith("video")] or res["detections"]
        d = v[0] if v else None
        warn = " ADC SATURÉ" if res["adc_peak_dbfs"] > -1 else ""
        t = time.strftime("%H:%M:%S", time.localtime(res["time"]))
        if d:
            hits += 1
            p = b210det.PRESETS[a.preset]
            ppm = (f"ppm estimé {ppm_from_cfo(d['cfo_hz'], a.freq * 1e6, a.ppm):+.2f}"
                   if abs(p["rate"] / p["n"] - 30e3) < 1 else "")
            ground = abs(p["rate"] / p["n"] - 30e3) < 1
            # SNR from the profile only in the ground mode (short bursts leave
            # noise-only positions); in flight compare the mean power with the floor
            snr = ("SNR   -   " if d["snr_db"] is None else f"SNR {d['snr_db']:5.1f} dB") if ground else ""
            print(f"  {t}  DÉTECTÉ  {d['over']:6.1f} x seuil  {d['comb']:2d} sym  {snr}  rho {d['rho']:.3f}  "
                  f"{d.get('role', '') or '':13s} {ppm}  puissance moy {res['mean_dbfs']:6.1f} "
                  f"ADC {res['adc_peak_dbfs']:5.1f}{warn}", flush=True)
        else:
            print(f"  {t}  rien     seuil {res['threshold']:.4f}  puissance moy {res['mean_dbfs']:6.1f} dBFS  "
                  f"ADC {res['adc_peak_dbfs']:5.1f}{warn}", flush=True)
    return hits, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "watch", "attn"])
    ap.add_argument("--fpga", required=True)
    ap.add_argument("--port", default="RX1", choices=list(b210det.PORTS))
    ap.add_argument("--gain", type=float, default=40)
    ap.add_argument("--band", default="2.4", choices=list(b210det.BANDS_MHZ))
    ap.add_argument("--freq", type=float, help="video channel centre, MHz")
    ap.add_argument("--preset", default="o4_vol", choices=list(b210det.PRESETS),
                    help="o4_vol: DJI O4 in flight (default); o4_10: on the ground")
    ap.add_argument("--seconds", type=float, default=1.0, help="folded per dwell (frames = seconds / frame)")
    ap.add_argument("--ppm", type=float, default=-3.75)
    ap.add_argument("--pfa", type=float, default=1e-6)
    ap.add_argument("--dwells", type=int, default=10)
    ap.add_argument("--delay", type=float, default=0, help="seconds before the first dwell")
    ap.add_argument("--steps", default="0,10,20,30,39", help="suggested attenuation steps, dB (any total can be typed)")
    ap.add_argument("--label", default="")
    ap.add_argument("--log", default="/media/ubuntu/capture/field_log.jsonl")
    a = ap.parse_args()
    if a.cmd != "scan" and a.freq is None:
        ap.error("--freq is needed")
    a.frames = max(1, round(a.seconds / b210det.PRESETS[a.preset]["frame_s"]))

    def log(row):
        with open(a.log, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    r = b210det.Radio(a.fpga)
    try:
        if a.cmd == "scan":
            scan(r, a, log)
        else:
            r.setup(b210det.PRESETS[a.preset], a.port, a.gain)
            print(f"{a.freq:.1f} MHz, {b210det.PRESETS[a.preset]['label']}, entrée {a.port}, gain {r.gain:.0f} dB, "
                  f"{a.frames} trames ({a.seconds:g} s), {a.ppm} ppm", flush=True)
            if a.delay:
                countdown(a.delay)
            if a.cmd == "watch":
                h, n = measure(r, a, a.dwells, a.label, None, log)
                print(f"{h} détection(s) sur {n} paliers", flush=True)
            else:
                summary = []
                sugg = [float(x) for x in a.steps.split(",") if x.strip()]
                while True:
                    hint = f" [Entrée = {sugg[len(summary)]:g}]" if len(summary) < len(sugg) else ""
                    try:
                        ans = input(f"\a\nAtténuation TOTALE devant le B210, en dB{hint} (q = fin) : ").strip()
                    except EOFError:
                        ans = "q"
                    if ans.lower().startswith("q"):
                        break
                    if not ans and hint:
                        s = sugg[len(summary)]
                    else:
                        try:
                            s = float(ans.replace(",", "."))
                        except ValueError:
                            print("  nombre attendu, par exemple 26 (= 20 + 6)")
                            continue
                    h, n = measure(r, a, a.dwells, a.label, s, log)
                    summary.append((s, h, n))
                    print(f"  -> {s:g} dB : {h}/{n} détections", flush=True)
                print("\nRésumé : " + ", ".join(f"{s:g} dB {h}/{n}" for s, h, n in summary), flush=True)
    except KeyboardInterrupt:
        print("\ninterrompu", flush=True)
    sys.stdout.flush()
    os._exit(0)                     # pyuhd crashes in interpreter teardown


if __name__ == "__main__":
    main()

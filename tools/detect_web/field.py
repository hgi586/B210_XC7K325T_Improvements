#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Field measurements without the web page (receive only, terminal output,
for a laptop on battery). Same driver as the page (b210det.py).

    field.py scan  --fpga IMG [--port RX1] [--gain 40] [--band 2.4]
        noise per channel of the band, drone off: floor (median over 0.5 s),
        mean power and the share of time with bursts 10 dB over the floor
    field.py watch --fpga IMG --freq MHZ [--dwells 10] [--delay S] [--label TEXT]
        repeated dwells on one frequency, one line per dwell and per form ([vol]
        15 kHz in flight, [sol] 30 kHz on the ground: --preset o4_both). A
        detection must pass two thresholds, one for the whole frame and one
        from its neighbours (local CFAR). "douteux" (under 1.25 times them, or
        does not survive without its strongest symbol) is not counted. The verdict at the end also asks the same
        carrier offset (within 500 Hz) in at least half of the dwells, 2 or
        more: one transmitter repeats it, interference does not
    field.py sweep --fpga IMG [--band 2.4] [--preset o4_vol]
        one pass over the band, one dwell per frequency and form
    field.py zc    --fpga IMG --freq MHZ
        drone flying: which of the 30 Zadoff-Chu groups its bursts use (60 ms of
        streamed samples). Also saves the symbol as received (--zc-file), for a
        drone of no known group (--zc-group appris)
    field.py distance --fpga IMG --freq MHZ [--ab]
        live: is the flying drone still received while it goes away? One line
        per cycle until a key: b (low battery), x (controller disconnected) or
        q ends it; D and H of the controller's screen + Enter note the
        position: 120 h30, 120 (D only), h30 (H only) (distance.py)
    field.py attn  --fpga IMG --freq MHZ [--steps 0,10,20,30,39] [--dwells 4]
        attenuator steps: asks for the total attenuation in place (any value:
        3, 6, 10, 20 dB pads and several 6 dB ones add up), Enter takes the
        next suggested step, then measures it

Every dwell is appended to --log (JSON lines) with the label and the
attenuation, for the analysis afterwards. The image is loaded into the
FPGA's RAM only. The [vol] lines end with the event count of the FPGA's
Zadoff-Chu correlator, programmed with the generated first symbol of group
--zc-group (29: Mini 5).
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
    p = b210det.PRESETS[b210det.members(a.preset)[0]]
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


TAGS = {"o4_vol": "vol", "o4_10": "sol"}


def same_cfo(dwells, spacing_hz, tol=500.0):
    """dwells: one list of carrier offsets (Hz, modulo the spacing) per dwell;
    returns (most dwells sharing one offset within tol, that offset)"""
    best = (0, 0.0)
    for c in {x for d in dwells for x in d}:
        k = sum(any(abs((x - c + spacing_hz / 2) % spacing_hz - spacing_hz / 2) < tol for x in d) for d in dwells)
        best = max(best, (k, c))
    return best


def confirmed(k, n):
    return k >= max(2, math.ceil(n / 2))


def measure(r, a, n, label, attn, log):
    """n dwells on a.freq, each with every numerology of a.preset (in flight
    and on the ground for o4_both) and, with --ab, the normalizer off and on
    (order swapped every dwell); returns ({(preset, norm): detections}, n)"""
    names = b210det.members(a.preset)
    norms = (False, True) if a.ab else (a.norm,)
    hits = {(name, nm): [] for name in names for nm in norms}     # per dwell: CFOs of the solid detections
    for i in range(n):
        for name, norm in [(name, nm) for name in names for nm in (norms if i % 2 == 0 else norms[::-1])]:
            p = b210det.PRESETS[name]
            if len(names) * len(norms) > 1:
                r.setup(p, a.port, a.gain, norm)
            frames = max(1, round(a.seconds / p["frame_s"]))
            res, _ = r.dwell(a.freq * 1e6, frames, a.ppm, a.pfa)
            z = res.get("zc")
            zc_txt = (f"  ZC {z['count']:5d} évén. max {z['max_level']:.2f}" + (" (file pleine)" if z["overflow"] else "")
                      if z else "")
            res.pop("plot", None)
            res.update(kind="dwell", label=label, attn_db=attn, preset=name)
            log(res)
            v = [d for d in res["detections"] if d.get("role", "").startswith("video")] or res["detections"]
            v.sort(key=lambda q: (not q["solid"], -q["over"]))
            d = v[0] if v else None
            warn = " ADC SATURÉ" if res["adc_peak_dbfs"] > -1 else ""
            t = time.strftime("%H:%M:%S", time.localtime(res["time"]))
            tag = f"[{TAGS.get(name, name)}" + (" norm ]" if norm else " brut ]" if a.ab else "]")
            if d:
                if d["solid"]:
                    hits[name, norm].append([q["cfo_hz"] for q in res["detections"] if q["solid"]])
                ground = abs(p["rate"] / p["n"] - 30e3) < 1
                # SNR and clock error from the profile only in the ground mode
                # (short bursts leave noise-only positions, centre on the raster);
                # in flight compare the mean power with the floor
                ppm = f"ppm estimé {ppm_from_cfo(d['cfo_hz'], a.freq * 1e6, a.ppm):+.2f}" if ground else ""
                snr = ("SNR   -   " if d["snr_db"] is None else f"SNR {d['snr_db']:5.1f} dB") if ground else ""
                print(f"  {t} {tag:5s} {'DÉTECTÉ ' if d['solid'] else 'douteux '} {d['over']:6.1f} x seuil  {snr}  rho {d['rho']:.3f}  "
                      f"{d.get('role', '') or '':13s} {ppm}  puissance moy {res['mean_dbfs']:6.1f} "
                      f"ADC {res['adc_peak_dbfs']:5.1f}{zc_txt}{warn}", flush=True)
            else:
                print(f"  {t} {tag:5s} rien     seuil {res['threshold']:.4f}  puissance moy {res['mean_dbfs']:6.1f} dBFS  "
                      f"ADC {res['adc_peak_dbfs']:5.1f}{zc_txt}{warn}", flush=True)
    return hits, n


def learn_zc(r, a, log):
    """drone flying on a.freq: find its Zadoff-Chu group, save the symbol as received"""
    if not getattr(r, "has_zc", False):
        print("Cette image FPGA n'a pas de corrélateur ZC.", flush=True)
        return
    r.setup(b210det.PRESETS["o4_vol"], a.port, a.gain)
    ids = r.zc_identify(a.freq * 1e6, a.ppm)
    known = ids[0][0] > 0.4 and ids[0][0] > 1.5 * ids[1][0]
    print("Groupe du ZC : " + (f"{ids[0][1]} (corrélation {ids[0][0]:.2f}, suivant {ids[1][0]:.2f})" if known else
                               f"aucun reconnu (meilleur : {ids[0][1]}, {ids[0][0]:.2f} ; suivant {ids[1][0]:.2f})"), flush=True)
    log(dict(kind="zc_group", time=time.time(), freq=a.freq * 1e6, port=a.port, gain=r.gain,
             group=ids[0][1] if known else None, levels=ids[:5]))
    try:
        z = r.zc_learn(a.freq * 1e6)
    except ValueError as e:
        print(f"Apprentissage impossible : {e}", flush=True)
        return
    np.savez(a.zc_file, template=z["template"], freq=z["freq"], rate=z["rate"], time=z["time"],
             groups=np.array(z["groups"]), coherence=z["coherence"])
    print(f"ZC appris à {a.freq:.1f} MHz : {z['bursts']} salves, {z['zc_bursts']} avec un ZC, séquences {z['groups']} "
          f"(gardée : {z['chosen']}), cohérence {z['coherence']:.2f} -> {a.zc_file}", flush=True)
    # check: the correlator on 1 s with the learned template, then the generated one
    r.zc_program(a.freq * 1e6)
    time.sleep(1.0)
    q = r.zc_read(0)
    log(dict(kind="zc_learn", time=z["time"], freq=z["freq"], port=a.port, gain=r.gain, groups=z["groups"],
             chosen=z["chosen"], bursts=z["bursts"], zc_bursts=z["zc_bursts"], coherence=z["coherence"],
             check_count=q["count"], check_max=q["max_level"]))
    print(f"Vérification : {q['count']} événements ZC en 1 s avec le symbole appris, max {q['max_level']:.2f} (1 = parfait)", flush=True)
    if known:
        r.zc_generate(ids[0][1])
        r.zc_program(a.freq * 1e6, ppm=a.ppm)
        time.sleep(1.0)
        q = r.zc_read(0)
        print(f"               {q['count']} avec le symbole généré du groupe {ids[0][1]}, max {q['max_level']:.2f}", flush=True)


def zc_group(text):
    """--zc-group: 0..29, "non" (None) or "appris" """
    if text in ("non", "appris"):
        return text
    g = int(text)
    if not 0 <= g <= 29:
        raise argparse.ArgumentTypeError("0 to 29, non or appris")
    return g


def load_zc(r, a):
    """template of the correlator (programmed at each dwell): generated from
    --zc-group, or the saved one (appris)"""
    if not getattr(r, "has_zc", False):
        return
    if a.zc_group != "appris":
        r.zc_generate(None if a.zc_group == "non" else a.zc_group)
    elif not os.path.exists(a.zc_file):
        r.zc_generate(None)
        print(f"Pas de ZC appris ({a.zc_file}) : corrélateur arrêté", flush=True)
    else:
        z = np.load(a.zc_file)
        r.zc = dict(template=z["template"], freq=float(z["freq"]), rate=float(z["rate"]), group=None)
        r.zc_loaded = None
        print(f"ZC chargé ({a.zc_file}, appris à {float(z['freq'])/1e6:.1f} MHz)", flush=True)


def hits_text(hits, n):
    out = []
    for (name, norm), h in hits.items():
        p = b210det.PRESETS[name]
        k, c = same_cfo(h, p["rate"] / p["n"])
        tag = TAGS.get(name, name) + (" normalisé" if norm else " brut" if len({m for _, m in hits}) > 1 else "")
        out.append(f"{tag} {len(h)}/{n}"
                   + (f" (même écart de fréquence dans {k}/{n} : {c/1e3:+.1f} kHz -> "
                      + ("CONFIRMÉ)" if confirmed(k, n) else "non confirmé)") if h else ""))
    return ", ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "watch", "attn", "zc", "sweep", "distance"])
    ap.add_argument("--fpga")
    ap.add_argument("--fake", action="store_true", help="no radio: synthetic results (fake_radio.py)")
    ap.add_argument("--port", default="RX1", choices=list(b210det.PORTS))
    ap.add_argument("--gain", type=float, default=40)
    ap.add_argument("--band", default="2.4", choices=list(b210det.BANDS_MHZ))
    ap.add_argument("--freq", type=float, help="video channel centre, MHz")
    ap.add_argument("--preset", default="o4_both", choices=list(b210det.COMBOS) + list(b210det.PRESETS),
                    help="o4_both: both DJI O4 forms in turn (default); o4_vol: in flight (15 kHz); o4_10: on the ground (30 kHz)")
    ap.add_argument("--seconds", type=float, default=1.0, help="averaged per dwell and per form (frames = seconds / frame)")
    ap.add_argument("--ppm", type=float, default=-3.75)
    ap.add_argument("--pfa", type=float, default=1e-6)
    ap.add_argument("--norm", action="store_true", help="block normalizer of the FPGA (detect_monitor v1.1) in front of the average")
    ap.add_argument("--ab", action="store_true", help="every dwell twice, normalizer off and on (order swapped every dwell)")
    ap.add_argument("--dwells", type=int, default=10)
    ap.add_argument("--delay", type=float, default=0, help="seconds before the first dwell")
    ap.add_argument("--steps", default="0,10,20,30,39", help="suggested attenuation steps, dB (any total can be typed)")
    ap.add_argument("--label", default="")
    ap.add_argument("--log", default="/media/ubuntu/capture/field_log.jsonl")
    ap.add_argument("--zc-group", type=zc_group, default=29,
                    help="Zadoff-Chu group of the correlator (0..29; 29: Mini 5), non: correlator off, appris: the symbol saved by zc")
    ap.add_argument("--zc-file", help="learned Zadoff-Chu (default: zc_template.npz next to --log)")
    a = ap.parse_args()
    if a.cmd not in ("scan", "sweep") and a.freq is None:
        ap.error("--freq is needed")
    if not a.fake and not a.fpga:
        ap.error("--fpga is needed (or --fake)")
    if a.fake:
        import fake_radio
        b210det.Radio = fake_radio.FakeRadio
    if not a.zc_file:
        a.zc_file = os.path.join(os.path.dirname(os.path.abspath(a.log)), "zc_template.npz")

    def log(row):
        with open(a.log, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    r = b210det.Radio(a.fpga or "fake.bin")
    if (a.ab or a.norm) and not r.norm_w:
        print("Cette image FPGA n'a pas de normaliseur (--norm, --ab).", flush=True)
        os._exit(1)
    try:
        if a.cmd == "zc":
            learn_zc(r, a, log)
        elif a.cmd == "scan":
            scan(r, a, log)
        else:
            r.setup(b210det.PRESETS[b210det.members(a.preset)[0]], a.port, a.gain, a.norm)
            load_zc(r, a)
            if a.cmd == "sweep":
                p = b210det.PRESETS[b210det.members(a.preset)[0]]
                found = []
                for f in b210det.band_centres(a.band, p["spacing_mhz"], p["occupied_mhz"]):
                    a.freq = f
                    print(f"{f:.1f} MHz", flush=True)
                    h, _ = measure(r, a, 1, a.label or "balayage", None, log)
                    found += [f"{f:.1f} ({TAGS.get(k, k)}{' normalisé' if nm else ''})" for (k, nm), v in h.items() if v]
                print("Balayage terminé. Détections solides : " + (", ".join(found) or "aucune"), flush=True)
                sys.stdout.flush()
                os._exit(0)
            if a.cmd == "distance":
                a.preset = "o4_vol"
            label = b210det.COMBOS[a.preset]["label"] if a.preset in b210det.COMBOS else b210det.PRESETS[a.preset]["label"]
            print(f"{a.freq:.1f} MHz, {label}, entrée {a.port}, gain {r.gain:.0f} dB, "
                  f"durée d'intégration {a.seconds:g} s par mode, {a.ppm} ppm{', avec et sans normalisation par bloc' if a.ab else ', normalisation par bloc' if a.norm else ''}", flush=True)
            if a.delay:
                countdown(a.delay)
            if a.cmd == "distance":
                import distance
                distance.follow(r, a, log, b210det)
            elif a.cmd == "watch":
                h, n = measure(r, a, a.dwells, a.label, None, log)
                print(f"Détections : {hits_text(h, n)} mesures d'une seconde" if a.seconds == 1 else
                      f"Détections : {hits_text(h, n)} mesures de {a.seconds:g} s", flush=True)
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
                    print(f"  -> {s:g} dB : {hits_text(h, n)}", flush=True)
                print("\nRésumé : " + " ; ".join(f"{s:g} dB {hits_text(h, n)}" for s, h, n in summary), flush=True)
    except KeyboardInterrupt:
        print("\ninterrompu", flush=True)
    sys.stdout.flush()
    os._exit(0)                     # pyuhd crashes in interpreter teardown


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: GPL-3.0-or-later
"""field.py distance: follow one flying drone while it goes away, live.

The controller stays next to the receiver and also sends 15 kHz bursts (hopping
on the raster), so a solid detection alone does not say that the drone is still
received. Two marks of the drone, in this order:
* the Zadoff-Chu events: only its video uses that symbol (proof);
* its carrier offset, learned with the events while it is near (probable: the
  controller's clock follows the drone's, and one of its channels in three, those
  a multiple of 3 MHz away, has the same offset modulo 15 kHz).
"""
import os
import select
import statistics
import sys
import threading
import time

ZC_DRONE = 20                               # events in a 1 s run: noise gives about one a minute
ZC_REF = 200                                # enough to take the carrier offset as the drone's
CFO_TOL = 500.0                             # Hz


def circ(d, m):
    """difference d modulo m, in -m/2..m/2"""
    return (d + m / 2) % m - m / 2


MOD = 15e3                                  # offsets of both forms compared modulo 15 kHz


class Tracker:
    """status of each measurement: 'drone' (solid + events), 'zc' (events
    only), 'probable' (solid, offset of the drone), 'autre' (solid, another
    offset), 'indetermine' (solid, offset of the drone not known yet), 'rien'"""

    def __init__(self):
        self.refs = []                      # last offsets of the drone
        self.other = []                     # offsets seen with events but off the reference

    def ref(self):
        if not self.refs:
            return None
        c = self.refs[-1]                   # circular median, around the last one
        return c + statistics.median(circ(x - c, MOD) for x in self.refs)

    def classify(self, dets, zc):
        """(status, detection or None)"""
        solid = sorted((d for d in dets if d["solid"]), key=lambda d: -d["over"])
        n = zc["count"] if zc else 0
        ref = self.ref()
        mine = [d for d in solid if ref is not None and abs(circ(d["cfo_hz"] - ref, MOD)) < CFO_TOL]
        if solid and n >= ZC_REF:
            d = mine[0] if mine else solid[0]
            if ref is None or mine:
                self.refs = (self.refs + [d["cfo_hz"]])[-9:]
                self.other = []
            else:                           # wrong first reference: three in a row replace it
                self.other.append(d["cfo_hz"])
                if len(self.other) >= 3 and max(abs(circ(x - d["cfo_hz"], MOD)) for x in self.other[-3:]) < CFO_TOL:
                    self.refs, self.other = self.other[-3:], []
            return "drone", d
        if solid and n >= ZC_DRONE:
            return "drone", (mine or solid)[0]
        if n >= ZC_DRONE:
            return "zc", None
        if mine:
            return "probable", mine[0]
        if solid:
            return ("indetermine" if ref is None else "autre"), solid[0]
        return "rien", None


SEEN = ("drone", "zc", "probable")


class Keys:
    """single keys without Enter from the terminal (lines if stdin is a pipe):
    digits then Enter = distance in metres, b / d / q = end"""
    END = {"b": "batterie faible", "d": "déconnexion de la RC 2", "q": "fin demandée"}

    def __init__(self, stop, on_distance):
        self.stop, self.on_distance = stop, on_distance
        self.reason = None
        self.typed = ""
        self.saved = None
        if sys.stdin.isatty():
            import termios
            import tty
            self.saved = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        fd = sys.stdin.fileno()
        while not self.stop.is_set():
            if not select.select([fd], [], [], 0.2)[0]:
                continue
            data = os.read(fd, 64)
            if not data:
                return                      # end of a pipe: keep measuring
            for c in data.decode("ascii", "ignore").lower():
                self.key(c)

    def key(self, c):
        if c in self.END and not self.stop.is_set():
            self.reason = self.END[c]
            self.stop.set()
        elif c.isdigit():
            self.typed = (self.typed + c)[-5:]
            self.echo()
        elif c in "\x7f\b":
            self.typed = self.typed[:-1]
            self.echo()
        elif c in "\r\n":
            if self.typed:
                self.on_distance(int(self.typed))
            self.typed = ""

    def echo(self):
        print(f"\r  distance : {self.typed} m (Entrée pour valider)   ", end="", flush=True)

    def close(self):
        if self.saved is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.saved)
            self.saved = None


def summary(rows):
    """lines of text: one per distance entered, in order (None: before the first)"""
    out, order = [], []
    for r in rows:
        if r["seg"] not in order:
            order.append(r["seg"])
    for s in order:
        q = [r for r in rows if r["seg"] == s]
        m = q[0]["distance_m"]
        txt = []
        for nm, tag in ((False, "brut"), (True, "normalisé")):
            v = [r for r in q if r["norm"] == nm and r["preset"] == "o4_vol"]
            if v:
                o = [r["over"] for r in v if r["status"] in SEEN and r["over"]]
                pb = sum(r["status"] == "probable" for r in v)
                txt.append(f"{tag} {sum(r['status'] in SEEN for r in v)}/{len(v)}" + (f" dont {pb} probables" if pb else "")
                           + (f" (médiane {statistics.median(o):.1f} x)" if o else ""))
        g = [r for r in q if r["preset"] == "o4_10"]
        if any(r["status"] in SEEN for r in g):
            txt.append(f"forme sol {sum(r['status'] in SEEN for r in g)}/{len(g)}")
        p = [r["mean_dbfs"] for r in q if not r["norm"] and r["preset"] == "o4_vol"]
        out.append(f"  {'?' if m is None else m:>6} m : {', '.join(txt)}" + (f", puissance {statistics.median(p):.1f} dBFS" if p else ""))
    return out


COLOR = {"drone": "1;32", "zc": "1;32", "probable": "32", "autre": "33", "indetermine": "33", "rien": "1;31"}
WORD = {"drone": "DRONE", "zc": "DRONE (ZC seul)", "probable": "drone probable", "autre": "AUTRE (RC 2 ?)", "indetermine": "signal non identifié", "rien": "RIEN"}


def follow(r, a, log, b210det):
    """measure until a key ends it: flight form, normalizer off then on (--ab) or
    as --norm says; the ground form too while the flight form is lost"""
    stop = threading.Event()
    tr = Tracker()
    rows, seg = [], dict(n=0, m=None)
    tty_out = sys.stdout.isatty()
    paint = (lambda s, c: f"\033[{c}m{s}\033[0m") if tty_out else (lambda s, c: s)

    def mark(m):
        seg["n"] += 1
        seg["m"] = m
        log(dict(kind="distance", time=time.time(), distance_m=m))
        print(f"\r  ---- distance {m} m ----                            ", flush=True)

    def one(name, norm):
        p = b210det.PRESETS[name]
        r.setup(p, a.port, a.gain, norm)
        at = dict(seg)                      # distance at the start of the measurement
        out = r.dwell(a.freq * 1e6, max(1, round(a.seconds / p["frame_s"])), a.ppm, a.pfa, stop_event=stop)
        if out is None:
            return None
        res = out[0]
        res.pop("plot", None)
        st, d = tr.classify(res["detections"], res.get("zc"))
        res.update(kind="dwell", label="distance", attn_db=None, preset=name, distance_m=at["m"], status=st)
        log(res)
        row = dict(seg=at["n"], distance_m=at["m"], norm=norm, preset=name, status=st, over=d["over"] if d else None,
                   mean_dbfs=res["mean_dbfs"], zc=(res.get("zc") or {}).get("count"), time=res["time"],
                   adc=res["adc_peak_dbfs"])
        rows.append(row)
        return row

    print("Touches (sans Entrée) : b = batterie faible, d = déconnexion de la RC 2, q = fin. "
          "Distance : chiffres puis Entrée.\n"
          "DRONE = événements ZC du drone ; « drone probable » = son écart de fréquence seul ; AUTRE = un autre émetteur "
          "(la RC 2 saute aussi en 15 kHz).\n"
          "Bip à chaque changement vu / perdu.", flush=True)
    keys = Keys(stop, mark)
    norms = (False, True) if a.ab else (a.norm,)
    seen, seen_before, last_seen, misses, k = None, False, None, 0, 0
    try:
        while not stop.is_set():
            cyc = [one("o4_vol", nm) for nm in (norms if k % 2 == 0 else norms[::-1])]
            if None in cyc:
                break
            ok = any(c["status"] in SEEN for c in cyc)
            extra = ""
            misses = 0 if ok else misses + 1
            if misses >= 2 and seen_before and misses % 3 == 2:
                g = one("o4_10", False)     # lost: has the link gone to the ground form?
                if g is None:
                    break
                extra = f"  forme sol : {WORD[g['status']]}" + (f" {g['over']:.1f} x" if g["over"] else "")
            t = max(c["time"] for c in cyc)
            if ok:
                last_seen, seen_before = t, True
            best = min((c["status"] for c in cyc), key=("drone", "zc", "probable", "autre", "indetermine", "rien").index)
            bell = "\a" if seen is not None and ok != seen else ""
            seen = ok
            parts = [f"{'norm' if c['norm'] else 'brut'} {c['over']:5.1f} x" if c["over"] else f"{'norm' if c['norm'] else 'brut'}   -    "
                     for c in sorted(cyc, key=lambda c: c["norm"])]
            zc = max((c["zc"] or 0) for c in cyc)
            lost = "" if ok else f"  non vu depuis {t - last_seen:.0f} s" if last_seen else "  pas encore vu"
            dist = f"{seg['m']} m" if seg["m"] is not None else "  ?"
            warn = "  ADC SATURÉ" if max(c["adc"] for c in cyc) > -1 else ""
            print(f"\r{bell}  {time.strftime('%H:%M:%S', time.localtime(t))} {dist:>7}  {paint(f'{WORD[best]:16s}', COLOR[best])} "
                  f"{'  '.join(parts)}  ZC {zc:5d}  puissance {statistics.mean(c['mean_dbfs'] for c in cyc):6.1f} dBFS{lost}{extra}{warn}", flush=True)
            k += 1
    except KeyboardInterrupt:
        keys.reason = keys.reason or "Ctrl-C"
    finally:
        stop.set()
        keys.close()
    reason = keys.reason or "interrompu"
    vu = [x for x in rows if x["status"] in SEEN]
    log(dict(kind="distance_fin", time=time.time(), raison=reason, distance_m=seg["m"], mesures=len(rows),
             derniere_detection=vu[-1]["time"] if vu else None, distance_derniere_detection_m=vu[-1]["distance_m"] if vu else None))
    print(f"\n\aFIN : {reason}" + (f", dernière distance notée {seg['m']} m" if seg["m"] is not None else ""), flush=True)
    if vu:
        x = vu[-1]
        print(f"Dernière détection du drone : {time.strftime('%H:%M:%S', time.localtime(x['time']))}, distance notée "
              f"{'?' if x['distance_m'] is None else x['distance_m']} m", flush=True)
    else:
        print("Le drone n'a jamais été identifié.", flush=True)
    print("Mesures où le drone est vu, par distance notée :\n" + "\n".join(summary(rows)), flush=True)
    return reason

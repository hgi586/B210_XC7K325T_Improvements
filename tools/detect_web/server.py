#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Web interface for the K7 B210 signal detectors (receive only).

    tools/detect_web/server.py --fpga IMG [--port 8080] [--host 127.0.0.1] [--log FILE]

then open http://127.0.0.1:8080/. The image is loaded into the FPGA's RAM
only (fpga= device argument), never flashed. Set UHD_IMAGES_DIR so UHD finds
the clone's FX3 firmware.

The page sets the numerology (DJI O4 by default), the frequencies, the input
port, the gain and the number of folded frames, starts and stops the sweep or
a dwell on one frequency, and shows what each dwell found. API (JSON):
  GET  /api/state            settings, progress, latest results and detections
  GET  /api/presets          numerologies, ports, bands
  POST /api/config {..}      change settings (applied from the next dwell)
  POST /api/start  {"mode": "sweep"} or {"mode": "dwell", "freq": Hz}, optional "delay": s
  POST /api/zc_learn {"freq": Hz}  learn the drone's Zadoff-Chu (flying), for the correlator
  POST /api/stop, POST /api/clear
"""
import argparse
import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b210det  # noqa: E402

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}


def clean(o):
    """JSON without NaN / inf, numpy scalars as Python ones"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


class Handler(BaseHTTPRequestHandler):
    scanner = None

    def log_message(self, fmt, *args):     # quiet: the page polls every second
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(clean(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            return self._send(200, self.scanner.state())
        if path == "/api/presets":
            return self._send(200, dict(presets=b210det.PRESETS, combos=b210det.COMBOS, ports=list(b210det.PORTS),
                                        bands=b210det.BANDS_MHZ))
        if path == "/":
            path = "/index.html"
        name = os.path.normpath(path.lstrip("/"))
        full = os.path.join(STATIC, name)
        if name.startswith("..") or not os.path.isfile(full):
            return self._send(404, {"error": "not found"})
        with open(full, "rb") as fh:
            self._send(200, fh.read(), TYPES.get(os.path.splitext(full)[1], "application/octet-stream"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if self.path == "/api/config":
                self.scanner.set_config(body)
            elif self.path == "/api/start":
                self.scanner.start(body.get("mode", "sweep"), body.get("freq"), body.get("delay", 0))
            elif self.path == "/api/stop":
                self.scanner.stop()
            elif self.path == "/api/zc_learn":
                return self._send(200, self.scanner.zc_learn(body["freq"]))
            elif self.path == "/api/clear":
                self.scanner.clear()
            else:
                return self._send(404, {"error": "not found"})
        except (ValueError, KeyError, TypeError) as e:
            return self._send(400, {"error": str(e)})
        self._send(200, {"ok": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fpga", help="detector image (.bin), loaded into RAM only")
    ap.add_argument("--fake", action="store_true", help="no radio: synthetic results (fake_radio.py), to test the page")
    ap.add_argument("--args", default="", help="extra UHD device arguments (serial=...)")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: the whole network)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--log", help="append every dwell's result to this JSON-lines file")
    ap.add_argument("--loop-tx", type=float, metavar="MHZ",
                    help="test only, TRANSMITS: also send synthetic DJI O4 bursts at this frequency on TRX2 "
                         "(RF loop TRX2 -> attenuator -> RX port needed; 15.36 MSa/s presets only; 0 ppm)")
    ap.add_argument("--loop-tx-gain", type=float, default=30.0)
    a = ap.parse_args()
    if not a.fake and not a.fpga:
        ap.error("--fpga is needed (or --fake)")
    if a.fake:
        import fake_radio
        b210det.Radio = fake_radio.FakeRadio
    elif not os.environ.get("UHD_IMAGES_DIR"):
        print("warning: UHD_IMAGES_DIR is not set (the clone needs its own FX3 firmware)", file=sys.stderr)
    radio = b210det.Radio(a.fpga or "fake.bin", a.args)
    Handler.scanner = b210det.Scanner(radio, a.log)
    if a.loop_tx:
        import loop_selftest
        cfg = Handler.scanner.cfg
        radio.setup(b210det.PRESETS[b210det.members(cfg["preset"])[0]], cfg["port"], cfg["gain"])   # RX streamer first
        loop_selftest.start_tx(radio, a.loop_tx * 1e6, a.loop_tx_gain)
        print(f"loop test: transmitting bursts on TRX2 at {a.loop_tx} MHz, TX gain {a.loop_tx_gain} dB", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"detector ready ({radio.serial}, {os.path.basename(radio.fpga)}): http://{a.host}:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    Handler.scanner.stop()
    # pyuhd crashes in interpreter teardown (double free); leave directly
    os._exit(0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: GPL-3.0-or-later
"""CyberEther Python block: the synchronous average of the cyclic-prefix
correlation, computed on recorded samples the way the FPGA core does it
(docs/o4-report, section 5.1), to show the peaks building up.

Input 0: CF32 samples of a DJI O4 flight recording at 30.72 MSa/s, centred on
the video channel (File Reader -> Cast -> Throttle).
Output 0: the averaged profile, rho over its threshold, in dB, scaled 0..1
(0.5, the middle of the plot, is the threshold).
Output 1: the same for the last single 0.5 ms period alone.
Output 2: the samples with the added noise (first SPEC samples), for a
Spectrum Analyzer.

This is the computation of the FPGA core and of the host chain
(tools/detect_web/b210det.py) redone in NumPy on a recording, not the FPGA.
"""
import numpy as np

# ---- settings (edit, then Ctrl+Enter in the block) -------------------------
NOISE_DB = 20.0        # white noise added, dB over the recording's mean power
RESET_PERIODS = 2000   # restart the average after this many periods (2000 = 1 s)
PPM = -3.75            # clock error of the drone (Mini 5)
PFA = 1e-6             # false-alarm probability per position (global threshold)
DB_LO, DB_HI = -10.0, 10.0  # plot range: rho over the threshold, dB (threshold in the middle)
# ---------------------------------------------------------------------------

FS = 30.72e6
N, L, K = 2048, 144, 7         # 15 kHz subcarriers at 30.72 MSa/s, normal prefix, 7 symbols per slot
SLOT = 15360                   # 0.5 ms averaging period, samples
STEP = 8                       # one profile entry per 8 samples: 1920 entries
ENTRIES = SLOT // STEP
SYM = (N + L) / STEP           # 274 entries per symbol
SPEC = 8192

rng = np.random.default_rng(1)
st = {}


def _reset_average():
    st["C"] = np.zeros(ENTRIES, np.complex128)
    st["E"] = np.zeros(ENTRIES, np.float64)
    st["start_period"] = None


def _init():
    st["n"] = 0                                    # samples seen
    st["tail"] = np.zeros(N + L - 1, np.complex64)
    st["power"] = None                             # mean power of the recording
    st["buffers"] = 0
    st["last"] = (np.zeros(ENTRIES, np.complex128), np.ones(ENTRIES))
    _reset_average()


def analyse(C, E):
    """rho of the profile summed over the K symbols, and its threshold
    (global CFAR on the 25 % quantile, and local, as in b210det.analyse)"""
    c0 = complex(np.median(C.real), np.median(C.imag))      # stationary part
    sym = int(round(SYM))
    idx = (np.arange(ENTRIES)[:, None] + np.arange(K)[None, :] * sym) % ENTRIES
    c = (C - c0)[idx].sum(1)
    e = E[idx].sum(1)
    rho = np.abs(c) / np.maximum(e / 2, 1e-30)
    q = rho.size // 4
    s = np.partition(rho, q)[q] / np.sqrt(-2.0 * np.log(0.75))
    thr = s * np.sqrt(-2.0 * np.log(PFA))
    return rho, thr


def to_plot(rho, thr):
    db = 10 * np.log10(np.maximum(rho / max(thr, 1e-30), 1e-6))
    return np.clip((db - DB_LO) / (DB_HI - DB_LO), 0.0, 1.0).astype(np.float32), float(db.max())


def compute(ctx):
    if not st:
        _init()
    x = np.asarray(ctx.inputs[0], np.complex64)
    b = x.size

    # white noise over the recording's mean power (estimated on the first buffers)
    p = float(np.mean(np.abs(x) ** 2))
    if st["buffers"] < 200:
        st["power"] = p if st["power"] is None else 0.98 * st["power"] + 0.02 * p
    st["buffers"] += 1
    sigma = np.sqrt(st["power"] * 10 ** (NOISE_DB / 10) / 2)
    x = x + (sigma * (rng.standard_normal(b) + 1j * rng.standard_normal(b))).astype(np.complex64)

    # lag-N product summed over L samples, for every new sample
    y = np.concatenate([st["tail"], x])
    st["tail"] = y[-(N + L - 1):]
    prod = y[N:] * np.conj(y[:-N])                       # b + L - 1 products
    en = np.abs(y[N:]) ** 2 + np.abs(y[:-N]) ** 2
    cs = np.concatenate([[0], np.cumsum(prod, dtype=np.complex128)])
    es = np.concatenate([[0], np.cumsum(en, dtype=np.float64)])
    c = cs[L:] - cs[:-L]                                 # b values
    e = es[L:] - es[:-L]

    # position in the averaging period, corrected for the drone's clock
    period = SLOT * (1 + PPM * 1e-6)
    t = (st["n"] + np.arange(b, dtype=np.float64)) / period
    k = np.floor(t)
    pos = np.minimum(((t - k) * ENTRIES).astype(np.int64), ENTRIES - 1)
    st["n"] += b

    if st["start_period"] is None:
        st["start_period"] = k[0]
    st["C"] += np.bincount(pos, c.real, ENTRIES) + 1j * np.bincount(pos, c.imag, ENTRIES)
    st["E"] += np.bincount(pos, e, ENTRIES)

    # last complete single period in this buffer
    last = k[-1] - 1
    sel = k == last
    if sel.sum() > 0.9 * SLOT:
        cs1 = np.bincount(pos[sel], c[sel].real, ENTRIES) + 1j * np.bincount(pos[sel], c[sel].imag, ENTRIES)
        st["last"] = (cs1, np.bincount(pos[sel], e[sel], ENTRIES))

    periods = int(k[-1] - st["start_period"]) + 1
    rho, thr = analyse(st["C"], st["E"])
    avg, avg_db = to_plot(rho, thr)
    rho1, thr1 = analyse(*st["last"])
    one, one_db = to_plot(rho1, thr1)

    ctx.outputs[0][...] = avg
    ctx.outputs[1][...] = one
    ctx.outputs[2][...] = x[:SPEC]

    # no frequency attributes on the profiles: the plot would label them in MHz
    attrs = ctx.input_attrs[0]
    ctx.output_attrs[2]["sampleRate"] = np.float32(attrs.get("sampleRate", FS))
    ctx.output_attrs[2]["frequency"] = np.float32(attrs.get("frequency", 0.0))

    if st["buffers"] % 50 == 0:
        state = "DETECTION" if avg_db >= 10 * np.log10(1.25) else "-"
        print(f"periods {periods:5d}  averaged max {avg_db:+6.1f} dB  single max {one_db:+6.1f} dB  {state}", flush=True)

    if periods >= RESET_PERIODS:
        _reset_average()

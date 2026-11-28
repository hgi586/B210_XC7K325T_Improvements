#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Figure: what the FPGA and the host compute (synthetic CP-OFDM, scaled down:
N = 64, L = 8, 4 symbols per burst, step 2; the labels give the real values)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

rng = np.random.default_rng(3)
N, L, K, STEP = 64, 8, 4, 2
S = N + L
FRAME = 600                                  # samples per frame
B0 = 120                                     # burst start in the frame
F = 200                                      # frames averaged
SNR = 10 ** (-6 / 10)                        # -6 dB: one frame alone shows little


def burst():
    out = []
    for _ in range(K):
        d = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
        out.append(np.r_[d[-L:], d])
    return np.concatenate(out)


def frame():
    y = (rng.standard_normal(FRAME + N) + 1j * rng.standard_normal(FRAME + N)) / np.sqrt(2)
    y[N + B0:N + B0 + K * S] += np.sqrt(SNR) * burst() * np.exp(2j * np.pi * 0.002 * np.arange(K * S))
    return y


def sums(y):
    """sample n of the frame is y[N + n]: C[n] = sum over i < L of y[n - i]* y[n + N - i]
    (the product of each sample with the one N earlier, the last L of them)"""
    c = np.conj(y[:-N]) * y[N:]                       # c[m] = y[m]* y[m + N]: product ending at frame sample m
    e = np.abs(y[:-N]) ** 2 + np.abs(y[N:]) ** 2
    k = np.ones(L)
    return np.convolve(c, k)[:FRAME], np.convolve(e, k)[:FRAME]


frames = [frame() for _ in range(F)]
CE = [sums(y) for y in frames]
pos = np.arange(2, FRAME, STEP)
Cs = sum(c[pos] for c, _ in CE)
Es = sum(e[pos] for _, e in CE)
rhoF = np.abs(Cs) / (Es / 2)
sym = S // STEP
idx = (np.arange(pos.size)[:, None] + np.arange(K)[None, :] * sym) % pos.size
rhoK = np.abs(Cs[idx].sum(1)) / (Es[idx].sum(1) / 2)

BLUE, ORANGE, GREEN, GREY, DARK = "#2a78d6", "#eb6834", "#1baf7a", "#9aa0a6", "#202124"


def draw(fig, A, zk=1.0, note=True):

    # 1. one burst: the cyclic prefix and the lag-N product
    a = A[0]
    a.set_title("1  In each period, a burst of K symbols. Each symbol starts with a copy\n    of its own end: the cyclic prefix, L samples",
                loc="left", fontsize=9.5 * zk)
    for k in range(K):
        s = B0 + k * S
        a.add_patch(Rectangle((s, 0.15), L, 0.7, color=ORANGE, alpha=0.9, lw=0))
        a.add_patch(Rectangle((s + L, 0.15), N, 0.7, color=BLUE, alpha=0.35, lw=0))
        a.add_patch(Rectangle((s + S - L, 0.15), L, 0.7, color=ORANGE, alpha=0.45, lw=0))
    a.annotate("", xy=(B0 + S - L / 2, 0.93), xytext=(B0 + L / 2, 0.93),
               arrowprops=dict(arrowstyle="<->", color=DARK, lw=1))
    a.text(B0 + S / 2, 1.0, "N samples apart: same signal", ha="center", va="bottom", fontsize=9 * zk)
    a.text(B0 + K * S + 8, 0.5, "symbol = L + N samples\nflight: 72 + 1024 (71.4 µs)\nground: 36 + 512 (35.7 µs)\nat 15.36 MSa/s",
           va="center", fontsize=8.5 * zk, color=DARK)
    a.set_xlim(0, FRAME); a.set_ylim(0, 1.35); a.set_yticks([]); a.set_xlabel("samples in the period")

    # 2. C over one frame, the positions kept
    b = A[1]
    b.set_title("2  FPGA, every sample n: C[n] = sum of the last L products y[n-N]* y[n],\n    E[n] = their energy; one value in 4 is kept (a position)", loc="left", fontsize=9.5 * zk)
    c0 = np.abs(CE[0][0]) / np.median(CE[0][1] / 2)
    b.plot(np.arange(FRAME), c0, color=GREY, lw=0.8, label="|C| / E, one period: lost in the noise")
    b.plot(pos, c0[pos], ".", color=DARK, ms=2.5, label="positions kept (every 4 samples, 0.26 µs)")
    for k in range(K):
        b.axvline(B0 + k * S + S - 1, color=ORANGE, lw=0.8, ls=":")
    b.set_xlim(0, FRAME); b.set_yticks([]); b.legend(loc="upper right", fontsize=8 * zk, frameon=False)
    b.set_xlabel("samples in the period (dotted: end of each symbol, where C peaks)")

    # 3. synchronous average over the frames
    c = A[2]
    c.set_title("3  FPGA, period after period: each position adds its C and E to its own\n    entry of the profile (synchronous average)", loc="left", fontsize=9.5 * zk)
    for i in range(6):
        off = 5.2 - i * 0.62
        r = np.abs(CE[i][0][pos]) / np.median(CE[i][1][pos] / 2)
        c.plot(pos, off + 0.5 * r / r.max(), color=GREY, lw=0.6)
        c.text(-8, off + 0.2, f"period {i + 1}", ha="right", fontsize=7.5 * zk, color=GREY)
    c.text(-8, 1.55, "...", ha="right", fontsize=9 * zk, color=GREY)
    c.plot(pos, 0.1 + 1.25 * rhoF / rhoF.max(), color=BLUE, lw=1.3)
    c.text(-8, 0.35, f"profile\n({F} periods)", ha="right", fontsize=8 * zk, color=BLUE)
    for k in range(K):
        c.axvline(B0 + k * S + S - 1, color=ORANGE, lw=0.8, ls=":")
    c.annotate("", xy=(FRAME * 0.78, 1.2), xytext=(FRAME * 0.78, 2.1), arrowprops=dict(arrowstyle="->", color=BLUE))
    c.text(FRAME * 0.79, 1.65, "noise averages out,\nprefix peaks add up", fontsize=8 * zk, va="center", color=BLUE)
    c.set_xlim(-60, FRAME); c.set_ylim(0, 5.9); c.set_yticks([])
    c.set_xlabel("samples in the period.  Flight form: 0.5 ms slot = 7680 samples = 1920 entries,\n2000 slots in 1 s (ground form: 2.5 ms frame, 9600 entries, 400 frames)")

    # 4. host: add the K symbols, threshold
    d = A[3]
    d.set_title("4  Host: add the entries of the K symbols (one symbol apart),\n    rho = |sum C| / (sum E / 2), compare with a threshold", loc="left", fontsize=9.5 * zk)
    d.plot(pos, rhoK, color=GREEN, lw=1.3, label=f"rho, {K} symbols added (smaller peaks:\npartial sums, one symbol apart)")
    d.axhline(np.percentile(rhoK, 25) * 6.93, color=DARK, lw=0.9, ls="--", label="threshold (25 % quantile x 6.93)")
    d.axvline(B0 + S - 1, color=ORANGE, lw=0.8, ls=":")
    d.annotate("end of the first symbol:\nall K peaks in one", xy=(B0 + S - 1, rhoK.max()), xytext=(B0 + 30, rhoK.max() * 0.5),
               fontsize=8 * zk, arrowprops=dict(arrowstyle="->", color=DARK))
    d.set_xlim(0, FRAME); d.set_ylim(0, rhoK.max() * 1.45); d.set_yticks([]); d.legend(loc="upper right", fontsize=8 * zk, frameon=False)
    d.set_xlabel("samples in the period.  Flight form: K = 7 symbols, 274 entries apart\n(ground form: K = 12, 137 entries apart)")
    if note:
        fig.text(0.01, 0.0, f"Synthetic CP-OFDM, scaled down (N = {N}, L = {L}, K = {K}, a position every {STEP} samples,\n"
                 f"burst at -6 dB SNR); the labels give the real values.", fontsize=7.5 * zk, color=GREY)


# article: four panels stacked
fig = plt.figure(figsize=(8.2, 11.5))
gs = fig.add_gridspec(4, 1, height_ratios=[1.1, 1.0, 1.3, 1.0], hspace=0.95)
draw(fig, [fig.add_subplot(gs[i]) for i in range(4)])
plt.savefig("average.png", dpi=110, bbox_inches="tight")
# slides: 2 x 2, larger text
fig = plt.figure(figsize=(16, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.75, wspace=0.12)
draw(fig, [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])], zk=1.25, note=False)
plt.savefig("average_slide.png", dpi=110, bbox_inches="tight")
print("ok", rhoK.max() / (np.percentile(rhoK, 25) * 6.93), int(pos[rhoK.argmax()]), B0 + S - 1)

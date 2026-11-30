# Cyclic-prefix average, shown in CyberEther

A CyberEther flowgraph that shows how the OFDM detector finds the DJI O4 video
of a drone in flight when the signal is under the noise: the peaks of the
cyclic-prefix correlation build up period after period and climb over the
threshold.

This is the computation of the FPGA core (`docs/o4-report`, section 5.1) and of
the host chain (`tools/detect_web/b210det.py`) redone in NumPy on a recording.
It is not the FPGA itself.

## Files

| File | Content |
|---|---|
| `cp_average.yml` | The flowgraph: File Reader, Cast (CF32), Throttle, the Python block, two line plots, a spectrum analyzer and a note. |
| `cp_average.py` | The Python block: added noise, lag-N product summed over L, average over the 0.5 ms period with the clock correction, sum over the K symbols, rho and its global threshold. |

## Running it

```
ce tools/cyberether_demo/cp_average.yml
```

The flowgraph uses absolute paths for the recording and for `cp_average.py`;
change `filepath` (File Reader) and `file` (Python block) to your own. The
recording used is the flight capture of 2026-11-25 on the video channel at
2467.5 MHz, 30.72 MSa/s, SigMF ci16_le (not in this repository).

CyberEther's Python block runs the system Python (NumPy needed).

## What it shows

- **Spectrum:** the samples with white noise 20 dB over the recording's mean
  power. Nothing is visible.
- **1. One 0.5 ms slot alone** (top plot): rho over its own threshold, in dB.
  It stays under the threshold.
- **2. Average of all slots since the restart** (bottom plot): the same,
  averaged. The seven OFDM symbols of the drone grow and cross the threshold
  after about 0.2 s of signal.
- In both plots the threshold (global, pfa 1e-6) is the middle line, 0 dB on
  the right-hand scale; the top edge is +10 dB, the bottom edge −10 dB. The
  x axis is the position in the 0.5 ms slot, 0 to 500 µs. CyberEther names
  every line plot "Lineplot", so a note above each one gives its title.
- The average restarts every 2000 slots (1 s of signal), about every 5 s on
  screen with the Throttle at 20 ms.

Measured outside CyberEther on the same recording, with 20 dB of added noise:

| Signal averaged | 0.01 s | 0.1 s | 0.25 s | 1 s |
|---|---|---|---|---|
| Highest averaged rho over the threshold | −2.4 dB | −0.6 dB | +2.6 dB | +4.9 dB |

A single period stays near −2 dB.

## Settings

At the top of `cp_average.py`: `NOISE_DB` (added noise), `RESET_PERIODS`,
`PPM` (clock correction, −3.75 ppm for the Mini 5 used), `PFA`, and the plot
range `DB_LO`, `DB_HI`. Edit, then Ctrl+Enter in the block.

Limits: only the global threshold (not the local one); the detection state is
printed in the Python block's console, not on the plots (rule used: averaged
peak at least 1.25 times the threshold, the SOLID factor of `b210det.py`
without its other tests); about 10 ms of
computation per 4.27 ms buffer, so the playback is slower than real time.

Licence: GPL-3.0-or-later.

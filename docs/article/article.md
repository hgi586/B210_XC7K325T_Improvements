# Finding a drone's video link by synchronous averaging of the cyclic prefix in an open FPGA image

hgi586, November 2026. Code: https://github.com/hgi586/B210_XC7K325T_Improvements , branch `detect-cores`; FPGA image: release `detect-925eb6a`. GPL-3.0 (host) and LGPL-3.0 (FPGA).

## Abstract

A drone's video link has to be found before anything can be said about it: which channel, which form, whether it is there at all. DJI's O4 link uses OFDM, and an OFDM symbol starts with a copy of its own end, the cyclic prefix. Correlating the samples with themselves one symbol later, and averaging the result at the same place of the frame over many frames, finds the link without knowing its sequences. We built this synchronous average into an open FPGA image for a B210-compatible board (Xilinx XC7K325T, AD9361, stock UHD), with the thresholds on the host. Making it hold up outside the lab took three more steps: a second numerology that the drone uses only in flight, a local threshold against Wi-Fi bursts, and a 64-sample power normalizer in front of the average. A sign-only correlator on the Zadoff-Chu symbol that starts each flight burst gives a second, specific mark. The receiver only listens.

## 1. The receiver

The board is a B210 clone built on a Kintex-7 XC7K325T: the vendor ports the Spartan-6 design of the Ettus B200 and leaves most of the larger FPGA unused. The open image keeps stock UHD and is loaded into the FPGA's RAM by UHD at every start (`fpga=` device argument), so trying it cannot brick a board. The detectors take the raw samples of the selected channel beside the normal receive path and talk to the host through UHD's user registers. The full image with the detectors uses 23 % of the LUTs, 33 % of the block RAMs and 30 % of the DSPs, and meets timing.

## 2. The cyclic-prefix detector: a synchronous average

In CP-OFDM the last L samples of each symbol of N samples are sent again in front of it (Figure 1, panel 1). A sample of the prefix and the sample N later therefore carry the same signal, and the product of the two has a mean that noise does not have [1]. The detector works in three steps (Figure 1).

**In the FPGA, at every sample.** For each new sample y[n], multiply it by the conjugate of the sample N earlier, and keep the sum of the last L such products, with their energy:

```
C[n] = sum over i = 0 .. L-1 of y[n-i-N]* y[n-i]
E[n] = sum over i = 0 .. L-1 of |y[n-i-N]|^2 + |y[n-i]|^2
```

C[n] is largest when its window holds a whole prefix and its copy, that is at the end of each symbol. The peak is about L samples wide, so the FPGA keeps one value in 4 (step 4): a position every 0.26 us at 15.36 MSa/s, still 9 values across a peak of the ground form (L = 36).

**In the FPGA, frame after frame.** A frame of the ground form lasts 2.5 ms, 38,400 samples, hence 9600 positions. Each position adds its C and E to its own entry of a profile in block RAM, and does so again in the next frame, at the same place counted from the frame start; the frame period follows the transmitter's clock (-3.75 ppm between this receiver and the drone, so the period is not a whole number of samples). One second is 400 frames. This is a synchronous average, as used to bring out a periodic waveform buried in noise: the noise averages out, while the prefix peak, at the same place and with the same phase in every frame (one carrier offset for the whole link), adds up (panel 3). The FPGA keeps the sums; dividing them by the number of frames is not needed, since only their ratio is used below.

**On the host.** The host reads the 9600 entries back and adds those of the K symbols of a burst, one symbol (N + L samples, 137 entries) apart, then computes

```
rho = |sum of C| / (sum of E / 2)
```

At the end of the first symbol the sum collects all K peaks (panel 4); one symbol earlier or later it collects K - 1, and so on, which leaves a comb of smaller peaks. For a burst present at that position in every averaged frame, rho estimates SNR / (SNR + 1). The receiver gain cancels, and so does the number of frames. On noise, rho is Rayleigh with a scale of about 1/sqrt(2M) for M independent products: four times more frames halve the noise level. The threshold is an ordered-statistic CFAR [2]: the noise scale comes from the 25 % quantile of rho over the frame, which stays among noise positions as long as bursts fill less than three quarters of it, and the threshold is 6.93 times that quantile for a false-alarm probability of 1e-6 per position.

![Figure 1. The detector, step by step, on synthetic CP-OFDM scaled down for legibility (N = 64, L = 8, K = 4, burst at -6 dB SNR): one frame alone shows nothing, 200 averaged frames show the prefix peaks, the sum over the symbols gives rho.](average.png)

The detector needs nothing of the sequences or the data, only N, L and the frame period. On a recording of a DJI Mini 5 at 5.8 GHz whose video data symbols were 17 dB below the noise in their band, one second (400 frames) placed the video at 1.7 times the threshold.

The price is time: the profile goes back over USB in about 2.6 s for 9600 entries, which sets the speed of a sweep, more than the one second of averaging.

## 3. Two forms of one link

The detector was first tuned on recordings of the drone on the ground: 30 kHz subcarrier spacing, one burst of 12 symbols per 2.5 ms frame. In the first test with the drone flying, that form was no longer there. In flight the Mini 5 sends an LTE-like form: 15 kHz spacing, symbols of 71.35 us, a 5 ms frame in which the video takes 53 symbols, or 40, or 3 then 39 (Figure 2). Averaging over a 0.5 ms slot of 7 symbols finds it, with a profile five times shorter, hence faster to read. The two forms are mutually blind, so a sweep runs both.

![Figure 2. The flight frame: 20 November 2026 recording at 61.44 MSa/s (top) and the layout measured on five recordings (bottom).](flight_frame.png)

The recordings also show the rest of the link on the same frame clock: the controller's 0.80 ms bursts, 4.4 MHz wide, hopping from frame to frame, 4.10 ms into the frame; a 9 MHz burst of the drone on 2419.5 MHz at 2.90 ms, sent while the video pauses; and the Drone ID broadcast on 2414.5, 2429.5 and 2444.5 MHz [5, 6], which we detect but do not decode.

## 4. When the noise is not noise

The CFAR threshold assumes the same noise at every position of the period. At 2.4 GHz a Wi-Fi burst is easily 40 dB above the noise, 10,000 times stronger: present in one frame of 400, it still decides C and E at the positions it covers. Nothing averages there, and rho is large with no cyclic prefix at all. With drone and controller off, 55 channels at 2.4, 5.2 and 5.8 GHz, ten passes of one second:

| Form, band | Measurements | Over the threshold | Over twice the threshold |
|---|---|---|---|
| ground, 2.4 GHz | 160 | 83 | 16 |
| ground, 5.2 and 5.8 GHz | 390 | 3 | 0 |
| flight, 2.4 GHz | 160 | 3 | 0 |
| flight, 5.2 and 5.8 GHz | 390 | 5 | 0 |

Two pitfalls appeared on the way. The number of symbol peaks grouped into a detection looked like evidence and was not: one outlier entry gives K peaks one symbol apart through the sum over the symbols alone. And the requirement of the same carrier offset in half of the measurements was passed by a steady interferer.

**A local threshold.** Each position also gets a threshold from its neighbours within three symbols, leaving out the places where the burst's own peaks fall; a detection must pass both thresholds by 1.25 times and survive without its strongest symbol. Interference that stands out raises its own neighbours. In a second run with the criterion fixed beforehand, 1100 measurements gave no solid detection (largest 1.17 times). This acts after the sum, though: a drone already drowned under a burst stays drowned, and on a busy channel the threshold is too high everywhere.

**Normalizing before the average.** The detection theory of impulsive noise says the same thing in several ways: put a nonlinearity on each sample before the correlation instead of correcting the threshold after it [3, 4]. Lunden, Kassam and Koivunen replace each sample by its phase in a cyclic-correlation detector and obtain a false-alarm rate that does not depend on the noise law, for independent samples [4]. We compared five such nonlinearities on recorded interference with a real drone recording added at several levels (102 one-second windows without drone, 36 per level):

| Processing, ground form | No drone, solid | Drone -5 dB | -10 dB | -15 dB |
|---|---|---|---|---|
| linear (as before) | 0 | 12 | 6 | 0 |
| blanking | 0 | 36 | 36 | 27 |
| 1 bit on I and Q | 0 | 36 | 36 | 27 |
| phase only | 0 | 36 | 36 | 28 |
| power normalized over a block | 0 | 36 | 36 | 30 |

All of them recover drones at least 10 dB weaker on the channels with Wi-Fi, and little on quiet ones. The block normalization divides each sample by the RMS of its neighbours:

```
y[n] = x[n] / sqrt( sum over W samples around n of |x[m]|^2 )
```

so a burst weighs by its duration, not its power. It loses about nothing in white noise, where phase only loses 0.5 to 1.2 dB, and needs no tuned threshold. A window of one sample is the phase-only detector; an infinite window is the linear one. With a bit-exact model of the FPGA arithmetic, windows of 16 to 256 samples gave the same results, so the window was chosen by cost: 64 samples (4.2 us at 15.36 MSa/s), a 16-entry gain table, 439 LUTs, 4 DSPs, no block RAM, 42 clocks of latency. It is identical to the model on every simulated sample and switched by one register bit.

On the radio, on 2.4 GHz channels without a known drone, it lowered the median threshold from 0.061 to 0.011 (ground form) and from 0.028 to 0.0042 (flight form), and removed the crossings of the global threshold (55 to 1 of 96). With the drone flying on a quiet channel it changes almost nothing (36.8 against 32.7 times the threshold). Where the video was only partly in the sampled band, next to interference, it did: 1.9 against 27.9 times.

## 5. A known symbol

The video burst that opens each flight frame starts with a Zadoff-Chu symbol of length 601, whose root follows from a group number. The Mini 5 uses group 29 in both forms. A 1024-tap correlator in the FPGA keeps only the signs of I and Q (four popcounts, no multiplier, about 12,700 LUTs) and counts the windows that match the template, generated on the host for the group and the local oscillator. On a flying Mini 5 it counts about 1700 events per second; without the drone, none or a few. Its events are bit-identical to the same correlation computed on the streamed samples (241 of 241). This mark is specific: the controller, near the receiver, also sends 15 kHz bursts, and its clock follows the drone's: on one of its channels in three, the carrier offset seen by the detector can equal the drone's.

## 6. What is not done

Range in the field is not measured yet: the margins come from recordings with noise added (about 50 dB at 87 m in flight, on a quiet channel), and the normalizer's gain on a busy channel has no distance attached. Everything was measured at one site, with one drone, mostly at 2.4 GHz and in the 10 MHz mode. The 61.44 MSa/s presets have not been tried with the normalizer, whose window then lasts only 1 us.

## References

1. J.-J. van de Beek, M. Sandell, P. O. Börjesson, "ML estimation of time and frequency offset in OFDM systems", IEEE Trans. Signal Processing 45(7):1800-1805, 1997.
2. H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations", IEEE Trans. Aerospace and Electronic Systems AES-19(4):608-621, 1983.
3. D. Middleton, A. D. Spaulding, "A Tutorial Review of Elements of Weak Signal Detection in Non-Gaussian EMI Environments", NTIA Report 86-194, 1986.
4. J. Lunden, S. A. Kassam, V. Koivunen, "Nonparametric Cyclic Correlation Based Detection for Cognitive Radio Systems", CrownCom 2008.
5. N. Schiller et al., "Drone Security and the Mysterious Case of DJI's DroneID", NDSS 2023.
6. C. Bender, "DJI drone IDs are not encrypted", arXiv:2207.10795, 2022.

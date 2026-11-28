# Finding a drone's digital video link by synchronous averaging of the cyclic prefix in an open FPGA image

Claude (Anthropic, Claude Opus 5.5) and hgi586, November 2026. Code: https://github.com/hgi586/B210_XC7K325T_Improvements , branch `detect-cores`; FPGA image: release `detect-925eb6a`. GPL-3.0 (host) and LGPL-3.0 (FPGA).

## Abstract

A drone's digital video link has to be found before anything can be said about it: whether it is there, on which channel, and in which of its two forms (the drone uses different OFDM parameters on the ground and in flight, and a detector tuned to one does not see the other). DJI's O4 link uses OFDM, and an OFDM symbol starts with a copy of its own end, the cyclic prefix. Multiplying the samples by themselves one symbol later gives a peak at every symbol, and averaging that product at the same place of the frame over thousands of frames brings it out of the noise. This requires only the FFT length N, the cyclic prefix length L, the period at which the bursts repeat and the centre frequency of the channel: no known synchronization sequence, and no demodulation of the data. We built this synchronous average into an open FPGA image for a B210-compatible board (Xilinx XC7K325T, AD9361, stock UHD), with the decision thresholds on the host, and tuned it to the form the drone uses in flight. Making it hold up outside the lab took a local threshold and a 64-sample power normalizer against Wi-Fi bursts. A sign-only correlator on the Zadoff-Chu symbol that leads the video bursts in flight tells the drone from other OFDM sources, such as its own controller. The receiver only listens.

## 1. The signal to find

We describe the link from recordings: public ones of a DJI Mini 4 Pro and an Avata 2 (RFUAV dataset [7], 100 MSa/s), and our own of a DJI Mini 5 at 2.4 and 5.8 GHz (61.44 and 30.72 MSa/s), with the drone on the ground and in flight.

**In flight** (Figure 1), the form that matters in practice, the Mini 5 sends an LTE-like signal: subcarriers 15 kHz apart, 9 MHz occupied in the 10 MHz mode, symbols of 71.35 us with a normal cyclic prefix, grouped by seven in slots of 0.5 ms. The link repeats every 5 ms (the flight frame, ten slots). In each flight frame the video takes 53 symbols, or 40, or 3 then 39 after a pause; it is on about two thirds of the time. A video burst therefore spans several slots, but the detector averages over the 0.5 ms slot (Section 3), so within one averaging period it sees K = 7 symbols: K is the number of symbols the detector adds up, not the length of a burst. At 15.36 MSa/s a symbol is N = 1024 samples plus a prefix of L = 72 (80 for the first symbol of a slot).

**On the ground**, motors off, the same drone sends a different form: 30 kHz spacing, one burst of 12 symbols per 2.5 ms frame (N = 512, L = 36); the detector averages over that frame, so there K = 12, the whole burst. The Mini 4 Pro recordings, whose flight state is not given, show this 2.5 ms, 30 kHz form too. A detector tuned to one form does not see the other.

The rest of the link shares the flight frame's clock: the controller's 0.80 ms bursts, 4.4 MHz wide, hopping from frame to frame, 4.10 ms into the frame; a 9 MHz burst of the drone on 2419.5 MHz, 2.90 ms into the frame, sent while the video pauses; and the Drone ID broadcast [5, 6] on 2414.5, 2429.5 and 2444.5 MHz, which we detect but do not decode. All channel centres sit on a raster of whole MHz plus 0.5.

![Figure 1. The flight frame. Top: 15 ms of a recording of 20 November 2026, 61.44 MSa/s at 2438.5 MHz, video on 2439.5 MHz, controller and 9 MHz burst below it. Bottom: the layout, measured on five recordings.](flight_frame.png)

## 2. A peak at every OFDM symbol

The detector follows van de Beek, Sandell and Börjesson [1]. The prefix of a symbol and the end of the same symbol, N samples later, carry the same signal. So for each new sample y[n] the FPGA multiplies it by the conjugate of the sample N earlier, and keeps the sum of the last L such products, with their energy:

```
C[n] = sum for i = 0 .. L-1 of  conj(y[n-N-i]) * y[n-i]          (correlation)
E[n] = sum for i = 0 .. L-1 of  |y[n-N-i]|^2 + |y[n-i]|^2       (energy of the same samples)
```

C measures how much the signal resembles itself N samples later, over a window of L samples. When the window covers exactly a prefix and its copy, that is when n reaches the end of a symbol, every term of the sum is |s|^2 times the same phase factor, and |C| peaks. E is the energy of the same samples: the ratio |C| / (E/2) is then a number between 0 and 1 that does not depend on the receiver gain (Section 3).

The peak rises and falls over about L samples on each side (a triangle 2L wide), so it does not need every sample: the FPGA keeps one value in 4, a position every 0.26 us at 15.36 MSa/s, still 36 values across the peak in flight (18 on the ground). A slot of the flight form, 7680 samples, then gives 1920 positions; a 2.5 ms ground frame gives 9600.

The detector needs only N, L, K, the period at which the bursts repeat (the 0.5 ms slot in flight, the 2.5 ms frame on the ground) and the centre frequency of the channel. It needs no known sequence, such as the synchronization symbols or pilots that a receiver correlates against (the Zadoff-Chu symbol of Section 7 is one), and it does not demodulate the data, the video carried by the other symbols.

## 3. The noise of the product, and the synchronous average

The product of the signal by itself has poor noise properties. With y = s + w (signal plus noise of powers S and W), one product is

```
conj(y[n-N]) y[n] = conj(s) s'  +  conj(s) w'  +  conj(w) s'  +  conj(w) w'
```

Inside a prefix only the first term has a mean, S times a phase factor; the other three average to zero but spread by about W at low SNR. As a power ratio, one product therefore has an SNR of about (S/W)^2: in decibels, the input SNR doubled. Video 17 dB below the noise in its band, as in the 5.8 GHz recording of Section 5, gives -34 dB per product. Averaging M independent products gains 10 log10(M) dB, so the output SNR is M (S/W)^2, where a matched filter on n samples of a known sequence gives n S/W: at -17 dB the product needs 50 times (W/S) more samples for the same result. This square law is the known price of detectors that do not know the waveform [8]. One slot of a burst in flight has L x K = 72 x 7 = 504 products, 27 dB of gain, which leaves it 7 dB below the noise. This is detection, not reception: the output says that bursts with this N and L are there and where they sit in the slot; data at -17 dB cannot be decoded, and the detector does not try.

The improvement in SNR comes from averaging many periods at the same position. The FPGA keeps a profile in block RAM: an array with one entry per position of the averaging period (1920 entries for the 0.5 ms slot in flight, 9600 for the 2.5 ms ground frame), each entry holding the running sums of C and of E at that position. Each new period adds its C and E to the entries, one period after the other: 2000 slots per second in flight, 400 frames per second on the ground. This is a synchronous average, the same method that brings out a periodic waveform buried in noise: the noise terms average out, while the prefix peak, at the same position and with the same phase in every period, adds up (Figure 2, panel 3). The FPGA keeps the sums; dividing them by the number of periods is not needed, since only their ratio is used.

On the host, the profile is read back and the entries of the K symbols of a burst are added as well. They are one symbol apart: N + L = 1096 samples in flight, or 274 entries of 4 samples (548 samples, 137 entries, on the ground):

```
rho = | sum of C | / ( sum of E / 2 )
```

At the end of the first symbol of a burst the sum collects all K peaks; one symbol earlier or later it collects K - 1, and so on, which leaves a comb of smaller peaks (panel 4). For a burst present at that position in every averaged period, rho estimates S / (S + W): the gain cancels, and so do L, K and the number of periods. On noise alone rho follows a Rayleigh law of scale about 1/sqrt(2M) for M independent products. In flight one second gives M = 72 x 7 x 2000, about one million products, and a scale near 0.001 (on the ground-form recordings about half the products were independent: the channel filter correlates neighbouring samples). Four times more periods halve the noise.

The decision threshold is an ordered-statistic CFAR [2]: the noise scale comes from the 25 % quantile of rho over the period, which stays among noise positions as long as bursts fill less than three quarters of it, and the threshold is 6.93 times that quantile for a false-alarm probability of 1e-6 per position. Measured in flight on a quiet channel it is 0.003 to 0.005.

![Figure 2. The detector, step by step, on synthetic CP-OFDM scaled down for legibility (N = 64, L = 8, K = 4, burst at -6 dB SNR): one period alone shows nothing, 200 averaged periods show the prefix peaks, the sum over the symbols gives rho. In flight a burst fills the whole 0.5 ms slot, so the averaged slot is a comb of 7 peaks with no quiet part.](average.png)

## 4. Why "synchronous", and what can break it

Two errors of the receiver's clock against the drone's matter, and they behave very differently.

**The carrier frequency offset** only turns the phase of C, by 2 pi f N / fs. As long as it does not change during the average, every period adds the same phase and nothing is lost: it does not need to be compensated, and the host reads it back from the phase of the summed C, modulo the subcarrier spacing (15 kHz in flight). A drift of the offset during the average does cost: half a radian over a one-second measurement takes about 1 kHz in flight, 0.4 ppm at 2.4 GHz, far more than the warm-up drift of a crystal oscillator.

**The clock rate error** d moves the bursts along the profile. The drone's frame lasts (1 + d) times its nominal length when counted in the receiver's samples, so if the averaging period is wrong by d, a burst slides by d x fs x (integration time) samples during the measurement: 15 samples per ppm during a one-second measurement (the integration time) at 15.36 MSa/s. The peak is about L samples wide on each side, so the error must stay well under L/2 slid samples: about 2 ppm in flight (L = 72), 1 ppm on the ground (L = 36). The FPGA therefore averages over a period corrected by d (a fractional number of samples, 16 bits of fraction).

How d is known:

- **From the recordings**, by trying averaging periods: the best was between -4 and -3.5 ppm on all of them, and an error of 2 ppm costs about 7 % of rho in flight.
- **From the carrier offset**: one crystal sets both the carrier and the sample clock in the AD9361, and presumably in the drone, so the offset is d times the carrier frequency (sign aside) when the channel is centred on the receiver's oscillator; it is known modulo the subcarrier spacing, 6 ppm at 2.4 GHz in flight, so a rough value is needed first. In flight at 2467.5 MHz the measured offset, -5.85 kHz modulo 15 kHz, gives -3.71 ppm; on the ground, +9.3 kHz modulo 30 kHz gives -3.77 ppm.
- **The receiver's share**: most of it is this receiver's own oscillator, about 3.8 ppm off on the 5.8 GHz recordings; the drone's is small.

It is not known in advance for another drone or another receiver. It becomes excessive when the guess is wrong by more than about 2 ppm in flight, for example with an unknown receiver whose crystal is a few ppm off, or a drone whose oscillator is. Then a search over d is needed: shorter measurements (40 slots, 20 ms, slide 0.3 sample per ppm), several values of d in turn, or the carrier offset of a strong detection used to set d for the next measurements. Locking the board to its GPS removes the receiver's part. The movement of the drone matters little: 30 m/s is 0.1 ppm of Doppler and 0.1 us of delay change per second.

## 5. The receiver

The board is a B210 clone built on a Kintex-7 XC7K325T: the vendor ports the Spartan-6 design of the Ettus B200 and leaves most of the larger FPGA unused. The open image keeps stock UHD and is loaded into the FPGA's RAM by UHD at every start (`fpga=` device argument), so trying it cannot brick a board. The detection cores (the cyclic-prefix detector, set by registers for the flight or the ground form, the normalizer in front of it and the Zadoff-Chu correlator of Section 7) read the raw IQ samples of the selected channel in the receive path, as they come from the AD9361 and before UHD's digital down-converter. The stream to the host is unchanged. The cores talk to the host through UHD's user registers. The full image with the detectors uses 23 % of the LUTs, 33 % of the block RAMs and 30 % of the DSPs, and meets timing.

The profile is read back over USB through those registers, one register read at a time: the transfer takes 0.5 s for the 1920 entries of the flight form and 2.6 s for the 9600 of the ground form. That, more than the one second of averaging, sets the speed of a sweep. On a recording of a Mini 5 at 5.8 GHz in the ground form, whose video data was 17 dB below the noise in its band, one second placed the video at 1.7 times the threshold. On flight recordings with white noise added, the drone is still detected with the noise 20 dB above the recording's mean power (1.8 to 2.2 times the threshold), not at 25 dB: a margin of about 50 dB at 87 m on a quiet channel.

## 6. When the noise is not noise

This section reports experimental observations at one site, in a suburban environment, where Wi-Fi is always present at 2.4 GHz. The CFAR threshold assumes the same noise at every position of the period. At 2.4 GHz a Wi-Fi burst is easily 40 dB above the noise, 10,000 times stronger: present in one period of hundreds, it still decides C and E at the positions it covers. Nothing averages there, and rho is large with no cyclic prefix at all. With drone and controller off, 55 channels at 2.4, 5.2 and 5.8 GHz, ten one-second measurements on each:

| Form, band | Measurements | Over the threshold | Over twice the threshold |
|---|---|---|---|
| ground, 2.4 GHz | 160 | 83 | 16 |
| ground, 5.2 and 5.8 GHz | 390 | 3 | 0 |
| flight, 2.4 GHz | 160 | 3 | 0 |
| flight, 5.2 and 5.8 GHz | 390 | 5 | 0 |

Two pitfalls appeared on the way. The number of symbol peaks grouped into a detection looked like evidence and was not: one outlier entry gives K peaks one symbol apart through the sum over the symbols alone. And the requirement of the same carrier offset in half of the measurements was passed by a steady interferer.

**A local threshold.** Each position also gets a threshold from its neighbours within three symbols, leaving out the places where the burst's own peaks fall; a detection must pass both thresholds by 1.25 times and survive without its strongest symbol. Interference that stands out raises its own neighbours. In a second series with the criterion fixed beforehand, 1100 measurements gave no solid detection (largest 1.17 times). This acts after the sum, though: a drone already drowned under a burst stays drowned, and on a busy channel the threshold is too high everywhere.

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

## 7. A known symbol: is it the drone?

The averaged prefix answers one question: is there OFDM with this N and L, and where in the slot. It does not say whose. The controller, near the receiver, also sends 15 kHz bursts; its clock follows the drone's, so on one of its channels in three even the carrier offset matches. A second, specific mark is needed.

The video bursts in flight start with a Zadoff-Chu symbol of length 601, whose root follows from a group number (group 29 for the Mini 5, in both forms), and later symbols of the bursts use the same sequence. The FPGA has a 1024-tap correlator for it that keeps only the signs of I and Q (four popcounts, no multiplier, about 12,700 LUTs). The host generates the template for the group and the local oscillator and writes it into registers; the correlator then counts the windows that match above a threshold. On a flying Mini 5 it counts about 1700 events per second; without the drone, 0 to 3 per measurement. Its events are bit-identical to the same correlation computed on the streamed samples (241 of 241).

Where it is: in the FPGA image `detect-925eb6a`, and on the host in the Python tools, which use UHD's Python API (UHD itself is not modified). It is selectable: the group is chosen with `--zc-group` (0 to 29, or `non` for off) or a field of the web page, and the FPGA core has its own enable bit. In the distance mode of the field tool, a solid prefix detection with 20 events or more in the same measurement is reported as the drone; a solid detection with the drone's carrier offset alone is only "drone probable".

It confirms, it does not extend the range. Each event is decided on one symbol, without averaging, while the prefix detector averages two thousand slots. On recordings with white noise added (0.5 s), the result depends on the level of the Zadoff-Chu symbol: on 21 November, where it stood 11 dB above the data, the correlator still counted 41 events with the noise 25 dB above the recording's mean power, where the prefix average no longer detects; on 20 November, where it was at the level of the data, none from 20 dB.

## 8. What is not done

Range in the field is not measured yet: the margins come from recordings with noise added (about 50 dB at 87 m in flight, on a quiet channel), and the normalizer's gain on a busy channel has no distance attached. Everything was measured at one site, with one drone, mostly at 2.4 GHz and in the 10 MHz mode. The 61.44 MSa/s presets have not been tried with the normalizer, whose window then lasts only 1 us. The Zadoff-Chu correlation is not averaged: averaging it synchronously over the slots, like the prefix, is the obvious way to make the known symbol help in more noise, and is not built.

## References

1. J.-J. van de Beek, M. Sandell, P. O. Börjesson, "ML estimation of time and frequency offset in OFDM systems", IEEE Trans. Signal Processing 45(7):1800-1805, 1997.
2. H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations", IEEE Trans. Aerospace and Electronic Systems AES-19(4):608-621, 1983.
3. D. Middleton, A. D. Spaulding, "A Tutorial Review of Elements of Weak Signal Detection in Non-Gaussian EMI Environments", NTIA Report 86-194, 1986.
4. J. Lunden, S. A. Kassam, V. Koivunen, "Nonparametric Cyclic Correlation Based Detection for Cognitive Radio Systems", CrownCom 2008.
5. N. Schiller et al., "Drone Security and the Mysterious Case of DJI's DroneID", NDSS 2023.
6. C. Bender, "DJI drone IDs are not encrypted", arXiv:2207.10795, 2022.
7. R. Shi et al., "RFUAV: A Benchmark Dataset for Unmanned Aerial Vehicle Detection and Identification", arXiv:2503.09033, 2025.
8. R. Tandra, A. Sahai, "SNR Walls for Signal Detection", IEEE Journal of Selected Topics in Signal Processing 2(1):4-17, 2008.

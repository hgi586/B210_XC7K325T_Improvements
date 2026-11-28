# Summary of the article

## Title

Finding a drone's digital video link by synchronous averaging of the cyclic prefix in an open FPGA image

## Abstract (short)

DJI drones send their digital video with OFDM, and every OFDM symbol carries its cyclic prefix: a copy of its own end. Multiplying the received samples by themselves one symbol later gives a peak at every symbol; averaging that product at the same place of the frame over thousands of frames inside the FPGA brings it out of the noise. It requires only the FFT length, the cyclic prefix length, the period at which the bursts repeat and the channel's centre frequency, which can be found blind on a recording: no known synchronization sequence, and no demodulation of the data. This work shows such a detector, built into an open FPGA image for a B210-compatible board (Kintex-7 and AD9361, stock UHD), tuned to the form the drone uses in flight, and what it took to make it hold up outside the lab: Wi-Fi bursts that crossed the threshold, and a normalizer in front of the average that removed them. Receive only; GPL and LGPL code, CC-BY documentation.

## Description

The board is one of the B210 clones built on a Xilinx XC7K325T. The open image replaces the vendor's, keeps stock UHD, and is loaded into RAM, never flashed. The detection cores read the raw IQ samples of the selected channel before UHD's DDC; the stream to the host is unchanged.

- **The signal.** From public recordings (RFUAV) and our own of a DJI Mini 5: in flight an LTE-like form, 15 kHz subcarriers, 0.5 ms slots in a 5 ms frame; on the ground a different one, 30 kHz on a 2.5 ms frame. A detector tuned to one does not see the other.
- **Synchronous average of the cyclic prefix (FPGA).** The product of each sample with the one N samples earlier, summed over the prefix length, peaks at every symbol but is very noisy: its SNR is the square of the input SNR, -34 dB for video 17 dB below the noise. Adding it at the same position of the 0.5 ms slot, 2000 times a second, brings the peaks out. It is synchronous because the clock error between drone and receiver (-3.75 ppm here) is small, known and corrected; the carrier offset only turns the phase. The host adds the symbols of a burst and computes rho = |C| / (E/2), which does not depend on the receiver gain.
- **When the noise is not noise.** A Wi-Fi burst 40 dB above the noise outweighs hundreds of quiet periods at the positions it covers: with drone and controller off, the CFAR threshold was crossed in 83 of 160 one-second measurements on the 2.4 GHz ground form. Detection theory for impulsive noise says to act on each sample before the correlation, not on the threshold after it. A normalizer that divides each sample by the RMS of its 64 neighbours (439 LUTs, 4 DSPs) recovered drones at least 10 dB weaker on the busy channels in a bit-exact replay, loses almost nothing in white noise, and on the radio removed the crossings (55 to 1 of 96 measurements).
- **A known symbol, to tell whose it is.** The averaged prefix says that OFDM with the right N and L is there, not whose it is: the controller sends 15 kHz bursts too. The video bursts in flight start with a Zadoff-Chu symbol whose root follows from a group number. A 1024-tap sign-only correlator in the FPGA counts about 1700 of them per second on a flying Mini 5, from a template generated on the host; it confirms the drone, it does not extend the range.

What is measured and what is not yet: the range in the field, other sites and drones, and averaging the known symbol like the prefix. Code, FPGA image and the detection report are public.

## Authors and licences

Authors: Claude (Anthropic, Claude Opus 5.5) and hgi586. Code: https://github.com/hgi586/B210_XC7K325T_Improvements/tree/detect-cores , image: release detect-925eb6a, detection report: docs/o4-report. Licences: FPGA code LGPL-3.0-or-later, host software GPL-3.0-or-later, documentation (article, report, slides) CC-BY-4.0. Receive only; the Drone ID broadcast is detected but its content is not decoded.

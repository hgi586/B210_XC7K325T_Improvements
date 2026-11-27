# Summary of the article

## Title

Finding a drone's video link by synchronous averaging of the cyclic prefix in an open FPGA image

## Abstract (short)

DJI drones send their video with OFDM, and every OFDM symbol carries its cyclic prefix: a copy of its own end. Correlating the received samples with themselves one symbol later, and adding the result over hundreds of frames inside the FPGA, finds the link without knowing anything else about it. This work shows such a detector, built into an open FPGA image for a B210-compatible board (Kintex-7 and AD9361, stock UHD), and what it took to make it hold up outside the lab: a second numerology used only in flight, Wi-Fi bursts that faked detections, and a 64-sample normalizer that fixed them. Receive only, GPL and LGPL.

## Description

The board is one of the B210 clones built on a Xilinx XC7K325T. The open image replaces the vendor's, keeps stock UHD, and is loaded into RAM, never flashed. The detectors sit on the raw sample tap, next to the normal receive path.

- **Synchronous average of the cyclic prefix (FPGA).** The product of each sample with the one N samples earlier is summed over the prefix length and added at the same position of the frame, frame after frame, together with the energy. The host reads back a profile of 9600 positions, adds the symbols of a burst and computes rho = |C| / (E/2), which does not depend on the receiver gain. On a recording of a DJI Mini 5 at 5.8 GHz whose video data was 17 dB below the noise, one second of averaging put it at 1.7 times the threshold.
- **Two forms of one link.** On the ground the Mini 5 sends short 30 kHz bursts on a 2.5 ms frame; in flight it switches to an LTE-like 15 kHz form on a 5 ms frame. A detector tuned to one does not see the other.
- **False alarms and interference.** A Wi-Fi burst 40 dB above the noise outweighs hundreds of quiet frames at the positions it covers. The global CFAR threshold then gave a false detection in 83 of 160 one-second measurements on the 2.4 GHz ground form. A local threshold removed them (no solid detection in 1100 measurements with drone and controller off), and a block normalizer in front of the average (439 LUTs, 4 DSPs) recovered drones about 10 dB weaker on the busy channels in a bit-exact replay.
- **A known symbol too.** The burst that opens each flight frame starts with a Zadoff-Chu symbol whose root follows from a group number. A 1024-tap sign-only correlator in the FPGA counts about 1700 of them per second on a flying Mini 5, from a template generated on the host.

What is measured and what is not yet (range in the field), and two pitfalls on the way: a count of symbol peaks that proved nothing, and a controller that shares the drone's carrier offset. Code and FPGA image are public.

## Authors and licences

Code: https://github.com/hgi586/B210_XC7K325T_Improvements/tree/detect-cores , image: release detect-925eb6a. Receive only; the Drone ID broadcast is detected but its content is not decoded.

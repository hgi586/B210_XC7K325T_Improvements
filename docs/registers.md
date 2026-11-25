# Register map

The added blocks sit on **radio 0's user settings bus**, reachable from stock
UHD with the `enable_user_regs` device argument:

```cpp
auto usrp = uhd::usrp::multi_usrp::make("type=b200,enable_user_regs");
auto regs = usrp->get_user_settings_iface(0);
regs->poke32(N * 4, value);        // write register N
uint64_t v = regs->peek64(N * 8);  // read readback N
```

The authoritative description is the header comment of each HDL file.

## GNSS / PPS telemetry, `fpga/top/b200/gnss_pps_telemetry.v` (v1.8)

Tick counts are in radio clock cycles (= the master clock rate) unless noted.

### Write

| N | Name | Bits |
|---|---|---|
| 0 | CTRL | [0] GPS UART RX pin: 0 = B14 (default), 1 = A14 · [1] drive GPS UART TX on the other pin (default 0) · [2] TX from the host bridge instead of UHD's UART · [3] feed the GPS UART to UHD's GPSDO path (set automatically after a successful auto-configuration) · [4] oscillator monitor reference: 0 = GPS PPS, 1 = SMA PPS · [5] CIC droop compensation off, both RX channels (default 0 = on; v1.7+) · [7:6] wideband filter profile at decimation 1, both RX channels: 0 = off (default), 1–3 (v1.8+) · [31:16] UART bit time in 100 MHz cycles (default 2604 = 38400 baud; 0 = UHD's value) |
| 1 | CLEAR | Any write clears counters and the RX ring |
| 2 | TXBYTE | [7:0] byte to send through the host UART bridge |

Don't set CTRL[1] unless the pin it drives shows zero toggles (readback 5):
driving a pin the GPS module also drives is contention. `gnss_status
--ubx-probe` does this check for you.

### Readback

| N | Contents |
|---|---|
| 0 | `{"K7OP", major[15:0], minor[15:0]}` |
| 1 | `{gps_pps_edges, ext_pps_edges}` since clear |
| 2 | `{gps_pps_period, ext_pps_period}` ticks between the last two edges |
| 3 | `{gps_pps_age, ext_pps_age}` ticks since the last edge (saturates) |
| 4 | `{gps_pps_width, ext_pps_width}` high time of the last pulse |
| 5 | `{a14_toggles, b14_toggles}` |
| 6 | `{0, CTRL}` |
| 7 | `{0, ext_valid, gps_valid, pps_ext, pps_gps, b14, a14}`: live levels and PPS health (valid = consistent period, not overdue) |
| 8 | `{a14_min_run, b14_min_run}` shortest level in ticks: baud = master clock / min_run |
| 9 | `{0, rx_total}` bytes received by the bridge since clear |
| 10 | `{0, autocfg_status}` GPS auto-configuration `{nak, ack, sent, skipped}` |
| 11 | `{gps_missed, gps_bad, ext_missed, ext_bad}` 16 bits each: missing pulses and irregular edges since clear |
| 12 | `{good_edges[15:0], tick_sum[47:0]}` oscillator monitor: 100 MHz cycles summed over good PPS periods. Read twice: error = Δsum / (Δedges × 10⁸) − 1 (both wrap) |
| 13 | `{0, last_period}` last good PPS period in 100 MHz cycles |
| 16–47 | RX ring: 256 bytes from the GPS UART, readback 16+i = bytes 8i..8i+7 |

## ADC overload monitor, `fpga/top/b200/adc_monitor.v` (v1.0)

Raw AD9361 samples (the samples the DDC gets), both data slots. Slot n is
radio n, i.e. UHD channel n; with one channel streaming both slots carry it.
(Before the `b200_io` two-channel word-order fix, UHD channel 0's antenna
showed up in slot 1 with two channels; see technical-notes.md.)

| N | Write | Readback |
|---|---|---|
| 64 | CLEAR (any write) | `{"ADCM", major, minor}` |
| 65 | THRESH [11:0], default 2047 (full scale) | slot 0: `{over_count[31:0], 3'b0, sticky, peak[11:0], 4'b0, thresh[11:0]}` |
| 66 | | slot 1, same layout |
| 67 | | `{0, samples[47:0]}` samples since clear |

`peak` is the largest |I| or |Q| (0..2048); `over_count` counts samples with
|I| or |Q| ≥ THRESH; `sticky` is set by the first such sample.

## Signal detectors, `fpga/top/b200/detect_monitor.v` (v1.1)

`ofdmdet_core` (cyclic-prefix delay-and-correlate with a frame profile in
block RAM) and `pwrdet_core` (average power, peak, clipping, threshold), the
same cores as the RFNoC blocks of `rfnoc-ofdmdet` and `rfnoc-pwrdet`
(`fpga/lib/detect/`). They take one data slot of the raw samples (slot n =
UHD channel n), as sc16 (16 × the 12-bit value). `radio_rst` resets the
configuration too: reconfigure after a master clock rate change.

The B210 FPGA has no DC or IQ correction: those are done in the AD9361 (BB
DC tracking and RX quadrature tracking), which UHD enables by default. Keep
them on (`set_rx_dc_offset(true)`, `set_rx_iq_balance(true)`, or do not call
them). Measured at 915 MHz, 17 dB gain, no signal: with DC tracking off the
AD9361's DC (about 210 sc16, 13 LSB of 12 bits, on UHD channel 0) is 60×
the noise power and dominates the tap: ofdmdet reads rho ≈ 0.98 on noise
alone and pwrdet reads the DC. With it on, rho ≈ 0.02 and pwrdet agrees
with the streamed samples within 1 %.

Numerology for the DJI video downlink (`STEP` = 4 × rate / 15.36 MSa/s, so the
profile is 9600 entries, 137 per symbol, at every rate):

| Rate (MSa/s) | N | L | PERIOD_INT (2.5 ms) | STEP |
|---|---|---|---|---|
| 15.36 | 512 | 36 | 38400 | 4 |
| 30.72 | 1024 | 72 | 76800 | 8 |
| 61.44 | 2048 | 144 | 153600 | 16 |

| N | Write | Readback |
|---|---|---|
| 96 | CTRL: bit0 start an ofdmdet run, bit1 stop, bit2 clear pwrdet stats, bit3 reset the pwrdet average | `{"DETM", major, minor}` |
| 97 | CONFIG: [0] slot (0: rx0, 1: rx1), [1] strobe on fp_gpio, [4:2] its pin (0–7), [5] strobe source (0: pwrdet `over_now`, 1: ofdmdet frame start, 64 samples), [6] block normalizer on the ofdmdet input (v1.1) | `{NMAX_LOG2[7:0], LMAX_LOG2[7:0], POS_LOG2[7:0], NORM_WLOG2[7:0], 0, config[6:0]}` (NORM_WLOG2 = 0 in v1.0) |
| 98 | N, 1 .. 4096 (default 512) | `{frame_count[31:0], 0, saturated, done, running}` |
| 99 | L, 1 .. 1024 (default 36) | t0: device time of the run's first sample |
| 100 | PERIOD_INT, ≥ 8 (default 38400) | fetched entry `{C.im[31:0], C.re[31:0]}` |
| 101 | PERIOD_FRAC [15:0] (default 0) | `{valid, 0, addr[15:0], E[31:0]}` of the fetched entry |
| 102 | STEP [7:0], ≥ 1 (default 4) | `{N, L}` |
| 103 | PROFILE_LEN, 1 .. 16384 (default 9600) | `{PERIOD_INT, 0, PERIOD_FRAC}` |
| 104 | NUM_FRAMES, 0 = until stopped (default 400) | `{STEP, PROFILE_LEN}` |
| 105 | SHIFT [5:0] (default 10) | `{NUM_FRAMES, SHIFT}` |
| 106 | PROF_ADDR: fetch this profile entry into readbacks 100–101 | |
| 112 | PWR_AVG_SHIFT [3:0] (default 10) | `{peak_power[31:0], avg_power[31:0]}` |
| 113 | PWR_THRESH (default 0xFFFFFFFF: never) | `{over_events[31:0], clip_count[31:0]}` |
| 114 | PWR_CLIP [15:0], sc16 units (default 32000) | `{0, clip_sticky, over_sticky, over_now, sample_count[31:0]}` |
| 115 | | device time of the last rising edge of `over_now` |
| 116 | | `{AVG_SHIFT, THRESH}` |
| 117 | | `{0, CLIP}` |

A run: write 98–105, write 1 to 96, poll 98 until `done`, then for each entry
write its address to 106 and read 101 (until `valid`) and 100. t0 is the
`vita_time` of sample n = 0 of the run, on the raw tap; the host stream has a
constant extra delay through the DDC (droop compensation, wide-band FIR), to
calibrate once. The frame-start strobe is the way to check it on a scope.

**Block normalizer (v1.1, `fpga/lib/detect/blocknorm.v`)**: with CONFIG bit 6
the samples going to ofdmdet are divided by the root of the power summed over a
64-sample window centred on them, so a strong interference burst weighs no more
than its duration (`docs/detect-web.md`). pwrdet keeps the raw samples. Bit 6
off (reset value) leaves ofdmdet exactly as in v1.0.

* Every CONFIG write restarts the normalizer (zero history). The first samples
  are zeros or normalized over a short window: write CONFIG first, then at
  least 128 sample clocks later start the run.
* The output has a fixed mean power, 2^28 / 64 over a window, whatever the
  input: a run's SHIFT follows from that, no longer from pwrdet's peak, and
  with the normalizer on E no longer measures the input level.
* Normalized samples reach ofdmdet 42 clocks late (10 pipeline, 32 window); t0
  is corrected, the frame-start strobe is not.
* The window is 64 raw samples: 4.2 µs at 15.36 MSa/s, 1 µs at 61.44 MSa/s.

## Zadoff-Chu correlator, `fpga/top/b200/zc_monitor.v` (v1.0)

A programmable 1024-tap correlator on the raw samples of one data slot (slot n
= UHD channel n), for the first symbol of a known burst: the DJI O4 flight
form starts its bursts with a Zadoff-Chu symbol and repeats it every 0.5 ms
slot (`docs/detect-web.md`). The host learns the template from samples streamed
through UHD and writes it here. Samples and template are reduced to the signs
of I and Q, so the result does not depend on the gain and a strong
interference burst weighs no more than noise.

For the window ending at sample n (tap k against sample n − 1023 + k), with a,
b the sign bits of the sample's I, Q and c, d those of the tap (1 = negative):
re = 1024 − pc(a⊕c) − pc(b⊕d), im = pc(a⊕d) − pc(b⊕c), mag2 = re² + im²
(1048576 for a perfect match; noise alone is exponential with mean 1024). An
event is a local maximum of mag2 over THRESH, at least HOLDOFF + 1 samples
after the previous one; its time is the vita_time of sample n, the last sample
of the matched window (the template's last tap).

| N | Write | Readback |
|---|---|---|
| 128 | CTRL: bit0 enable (level), bit1 clear count, max and FIFO, bit2 pop the FIFO head | `{"ZCDT", major, minor}` |
| 129 | CONFIG: [0] slot | `{TAPS_LOG2[7:0], FIFO_LOG2[7:0], 0, slot, enable}` |
| 130 | THRESH on mag2 (default 24000: about 1e-10 false events per sample in noise) | `{event_count[31:0], 0, overflow (bit 16), 0, fifo_count[7:0]}` |
| 131 | HOLDOFF [15:0] samples (default 256) | `{max_mag2[31:0], mag2 now[31:0]}` |
| 132 | TMPL_ADDR: template word (16 taps per word, 0 .. 63) | vita_time of max_mag2 |
| 133 | TMPL_DATA: taps 16a .. 16a+15, a = TMPL_ADDR, which then increments: bit 2j = sign of I of tap 16a+j (1 = negative), bit 2j+1 = sign of Q; tap 0 is the earliest sample | FIFO head: vita_time |
| 134 | | FIFO head: `{re[15:0], im[15:0], mag2[31:0]}` |
| 135 | | `{THRESH[31:0], 0, HOLDOFF[15:0]}` |
| 136 | | `{TMPL_ADDR, template word at TMPL_ADDR}` |

Reading events: while readback 130 shows fifo_count > 0, read 133 and 134, then
write 0x5 to 128 (enable + pop). The FIFO holds 32 events; when it is full,
new events still count (event_count) but set the overflow flag and are lost.
radio_rst resets everything, the template included: reload it after a master
clock rate change.

Registers 160–255 are reserved for future blocks.

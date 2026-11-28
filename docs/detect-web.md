# Signal detector: web interface (`tools/detect_web/`)

A receive-only host program for the detector image (`detect_monitor.v`,
registers 96–117 in `registers.md`). It tunes the radio over a list of
frequencies, runs the FPGA's cyclic-prefix detector (`ofdmdet_core`) for a
number of averaging periods at each one, reads the profile back over USB and shows
what it found in a web page.

Two periods of the link and one of the detector must not be confused: the **ground
frame** (2.5 ms, 30 kHz spacing, drone on the ground), the **flight frame** (5 ms, 15 kHz)
and the **averaging period** over which the FPGA adds up the correlation (the ground frame
for `o4_10`, the 0.5 ms flight slot for `o4_vol`, the registers' PERIOD).

| File | Contents |
|---|---|
| `b210det.py` | Driver: `Radio` (UHD, registers, one dwell), `analyse()` (host chain), `Scanner` (sweep thread), numerology presets |
| `server.py` | HTTP server (Python standard library only) and JSON API |
| `static/` | The page (`index.html`, `app.js`, `style.css`), in French |
| `loop_selftest.py` | End-to-end test on an RF loop: transmits synthetic DJI O4 bursts and detects them |

## Running it

```bash
export UHD_IMAGES_DIR=$HOME/uhd_images        # the clone's FX3 firmware
python3 tools/detect_web/server.py --fpga /path/to/b210_k7_detect.bin
```

then open <http://127.0.0.1:8080/>. The image is loaded into the FPGA's RAM
(`fpga=` device argument), never flashed. Options:

* `--host 0.0.0.0` serves the page to the network. There is no
  authentication: anyone who reaches the port can retune the radio.
* `--port N` (default 8080), `--args serial=...` (extra UHD device arguments).
* `--log FILE` appends every dwell's result (without the plot) to a JSON-lines
  file.
* `--loop-tx MHZ [--loop-tx-gain G]`: test only, **transmits** synthetic O4
  bursts on TRX2 while detecting; needs the RF loop (TRX2 → attenuator → the RX
  port). Set the clock correction to 0 ppm: TX and RX share the clock.

Requirements: UHD 4.x with its Python bindings, NumPy. Nothing else.

## Field measurements without the page (`field.py`)

For a laptop on battery: terminal only, no browser, same driver.

```bash
field.py scan  --fpga IMG --port RX1 --band 2.4          # noise per channel, drone off
field.py watch --fpga IMG --port RX1 --freq 2477.5 --dwells 8 --delay 120
field.py sweep --fpga IMG --port RX1 --band 2.4 --preset o4_vol   # one pass, one dwell per channel
field.py attn  --fpga IMG --port RX1 --freq 2477.5 --steps 0,10,20,30,39 --dwells 4
```

`scan` reads pwrdet (1 ms average) for 0.5 s per channel: the floor (median),
the mean power and the share of time 10 dB over the floor. `watch` prints one
line per dwell: peak over threshold, "DÉTECTÉ" or "douteux" (under 1.25
times the thresholds, or does not survive without its strongest symbol; not
counted), rho and the mean power of
the run; in the ground mode also the SNR and the clock error estimated from the
carrier offset (burst centred on the LO). `--preset` (default `o4_both`: each
step runs the flight form `[vol]` then the ground form `[sol]`; `o4_vol` or
`o4_10` for one only) and `--seconds` (default 1 per form: 2000 slots in
flight, 400 ground frames on the ground) set the numerology and the averaging time. `--fake`
runs without a radio (synthetic results, `fake_radio.py`), for testing.

The `[vol]` lines of `watch`, `sweep` and `attn` end with the event count of the FPGA's
Zadoff-Chu correlator over the dwell (`ZC n évén. max m`, m = 1 for a perfect match),
programmed with the generated symbol of `--zc-group` (default 29, Mini 5). `field.py zc
--freq MHZ` (drone flying) tells which of the 30 groups is on the air; see "Zadoff-Chu
correlator" below. `attn` asks for
the total attenuation in place at each step (any value, so pads add up: 3,
6, 10, 20 dB and several 6 dB ones; Enter takes the next suggested step) and
measures it. Every dwell goes to `--log` (JSON lines)
with its label and attenuation. Set `UHD_LOG_CONSOLE_LEVEL=warning` to keep
UHD's start-up lines out of the prompts.

`field.py distance --freq MHZ --ab` follows one flying drone live (`distance.py`): one line
per cycle of about 3.2 s (flight form, normalizer off then on), a bell when the drone is
lost or found again, until a key: `b` (low battery), `x` (controller disconnected) or
`q`; the measurement in progress is abandoned. D and H of the controller's screen + Enter
note the position (`120 h30`, `120` for D only, `h30` for H only; the other keeps its value);
the straight distance sqrt(D² + H²) is added, D taken as horizontal; the end lists what was
seen per position noted. While the flight form is lost,
the ground form is tried every third cycle. Status of a line: **DRONE** (Zadoff-Chu events
of its video), **drone probable** (solid detection with its carrier offset only, learned
while near), **AUTRE** (solid, another offset), **signal non identifié** (offset not learned
yet) or **RIEN**. The controller next to the receiver sends 15 kHz bursts too, with the same
offset on one of its channels in three, hence "probable". Logged as `kind: dwell` with
`distance_m`, `hauteur_m`, `droite_m` and `status`, `kind: distance` (marks) and `kind: distance_fin` (reason). The
classification is checked by `test_distance.py`; the live display on the radio without
drone and with the fake radio, **not yet with a drone**
(without one, up to 3 Zadoff-Chu events in one measurement were seen; 20 make a DRONE).

## Another host computer (Raspberry Pi 5): `host_bench.py`

The detection itself runs in the FPGA, so a smaller host does not change the
sensitivity; it changes how long a dwell takes (the profile is read back one
entry at a time over USB control transfers) and what can be streamed or
recorded. `host_bench.py` measures that on any host, receive only:

```bash
UHD_IMAGES_DIR=~/uhd_images python3 tools/detect_web/host_bench.py --fpga IMG \
    --stream --disk /path/to/the/capture/disk --json host.json
```

Reference, this laptop (i7-1185G7, UHD 4.9, image dfabf60):

| Measure | Value |
|---|---|
| benchmark_rate 15.36 / 30.72 / 61.44 MSa/s, 10 s | no drop, no overrun |
| Register reads / writes | 10 700 / 17 500 per second (0.093 / 0.057 ms) |
| Flight-form dwell (1 s) | 1.82 s: acquisition 1.31 s, readout 0.50 s (1920 entries) |
| Ground-form dwell (1 s) | 3.70 s: acquisition 1.09 s, readout 2.61 s (9600 entries) |
| Sweep of 42 frequencies | 3.9 min both forms, 1.3 min flight form only |
| Host analysis | 1 ms (flight), 10 ms (ground); Zadoff-Chu learning 0.03 s |
| pyuhd at 15.36 MSa/s, 3 s | complete |
| Capture disk | 748 MB/s (61.44 MSa/s needs 246) |

On a Raspberry Pi 5 (Raspberry Pi OS 64-bit): `sudo apt install uhd-host
python3-uhd python3-numpy`, the official 27 W supply (so the USB ports give
1.6 A; the B210 draws about 0.9 A), the B210 on a blue USB 3 port, and a copy
of `tools/detect_web/`, the image and `~/uhd_images` (the clone's FX3 files).
If that UHD refuses the image (FPGA compatibility number), build UHD 4.9 from
source. Nothing else is needed (numpy only, no scipy).

## The page

Settings (**Appliquer**: the dwell in progress is dropped and the list starts
again with the new settings; changing the signal or the input also clears the
results; only the frequencies of the present list are shown):

* **Signal recherché**: the numerology preset (table below), DJI O4 10 MHz by
  default. Changing it may change the master clock rate; the driver
  reprograms the detector on every dwell, so this is safe.
* **Entrée du B210**: RX1, RX2 (default), TRX1 or TRX2 in reception. RX1/TRX1
  are UHD channel 0, RX2/TRX2 channel 1; the detector takes the slot of the
  same channel.
* **Gain RX**, **Périodes moyennées** (averaging periods added up by the FPGA per dwell,
  default 2000 = 1 s of 0.5 ms flight slots, 400 for the 2.5 ms ground frame), **Correction d'horloge** (ppm,
  below), **Fausses alarmes** (CFAR false-alarm probability per profile
  position, default 1e-6).
* **Fréquences centrales**: MHz, as ranges `start-stop:step` and/or single
  values. The band buttons fill the DJI bands (2.4, 5.8, 5.2 GHz) on the x.5 MHz
  raster with the preset's step, chosen so that every channel lies entirely
  inside one dwell's sampled band.

**Délai avant le début des mesures** (s, default 0): the sweep or the watch
starts that long after the button, for someone alone who has to walk to the
drone and take off. The server keeps the countdown (closing the page does not
cancel it); **Arrêter** cancels it.

Buttons: start / stop the sweep (it repeats until stopped), watch one frequency
(**Surveiller**: repeated dwells on it; also by clicking a bar of the
overview or a row's button), clear the results.

Display:

* **Vue d'ensemble**: per frequency, the best peak over its threshold (log
  scale; red = detection). Click a bar to watch that frequency.
* **Dernière mesure**: rho, summed over the K symbols, along one averaging period and the threshold (per
  position: the higher of the global and the local one), with
  the dwell's noise level, ADC peak and timings. Warnings for ADC overload,
  profile saturation and unreadable entries.
* **Observations**: the latest dwell at each frequency: detection, rho, peak
  over threshold, SNR, signal and noise level, ADC peak, carrier offset.
* **Détections**: every detection, newest first, with its position in the
  averaging period and its reliability (solide / douteuse, see below). For the DJI presets,
  two bursts 2007.6 µs apart are labelled video (drone) and controller. Which
  of the two is which was inferred with both ends on, not checked with only one
  on: see "Reliability" below.

Levels are in dBFS (full scale = an sc16 sample of magnitude 32768), not
calibrated in dBm. SNR is over the whole sampled band (15.36 MHz for the 10
MHz preset), so 2.3 dB below the SNR in the 9 MHz the O4 video occupies.

## One dwell

1. Tune (`set_rx_freq`), wait 30 ms (LO lock; the AD9361 DC tracking settles
   in about 5 ms after a retune of less than 100 MHz, see technical-notes).
2. Levels over 50 ms: pwrdet average and peak power, ADC monitor peak.
3. SHIFT: the smallest that keeps an entry below 2^30 if every averaging period carried
   the measured peak power over the whole L window (about 10 dB of headroom
   over a burst's average power). If the run still saturates, it is repeated
   with SHIFT + 3.
4. ofdmdet run: N, L, the averaging period corrected by the ppm setting
   (PERIOD_INT + PERIOD_FRAC / 65536 samples), STEP, PROFILE_LEN, the number of
   averaging periods.
5. Profile readout: 9600 entries × (1 write + 2 reads) over USB, about 2.6 s.
   This, not the acquisition, sets the sweep speed: one dwell of 400 ground frames of
   2.5 ms takes about 3.7 s, a sweep of both DJI bands (42 frequencies) about
   2.6 min.
6. Host chain (`analyse()`): the same steps as rfnoc-ofdmdet
   `sim/host_chain.py` (sum over K symbols, ordered-statistic CFAR, grouping
   of spikes whole symbols apart), with two additions:
   * **Stationary part removed.** Before the sum over the symbols, the complex median of C
     over the averaging period is subtracted from every entry. A tone or DC residue in the
     band gives the same lag-N correlation at every position; averaged over
     hundreds of periods it does not average out, and since the CFAR assumes a
     zero-mean statistic it raised the threshold about 12-fold (0.13 instead of
     0.011 at 400 ground frames on the loop). This is what the "spurs notched" test of
     the DC tracking study measured on streamed samples (the ±1 MHz pair and
     the near-DC hump), done here on the profile. Bursts cover less than half
     the ground frame, so the median does not see them.
   * **Self-masking.** A strong burst leaves partial-sum peaks inside its own
     K symbols; detections that start within K symbols (+10 µs) of a stronger
     one are dropped. The DJI controller burst is 492 µs or more from the video,
     outside the mask.

   SNR: from rho (S / (S + N) for a burst present in every averaged period) on
   weak bursts, from the energy excess over the median above +3 dB, where rho
   levels off near 0.95.

## Clock correction (ppm)

The FPGA averages at a fixed period. The transmitter's ground frame, counted in
this receiver's samples, is (1 + d) × 2.5 ms, d the relative clock error. Over
400 ground frames, 1 ppm of error smears a burst by 15 samples (the CP window is 36),
so d must be known within about ±0.5 ppm. The default −3.75 ppm is what all
four Mini 5 captures gave with this receiver (its own error is about 3.8 ppm,
O4 report). Use 0 ppm on the RF loop. With fewer ground frames the setting matters
less (40: 1.5 samples per ppm).

## Presets

The default, **DJI O4 in flight + on the ground** (`o4_both`), runs the two
10 MHz forms one after the other at each frequency (same sample rate, so no
master clock change): about 1.6 + 3.8 s per frequency. The page then shows one
row per frequency and form (column Mode), and the overview the best of the
two. Why the drone picks one form or the other is not established: flight vs
ground, or link adaptation (a longer symbol and cyclic prefix for a harder
channel). An attenuator in front of our receiver does not change the drone's
own link, so the form can only change with the drone's geometry or channel;
sweeping both covers either case. `server.py --fake` runs the page without a
radio.

| Preset | Rate (MSa/s) | N | L | Averaging period | K | Step (MHz) | Tested |
|---|---|---|---|---|---|---|---|
| DJI O4 in flight 10 MHz (default, `o4_vol`) | 15.36 | 1024 | 72 | 0.5 ms slot | 7 | 5 | Mini 5 in flight, park captures (below) |
| DJI O4 in flight 20 MHz (`o4_vol_20`) | 30.72 | 2048 | 144 | 0.5 ms slot | 7 | 9 | assumed: 20 MHz flight mode not captured |
| DJI O4 on the ground 10 MHz (`o4_10`) | 15.36 | 512 | 36 | 2.5 ms | 12 | 5 | Mini 5 captures (host model); RF loop (below) |
| DJI O4 on the ground 20 MHz | 30.72 | 1024 | 72 | 2.5 ms | 12 | 9 | Mini 5 captures (host model) |
| DJI O4 on the ground 40 MHz | 61.44 | 2048 | 144 | 2.5 ms | 12 | 18 | never captured: numerology assumed |
| LTE 5 MHz | 7.68 | 512 | 36 | 0.5 ms slot | 7 | 2 | no |
| LTE 10 MHz | 15.36 | 1024 | 72 | 0.5 ms slot | 7 | 4 | no |
| LTE 20 MHz | 30.72 | 2048 | 144 | 0.5 ms slot | 7 | 9 | no |

LTE: the first symbol of each slot has a longer CP (by 8 samples at 15.36
MSa/s), so the sum over the 7 symbols is off by 2 entries on that symbol. All presets
run on the radio without errors and without detections on the terminated loop
(1 s dwells at 2440 MHz).

## The DJI O4 video changes form in flight

Found in the park test of 2026-11-20 (Mini 5, RC 2, drone hovering at about
67 m altitude, 87 m from the radio, video set to 2467.5 then 2438.5 MHz on
the RC 2; captures `parc_20261120_1241`, analysis scripts in
`b210-k7-images/baselines/parc-20261120`):

| | On the ground | In flight |
|---|---|---|
| Subcarrier spacing | 30 kHz (symbol 33.3 µs) | 15 kHz (symbol 66.7 µs), normal CP (4.7 µs) |
| Bursts | 12 symbols, one per 2.5 ms ground frame | 0.5 ms slots of 7 symbols; one burst of 1.75-3.7 ms every 5 ms, about 67 % of the time |
| Ground preset (`o4_10`) | 26-48 x threshold | 1.0 x: not seen |
| Flight preset (`o4_vol`, as LTE 10 MHz) | | 20.9 x and 15.1 x (the two captures) |

All the Mini 5 captures the ground presets were designed on show the ground
form. In flight the video level was 16 dB higher, yet the ground preset lost
it, which is what limited the range on 2026-11-19 too. The flight form needs
the same -3.75 ppm (search over the averaging period on both captures: best between -4 and
-3.5 ppm; +-2 ppm costs about 7 %). Its centre is
on the x.5 MHz raster (2466.50 and 2439.51 MHz in these two captures, one
channel away from the values noted for the session; 2467.51 MHz on 21, 24 and 25
November): an earlier version of this page took it as an offset of the signal.

Margin, from the captures with white noise added (equivalent to an attenuator
in front of the receiver), flight preset, 1 s:

| Added attenuation (dB) | 0 | 30 | 40 | 45 | 50 | 55 |
|---|---|---|---|---|---|---|
| 2467.5 MHz (quiet channel) | 19.8 x | 19.5 x | 11.8 x | 5.4 x | 1.7 x | 0.5 x |
| 2438.5 MHz | 15.0 x | 13.5 x | 6.9 x | 1.6 x | 0.8 x | 0.5 x |

about 51 and 46 dB of margin at about 87 m. Averaging over the slot also reads back only
1920 entries (0.5 s instead of 2.6 s), so a sweep is about four times faster.
With a 0.5 ms averaging period the drone fills every profile position two thirds of the
time: there is no noise-only part, so the SNR cannot be estimated from the
profile; the mean power of the run is shown instead, to compare with the floor
measured with the drone off.

### Field measurement of 25 November (image 925eb6a, normalizer off and on)

`mesure_parc.sh` at 2467.5 MHz, gain 40, RX1 (`parc_20261125_0735`; the optional
distance and attenuator steps were not run). Solid detections and median ratio to
the threshold, each measurement done with the normalizer off and on:

| State | Form | Off | On |
|---|---|---|---|
| drone and RC 2 off | flight and ground | 0/12 | 0/12 |
| on the ground | ground | 4/4, 41.8 x | 4/4, 40.0 x |
| on the ground | flight | 0/4 | 0/4 |
| in flight | flight | 3/3, 36.8 x | 3/3, 32.7 x |
| in flight | ground | 0/3 | 0/3 |

Offsets steady within 25 Hz per form (confirmed). On this quiet channel the
normalizer lowers the ratio by 4 and 11 % and gains nothing, as expected. It does gain where the video is only partly in
the band and interference is present (sweep in flight, one measurement each):

| Sweep frequency, MHz | Off | On |
|---|---|---|
| 2459.5 | 1.9 x | 27.9 x |
| 2464.5 | 35.9 x | 40.9 x |
| 2469.5 | 31.9 x | 30.7 x |
| 2474.5 | 15.5 x | 20.0 x |
| 2479.5 | nothing | 10.4 x |

(2479.5: bursts of 0.28 ms at 2480 MHz, about -23 dBFS in the capture.) No known
attenuation or distance: not a measured gain in dB.

From 2404.5 to 2454.5 MHz the same sweep gives a solid detection at 10 of 11
frequencies off and 10 of 11 on (1.5 to 8 x). The captures show 15 kHz bursts of the link
itself there: controller bursts hopping on the raster, sync pairs at 2419.5 MHz
and Drone ID at 2414.5, 2429.5 and 2444.5 MHz
(`~/o4_detect/O4_detector_report.md`, section 3.7). Drone and RC 2 off, the same form
gave none in 160 measurements (24 November), but this session has no sweep with the drone off.
So in flight a solid detection means the link is there, not that the video is on that
channel; the strongest ratio is the video.

ZC correlator: learned in flight, 1670 to 1693 events/s at 2467.5, 2464.5 and 2469.5 MHz,
level max 0.85 to 0.90.

## Zadoff-Chu correlator (flight form)

The video bursts in flight start with a Zadoff-Chu symbol of length 601 on 601
subcarriers, DC nulled, root q = floor(601 (group + 1) / 31 + 0.5), **group 29** (root
582) on the Mini 5: the group of the ground form (O4 report, sections 3.1 and 3.7). It
leads the bursts of 53, 40 and 3 symbols; later symbols of the bursts use the same
sequence, so a 1-bit correlator on it fires about 1700 times a second on a flying Mini 5.
Its level above the data is 11 dB on 21 November and 0 dB on the other days.

**The host generates it** (`zc.generate()`), rotated by the carrier offset of the clock
error (ppm x LO) and written to the FPGA at each LO; nothing has to be learned. The video
is taken at the LO. `--zc-group` of `field.py` (default 29; `non`: off) and "Groupe du ZC
vidéo" in the page choose the group. Offline check on the recordings, with the
threshold and holdoff of the FPGA (`parc_20261125_0735/analyse/zcgen`), events per second
over 1 s and best level (1 = perfect):

| Recording | Learned on 25 Nov | Generated, group 29 | LO 1 MHz off | LO 2 MHz off |
|---|---|---|---|---|
| flight 20 Nov, 2466.5 | 1669, 0.87 | 1671, 0.95 | 1680, 1864 | 2257, 3167 |
| flight 20 Nov, 2439.5, busy | 1666, 0.88 | 1671, 0.95 | 1684, 1918 | 2315, 3223 |
| flight 21 Nov, 2467.5 | 1660, 0.87 | 1659, 0.92 | 1674, 1758 | 2018, 3054 |
| flight 24 Nov, 2467.5 | 1672, 0.88 | 1677, 0.92 | 1673, 1953 | 1909, 3304 |
| flight 25 Nov, 2467.5 | 1672, 0.85 | 1676, 0.94 | 1685, 1842 | 2247, 3164 |
| ground 22 Nov; nothing on 25 Nov; RC 2 alone 24 Nov | 0 | 0 | 0 | 0 or 1 |

(Off by 1 or 2 MHz, LO below then above: the level falls to 0.5 and one symbol gives
several events, so the count is no longer a count of symbols; it still tells there is a
video within +-2 MHz.) Groups 0, 5, 21 and 28 give 0 to 2 events. With white noise added
(+10, +15, +20, +25 dB, 0.5 s), learned against generated: 771/807, 90/107, 75/75, 34/41 on
21 November; 801/801, 112/178, 0/0, 0/0 on 20 November.

`field.py zc` (drone flying) tells which group is on the air from 60 ms of samples
(`zc.identify()`): 0.99 to 1.00 for group 29 on three flight recordings, 0.73 with the LO
1 MHz off, at most 0.19 for another group; 0.14 on the ground form and 0.13 without a
drone. It also saves the symbol as received, for a drone that uses none of the 30 groups
(`--zc-group appris`).

`zc_monitor.v` (registers 128-136) is the FPGA side: 1024 taps, signs only
(four 1024-bit popcounts, no multiplier), about 12 700 LUTs and 2 DSPs.
Checked against the bit-exact model (`sw/dsp_models/zcdet_model.py`,
`make -C fpga/sim zc_monitor`: 8 cases on a 64-tap core, synthetic bursts and
a stretch of the flight capture on the 1024-tap core), and on the radio: no
event in 10 s of noise at the default threshold, FIFO, holdoff and device
times as specified, throughput unchanged.

The count itself, on the radio (2026-11-24): random template, ambient noise,
events from the registers against the same correlation computed on the streamed
samples: 32 of 32 (gain 40) and 24 of 24 (gain 65) identical, same sample and
same mag2, none missing and none extra. This needs the DDC's frequency shift
forced to 0 (manual `dsp_freq`): UHD otherwise leaves -0.894 Hz, which rotates
the streamed samples with respect to the tap the correlator reads (constant
delay of 51 samples between the two). Same test with the generated symbols of groups 29 and 5
(2026-11-25, gain 60, threshold 9000): 241 of 241 identical, delay 51.

## Reliability of a detection

* The number of symbol peaks grouped into a detection proves nothing: one
  outlier entry gives 7 "symbols" in the flight form and 12 in the ground form
  through the sum over the symbols alone (an earlier version of this page took 5 or more as
  proof; that was wrong).
* **Two thresholds, both must be passed** (`analyse()`). The global one takes
  one noise level for the whole averaging period (25th percentile of rho). The local one
  (`local_threshold()`) takes the mean of rho² over the neighbours within 3
  symbols, leaving out 2 L around the position and around each whole number of
  symbols. Interference that stands out where it falls raises its own
  neighbours, so it also raises its own threshold.
* **solide** = at least 1.25 times both thresholds (`SOLID`), and still over
  the global one without its strongest symbol. Anything else is **douteux** and
  not counted.
* `field.py watch` and `attn` also print whether the solid detections share
  one carrier offset (within 500 Hz, modulo the subcarrier spacing) in at least
  half of the dwells, 2 or more: CONFIRMÉ / non confirmé. With the earlier
  criterion (global threshold only, 2 x) this test let a steady interferer
  through: 2429.5 MHz, 7 of 10 dwells with one offset, drone and RC 2 off. It
  does not prove a drone on its own.

False alarms, drone and RC 2 off (2026-11-24 16:52-17:41, 55 channels of the
2.4, 5.2 and 5.8 GHz bands, 10 passes in random order, 1 s per form, gain 40,
pfa 1e-6, RX1): dwells with at least one detection.

| Form, band | Dwells | Global >= 1 x | Global >= 2 x | Both >= 1 x | Both >= 1.25 x |
|---|---|---|---|---|---|
| ground, 2.4 GHz | 160 | 83 | 16 | 5 | 0 |
| ground, 5.2 and 5.8 GHz | 390 | 3 | 0 | 1 | 0 |
| flight, 2.4 GHz | 160 | 3 | 0 | 1 | 0 |
| flight, 5.2 and 5.8 GHz | 390 | 5 | 0 | 2 | 0 |

The 1.25 was chosen after seeing this run's maximum (1.22), so its zeros are
not an independent estimate. A second run (18:53-19:51 the same day, same 55
channels, 10 passes in another random order, criterion and code frozen
beforehand) is: **0 solid in 1100 dwells** (12 of 1100 at 1 x; largest 1.17).
0 of 1100 bounds the rate below 0.27 % per dwell at 95 %; 0 of the 160 ground
dwells at 2.4 GHz only below 1.9 %. One site, one afternoon and evening.

Real drone captures with white noise added keep their sensitivity (ground 22
Nov, flight 21 and 24 Nov: still detected at the same noise level, +20 dB over
the mean power).

### Normalizing before the average (offline)

Offline test on recorded samples (no-drone IQ at 2415-2465 MHz, 102 windows of
1 s; drone captures of 21 and 22 Nov added at several levels, 36 windows per
level; scripts and data in `fa_20261124/nl_*`): the nonlinearity is applied to
each sample before the lag product, then the same chain and the same thresholds.

| Ground form | No drone, both >= 1.25 x (max) | Drone -5 dB | -10 dB | -15 dB |
|---|---|---|---|---|
| linear (as built) | 0 (1.23) | 12/36 | 6/36 | 0/36 |
| phase only, x/abs(x) | 0 (1.02) | 36/36 | 36/36 | 28/36 |
| 1 bit I and Q | 0 (1.06) | 36/36 | 36/36 | 27/36 |
| blanker, 3 x median | 0 (0.98) | 36/36 | 36/36 | 27/36 |
| 128-sample block normalization | 0 (1.12) | 36/36 | 36/36 | 30/36 |

(drone level relative to the capture; linear at 0 dB: 27/36.) The flight form
behaves the same (linear 25, 14, 5, 2 of 36 at -10, -15, -20, -25 dB, block
normalization 36, 36, 36, 34). The gain comes from the busy channels; on the two
quiet ones (2417.5 and 2462.5 MHz) it is small. White-noise control, ground
form: phase only loses about 0.5 to 1.2 dB, 1 bit 1.2 to 1.8 dB, block
normalization about 0.

### Bit-exact model of the normalization

`sw/dsp_models/blocknorm_model.py`: sliding power sum over W samples, gain from
a small table (3 mantissa bits, 10-bit entries) and a shift, 16-bit output.
Same data as above, now with a 12-bit ADC, the exact `ofdmdet_core` arithmetic
(checked against `ofdmdet_model.py`) and the shipped host thresholds. Scripts
`fa_20261124/bn_*`.

| Ground form (36 windows per level) | No drone, both >= 1.25 x, of 102 (max) | -5 dB | -10 dB | -15 dB |
|---|---|---|---|---|
| linear (as built) | 0 (1.23) | 13 | 7 | 0 |
| W = 128, table | 0 (1.19) | 36 | 36 | 30 |
| W = 128, power-of-two gain (no multiplier) | 0 (1.16) | 36 | 36 | 30 |
| W = 64, table | 0 (1.16) | 36 | 36 | 29 |
| W = 256, table | 0 (1.21) | 36 | 36 | 29 |
| W = 128, table, causal (no data delay) | 0 (1.19) | 36 | 36 | 29 |

Flight form, -15, -20, -25 dB: linear 14, 5, 2 of 36; W = 64 or 128 with table 36,
36, 34. No flight false alarm >= 1 x (max 1.00). White noise, floors -63 and
-50 dBFS, weak signal: every variant within about 0.2 dB of linear in the
ground form. No saturation. Window length (16 and 32 tested later give the same too: `fa_20261124/bn_short.jsonl`, O4 report C.5), centring and the table matter
little; the gain is on busy channels, about none on 2417.5 and 2462.5 MHz
(ground form, -15 dB). Not covered: multipath, real simultaneous reception.

The Verilog is `fpga/lib/detect/blocknorm.v` (W = 64, table), in front of
`ofdmdet_core` in `detect_monitor.v`, off by default (CONFIG bit 6,
`docs/registers.md`). Simulation: identical to the model on every sample of the
cases of `fpga/sim/blocknorm.py` (W = 16, 64, 128; noise, extremes, impulses, level
steps, restarts) and of 1 048 576 samples of a recording (W = 64, level as streamed by
UHD); `detect_monitor.py` checks the whole path to the profile and t0, with the
normalizer off and on. All 14 deliberate faults were caught. Out of context
on xc7k325t-2, 61.44 MHz: 439 LUT, 307 registers, 4 DSP, no BRAM, slack 13.8 ns
alone; `detect_monitor` 2076 -> 2591 LUT, 10 -> 14 DSP, slack 10.8 ns. The netlist
after synthesis (W = 64, funcsim in xsim) gives the same samples as the model.

**Full image 925eb6a** (2026-11-25): 47218 LUT (23.2 %), 144.5 BRAM, 248 DSP, all
timing met (WNS +0.111 ns, at the FX3 interface as before; radio_clk +3.76 ns, a
reset path of the DDC; worst path into the normalizer +5.7 ns). Loaded in RAM
only; receive-only throughput (`tools/baseline.sh`, up to 1 x 61.44 and 2 x 30.72
MSa/s): no dropped sample.

Host option: `field.py --norm` (`--ab`: every dwell off then on, order swapped each
time, results counted apart), "Normalisation par bloc" in the page, off by
default, refused on an image without it. SHIFT then comes from the fixed output power
and the levels (mean power, floor, signal) from pwrdet readings during the run:
one every 4 ms or more, each averaged over 16384 samples (1.07 ms at 15.36 MSa/s; 4096 in the bench run below), so they
are rougher than those of E.

Bench run, antenna on RX1, gain 40 dB, 2404.5 to 2479.5 MHz, off and on alternating
at each frequency (order swapped every pass), 6 passes, 1 s averaged, data and scripts
in `fa_20261125/`. The radio was not told whether the drone was off; nothing was
confirmed in either setting.

| Form | Normalizer | Runs | Global >= 1 x | Global >= 2 x | Both, max | Both >= 1.25 x | Median global threshold |
|---|---|---|---|---|---|---|---|
| ground | off | 96 | 55 | 19 | 1.13 | 0 | 0.061 |
| ground | on | 96 | 1 | 0 | 0.95 | 0 | 0.011 |
| flight | off | 96 | 2 | 0 | 1.00 | 0 | 0.028 |
| flight | on | 96 | 0 | 0 | 0.90 | 0 | 0.0042 |

The threshold falls by 4 to 17 dB (ground) and 3 to 19 dB (flight) on the channels
with interference, and by 0 to 2 dB on 2464.5 and 2469.5 MHz. That is a drop of the
threshold, not a measured gain in sensitivity: no known signal was present, and
the burst's own rho also changes under interference. Not done: a drone, the
loop, 61.44 MSa/s presets with the normalizer.

Replayed on the logged dwells, earlier criterion (global, 2 x; offsets and ratios only: `rho_loo` did not exist
in the older logs):

| Session | Form | Solid (>= 2 x) | Same offset | Verdict |
|---|---|---|---|---|
| 20 Nov 2467.5 MHz | ground | 5/8 | 5 | confirmed |
| 21 Nov 2465.5 MHz, free and 0/10/20 dB steps | flight | 3/3, 8/8, 4/4, 4/4, 4/4 | all | confirmed |
| 21 Nov 30 dB step | flight | 1/4 | 1 | not confirmed |
| 22 Nov 2465.5 MHz | ground | 8/8 | 8 | confirmed |
| 24 Nov 2467.5 MHz, basement | flight | 8/8 | 8 | confirmed |
| 24 Nov 15:41, 2437.5 MHz | ground | 2/6 | 1 | not confirmed |
| 24 Nov 15:56, 2437.5, 2434.5, 2467.5 MHz | both | 0/24 each | - | nothing |

Switch-off test (2026-11-24 16:31, 2467.5 MHz, ground form, drone and RC 2
linked, motors off; the drone is then switched off with the RC 2 left on):

* linked: one steady burst per ground frame, 13 to 73 x the threshold, carrier offset
  +9.33 to +9.41 kHz in 36 of 37 dwells (the missing one, 16:32:24, had strong
  interference, mean power -44 dBFS), level -55 to -48 dBFS;
* in 5 of those dwells a second, stronger burst (-44 to -36 dBFS) whose offset
  changes; in all but one (16:33:07, not solid) it is at the 2007.6 µs spacing
  from the steady one;
* at 16:33:39 the steady burst is gone while the stronger one is still there
  (one dwell); from 16:33:43 nothing is left at 2467.5 MHz apart from one weak
  2.3 x hit, and the 2.4 and 5.8 GHz sweeps count no detection.

So the steady burst is the drone's, the stronger intermittent one is the RC
2's, the labels "video (drone)" and "controller" hold (one switch-off), and
**within seconds of the drone going off, the steady burst goes**. The RC 2
alone, before any link or after the drone is off, gave no confirmed DJI
detection (4 minutes before, 3 minutes after; a fast hop or a channel not
listened to would be missed).

The 20 of 20 dwells at 15:36, 2437.5 MHz, steady at -1.05 kHz, therefore point
to a drone that was on at that time (same steady behaviour, not the RC's
intermittent one); another DJI drone nearby is not excluded.

The gain: nominal floor minus gain fell from -101.4 (gain 40) to -103.3 (50),
-106.2 (60) and -107.6 dB (76) at 2477.5 MHz (antenna, ambient signals), so gain
60 is about 4-5 dB more sensitive than 40 on a quiet channel; watch the ADC
peak near the drone.

## Results on the RF loop

`loop_selftest.py`: TRX2 → 10 dB → RX2, 2440 MHz, RX gain 17 dB, bursts at
−30 dBFS RMS, 400 ground frames, 0 ppm, image 911c6a8.

| TX gain (dB) | Detections | rho | × threshold | SNR (dB, sampled band) |
|---|---|---|---|---|
| 60 | 1 | 0.94 | 89 | +18.2 (energy) |
| 40 | 1 | 0.40 | 36 | −1.7 |
| 30 | 1 | 0.067 | 6.6 | −11.4 |
| 24 | 1 | 0.020 | 2.2 | −16.8 |
| 20 | 1 | 0.010 | 1.1 | −19.8 |
| 16, 12 | 0 | | | |
| zeros | 0 | | threshold 0.009 | |

The SNR estimates follow the TX gain dB for dB down to −17 dB. The sweep
2427.5–2452.5 MHz in 5 MHz steps finds the 2440 MHz burst in the four windows
that contain part of it, and nothing in the two that do not.

**RX1** (cable moved: TRX2 → 10 dB → RX1, UHD RX channel 0, TX channel 1):

| TX gain (dB) | 60 | 40 | 30 | 24 | 20 | 16 | 12 | 8 | 4 | 0 | zeros |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SNR (dB) | +18.5 | −1.7 | −12.6 | −16.3 | −17.1 | −18.5 | −16.3 | −16.3 | −18.2 | −16.1 | no detection |

Down to 30 dB of TX gain RX1 gives the same figures as RX2. Below, the bursts
stay at about −17 dB whatever the TX gain, even at 0 dB, where the cable
brings nothing: TX channel 1's signal reaches RX channel 0 inside the board.
A sweep shows that the coupling is in baseband, not at RF: with TX fixed at
2440 MHz, the bursts are also found with RX tuned to 2427.5 and 2452.5 MHz,
where the RF signal lies outside the sampled band. Most likely the AD9361's
TX2 → RX1 isolation (not confirmed). It needs the other channel to transmit, so
reception-only use is not affected; it limits loop tests across channels to
about −16 dB SNR. On the same channel (cable on RX1, RX2 listening, TX on
TRX2) no coupling shows up from 60 dB of TX gain down; one weak hit (1.2 ×
threshold) appeared at 0 dB.

Not tested yet: the TRX ports with a signal (they show the same noise level),
a real drone, the 20 and 40 MHz presets and LTE with signals.

This document is licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/).

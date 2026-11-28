# OcuSync 4 analysis programs (RFUAV recordings)

Offline analysis programs used to find the parameters of the DJI OcuSync 4
link with nothing assumed, described in Appendix D.1 of the detection report
(`docs/o4-report`). They were written in Claude chat conversations between
September and November 2026, on a Windows desktop, and run on the RFUAV
recordings (DJI Mini 4 Pro, 100 MSa/s, interleaved float32), before the B210
clone was used. They are kept as they were run: several paths inside them are
still Windows paths (`C:\DroneDatasets\...`), and the shorter scripts take their
input file inside the code. They need Python 3, NumPy and SciPy (Matplotlib for
the plots). Licence: GPL-3.0-or-later, like the other host tools of this
repository.

## Finding the parameters of an unknown OFDM link (nothing assumed)

| Program | Finds | Method |
|---|---|---|
| `ofdm_cp_search.py` | N_FFT, N_cp, symbol period, timing, fractional CFO | Autocorrelation over every lag at once by FFT (van de Beek et al. 1997), then a fine search ±6 lags with a fixed window; N_cp from the width (FWHM) of the CP peak; period from the spacing of the peaks. `--nmin/--nmax` bound the search. |
| `ofdm_burst_scan.py` | Same, per burst, with each burst's own centre and bandwidth | Energy gate, Welch PSD band estimate, recentre and filter, then the same search. Symbol period from the autocorrelation of the CP metric. `--expect-khz` constrains short bursts once long ones have fixed the numerology. |
| `dl_channel_scan.py` | Channel centre over time, channel grid, hops | Averaged periodogram per time slice, runs above the floor. |
| `tdd_phase.py` | Burst period of each burst family, which end transmits it | Period from inter-arrival times, refined iteratively to about 1 ns; phase of each family against the video downlink. |
| `burst_inventory.py` | Every burst: uplink, downlink, unidentified | Segmenter, per-burst channel, ZC test (uplink), lag-256 pilot test (downlink). |
| `burst_structure.py`, `first_symbol_cluster.py` | Burst edges in symbols; the first symbol of each video burst | CP correlation peaks against the sharp energy edge; clustering of first symbols. |

## Finding sequences and pilots

| Program | Finds | Method |
|---|---|---|
| `sync_recover.py` | An unknown sync sequence | Normalised differential Y[k]·conj(Y[k−1]) averaged over bursts per symbol index; a repeated sequence keeps |mean| near 1. |
| `zc_search.py` | Zadoff-Chu root (search) and hit rate (verify) | The DFT of the differential of a ZC is one peak at the root. |
| `zc_locate.py` | Which symbol carries a known ZC | Differential against a stored template, one burst. |
| `pilot_scan.py` | Pilot comb position | Per-subcarrier power and modulus stability. |
| `pilot_values.py` | Whether pilot values are fixed, and their values | Comb differential averaged over bursts. |
| `preamble_search.py`, `preamble_matched_filter.py`, `preamble_power_cycle.py` | A time-domain preamble; power cycle of the first symbol | Burst-to-burst cross-correlation; matched filter on one symbol. |
| `o4_discover.py` | Chirp rate of the symbol before a 12-symbol block | CP comb over 12 symbols, then the differential spectrum. |
| `uplink_dsss_search.py` | 802.11b DSSS | 11-chip Barker correlation. |
| `papr_check.py` | Receiver compression | PAPR and amplitude CCDF against the Gaussian prediction. |

## Detectors (prototypes of what went into the FPGA)

`o4_slotcomb.py`, `o4_detect.py`, `o4_scan.py`, `o4_validate.py`,
`downlink_uplink_detect.py`, `stream_detect.py`, `zc_detect.py`, `zc_stream.py`.

## Checked on 2026-11-28

`ofdm_cp_search.py --selftest` and `ofdm_burst_scan.py --selftest` pass on
this laptop (synthetic signals, no radio). N_FFT is found exactly in all cases
(1024 at 15.36 MSa/s, 4096 at 61.44 MSa/s, 6667 at 100 MSa/s); N_cp from the
peak width is within about 10 % (65 for 72, 278 for 288, 465 for 469). The
other programs were not run here.

Limits stated in the programs: the blind search needs a strong signal (energy
gate 8 dB, the RFUAV recordings are 30–40 dB) and at least about 10 symbols
per burst; the CFO is found modulo one subcarrier.

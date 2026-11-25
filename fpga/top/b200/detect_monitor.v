//
// Copyright 2026 hgi586
//
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Signal detectors on raw AD9361 samples, beside adc_monitor: the same
// ofdmdet_core and pwrdet_core as the RFNoC blocks of rfnoc-ofdmdet and
// rfnoc-pwrdet, with a register wrapper on radio 0's user settings bus.
// radio_clk domain, one sample per clock from the selected data slot.
// rx0/rx1 = {I[11:0], 4'b0, Q[11:0], 4'b0} is already sc16 (I in [31:16],
// Q in [15:0], 16 x the 12-bit value), so it feeds the cores directly.
//
// ofdmdet (cyclic-prefix delay-and-correlate, frame profile in BRAM): the
// host sets N, L, frame period, step and profile length for its sample rate
// (15.36 MSa/s: 512 / 36 / 38400 / 4 / 9600), starts a run, waits for done,
// then reads the profile one entry at a time (write 106, read 100 and 101).
// pwrdet (average power, peak, clipping, threshold) runs all the time.
//
// radio_rst resets everything, including the configuration: reconfigure
// after a master clock rate change (radio_clk stops while it changes).
//
// Register range 96-127 (docs/registers.md).
//
// Write
//   96  CTRL        bit0 start an ofdmdet run, bit1 stop it,
//                   bit2 clear pwrdet stats, bit3 reset the pwrdet average
//   97  CONFIG      [0] data slot (0: rx0, 1: rx1)
//                   [1] drive the strobe on an fp_gpio pin
//                   [4:2] that pin (0..7)
//                   [5] strobe source: 0 pwrdet over_now, 1 ofdmdet frame start
//                       (stretched to 64 samples)
//                   [6] ofdmdet input: 0 raw samples, 1 block-normalized
//                       (blocknorm.v, 2^NORM_WLOG2 samples). A write here
//                       restarts the normalizer (zero history): leave at least
//                       2 x 2^NORM_WLOG2 samples before starting a run.
//                       pwrdet always takes the raw samples
//   98  N           delay, 1 .. 2^NMAX_LOG2 (default 512)
//   99  L           cyclic prefix, 1 .. 2^LMAX_LOG2 (default 36)
//   100 PERIOD_INT  frame period, integer samples, >= 8 (default 38400)
//   101 PERIOD_FRAC [15:0] frame period, fraction (default 0)
//   102 STEP        [7:0] positions per profile entry, >= 1 (default 4)
//   103 PROFILE_LEN entries, 1 .. 2^POS_LOG2 (default 9600)
//   104 NUM_FRAMES  frames per run, 0 = until stopped (default 400)
//   105 SHIFT       [5:0] right shift before accumulation (default 10)
//   106 PROF_ADDR   fetch profile entry [POS_LOG2-1:0] into readbacks 100-101
//   112 PWR_AVG_SHIFT [3:0] IIR time constant 2^n samples (default 10)
//   113 PWR_THRESH  average-power threshold (default 0xFFFFFFFF, never)
//   114 PWR_CLIP    [15:0] |I| or |Q| clip level, sc16 units (default 32000)
//
// Readback (64-bit; UHD: peek64(N * 8))
//   96  {"DETM", major[15:0], minor[15:0]}
//   97  {NMAX_LOG2[7:0], LMAX_LOG2[7:0], POS_LOG2[7:0], NORM_WLOG2[7:0], 25'b0, config[6:0]}
//       (NORM_WLOG2 = 0 and minor = 0 in images without the normalizer)
//   98  {frame_count[31:0], 29'b0, saturated, done, running}
//   99  t0: vita_time of the run's first sample (n = 0), at the antenna side of
//       the normalizer when it is on
//   100 {C.im[31:0], C.re[31:0]} of the fetched entry
//   101 {valid, 15'b0, addr[15:0], E[31:0]}; valid clears on a fetch, sets
//       when the entry is in
//   102 {N, L}
//   103 {PERIOD_INT, 16'b0, PERIOD_FRAC}
//   104 {STEP, PROFILE_LEN}
//   105 {NUM_FRAMES, SHIFT}
//   112 {peak_power[31:0], avg_power[31:0]}
//   113 {over_events[31:0], clip_count[31:0]}
//   114 {29'b0, clip_sticky, over_sticky, over_now, sample_count[31:0]}
//   115 vita_time of the last rising edge of over_now
//   116 {AVG_SHIFT, THRESH} ; 117 {0, CLIP}

module detect_monitor #(
  parameter [7:0] BASE      = 8'd96,
  parameter       NMAX_LOG2 = 12,
  parameter       LMAX_LOG2 = 10,
  parameter       POS_LOG2  = 14,
  parameter       NORM_WLOG2 = 6      // 2 to 7
) (
  input             clk,
  input             rst,
  input             set_stb,
  input      [7:0]  set_addr,
  input      [31:0] set_data,
  input      [7:0]  rb_addr,
  output reg [63:0] rb_data,
  input      [31:0] rx0,
  input      [31:0] rx1,
  input      [63:0] vita_time,
  output reg        strobe,
  output reg [9:0]  strobe_mask       // fp_gpio pin taken over by the strobe
);
  localparam [15:0] VERSION_MAJOR = 16'd1;
  localparam [15:0] VERSION_MINOR = 16'd1;

  localparam [POS_LOG2:0] PLEN_MAX     = 1 << POS_LOG2;
  localparam [POS_LOG2:0] PLEN_DEFAULT = (PLEN_MAX < 9600) ? PLEN_MAX : 9600;

  //---------------------------------------------------------------------------
  // Settings
  //---------------------------------------------------------------------------
  reg  [6:0]          config_r;
  reg  [NMAX_LOG2:0]  reg_n;
  reg  [LMAX_LOG2:0]  reg_l;
  reg  [31:0]         reg_period_int;
  reg  [15:0]         reg_period_frac;
  reg  [7:0]          reg_step;
  reg  [POS_LOG2:0]   reg_plen;
  reg  [31:0]         reg_num_frames;
  reg  [5:0]          reg_shift;
  reg  [3:0]          reg_avg_shift;
  reg  [31:0]         reg_thresh;
  reg  [15:0]         reg_clip;
  reg                 run_start, run_stop, clear_stats, clear_avg;
  reg                 prof_req;
  reg  [POS_LOG2-1:0] prof_addr;

  wire [31:0] wd = set_data;
  wire [NMAX_LOG2:0] n_ok = (wd == 0) ? 1 :
                            (wd > (1 << NMAX_LOG2)) ? (1 << NMAX_LOG2) : wd[NMAX_LOG2:0];
  wire [LMAX_LOG2:0] l_ok = (wd == 0) ? 1 :
                            (wd > (1 << LMAX_LOG2)) ? (1 << LMAX_LOG2) : wd[LMAX_LOG2:0];
  wire [POS_LOG2:0]  p_ok = (wd == 0) ? 1 :
                            (wd > PLEN_MAX) ? PLEN_MAX : wd[POS_LOG2:0];

  always @(posedge clk) begin
    if (rst) begin
      config_r        <= 7'd0;
      reg_n           <= 512;
      reg_l           <= 36;
      reg_period_int  <= 32'd38400;
      reg_period_frac <= 16'd0;
      reg_step        <= 8'd4;
      reg_plen        <= PLEN_DEFAULT;
      reg_num_frames  <= 32'd400;
      reg_shift       <= 6'd10;
      reg_avg_shift   <= 4'd10;
      reg_thresh      <= 32'hFFFFFFFF;
      reg_clip        <= 16'd32000;
      run_start       <= 1'b0;
      run_stop        <= 1'b0;
      clear_stats     <= 1'b0;
      clear_avg       <= 1'b0;
      prof_req        <= 1'b0;
      prof_addr       <= 0;
    end else begin
      run_start   <= 1'b0;
      run_stop    <= 1'b0;
      clear_stats <= 1'b0;
      clear_avg   <= 1'b0;
      prof_req    <= 1'b0;
      if (set_stb) begin
        case (set_addr)
          BASE:          begin
                           run_start   <= wd[0];
                           run_stop    <= wd[1];
                           clear_stats <= wd[2];
                           clear_avg   <= wd[3];
                         end
          BASE + 8'd1:   config_r        <= wd[6:0];
          BASE + 8'd2:   reg_n           <= n_ok;
          BASE + 8'd3:   reg_l           <= l_ok;
          BASE + 8'd4:   reg_period_int  <= (wd < 8) ? 32'd8 : wd;
          BASE + 8'd5:   reg_period_frac <= wd[15:0];
          BASE + 8'd6:   reg_step        <= (wd[7:0] == 0) ? 8'd1 : wd[7:0];
          BASE + 8'd7:   reg_plen        <= p_ok;
          BASE + 8'd8:   reg_num_frames  <= wd;
          BASE + 8'd9:   reg_shift       <= wd[5:0];
          BASE + 8'd10:  begin prof_addr <= wd[POS_LOG2-1:0]; prof_req <= 1'b1; end
          BASE + 8'd16:  reg_avg_shift   <= wd[3:0];
          BASE + 8'd17:  reg_thresh      <= wd;
          BASE + 8'd18:  reg_clip        <= wd[15:0];
          default: ;
        endcase
      end
    end
  end

  //---------------------------------------------------------------------------
  // Sample tap: one register stage (the inputs come from the IOB registers),
  // with the device time of the same sample
  //---------------------------------------------------------------------------
  reg [31:0] y;
  reg [63:0] y_time;
  always @(posedge clk) begin
    y      <= config_r[0] ? rx1 : rx0;
    y_time <= vita_time;
  end

  //---------------------------------------------------------------------------
  // Block normalizer in front of ofdmdet. A CONFIG write restarts it on the
  // first sample of the selected slot (y shows it two cycles after the write).
  //---------------------------------------------------------------------------
  localparam [63:0] NORM_DELAY = 10 + (1 << NORM_WLOG2) / 2;   // blocknorm.v

  wire [31:0] yn;
  reg         cfg_wr_d, norm_restart;
  always @(posedge clk) begin
    cfg_wr_d     <= set_stb && (set_addr == BASE + 8'd1);
    norm_restart <= rst || cfg_wr_d;
  end

  blocknorm #(.WLOG2(NORM_WLOG2)) blocknorm (
    .clk(clk), .restart(norm_restart), .i_tdata(y), .o_tdata(yn));

  wire [31:0] y_det = config_r[6] ? yn : y;

  //---------------------------------------------------------------------------
  // ofdmdet
  //---------------------------------------------------------------------------
  wire               running, done, saturated;
  wire [31:0]        frame_count;
  wire               prof_ack;
  wire [95:0]        prof_data;

  ofdmdet_core #(
    .NMAX_LOG2(NMAX_LOG2), .LMAX_LOG2(LMAX_LOG2), .POS_LOG2(POS_LOG2)
  ) ofdmdet_core (
    .clk(clk), .rst(rst),
    .cfg_n(reg_n), .cfg_l(reg_l),
    .cfg_period_int(reg_period_int), .cfg_period_frac(reg_period_frac),
    .cfg_step(reg_step), .cfg_profile_len(reg_plen),
    .cfg_num_frames(reg_num_frames), .cfg_shift(reg_shift),
    .cfg_pass_en(1'b0),
    .start(run_start), .stop(run_stop),
    .running(running), .done(done), .saturated(saturated), .frame_count(frame_count),
    .rd_req(prof_req), .rd_addr(prof_addr), .rd_ack(prof_ack), .rd_data(prof_data),
    .i_tdata(y_det), .i_tlast(1'b0), .i_tvalid(1'b1), .i_tready(),
    .o_tdata(), .o_tlast(), .o_tvalid(), .o_tready(1'b1));

  // The core takes sample n = 0 in the cycle after start (normalized samples
  // are NORM_DELAY old by then)
  reg        t0_pending;
  reg [63:0] t0;
  always @(posedge clk) begin
    if (rst) begin
      t0_pending <= 1'b0;
      t0         <= 64'd0;
    end else begin
      t0_pending <= run_start;
      if (t0_pending) t0 <= y_time - (config_r[6] ? NORM_DELAY : 64'd0);
    end
  end

  reg [95:0]         prof_q;
  reg [POS_LOG2-1:0] prof_q_addr;
  reg                prof_valid;
  always @(posedge clk) begin
    if (rst) begin
      prof_valid <= 1'b0;
    end else if (prof_req) begin
      prof_valid  <= 1'b0;
      prof_q_addr <= prof_addr;
    end else if (prof_ack) begin
      prof_valid <= 1'b1;
      prof_q     <= prof_data;
    end
  end

  //---------------------------------------------------------------------------
  // pwrdet
  //---------------------------------------------------------------------------
  wire [31:0] avg_power, peak_power, clip_count, over_events, sample_count;
  wire        over_now, over_sticky, clip_sticky;

  pwrdet_core pwrdet_core (
    .clk(clk), .rst(rst),
    .cfg_avg_shift(reg_avg_shift), .cfg_thresh(reg_thresh), .cfg_clip_level(reg_clip),
    .clear_stats(clear_stats), .clear_avg(clear_avg),
    .avg_power(avg_power), .peak_power(peak_power), .clip_count(clip_count),
    .over_events(over_events), .sample_count(sample_count),
    .over_now(over_now), .over_sticky(over_sticky), .clip_sticky(clip_sticky),
    .i_tdata(y), .i_tlast(1'b0), .i_tvalid(1'b1), .i_tready(),
    .o_tdata(), .o_tlast(), .o_tvalid(), .o_tready(1'b1));

  // over_now lags the sample by the core's pipeline (constant, see the docs);
  // the time is that of the sample at the tap when the flag rises
  reg        over_d;
  reg [63:0] over_time;
  always @(posedge clk) begin
    if (rst) begin
      over_d    <= 1'b0;
      over_time <= 64'd0;
    end else begin
      over_d <= over_now;
      if (over_now && !over_d) over_time <= y_time;
    end
  end

  //---------------------------------------------------------------------------
  // Strobe for an oscilloscope on fp_gpio
  //---------------------------------------------------------------------------
  reg [31:0] fc_d;
  reg [5:0]  stretch;
  always @(posedge clk) begin
    if (rst) begin
      fc_d        <= 32'd0;
      stretch     <= 6'd0;
      strobe      <= 1'b0;
      strobe_mask <= 10'd0;
    end else begin
      fc_d <= frame_count;
      if (frame_count != fc_d && frame_count != 32'd0) stretch <= 6'd63;
      else if (stretch != 0) stretch <= stretch - 1'b1;
      strobe      <= config_r[5] ? (stretch != 0) : over_now;
      strobe_mask <= config_r[1] ? (10'd1 << config_r[4:2]) : 10'd0;
    end
  end

  //---------------------------------------------------------------------------
  // Readback
  //---------------------------------------------------------------------------
  always @(posedge clk) begin
    case (rb_addr)
      BASE:          rb_data <= {32'h4445544D, VERSION_MAJOR, VERSION_MINOR};   // "DETM"
      BASE + 8'd1:   rb_data <= {NMAX_LOG2[7:0], LMAX_LOG2[7:0], POS_LOG2[7:0], NORM_WLOG2[7:0], 25'd0, config_r};
      BASE + 8'd2:   rb_data <= {frame_count, 29'd0, saturated, done, running};
      BASE + 8'd3:   rb_data <= t0;
      BASE + 8'd4:   rb_data <= prof_q[63:0];
      BASE + 8'd5:   rb_data <= {prof_valid, 15'd0, {(16-POS_LOG2){1'b0}}, prof_q_addr, prof_q[95:64]};
      BASE + 8'd6:   rb_data <= {{(31-NMAX_LOG2){1'b0}}, reg_n, {(31-LMAX_LOG2){1'b0}}, reg_l};
      BASE + 8'd7:   rb_data <= {reg_period_int, 16'd0, reg_period_frac};
      BASE + 8'd8:   rb_data <= {24'd0, reg_step, {(31-POS_LOG2){1'b0}}, reg_plen};
      BASE + 8'd9:   rb_data <= {reg_num_frames, 26'd0, reg_shift};
      BASE + 8'd16:  rb_data <= {peak_power, avg_power};
      BASE + 8'd17:  rb_data <= {over_events, clip_count};
      BASE + 8'd18:  rb_data <= {29'd0, clip_sticky, over_sticky, over_now, sample_count};
      BASE + 8'd19:  rb_data <= over_time;
      BASE + 8'd20:  rb_data <= {28'd0, reg_avg_shift, reg_thresh};
      BASE + 8'd21:  rb_data <= {48'd0, reg_clip};
      default:       rb_data <= 64'h0;
    endcase
  end

endmodule

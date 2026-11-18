//
// Copyright 2026 hgi586
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Module: pwrdet_core
//
// Description:
//
//   In-line power and overload detector for sc16 samples. The input stream is
//   passed to the output unchanged (combinational pass-through, no added
//   latency). Every sample accepted on the output handshake (i_tvalid &&
//   o_tready) is also fed into a measurement pipeline:
//
//     p        = I*I + Q*Q                       (instantaneous power, U32)
//     acc     += ((p << FRAC_W) - acc) >>> avg_shift   (single-pole IIR)
//     avg      = acc >> FRAC_W                    (average power, U32)
//     peak     = max(p) since last clear
//     clip     = |I| >= clip_level || |Q| >= clip_level
//     over     = avg >= thresh
//
//   The sample format follows RFNoC sc16: tdata[31:16] = I, tdata[15:0] = Q.
//   Average time constant is about 2^avg_shift samples.
//
//   The measurement pipeline is four cycles deep and never back-pressures
//   the stream, so the detector can sit after a radio at full rate.
//
// Parameters:
//
//   FRAC_W : Number of fractional bits kept in the IIR accumulator.
//

`timescale 1ns/1ps
`default_nettype none

module pwrdet_core #(
  parameter FRAC_W = 16
) (
  input  wire        clk,
  input  wire        rst,

  // Configuration
  input  wire [ 3:0] cfg_avg_shift,
  input  wire [31:0] cfg_thresh,
  input  wire [15:0] cfg_clip_level,
  input  wire        clear_stats,   // Pulse: clear peak, counters and sticky flags
  input  wire        clear_avg,     // Pulse: reset the average accumulator

  // Results
  output wire [31:0] avg_power,
  output reg  [31:0] peak_power,
  output reg  [31:0] clip_count,    // Saturating
  output reg  [31:0] over_events,   // Rising edges of "over", saturating
  output reg  [31:0] sample_count,  // Saturating
  output reg         over_now,
  output reg         over_sticky,
  output reg         clip_sticky,

  // Sample stream in
  input  wire [31:0] i_tdata,
  input  wire        i_tlast,
  input  wire        i_tvalid,
  output wire        i_tready,

  // Sample stream out
  output wire [31:0] o_tdata,
  output wire        o_tlast,
  output wire        o_tvalid,
  input  wire        o_tready
);

  localparam ACC_W = 32 + FRAC_W;

  assign o_tdata  = i_tdata;
  assign o_tlast  = i_tlast;
  assign o_tvalid = i_tvalid;
  assign i_tready = o_tready;

  wire xfer = i_tvalid && o_tready;

  //---------------------------------------------------------------------------
  // Stage 1: squares and clip check
  //---------------------------------------------------------------------------

  wire signed [15:0] samp_i = i_tdata[31:16];
  wire signed [15:0] samp_q = i_tdata[15: 0];

  // |x| needs 17 bits to represent |-32768|
  wire [16:0] abs_i = samp_i[15] ? (17'd0 - {samp_i[15], samp_i}) : {1'b0, samp_i};
  wire [16:0] abs_q = samp_q[15] ? (17'd0 - {samp_q[15], samp_q}) : {1'b0, samp_q};

  reg        s1_valid;
  reg [31:0] s1_ii, s1_qq;
  reg        s1_clip;

  always @(posedge clk) begin
    if (rst) begin
      s1_valid <= 1'b0;
      s1_clip  <= 1'b0;
      s1_ii    <= 32'd0;
      s1_qq    <= 32'd0;
    end else begin
      s1_valid <= xfer;
      s1_ii    <= $signed(samp_i) * $signed(samp_i);
      s1_qq    <= $signed(samp_q) * $signed(samp_q);
      s1_clip  <= (abs_i >= {1'b0, cfg_clip_level}) ||
                  (abs_q >= {1'b0, cfg_clip_level});
    end
  end

  //---------------------------------------------------------------------------
  // Stage 2: instantaneous power
  //---------------------------------------------------------------------------

  reg        s2_valid;
  reg [31:0] s2_pwr;
  reg        s2_clip;

  always @(posedge clk) begin
    if (rst) begin
      s2_valid <= 1'b0;
      s2_clip  <= 1'b0;
      s2_pwr   <= 32'd0;
    end else begin
      s2_valid <= s1_valid;
      s2_clip  <= s1_clip;
      // Max is 2 * 2^30 = 2^31, which fits in U32
      s2_pwr   <= s1_ii + s1_qq;
    end
  end

  //---------------------------------------------------------------------------
  // Stage 3: averaging, peak, counters
  //---------------------------------------------------------------------------

  reg  [ACC_W-1:0] acc;
  wire signed [ACC_W:0] diff  = $signed({1'b0, s2_pwr, {FRAC_W{1'b0}}}) -
                                $signed({1'b0, acc});
  wire signed [ACC_W:0] delta = diff >>> cfg_avg_shift;
  // The MSB of acc_next is always 0 (the average never goes negative)
  /* verilator lint_off UNUSEDSIGNAL */
  wire [ACC_W:0]        acc_next = {1'b0, acc} + delta;
  /* verilator lint_on UNUSEDSIGNAL */

  assign avg_power = acc[ACC_W-1:FRAC_W];

  reg s3_valid;

  always @(posedge clk) begin
    if (rst || clear_avg) begin
      acc      <= {ACC_W{1'b0}};
      s3_valid <= 1'b0;
    end else begin
      if (s2_valid)
        acc    <= acc_next[ACC_W-1:0];
      s3_valid <= s2_valid;
    end
  end

  //---------------------------------------------------------------------------
  // Stage 4: threshold, on the registered average (keeps the IIR adder and
  // the compare in separate cycles)
  //---------------------------------------------------------------------------

  wire over_cur = (avg_power >= cfg_thresh);

  always @(posedge clk) begin
    if (rst || clear_avg)
      over_now <= 1'b0;
    else if (s3_valid)
      over_now <= over_cur;
  end

  always @(posedge clk) begin
    if (rst || clear_stats) begin
      peak_power   <= 32'd0;
      clip_count   <= 32'd0;
      sample_count <= 32'd0;
      clip_sticky  <= 1'b0;
    end else if (s2_valid) begin
      if (s2_pwr > peak_power)
        peak_power <= s2_pwr;
      if (sample_count != 32'hFFFFFFFF)
        sample_count <= sample_count + 32'd1;
      if (s2_clip) begin
        clip_sticky <= 1'b1;
        if (clip_count != 32'hFFFFFFFF)
          clip_count <= clip_count + 32'd1;
      end
    end
  end

  always @(posedge clk) begin
    if (rst || clear_stats) begin
      over_events <= 32'd0;
      over_sticky <= 1'b0;
    end else if (s3_valid && over_cur) begin
      over_sticky <= 1'b1;
      if (!over_now && over_events != 32'hFFFFFFFF)
        over_events <= over_events + 32'd1;
    end
  end

endmodule // pwrdet_core

`default_nettype wire

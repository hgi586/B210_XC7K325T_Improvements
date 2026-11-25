//
// Copyright 2026 hgi586
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Module: blocknorm
//
// Description:
//
//   Sliding-window amplitude normalizer for sc16 samples, one per clock, put in
//   front of ofdmdet_core so that a short strong burst (Wi-Fi, Bluetooth) weighs
//   no more than its duration. Plain Verilog-2001.
//
//     S[n] = sum of I^2 + Q^2 over the last W = 2^WLOG2 input samples
//     z[n] = x[n - W/2]                     (the window is centred on z)
//     y[n] = round(z[n] * G * 2^5 / 2^h),   G * 2^-9 / 2^(k/2) ~ 1 / sqrt(S)
//
//   k = floor(log2 S), h = k >> 1, G from a 16-entry table addressed by k[0] and
//   the 3 bits below the leading one of S. |y|^2 is about 2^28 |z|^2 / S. z[n] is
//   in the window of S[n], so |y| <= 2^14 * 1.04: y never saturates.
//
//   S is exact (integer, add the new term, subtract the one W samples ago).
//   restart: the sample on i_tdata while restart is high is the first one, with
//   everything before counted as zero (hold it as long as needed, the last cycle
//   counts). Delay lines have no reset; the restart masks what they still hold.
//
//   Latency: o_tdata shows y[n] 10 clocks after x[n] is on i_tdata, that is
//   10 + W/2 clocks after the sample z[n] itself.
//
//   Bit-exact model: sw/dsp_models/blocknorm_model.py (mbits = 3, centred).
//
// Parameters:
//
//   WLOG2 : window length, 2^WLOG2 samples, 2 to 7
//

`default_nettype none

module blocknorm #(
  parameter WLOG2 = 6
) (
  input  wire         clk,
  input  wire         restart,
  input  wire [31:0]  i_tdata,          // {I, Q}, int16
  output wire [31:0]  o_tdata
);

  localparam W  = 1 << WLOG2;
  localparam D  = W / 2;
  localparam SW = 32 + WLOG2;           // S <= W * 2^31

  //---------------------------------------------------------------------------
  // Stages 1-2: power of the sample, delay of W
  //---------------------------------------------------------------------------
  wire signed [15:0] x_i = i_tdata[31:16];
  wire signed [15:0] x_q = i_tdata[15:0];

  reg  [31:0]     p_i, p_q, p;
  reg             first1, first2;
  reg  [WLOG2:0]  cnt2;                 // samples before this one, up to W

  always @(posedge clk) begin
    p_i    <= x_i * x_i;
    p_q    <= x_q * x_q;
    first1 <= restart;
    p      <= p_i + p_q;                // up to 2^31, fits 32 bits unsigned
    first2 <= first1;
    cnt2   <= first1 ? {(WLOG2+1){1'b0}} : cnt2[WLOG2] ? cnt2 : cnt2 + 1'b1;
  end

  // p[n - W], W words deep (SRL)
  (* shreg_extract = "yes" *) reg [31:0] pline [0:W-1];
  integer i;
  always @(posedge clk) begin
    pline[0] <= p;
    for (i = 1; i < W; i = i + 1) pline[i] <= pline[i-1];
  end

  //---------------------------------------------------------------------------
  // Stages 3-4: S
  //---------------------------------------------------------------------------
  reg  signed [32:0]  diff;
  reg                 first3;
  reg  [SW-1:0]       s;
  reg                 zok3, zok4, zok5, zok6;

  always @(posedge clk) begin
    diff   <= {1'b0, p} - (cnt2[WLOG2] ? {1'b0, pline[W-1]} : 33'd0);
    first3 <= first2;
    s      <= (first3 ? {SW{1'b0}} : s) + {{(SW-32){diff[32]}}, diff[31:0]};
    zok3   <= (cnt2 >= D);
    zok4   <= zok3;
    zok5   <= zok4;
    zok6   <= zok5;
  end

  //---------------------------------------------------------------------------
  // Stages 5-6: leading one (shift left by 32, 16, 8, then 4, 2, 1)
  //---------------------------------------------------------------------------
  wire [39:0] a0 = {{(40-SW){1'b0}}, s};
  wire        c32 = (a0[39:8]  == 32'd0);
  wire [39:0] a1 = c32 ? {a0[7:0], 32'd0} : a0;
  wire        c16 = (a1[39:24] == 16'd0);
  wire [39:0] a2 = c16 ? {a1[23:0], 16'd0} : a1;
  wire        c8  = (a2[39:32] == 8'd0);
  wire [39:0] a3 = c8  ? {a2[31:0], 8'd0} : a2;

  reg  [39:0] a3_r;
  reg  [2:0]  lz_hi;

  wire        c4  = (a3_r[39:36] == 4'd0);
  wire [39:0] a4 = c4 ? {a3_r[35:0], 4'd0} : a3_r;
  wire        c2  = (a4[39:38] == 2'd0);
  wire [39:0] a5 = c2 ? {a4[37:0], 2'd0} : a4;
  wire        c1  = !a5[39];
  wire [39:0] a6 = c1 ? {a5[38:0], 1'b0} : a5;
  // 39 - leading zeros; meaningless (and unused, z = 0) when S = 0
  wire [5:0]  k_w = 6'd39 - {lz_hi, c4, c2, c1};

  reg  [5:0]  k6;
  reg  [2:0]  f6;

  always @(posedge clk) begin
    a3_r  <= a3;
    lz_hi <= {c32, c16, c8};
    k6    <= k_w;
    f6    <= a6[38:36];
  end

  //---------------------------------------------------------------------------
  // Stage 7: gain, with z aligned (x delayed by D + 7; the mask drops what came
  // before the restart)
  //---------------------------------------------------------------------------
  reg  [9:0]  g7;
  reg  [4:0]  h7;
  always @(posedge clk) begin
    h7 <= k6[5:1];
    case ({k6[0], f6})                  // round(2^9 / sqrt(2^k0 (1 + (f + 1/2) / 8)))
      4'd0:  g7 <= 10'd497;  4'd1:  g7 <= 10'd470;  4'd2:  g7 <= 10'd447;  4'd3:  g7 <= 10'd427;
      4'd4:  g7 <= 10'd410;  4'd5:  g7 <= 10'd394;  4'd6:  g7 <= 10'd380;  4'd7:  g7 <= 10'd368;
      4'd8:  g7 <= 10'd351;  4'd9:  g7 <= 10'd332;  4'd10: g7 <= 10'd316;  4'd11: g7 <= 10'd302;
      4'd12: g7 <= 10'd290;  4'd13: g7 <= 10'd279;  4'd14: g7 <= 10'd269;  4'd15: g7 <= 10'd260;
    endcase
  end

  (* shreg_extract = "yes" *) reg [31:0] xline [0:D+5];
  reg  signed [15:0] z7_i, z7_q;
  integer j;
  always @(posedge clk) begin
    xline[0] <= i_tdata;
    for (j = 1; j < D + 6; j = j + 1) xline[j] <= xline[j-1];
    z7_i <= zok6 ? xline[D+5][31:16] : 16'd0;
    z7_q <= zok6 ? xline[D+5][15:0]  : 16'd0;
  end

  //---------------------------------------------------------------------------
  // Stages 8-10: product, rounding, shift (|z G 2^5| < 2^29)
  //---------------------------------------------------------------------------
  wire signed [10:0] g7_s = {1'b0, g7};
  reg  signed [26:0] m_i, m_q;
  reg  signed [31:0] t_i, t_q;
  reg  [4:0]         h8, h9;
  reg  [31:0]        half;
  reg  signed [15:0] y_i, y_q;

  // half = 2^(h-1), 0 when h = 0; same stage as the product
  always @(posedge clk) begin
    m_i  <= z7_i * g7_s;
    m_q  <= z7_q * g7_s;
    h8   <= h7;
    half <= (32'd1 << h7) >> 1;
    t_i  <= {m_i, 5'd0} + half;
    t_q  <= {m_q, 5'd0} + half;
    h9   <= h8;
    y_i  <= t_i >>> h9;
    y_q  <= t_q >>> h9;
  end

  assign o_tdata = {y_i, y_q};

endmodule // blocknorm

`default_nettype wire

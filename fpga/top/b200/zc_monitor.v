//
// Copyright 2026 hgi586
//
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Programmable Zadoff-Chu (or any known symbol) correlator on the raw
// AD9361 samples, beside detect_monitor: 2^TAPS_LOG2 complex taps (1024:
// one 15 kHz OFDM symbol at 15.36 MSa/s, the DJI O4 flight form), one
// sample per radio_clk.
//
// Samples and template are reduced to the signs of I and Q (1 bit each), so
// the correlation is four popcounts of XORed bit vectors, no multiplier: the
// level does not depend on the gain, and a strong interference burst weighs
// no more than noise. For a window ending at sample n (tap k against sample
// n - T + 1 + k, T = 2^TAPS_LOG2), with a, b the signs of the sample's I, Q
// and c, d those of the tap's I, Q (1 = negative):
//   re = T - pc(a ^ c) - pc(b ^ d)       (= Re(sum x conj(r)) / 2)
//   im = pc(a ^ d) - pc(b ^ c)           (= Im(sum x conj(r)) / 2)
//   mag2 = re^2 + im^2                   (T^2 for a perfect match; noise
//                                         alone: exponential, mean T)
// An event is a local maximum of mag2 over THRESH (mag2(n) >= mag2(n-1) and
// > mag2(n+1)), at least HOLDOFF + 1 samples after the previous event. Its
// time is the vita_time of sample n, the last sample of the matched window.
// Events go to a FIFO (time, re, im, mag2) the host pops; a counter and the
// largest mag2 since the last clear (with its time) run alongside.
//
// The host learns the template from samples streamed through UHD (the first
// symbol of the drone's bursts) and writes it 16 taps per word.
//
// radio_rst resets everything, including the template.
//
// Register range BASE .. BASE + 31 (docs/registers.md), BASE = 128.
//
// Write
//   +0  CTRL       bit0 enable (level), bit1 clear count, max and FIFO,
//                  bit2 pop the FIFO head
//   +1  CONFIG     [0] data slot (0: rx0, 1: rx1)
//   +2  THRESH     mag2 threshold (default 24000: about 1e-10 false events
//                  per sample in noise for T = 1024)
//   +3  HOLDOFF    [15:0] samples without a new event after one (default 256)
//   +4  TMPL_ADDR  template word address (16 taps per word)
//   +5  TMPL_DATA  taps 16 a .. 16 a + 15, a = TMPL_ADDR, then TMPL_ADDR + 1:
//                  bit 2 j = sign of I of tap 16 a + j (1 = negative),
//                  bit 2 j + 1 = sign of Q; tap 0 is the earliest sample
//
// Readback (64-bit; UHD: peek64(N * 8))
//   +0  {"ZCDT", major[15:0], minor[15:0]}
//   +1  {TAPS_LOG2[7:0], FIFO_LOG2[7:0], 46'b0, slot, enable}
//   +2  {event_count[31:0], 15'b0, overflow, 8'b0, fifo_count[7:0]}
//   +3  {max_mag2[31:0], mag2 now[31:0]}
//   +4  vita_time of max_mag2
//   +5  FIFO head: vita_time (valid when fifo_count > 0)
//   +6  FIFO head: {re[15:0], im[15:0], mag2[31:0]}
//   +7  {THRESH[31:0], 16'b0, HOLDOFF[15:0]}
//   +8  {TMPL_ADDR[31:0], template word at TMPL_ADDR[31:0]}

module zc_monitor #(
  parameter [7:0] BASE      = 8'd128,
  parameter       TAPS_LOG2 = 10,
  parameter       FIFO_LOG2 = 5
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
  input      [63:0] vita_time
);
  localparam [15:0] VERSION_MAJOR = 16'd1;
  localparam [15:0] VERSION_MINOR = 16'd0;
  localparam T  = 1 << TAPS_LOG2;
  localparam WA = TAPS_LOG2 - 4;           // template word address bits (16 taps per word)
  localparam NW = T / 16;
  localparam MW = 2 * TAPS_LOG2 + 2;       // mag2 width: up to 2 T^2

  //---------------------------------------------------------------------------
  // Settings and template
  //---------------------------------------------------------------------------
  reg          enable, slot;
  reg  [31:0]  reg_thresh;
  reg  [15:0]  reg_holdoff;
  reg  [WA-1:0] tmpl_addr;
  reg          clear, pop;
  // tmpl_i[b] / tmpl_q[b] hold tap T - 1 - b, so bit b faces shift-register
  // bit b (xs[0] is the newest sample, the last tap)
  reg  [T-1:0] tmpl_i, tmpl_q;
  integer j;

  always @(posedge clk) begin
    if (rst) begin
      enable      <= 1'b0;
      slot        <= 1'b0;
      reg_thresh  <= 32'd24000;
      reg_holdoff <= 16'd256;
      tmpl_addr   <= {WA{1'b0}};
      tmpl_i      <= {T{1'b0}};
      tmpl_q      <= {T{1'b0}};
      clear       <= 1'b0;
      pop         <= 1'b0;
    end else begin
      clear <= 1'b0;
      pop   <= 1'b0;
      if (set_stb) begin
        case (set_addr)
          BASE:         begin enable <= set_data[0]; clear <= set_data[1]; pop <= set_data[2]; end
          BASE + 8'd1:  slot        <= set_data[0];
          BASE + 8'd2:  reg_thresh  <= set_data;
          BASE + 8'd3:  reg_holdoff <= set_data[15:0];
          BASE + 8'd4:  tmpl_addr   <= set_data[WA-1:0];
          BASE + 8'd5:  begin
                          for (j = 0; j < 16; j = j + 1) begin
                            tmpl_i[T - 1 - (tmpl_addr * 16 + j)] <= set_data[2 * j];
                            tmpl_q[T - 1 - (tmpl_addr * 16 + j)] <= set_data[2 * j + 1];
                          end
                          tmpl_addr <= tmpl_addr + 1'b1;
                        end
          default: ;
        endcase
      end
    end
  end

  //---------------------------------------------------------------------------
  // Pipeline. Sample S is in y in cycle S; its window result reaches the peak
  // decision (as m1) in cycle S + DEC; y_time is delayed to match.
  //---------------------------------------------------------------------------
  // initial values: the FPGA starts at 0; in simulation they keep the X of
  // the first cycles out of the correlation (and so out of the counters)
  reg [31:0]   y = 32'd0;
  reg [63:0]   y_time;
  reg [T-1:0]  xs_i = {T{1'b0}}, xs_q = {T{1'b0}};   // signs, xs[0] newest
  reg [T-1:0]  l1 = {T{1'b0}}, l2 = {T{1'b0}}, l3 = {T{1'b0}}, l4 = {T{1'b0}};   // XOR leaves
  wire [TAPS_LOG2:0] p1, p2, p3, p4;

  always @(posedge clk) begin
    y      <= slot ? rx1 : rx0;
    y_time <= vita_time;
    xs_i   <= {xs_i[T-2:0], y[31]};       // S + 1
    xs_q   <= {xs_q[T-2:0], y[15]};
    l1     <= xs_i ^ tmpl_i;               // S + 2
    l2     <= xs_q ^ tmpl_q;
    l3     <= xs_i ^ tmpl_q;
    l4     <= xs_q ^ tmpl_i;
  end

  zc_popcount #(.LOG2(TAPS_LOG2)) pc1 (.clk(clk), .bits(l1), .count(p1));   // S + 2 + TAPS_LOG2
  zc_popcount #(.LOG2(TAPS_LOG2)) pc2 (.clk(clk), .bits(l2), .count(p2));
  zc_popcount #(.LOG2(TAPS_LOG2)) pc3 (.clk(clk), .bits(l3), .count(p3));
  zc_popcount #(.LOG2(TAPS_LOG2)) pc4 (.clk(clk), .bits(l4), .count(p4));

  reg signed [TAPS_LOG2+2:0] re, im;
  reg [MW-1:0] sq_re, sq_im, m0, m1, m2;
  always @(posedge clk) begin
    re    <= $signed({2'b0, T[TAPS_LOG2:0]}) - $signed({2'b0, p1}) - $signed({2'b0, p2});  // S + 3 + LOG2
    im    <= $signed({2'b0, p3}) - $signed({2'b0, p4});
    sq_re <= re * re;                       // S + 4 + LOG2
    sq_im <= im * im;
    m0    <= sq_re + sq_im;                 // S + 5 + LOG2
    m1    <= m0;                            // S + 6 + LOG2: decision on m1
    m2    <= m1;
  end
  // re / im of the decided sample, delayed with it
  reg signed [TAPS_LOG2+2:0] re_d1, re_d2, re_d3, im_d1, im_d2, im_d3;
  always @(posedge clk) begin
    re_d1 <= re; re_d2 <= re_d1; re_d3 <= re_d2;
    im_d1 <= im; im_d2 <= im_d1; im_d3 <= im_d2;
  end

  // y and y_time are registered together: y_time in cycle S is the time of
  // sample S. t_pipe[k] holds it in cycle S + 1 + k, so in cycle S + DEC the
  // decided sample's time is t_pipe[DEC - 1].
  localparam DEC = TAPS_LOG2 + 6;
  reg [63:0] t_pipe [0:DEC-1];
  integer k;
  always @(posedge clk) begin
    t_pipe[0] <= y_time;
    for (k = 1; k < DEC; k = k + 1) t_pipe[k] <= t_pipe[k - 1];
  end
  wire [63:0] t_dec = t_pipe[DEC - 1];
  wire signed [15:0] re16 = re_d3;
  wire signed [15:0] im16 = im_d3;
  wire [63:0] m0x = m0;
  wire [63:0] m1x = m1;
  wire [63:0] maxx;

  //---------------------------------------------------------------------------
  // Peak decision, holdoff, counters, FIFO
  //---------------------------------------------------------------------------
  wire        peak = (m1x > {32'd0, reg_thresh}) && (m1 >= m2) && (m1 > m0);
  reg  [15:0] hold;
  reg  [31:0] event_count;
  reg  [MW-1:0] max_mag2;
  reg  [63:0] max_time;
  reg         overflow;
  assign maxx = max_mag2;

  reg  [127:0] fifo [0:(1 << FIFO_LOG2) - 1];
  reg  [FIFO_LOG2-1:0] wr_ptr, rd_ptr;
  reg  [FIFO_LOG2:0]   fifo_count;
  wire fire = enable && peak && (hold == 16'd0);
  wire full = fifo_count[FIFO_LOG2];
  wire do_pop = pop && (fifo_count != 0);

  always @(posedge clk) begin
    if (rst || clear) begin
      hold        <= 16'd0;
      event_count <= 32'd0;
      max_mag2    <= {MW{1'b0}};
      max_time    <= 64'd0;
      overflow    <= 1'b0;
      wr_ptr      <= {FIFO_LOG2{1'b0}};
      rd_ptr      <= {FIFO_LOG2{1'b0}};
      fifo_count  <= {(FIFO_LOG2+1){1'b0}};
    end else begin
      if (fire) hold <= reg_holdoff;
      else if (hold != 16'd0) hold <= hold - 1'b1;
      if (fire) event_count <= event_count + 1'b1;
      if (fire && m1 > max_mag2) begin
        max_mag2 <= m1;
        max_time <= t_dec;
      end
      if (fire && !full) begin
        fifo[wr_ptr] <= {t_dec, re16, im16, m1x[31:0]};
        wr_ptr <= wr_ptr + 1'b1;
      end
      if (fire && full) overflow <= 1'b1;
      if (do_pop) rd_ptr <= rd_ptr + 1'b1;
      fifo_count <= fifo_count + (fire && !full) - do_pop;
    end
  end

  //---------------------------------------------------------------------------
  // Readback
  //---------------------------------------------------------------------------
  wire [127:0] head = fifo[rd_ptr];
  reg  [31:0]  tmpl_word;
  integer w;
  always @(*) begin
    for (w = 0; w < 16; w = w + 1) begin
      tmpl_word[2 * w]     = tmpl_i[T - 1 - (tmpl_addr * 16 + w)];
      tmpl_word[2 * w + 1] = tmpl_q[T - 1 - (tmpl_addr * 16 + w)];
    end
  end

  always @(posedge clk) begin
    case (rb_addr)
      BASE:         rb_data <= {32'h5A434454, VERSION_MAJOR, VERSION_MINOR};        // "ZCDT"
      BASE + 8'd1:  rb_data <= {TAPS_LOG2[7:0], FIFO_LOG2[7:0], 46'd0, slot, enable};
      BASE + 8'd2:  rb_data <= {event_count, 15'd0, overflow, 8'd0, {(7-FIFO_LOG2){1'b0}}, fifo_count};
      BASE + 8'd3:  rb_data <= {maxx[31:0], m0x[31:0]};
      BASE + 8'd4:  rb_data <= max_time;
      BASE + 8'd5:  rb_data <= head[127:64];
      BASE + 8'd6:  rb_data <= head[63:0];
      BASE + 8'd7:  rb_data <= {reg_thresh, 16'd0, reg_holdoff};
      BASE + 8'd8:  rb_data <= {{(32-WA){1'b0}}, tmpl_addr, tmpl_word};
      default:      rb_data <= 64'h0;
    endcase
  end
endmodule

// Pipelined population count: LOG2 registered adder levels, latency LOG2.
// A heap in one array (node 1 the root, children 2i and 2i + 1, the input
// bits below node W/2 .. W - 1), so no generate scope refers to another.
module zc_popcount #(
  parameter LOG2 = 10
) (
  input                   clk,
  input  [(1<<LOG2)-1:0]  bits,
  output [LOG2:0]         count
);
  localparam W = 1 << LOG2;
  reg [LOG2:0] node [1:W-1];
  genvar i;
  generate
    for (i = 1; i < W; i = i + 1) begin : N
      if (i >= W / 2) begin : low
        always @(posedge clk) node[i] <= bits[2 * i - W] + bits[2 * i + 1 - W];
      end else begin : high
        always @(posedge clk) node[i] <= node[2 * i] + node[2 * i + 1];
      end
    end
  endgenerate
  assign count = node[1];
endmodule

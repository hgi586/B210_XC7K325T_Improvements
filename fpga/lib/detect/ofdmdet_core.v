//
// Copyright 2026 hgi586
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Module: ofdmdet_core
//
// Description:
//
//   Blind OFDM detector (cyclic prefix, delay line). Plain Verilog-2001.
//
//   The sc16 input stream passes through unchanged (cfg_pass_en = 1) or is
//   consumed (cfg_pass_en = 0, never back-pressures). Every accepted sample
//   y[n] of a run, counted from the run start, gives
//
//     d[n] = y[n - N]                        (0 before the run start)
//     c[n] = d[n] * conj(y[n]),  e[n] = |d[n]|^2 + |y[n]|^2
//     C[n] = sum of c over the last L samples, E[n] = same for e
//
//   Frames start at s_f = floor(f * PERIOD / 2^16) (PERIOD = period_int
//   * 2^16 + period_frac, so the frame length can follow a clock error). In
//   frame f, the position p = n - s_f is accumulated when p % step == 0 and
//   p / step < profile_len: entry p / step of the profile becomes
//   round({E, C.im, C.re} / 2^shift) (adding 2^(shift-1) then shifting,
//   saturated to 32 bits) in frame 0, and that
//   value plus the entry in later frames (32-bit saturation). The run stops
//   when frame num_frames starts (done), unless num_frames is 0.
//
//   The host reads the profile through a request/acknowledge port, served
//   in cycles where the accumulation does not read the profile RAM.
//
//   Bit-exact model: sim/ofdmdet_model.py.
//
// Parameters:
//
//   NMAX_LOG2 : largest delay N is 2^NMAX_LOG2 samples
//   LMAX_LOG2 : largest cyclic prefix L is 2^LMAX_LOG2 samples
//   POS_LOG2  : profile entries (2^POS_LOG2)
//

`default_nettype none

module ofdmdet_core #(
  parameter NMAX_LOG2 = 12,
  parameter LMAX_LOG2 = 10,
  parameter POS_LOG2  = 14
) (
  input  wire                  clk,
  input  wire                  rst,

  // Configuration (change only while no run is active)
  input  wire [NMAX_LOG2:0]    cfg_n,            // 1 .. 2^NMAX_LOG2
  input  wire [LMAX_LOG2:0]    cfg_l,            // 1 .. 2^LMAX_LOG2
  input  wire [31:0]           cfg_period_int,   // >= 8
  input  wire [15:0]           cfg_period_frac,
  input  wire [7:0]            cfg_step,         // >= 1
  input  wire [POS_LOG2:0]     cfg_profile_len,  // 1 .. 2^POS_LOG2
  input  wire [31:0]           cfg_num_frames,   // 0: no limit
  input  wire [5:0]            cfg_shift,
  input  wire                  cfg_pass_en,

  input  wire                  start,            // pulse: begin a new run
  input  wire                  stop,             // pulse: end the run

  output reg                   running,
  output reg                   done,
  output reg                   saturated,        // sticky for the run
  output reg  [31:0]           frame_count,      // frames started in this run

  // Profile read port: pulse rd_req, data on rd_ack
  input  wire                  rd_req,
  input  wire [POS_LOG2-1:0]   rd_addr,
  output reg                   rd_ack,
  output wire [95:0]           rd_data,          // {E, C.im, C.re}

  // Sample stream (sc16: I in [31:16], Q in [15:0])
  input  wire [31:0]           i_tdata,
  input  wire                  i_tlast,
  input  wire                  i_tvalid,
  output wire                  i_tready,
  output wire [31:0]           o_tdata,
  output wire                  o_tlast,
  output wire                  o_tvalid,
  input  wire                  o_tready
);

  localparam CW = 33 + LMAX_LOG2 + 1;   // C sums, signed
  localparam EW = 34 + LMAX_LOG2 + 1;   // E sums, unsigned
  localparam NW = 48;                   // sample index

  //---------------------------------------------------------------------------
  // Pass-through or sink
  //---------------------------------------------------------------------------

  assign o_tdata  = i_tdata;
  assign o_tlast  = i_tlast;
  assign o_tvalid = cfg_pass_en & i_tvalid;
  assign i_tready = cfg_pass_en ? o_tready : 1'b1;

  wire xfer = i_tvalid && i_tready;

  //---------------------------------------------------------------------------
  // Stage 0: run control, frame position, delay line read
  //---------------------------------------------------------------------------

  reg  [NW-1:0]       n_cnt;          // sample index in the run
  reg  [63:0]         frame_acc;      // start of the next frame, Q48.16
  reg  [31:0]         frame_idx;      // frames started
  reg  [7:0]          step_cnt;
  reg  [POS_LOG2:0]   addr_cnt;
  reg                 first_frame;

  wire                s0 = xfer && running;
  wire                is_start = (n_cnt == frame_acc[63:16]);
  wire                hit_end  = is_start && (cfg_num_frames != 0) && (frame_idx == cfg_num_frames);
  wire [7:0]          cur_step = is_start ? 8'd0 : step_cnt;
  wire [POS_LOG2:0]   cur_addr = is_start ? {(POS_LOG2+1){1'b0}} : addr_cnt;
  wire                cur_first = is_start ? (frame_idx == 0) : first_frame;
  wire                s0_acc  = s0 && !hit_end && (cur_step == 0) && (cur_addr < cfg_profile_len);
  wire                s0_take = s0 && !hit_end;

  always @(posedge clk) begin
    if (rst) begin
      running     <= 1'b0;
      done        <= 1'b0;
      frame_count <= 32'd0;
    end else if (start) begin
      running     <= 1'b1;
      done        <= 1'b0;
      n_cnt       <= {NW{1'b0}};
      frame_acc   <= 64'd0;
      frame_idx   <= 32'd0;
      frame_count <= 32'd0;
      step_cnt    <= 8'd0;
      addr_cnt    <= {(POS_LOG2+1){1'b0}};
      first_frame <= 1'b1;
    end else if (stop) begin
      running <= 1'b0;
    end else if (s0) begin
      if (hit_end) begin
        running <= 1'b0;
        done    <= 1'b1;
      end else begin
        n_cnt <= n_cnt + 1'b1;
        if (is_start) begin
          frame_acc   <= frame_acc + {cfg_period_int, cfg_period_frac};
          frame_idx   <= frame_idx + 1'b1;
          frame_count <= frame_idx + 1'b1;
        end
        first_frame <= cur_first;
        step_cnt    <= (cur_step + 1'b1 == cfg_step) ? 8'd0 : cur_step + 1'b1;
        // stops at profile_len, so a long frame never wraps to entry 0
        addr_cnt    <= cur_addr + ((cur_step == 0) && (cur_addr < cfg_profile_len));
      end
    end
  end

  // Delay line for y[n - N]
  reg  [31:0]           dline [0:(1<<NMAX_LOG2)-1];
  reg  [NMAX_LOG2-1:0]  dl_wptr = 0;
  reg  [31:0]           dl_q;
  wire [NMAX_LOG2-1:0]  dl_raddr = dl_wptr - cfg_n[NMAX_LOG2-1:0];

  always @(posedge clk) begin
    if (s0_take) begin
      dline[dl_wptr] <= i_tdata;
      dl_wptr        <= dl_wptr + 1'b1;
    end
    dl_q <= dline[dl_raddr];
  end

  // Pipeline flags carried with each sample
  reg                 s1_v = 1'b0;
  reg  [31:0]         s1_y;
  reg                 s1_dok, s1_cok, s1_acc, s1_first;
  reg  [POS_LOG2-1:0] s1_addr;

  always @(posedge clk) begin
    s1_v     <= s0_take && !rst && !start;
    s1_y     <= i_tdata;
    s1_dok   <= (n_cnt >= cfg_n);
    s1_cok   <= (n_cnt >= cfg_l);
    s1_acc   <= s0_acc;
    s1_first <= cur_first;
    s1_addr  <= cur_addr[POS_LOG2-1:0];
  end

  //---------------------------------------------------------------------------
  // Stage 1B: register the delay line output (zero before the run's N-th sample)
  //---------------------------------------------------------------------------

  reg                 s1b_v = 1'b0;
  reg  [31:0]         s1b_y, s1b_d;
  reg                 s1b_cok, s1b_acc, s1b_first;
  reg  [POS_LOG2-1:0] s1b_addr;

  always @(posedge clk) begin
    s1b_v     <= s1_v && !rst && !start;
    s1b_y     <= s1_y;
    s1b_d     <= s1_dok ? dl_q : 32'd0;
    s1b_cok   <= s1_cok;
    s1b_acc   <= s1_acc;
    s1b_first <= s1_first;
    s1b_addr  <= s1_addr;
  end

  //---------------------------------------------------------------------------
  // Stage 2: products
  //---------------------------------------------------------------------------

  wire signed [15:0] y_i = s1b_y[31:16];
  wire signed [15:0] y_q = s1b_y[15:0];
  wire signed [15:0] d_i = s1b_d[31:16];
  wire signed [15:0] d_q = s1b_d[15:0];

  reg                 s2_v = 1'b0;
  reg                 s2_cok, s2_acc, s2_first;
  reg  [POS_LOG2-1:0] s2_addr;
  reg  signed [31:0]  p_ii, p_qq, p_qi, p_iq, q_di, q_dq, q_yi, q_yq;

  always @(posedge clk) begin
    s2_v     <= s1b_v && !rst && !start;
    s2_cok   <= s1b_cok;
    s2_acc   <= s1b_acc;
    s2_first <= s1b_first;
    s2_addr  <= s1b_addr;
    p_ii     <= d_i * y_i;
    p_qq     <= d_q * y_q;
    p_qi     <= d_q * y_i;
    p_iq     <= d_i * y_q;
    q_di     <= d_i * d_i;
    q_dq     <= d_q * d_q;
    q_yi     <= y_i * y_i;
    q_yq     <= y_q * y_q;
  end

  //---------------------------------------------------------------------------
  // Stage 3: c and e, delay of L for the moving sums
  //---------------------------------------------------------------------------

  reg                 s3_v = 1'b0;
  reg                 s3_cok, s3_acc, s3_first;
  reg  [POS_LOG2-1:0] s3_addr;
  reg  signed [32:0]  c_re, c_im;
  reg         [33:0]  e_s;

  always @(posedge clk) begin
    s3_v     <= s2_v && !rst && !start;
    s3_cok   <= s2_cok;
    s3_acc   <= s2_acc;
    s3_first <= s2_first;
    s3_addr  <= s2_addr;
    c_re     <= {p_ii[31], p_ii} + {p_qq[31], p_qq};
    c_im     <= {p_qi[31], p_qi} - {p_iq[31], p_iq};
    e_s      <= {2'b00, q_di} + {2'b00, q_dq} + {2'b00, q_yi} + {2'b00, q_yq};
  end

  reg  [99:0]           cline [0:(1<<LMAX_LOG2)-1];
  reg  [LMAX_LOG2-1:0]  cl_wptr = 0;
  reg  [99:0]           cl_q;
  wire [LMAX_LOG2-1:0]  cl_raddr = cl_wptr - cfg_l[LMAX_LOG2-1:0];

  always @(posedge clk) begin
    if (s3_v) begin
      cline[cl_wptr] <= {e_s, c_im, c_re};
      cl_wptr        <= cl_wptr + 1'b1;
    end
    cl_q <= cline[cl_raddr];
  end

  //---------------------------------------------------------------------------
  // Stage 4: moving sums over L
  //---------------------------------------------------------------------------

  reg                 s4_v = 1'b0;
  reg                 s4_cok, s4_acc, s4_first;
  reg  [POS_LOG2-1:0] s4_addr;
  reg  signed [32:0]  c4_re, c4_im;
  reg         [33:0]  e4;

  always @(posedge clk) begin
    s4_v     <= s3_v && !rst && !start;
    s4_cok   <= s3_cok;
    s4_acc   <= s3_acc;
    s4_first <= s3_first;
    s4_addr  <= s3_addr;
    c4_re    <= c_re;
    c4_im    <= c_im;
    e4       <= e_s;
  end

  // Stage 4B: register the CP delay output (zero before the run's L-th sample)
  reg                 s4b_v = 1'b0;
  reg                 s4b_acc, s4b_first;
  reg  [POS_LOG2-1:0] s4b_addr;
  reg  signed [32:0]  c4b_re, c4b_im, old_re, old_im;
  reg         [33:0]  e4b, old_e;

  always @(posedge clk) begin
    s4b_v     <= s4_v && !rst && !start;
    s4b_acc   <= s4_acc;
    s4b_first <= s4_first;
    s4b_addr  <= s4_addr;
    c4b_re    <= c4_re;
    c4b_im    <= c4_im;
    e4b       <= e4;
    old_re    <= s4_cok ? $signed(cl_q[32:0])  : 33'sd0;
    old_im    <= s4_cok ? $signed(cl_q[65:33]) : 33'sd0;
    old_e     <= s4_cok ? cl_q[99:66]          : 34'd0;
  end

  reg                 s5_v = 1'b0;
  reg                 s5_acc, s5_first;
  reg  [POS_LOG2-1:0] s5_addr;
  reg  signed [CW-1:0] sum_re, sum_im;
  reg         [EW-1:0] sum_e;

  always @(posedge clk) begin
    if (rst || start) begin
      s5_v   <= 1'b0;
      sum_re <= {CW{1'b0}};
      sum_im <= {CW{1'b0}};
      sum_e  <= {EW{1'b0}};
    end else begin
      s5_v <= s4b_v;
      if (s4b_v) begin
        sum_re <= sum_re + c4b_re - old_re;
        sum_im <= sum_im + c4b_im - old_im;
        sum_e  <= sum_e + e4b - old_e;
      end
    end
    s5_acc   <= s4b_acc;
    s5_first <= s4b_first;
    s5_addr  <= s4b_addr;
  end

  //---------------------------------------------------------------------------
  // Stage R: rounding (adds half an output LSB, so the shift does not bias
  // the accumulation); stage 6: shift; stage 7: saturate, read the profile
  //---------------------------------------------------------------------------

  wire [EW-1:0] half = (cfg_shift == 0) ? {EW{1'b0}} : ({{(EW-1){1'b0}}, 1'b1} << (cfg_shift - 1'b1));

  reg                 sr_v = 1'b0;
  reg                 sr_acc, sr_first;
  reg  [POS_LOG2-1:0] sr_addr;
  reg  signed [CW:0]  rd_re, rd_im;
  reg         [EW:0]  rd_e;

  always @(posedge clk) begin
    sr_v     <= s5_v && !rst && !start;
    sr_acc   <= s5_acc;
    sr_first <= s5_first;
    sr_addr  <= s5_addr;
    rd_re    <= {sum_re[CW-1], sum_re} + $signed({1'b0, half[CW-1:0]});
    rd_im    <= {sum_im[CW-1], sum_im} + $signed({1'b0, half[CW-1:0]});
    rd_e     <= {1'b0, sum_e} + {1'b0, half};
  end

  reg                 s6_v = 1'b0;
  reg                 s6_acc, s6_first;
  reg  [POS_LOG2-1:0] s6_addr;
  reg  signed [CW:0]  sh_re, sh_im;
  reg         [EW:0]  sh_e;

  always @(posedge clk) begin
    s6_v     <= sr_v && !rst && !start;
    s6_acc   <= sr_acc;
    s6_first <= sr_first;
    s6_addr  <= sr_addr;
    sh_re    <= rd_re >>> cfg_shift;
    sh_im    <= rd_im >>> cfg_shift;
    sh_e     <= rd_e >> cfg_shift;
  end

  function [31:0] sat_s;
    input signed [CW:0] v;
    begin
      if (v > $signed({{(CW+1-32){1'b0}}, 32'h7FFFFFFF}))
        sat_s = 32'h7FFFFFFF;
      else if (v < $signed({{(CW+1-32){1'b1}}, 32'h80000000}))
        sat_s = 32'h80000000;
      else
        sat_s = v[31:0];
    end
  endfunction

  wire ovf6 = (sh_re != {{(CW+1-32){sh_re[31]}}, sh_re[31:0]}) ||
              (sh_im != {{(CW+1-32){sh_im[31]}}, sh_im[31:0]}) ||
              (sh_e[EW:32] != 0);

  reg                 s7_v = 1'b0;
  reg                 s7_acc, s7_first, s7_ovf;
  reg  [POS_LOG2-1:0] s7_addr;
  reg  [31:0]         v7_re, v7_im, v7_e;

  always @(posedge clk) begin
    s7_v     <= s6_v && s6_acc && !rst && !start;
    s7_acc   <= s6_acc;
    s7_first <= s6_first;
    s7_addr  <= s6_addr;
    s7_ovf   <= ovf6;
    v7_re    <= sat_s(sh_re);
    v7_im    <= sat_s(sh_im);
    v7_e     <= (sh_e[EW:32] != 0) ? 32'hFFFFFFFF : sh_e[31:0];
  end

  //---------------------------------------------------------------------------
  // Profile RAM: read in stage 7 (or for the host), add in stage 9
  //---------------------------------------------------------------------------

  reg  [95:0]          prof [0:(1<<POS_LOG2)-1];
  reg  [95:0]          prof_q;
  reg                  rd_pend = 1'b0;
  wire                 host_rd = rd_pend && !s7_v;
  wire [POS_LOG2-1:0]  prof_raddr = s7_v ? s7_addr : rd_addr;

  always @(posedge clk) begin
    prof_q <= prof[prof_raddr];
  end

  always @(posedge clk) begin
    if (rst) begin
      rd_pend <= 1'b0;
      rd_ack  <= 1'b0;
    end else begin
      rd_ack <= host_rd;
      if (rd_req)
        rd_pend <= 1'b1;
      else if (host_rd)
        rd_pend <= 1'b0;
    end
  end

  assign rd_data = prof_q;

  reg                 s8_v = 1'b0;
  reg                 s8_first, s8_ovf;
  reg  [POS_LOG2-1:0] s8_addr;
  reg  [31:0]         v8_re, v8_im, v8_e;

  always @(posedge clk) begin
    s8_v     <= s7_v && !rst && !start;
    s8_first <= s7_first;
    s8_ovf   <= s7_ovf;
    s8_addr  <= s7_addr;
    v8_re    <= v7_re;
    v8_im    <= v7_im;
    v8_e     <= v7_e;
  end

  reg                 s9_v = 1'b0;
  reg                 s9_first, s9_ovf;
  reg  [POS_LOG2-1:0] s9_addr;
  reg  [31:0]         v9_re, v9_im, v9_e, o9_re, o9_im, o9_e;

  always @(posedge clk) begin
    s9_v     <= s8_v && !rst && !start;
    s9_first <= s8_first;
    s9_ovf   <= s8_ovf;
    s9_addr  <= s8_addr;
    v9_re    <= v8_re;
    v9_im    <= v8_im;
    v9_e     <= v8_e;
    o9_re    <= prof_q[31:0];
    o9_im    <= prof_q[63:32];
    o9_e     <= prof_q[95:64];
  end

  wire signed [32:0] a_re = $signed({v9_re[31], v9_re}) + $signed({o9_re[31], o9_re});
  wire signed [32:0] a_im = $signed({v9_im[31], v9_im}) + $signed({o9_im[31], o9_im});
  wire        [32:0] a_e  = {1'b0, v9_e} + {1'b0, o9_e};
  wire               ov_re = (a_re[32] != a_re[31]);
  wire               ov_im = (a_im[32] != a_im[31]);
  wire [31:0] w_re = s9_first ? v9_re : ov_re ? (a_re[32] ? 32'h80000000 : 32'h7FFFFFFF) : a_re[31:0];
  wire [31:0] w_im = s9_first ? v9_im : ov_im ? (a_im[32] ? 32'h80000000 : 32'h7FFFFFFF) : a_im[31:0];
  wire [31:0] w_e  = s9_first ? v9_e  : a_e[32] ? 32'hFFFFFFFF : a_e[31:0];
  wire        w_ovf = s9_ovf || (!s9_first && (ov_re || ov_im || a_e[32]));

  always @(posedge clk) begin
    if (s9_v)
      prof[s9_addr] <= {w_e, w_im, w_re};
  end

  always @(posedge clk) begin
    if (rst || start)
      saturated <= 1'b0;
    else if (s9_v && w_ovf)
      saturated <= 1'b1;
  end

endmodule // ofdmdet_core

`default_nettype wire

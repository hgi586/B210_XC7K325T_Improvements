// SPDX-License-Identifier: LGPL-3.0-or-later
// detect_monitor: register wrapper of ofdmdet_core and pwrdet_core on the raw
// sample tap. Streams 12-bit I/Q from a hex file into one data slot (the other
// slot gets a different signal), runs ofdmdet through the user bus, reads the
// whole profile back through the readback registers and dumps it, with t0 and
// the pwrdet results, for detect_monitor.py to compare with the bit-exact
// models. vita_time is the cycle count, so t0 locates the run in the file.
//
// Plusargs: STIM, OUT, NSAMP, SLOT, N, L, PINT, PFRAC, STEP, PLEN, NFR, SHIFT,
// START_AT (sample index of the start write), THRESH, NORM (normalizer on)
`timescale 1ns/1ps
module detect_monitor_tb;
  reg clk = 0, rst = 1;
  always #8 clk = ~clk;                       // 62.5 MHz, about radio_clk

  reg         set_stb = 0;
  reg  [7:0]  set_addr = 0;
  reg  [31:0] set_data = 0;
  reg  [7:0]  rb_addr = 0;
  wire [63:0] rb_data;
  reg  [31:0] rx0 = 0, rx1 = 0;
  reg  [63:0] cyc = 0;
  wire        strobe;
  wire [9:0]  strobe_mask;

  detect_monitor dut (.clk(clk), .rst(rst), .set_stb(set_stb), .set_addr(set_addr), .set_data(set_data),
    .rb_addr(rb_addr), .rb_data(rb_data), .rx0(rx0), .rx1(rx1), .vita_time(cyc),
    .strobe(strobe), .strobe_mask(strobe_mask));

  integer errors = 0;
  task check(input [8*40-1:0] name, input [63:0] got, input [63:0] exp);
    if (got !== exp) begin
      $display("FAIL %0s: got %0d (0x%0h) expected %0d (0x%0h)", name, got, got, exp, exp);
      errors = errors + 1;
    end else $display("ok   %0s = 0x%0h", name, got);
  endtask
  task poke(input [7:0] a, input [31:0] d);
    begin @(posedge clk); set_stb <= 1; set_addr <= a; set_data <= d; @(posedge clk); set_stb <= 0; end
  endtask
  task peek(input [7:0] a, output [63:0] d);
    begin @(posedge clk); rb_addr <= a; repeat (3) @(posedge clk); d = rb_data; end
  endtask

  // Stimulus: one 24-bit word per line, {I[11:0], Q[11:0]}
  reg [23:0] stim [0:4194303];
  integer nsamp, slot, n, l, pint, pfrac, step, plen, nfr, shift, start_at, thresh, norm;
  integer k = 0, fd, a, guard;
  reg go = 0;
  reg [63:0] c0 = 0;
  reg [8*256-1:0] stim_f, out_f;
  reg [63:0] r, r2;

  // Sample k of the file is on rx in cycle c0 + k and at the tap, with
  // y_time = c0 + k + 1, one cycle later
  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (go && k < nsamp) begin
      if (k == 0) c0 <= cyc;
      rx0 <= slot ? {~stim[k][23:12], 4'h0, stim[k][11:0], 4'h0} : {stim[k][23:12], 4'h0, stim[k][11:0], 4'h0};
      rx1 <= slot ? {stim[k][23:12], 4'h0, stim[k][11:0], 4'h0} : {stim[k][11:0], 4'h0, stim[k][23:12], 4'h0};
      k <= k + 1;
    end else if (go) begin
      rx0 <= 0; rx1 <= 0;
    end
  end

  initial begin
    if (!$value$plusargs("STIM=%s", stim_f) || !$value$plusargs("OUT=%s", out_f)) begin
      $display("FAIL: need +STIM and +OUT"); $finish;
    end
    if (!$value$plusargs("NSAMP=%d", nsamp)) nsamp = 0;
    if (!$value$plusargs("SLOT=%d", slot)) slot = 0;
    if (!$value$plusargs("N=%d", n)) n = 512;
    if (!$value$plusargs("L=%d", l)) l = 36;
    if (!$value$plusargs("PINT=%d", pint)) pint = 38400;
    if (!$value$plusargs("PFRAC=%d", pfrac)) pfrac = 0;
    if (!$value$plusargs("STEP=%d", step)) step = 4;
    if (!$value$plusargs("PLEN=%d", plen)) plen = 9600;
    if (!$value$plusargs("NFR=%d", nfr)) nfr = 4;
    if (!$value$plusargs("SHIFT=%d", shift)) shift = 10;
    if (!$value$plusargs("START_AT=%d", start_at)) start_at = 100;
    if (!$value$plusargs("THRESH=%d", thresh)) thresh = -1;
    if (!$value$plusargs("NORM=%d", norm)) norm = 0;
    $readmemh(stim_f, stim, 0, nsamp - 1);

    repeat (4) @(posedge clk); rst = 0;
    peek(96, r);  check("magic DETM", r[63:32], 32'h4445544D); check("version 1.1", r[31:0], 32'h00010001);
    peek(97, r);  check("caps", r[63:32], {8'd12, 8'd10, 8'd14, 8'd6});
    peek(102, r); check("default N, L", r, {32'd512, 32'd36});
    peek(104, r); check("default step, plen", r, {32'd4, 32'd9600});

    // Strobe on pin 5, source frame start
    poke(97, {25'd0, norm[0], 1'b1, 3'd5, 1'b1, slot[0]});
    peek(97, r);  check("config", r[6:0], {norm[0], 1'b1, 3'd5, 1'b1, slot[0]});
    repeat (2) @(posedge clk);
    check("strobe mask pin 5", strobe_mask, 10'h020);

    poke(98, n); poke(99, l); poke(100, pint); poke(101, pfrac); poke(102, step);
    poke(103, plen); poke(104, nfr); poke(105, shift);
    poke(113, thresh); poke(112, 6);
    peek(102, r); check("N, L", r, {n[31:0], l[31:0]});
    peek(105, r); check("frames, shift", r, {nfr[31:0], 26'd0, shift[5:0]});

    // Stream, clear pwrdet at sample 0, start ofdmdet at START_AT
    go = 1;
    poke(96, 32'h0C);
    $display("CLEAR_CYC %0d", cyc);
    wait (k >= start_at);
    poke(96, 32'h01);
    guard = 0;
    r[2:0] = 3'b001;
    while (!r[1] && guard < 1000) begin
      repeat (2000) @(posedge clk);
      peek(98, r);
      guard = guard + 1;
    end
    check("done", r[1], 1);
    wait (k >= nsamp);
    repeat (200) @(posedge clk);

    fd = $fopen(out_f, "w");
    peek(98, r);  $fdisplay(fd, "status %0d %0d %0d %0d", r[63:32], r[2], r[1], r[0]);
    peek(99, r);  $fdisplay(fd, "t0 %0d", r);
    $fdisplay(fd, "c0 %0d", c0);
    peek(112, r); $fdisplay(fd, "pwr_peak_avg %0d %0d", r[63:32], r[31:0]);
    peek(113, r); $fdisplay(fd, "pwr_over_clip %0d %0d", r[63:32], r[31:0]);
    peek(114, r); $fdisplay(fd, "pwr_flags_count %0d %0d", r[34:32], r[31:0]);
    peek(115, r); $fdisplay(fd, "over_time %0d", r);
    for (a = 0; a < plen; a = a + 1) begin
      poke(106, a);
      peek(101, r2);
      guard = 0;
      while (!r2[63] && guard < 100) begin peek(101, r2); guard = guard + 1; end
      peek(100, r);
      if (!r2[63] || r2[47:32] != a) begin
        $display("FAIL profile read %0d: valid %0d addr %0d", a, r2[63], r2[47:32]);
        errors = errors + 1;
      end
      $fdisplay(fd, "p %0d %0d %0d", $signed(r[31:0]), $signed(r[63:32]), r2[31:0]);
    end
    $fclose(fd);
    if (errors == 0) $display("TB_OK");
    else $display("TB_FAIL %0d errors", errors);
    $finish;
  end

  // Frame-start strobe: count rising edges, must equal the frames started
  integer strobe_edges = 0;
  reg strobe_d = 0;
  always @(posedge clk) begin
    strobe_d <= strobe;
    if (strobe && !strobe_d) strobe_edges = strobe_edges + 1;
  end
  final $display("STROBE_EDGES %0d", strobe_edges);
endmodule

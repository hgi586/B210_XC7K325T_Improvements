// SPDX-License-Identifier: LGPL-3.0-or-later
// zc_monitor: writes a template through the user bus (and reads it back),
// streams 12-bit I/Q from a hex file into one data slot (the other slot gets
// a different signal), pops the event FIFO while streaming and dumps the
// events and counters for zc_monitor.py to compare with the bit-exact model
// (sw/dsp_models/zcdet_model.py). vita_time is the cycle count: sample k of
// the file has time c0 + k + 1 at the tap.
//
// Compile with -DTAPS_LOG2=n for a smaller core (fast under Icarus).
// Plusargs: STIM, TMPL (2^TAPS_LOG2 / 16 hex words), OUT, NSAMP, SLOT, THRESH, HOLDOFF,
// NOPOP (1: do not pop while streaming, to fill the FIFO)
`timescale 1ns/1ps
`ifndef TAPS_LOG2
 `define TAPS_LOG2 10
`endif
module zc_monitor_tb;
  localparam TL = `TAPS_LOG2;
  localparam NW = (1 << TL) / 16;          // template words
  reg clk = 0, rst = 1;
  always #8 clk = ~clk;

  reg         set_stb = 0;
  reg  [7:0]  set_addr = 0;
  reg  [31:0] set_data = 0;
  reg  [7:0]  rb_addr = 0;
  wire [63:0] rb_data;
  reg  [31:0] rx0 = 0, rx1 = 0;
  reg  [63:0] cyc = 0;

  zc_monitor #(.TAPS_LOG2(TL)) dut (.clk(clk), .rst(rst), .set_stb(set_stb), .set_addr(set_addr), .set_data(set_data),
    .rb_addr(rb_addr), .rb_data(rb_data), .rx0(rx0), .rx1(rx1), .vita_time(cyc));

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

  reg [23:0] stim [0:4194303];
  reg [31:0] tmpl [0:63];
  integer nsamp, slot, thresh, holdoff, nopop;
  integer k = 0, fd, a, finished;
  reg go = 0;
  reg [63:0] c0 = 0;
  reg [8*256-1:0] stim_f, tmpl_f, out_f;
  reg [63:0] r, rt, rd;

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
    if (!$value$plusargs("STIM=%s", stim_f) || !$value$plusargs("TMPL=%s", tmpl_f) ||
        !$value$plusargs("OUT=%s", out_f)) begin
      $display("FAIL: need +STIM, +TMPL and +OUT"); $finish;
    end
    if (!$value$plusargs("NSAMP=%d", nsamp)) nsamp = 0;
    if (!$value$plusargs("SLOT=%d", slot)) slot = 0;
    if (!$value$plusargs("THRESH=%d", thresh)) thresh = 24000;
    if (!$value$plusargs("HOLDOFF=%d", holdoff)) holdoff = 256;
    if (!$value$plusargs("NOPOP=%d", nopop)) nopop = 0;
    $readmemh(stim_f, stim, 0, nsamp - 1);
    $readmemh(tmpl_f, tmpl, 0, NW - 1);

    repeat (4) @(posedge clk); rst = 0;
    peek(128, r); check("magic ZCDT", r[63:32], 32'h5A434454); check("version 1.0", r[31:0], 32'h00010000);
    peek(129, r); check("caps", r[63:48], {TL[7:0], 8'd5});
    peek(135, r); check("default thresh, holdoff", r, {32'd24000, 32'd256});

    // template: address 0, 64 words (the address increments), then read back
    poke(132, 0);
    for (a = 0; a < NW; a = a + 1) poke(133, tmpl[a]);
    for (a = 0; a < NW; a = a + 1) begin
      poke(132, a);
      peek(136, r);
      if (r[31:0] !== tmpl[a] || r[63:32] != a) begin
        $display("FAIL template word %0d: got %0h expected %0h", a, r[31:0], tmpl[a]);
        errors = errors + 1;
      end
    end
    poke(129, slot);
    poke(130, thresh);
    poke(131, holdoff);
    peek(135, r); check("thresh, holdoff", r, {thresh[31:0], 16'd0, holdoff[15:0]});
    poke(128, 32'h3);                           // enable + clear
    peek(129, r); check("enable, slot", r[1:0], {slot[0], 1'b1});

    fd = $fopen(out_f, "w");
    go = 1;
    if (nopop == 0) begin
      // pop the FIFO while streaming, then drain it once the pipeline is empty
      finished = 0;
      while (!finished) begin
        peek(130, r);
        if (r[7:0] != 0) begin
          peek(133, rt); peek(134, rd);
          $fdisplay(fd, "e %0d %0d %0d %0d", rt, $signed(rd[63:48]), $signed(rd[47:32]), rd[31:0]);
          poke(128, 32'h5);                   // enable + pop
        end else if (k >= nsamp) begin
          repeat (2000) @(posedge clk);
          peek(130, r);
          if (r[7:0] == 0) finished = 1;
        end
      end
    end else begin
      // let the FIFO fill, then read what is in it
      wait (k >= nsamp);
      repeat (2000) @(posedge clk);
      peek(130, r);
      $fdisplay(fd, "fifo %0d %0d", r[7:0], r[16]);
      while (r[7:0] != 0) begin
        peek(133, rt); peek(134, rd);
        $fdisplay(fd, "e %0d %0d %0d %0d", rt, $signed(rd[63:48]), $signed(rd[47:32]), rd[31:0]);
        poke(128, 32'h5);
        peek(130, r);
      end
    end
    peek(130, r); $fdisplay(fd, "count %0d overflow %0d", r[63:32], r[16]);
    peek(131, r); $fdisplay(fd, "max %0d", r[63:32]);
    peek(132, r); $fdisplay(fd, "max_time %0d", r);
    $fdisplay(fd, "c0 %0d", c0);
    $fclose(fd);
    if (errors == 0) $display("TB_OK");
    else $display("TB_FAIL %0d errors", errors);
    $finish;
  end
endmodule

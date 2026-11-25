// SPDX-License-Identifier: LGPL-3.0-or-later
// blocknorm: streams {restart, I, Q} words (33 bits, hex) and dumps every
// output word, for blocknorm.py to compare with the bit-exact model. The file
// is streamed right from power-up: the delay lines and S hold X until the
// first restart, and the model defines the output from there on.
//
// Plusargs: STIM, OUT, NSAMP
`timescale 1ns/1ps
module blocknorm_tb;
  parameter WLOG2 = 6;
  reg clk = 0;
  always #8 clk = ~clk;

  reg         restart = 0;
  reg  [31:0] x = 0;
  wire [31:0] y;
  blocknorm #(.WLOG2(WLOG2)) dut (.clk(clk), .restart(restart), .i_tdata(x), .o_tdata(y));

  reg [35:0] stim [0:2097151];
  integer nsamp, k, fd;
  reg [8*256-1:0] stim_f, out_f;

  initial begin
    if (!$value$plusargs("STIM=%s", stim_f) || !$value$plusargs("OUT=%s", out_f) ||
        !$value$plusargs("NSAMP=%d", nsamp)) begin
      $display("FAIL: need +STIM, +OUT, +NSAMP"); $finish;
    end
    $readmemh(stim_f, stim, 0, nsamp - 1);
    fd = $fopen(out_f, "w");
    // stim[k] is on the input in the cycle that ends at edge k; line k of the
    // dump is the output in that same cycle
    for (k = 0; k < nsamp; k = k + 1) begin
      #1 {restart, x} = stim[k][32:0];
      @(posedge clk);
      $fdisplay(fd, "%h", y);
    end
    $fclose(fd);
    $display("TB_OK");
    $finish;
  end
endmodule

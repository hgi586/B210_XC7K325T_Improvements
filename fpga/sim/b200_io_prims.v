// SPDX-License-Identifier: LGPL-3.0-or-later
// Behavioural 7-series clock and I/O primitives for b200_io_tb, with buffer
// delays: MUX_DLY on the radio_clk BUFGMUX, BUFR_DLY on the DATA_CLK / 2 BUFR.
`timescale 1ns/1ps
module BUFG(input I, output O); assign #0.5 O = I; endmodule
module BUFR #(parameter BUFR_DIVIDE="2", parameter SIM_DEVICE="7SERIES") (input I, input CE, input CLR, output reg O = 0);
  always @(posedge I or posedge CLR) if (CLR) O <= 0; else O <= #(`BUFR_DLY) ~O;
endmodule
module BUFGMUX (input I0, input I1, input S, output O); assign #(`MUX_DLY) O = S ? I1 : I0; endmodule
module IDDR #(parameter DDR_CLK_EDGE="SAME_EDGE") (input C, input CE, input R, input S, input D, output reg Q1, output reg Q2);
  reg dn;
  always @(negedge C) dn <= D;
  always @(posedge C) begin Q1 <= D; Q2 <= dn; end
endmodule
module ODDR #(parameter DDR_CLK_EDGE="SAME_EDGE") (input C, input CE, input R, input S, input D1, input D2, output Q);
  assign Q = C ? D1 : D2;
endmodule

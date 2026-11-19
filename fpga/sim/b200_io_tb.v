// SPDX-License-Identifier: LGPL-3.0-or-later
`timescale 1ns/1ps
// b200_io word order: MIMO R1 (RX_FRAME high) -> radio 1, R2 -> radio 0;
// T1 (TX_FRAME high) <- radio 1, T2 <- radio 0. SISO: the one word in both.
module b200_io_tb;
  reg rx_clk = 0, areset = 1, mimo = 0, rx_frame = 0;
  reg [11:0] rx_data = 0;
  always #8 rx_clk = ~rx_clk;
  reg [7:0] w = 0; wire [7:0] wm = w - 8'd1;                                // word counter
  // I on the falling edge, Q on the next rising edge, frame high for R1
  always @(posedge rx_clk) begin
    #4 w = w + 1;
    rx_frame = mimo ? w[0] : 1'b1;
    rx_data = (mimo ? (w[0] ? 12'h100 : 12'h300) : 12'h500) | (wm >> 1);   // I
  end
  always @(negedge rx_clk) #4 rx_data = (mimo ? (w[0] ? 12'h200 : 12'h400) : 12'h600) | (wm >> 1);  // Q
  wire rclk, rrst; wire [11:0] i0, q0, i1, q1; wire stb, txstb, tx_clk, tx_frame; wire [11:0] tx_data;
  b200_io dut (.areset(areset), .mimo(mimo), .radio_clk(rclk), .radio_rst(rrst),
    .rx_i0(i0), .rx_q0(q0), .rx_i1(i1), .rx_q1(q1), .rx_stb(stb),
    .tx_i0(12'hA0A), .tx_q0(12'hB0B), .tx_i1(12'hC0C), .tx_q1(12'hD0D), .tx_stb(txstb),
    .rx_clk(rx_clk), .rx_frame(rx_frame), .rx_data(rx_data), .tx_clk(tx_clk), .tx_frame(tx_frame), .tx_data(tx_data));
  integer err = 0, nrx = 0, ntx1 = 0, ntx2 = 0;
  initial begin
    #100 areset = 0;
    #2000 mimo = `MIMO;
    #6000 $display("%s rx checked %0d, tx T1 %0d T2 %0d, errors %0d", `MIMO ? "MIMO" : "SISO", nrx, ntx1, ntx2, err);
    if (err == 0 && nrx > 50 && ntx1 > 50 && (`MIMO == 0 || ntx2 > 50)) $display("PASS"); else $display("FAIL");
    $finish;
  end
  always @(posedge rclk) if (!rrst && $time > 4000 && stb) begin
    nrx = nrx + 1;
    if (`MIMO) begin
      if (i0[11:8] != 4'h3 || q0[11:8] != 4'h4 || i1[11:8] != 4'h1 || q1[11:8] != 4'h2 ||
          i0[7:0] != q0[7:0] || i1[7:0] != q1[7:0] || i0[7:0] != i1[7:0]) begin
        err = err + 1; if (err < 5) $display("rx bad %h %h %h %h", i0, q0, i1, q1);
      end
    end else if (i0[11:8] != 4'h5 || q0[11:8] != 4'h6 || i0 != i1 || q0 != q1 || i0[7:0] != q0[7:0]) begin
      err = err + 1; if (err < 5) $display("rx bad %h %h %h %h", i0, q0, i1, q1);
    end
  end
  // TX: sample the pins mid-phase (ODDR: I while tx_clk high, Q while low)
  always @(posedge tx_clk) if ($time > 4000) begin
    #4 if (`MIMO) begin
      if (tx_frame) begin ntx1 = ntx1 + 1; if (tx_data != 12'hC0C) begin err = err + 1; $display("T1 I %h", tx_data); end end
      else          begin ntx2 = ntx2 + 1; if (tx_data != 12'hA0A) begin err = err + 1; $display("T2 I %h", tx_data); end end
    end else begin ntx1 = ntx1 + 1; if (tx_data != 12'hA0A) begin err = err + 1; $display("SISO I %h", tx_data); end end
  end
endmodule

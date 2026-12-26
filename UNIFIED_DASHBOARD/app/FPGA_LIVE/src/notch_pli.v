// ------------------------------------------------------------
// NOTCH_PLI — Power Line Interference Notch Filter (50 Hz)
// 2nd-order IIR Notch = 1 Direct Form II Transposed biquad
//
// Source SOS coefficients (from filters/notch/outputs/notch_sos_coeffs.npz):
//   fs = 128 Hz, fc = 50 Hz, Q = 35, order = 2
//   Section 1: b=[0.96611189, 1.49362918, 0.96611189], a=[1, 1.49362918, 0.93222379]
//
// Q2.14 FIXED-POINT COEFFICIENTS (exact, no saturation needed — all fit in [-2.0, +1.99994]):
//   value * 16384, rounded to nearest integer, then 16-bit hex
//
//   b0 = 0.96611189 -> 15830 -> 0x3DD6
//   b1 = 1.49362918 -> 24472 -> 0x5F98
//   b2 = 0.96611189 -> 15830 -> 0x3DD6
//   a1 = 1.49362918 -> 24472 -> 0x5F98
//   a2 = 0.93222379 -> 15273 -> 0x3B99
//
// ------------------------------------------------------------

`timescale 1ns / 1ps

module notch_pli (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    sample_en,
    input  wire signed [15:0]      x_in,
    output wire signed [15:0]      y_out
);

    // Coefficients (Q2.14, exact from .npz)
    localparam signed [15:0] B0 = 16'sh3DD5;   //  0.9661
    localparam signed [15:0] B1 = 16'sh5F98;   //  1.4936
    localparam signed [15:0] B2 = 16'sh3DD5;   //  0.9661
    localparam signed [15:0] A1 = 16'sh5F98;   //  1.4936
    localparam signed [15:0] A2 = 16'sh3BAA;   //  0.9322

    biquad_df2t #(
        .DATA_WIDTH  (16),
        .COEFF_WIDTH (16),
        .ACC_WIDTH   (32)
    ) pli_biquad (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (x_in),
        .y_out     (y_out),
        .b0        (B0),
        .b1        (B1),
        .b2        (B2),
        .a1        (A1),
        .a2        (A2),
        .sat_flag  ()
    );

endmodule

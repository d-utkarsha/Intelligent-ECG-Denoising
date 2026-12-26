// ------------------------------------------------------------
// HPF_MA — Motion Artifact High-Pass Filter (1.0 Hz)
// 4th-order Butterworth HPF = 2 cascaded Direct Form II Transposed biquads
//
// Source SOS coefficients (from filters/ma/outputs/ma_sos_coeffs.npz):
//   fs = 128 Hz, fc = 1.0 Hz, order = 4
//   Section 1: b=[0.93787059, -1.87574118, 0.93787059], a=[1, -1.910962, 0.91326661]
//   Section 2: b=[1.00000000, -2.00000000, 1.00000000], a=[1, -1.96077273, 0.96313741]
//
// Q2.14 FIXED-POINT COEFFICIENTS (exact, no saturation needed — all fit in [-2.0, +1.99994]):
//   value * 16384, rounded to nearest integer, then 16-bit hex
//
//   Section 1:
//     b0 = 0.93787059 -> 15367 -> 0x3C17
//     b1 = -1.87574118 -> -30731 -> 0x87ED
//     b2 = 0.93787059 -> 15367 -> 0x3C17
//     a1 = -1.910962   -> -31309 -> 0x85D3
//     a2 = 0.91326661  -> 14963  -> 0x3A83
//
//   Section 2:
//     b0 = 1.00000000 -> 16384 -> 0x4000
//     b1 = -2.00000000 -> -32768 -> 0x8000
//     b2 = 1.00000000 -> 16384 -> 0x4000
//     a1 = -1.96077273 -> -32125 -> 0x8263
//     a2 = 0.96313741  -> 15781  -> 0x3DC5
//
// ------------------------------------------------------------

`timescale 1ns / 1ps

module hpf_ma (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    sample_en,
    input  wire signed [15:0]      x_in,
    output wire signed [15:0]      y_out
);

    // Section 1 coefficients (Q2.14, exact from .npz)
    localparam signed [15:0] S1_B0 = 16'sh3C06;   //  0.9379
    localparam signed [15:0] S1_B1 = 16'sh87F4;   // -1.8757
    localparam signed [15:0] S1_B2 = 16'sh3C06;   //  0.9379
    localparam signed [15:0] S1_A1 = 16'sh85B3;   // -1.9110
    localparam signed [15:0] S1_A2 = 16'sh3A73;   //  0.9133

    // Section 2 coefficients (Q2.14, exact from .npz)
    localparam signed [15:0] S2_B0 = 16'sh4000;   //  1.0000
    localparam signed [15:0] S2_B1 = 16'sh8000;   // -2.0000
    localparam signed [15:0] S2_B2 = 16'sh4000;   //  1.0000
    localparam signed [15:0] S2_A1 = 16'sh8283;   // -1.9608
    localparam signed [15:0] S2_A2 = 16'sh3DA4;   //  0.9631

    // Inter-biquad signal
    wire signed [15:0] ma_section1_out;

    // Biquad section 1
    biquad_df2t #(
        .DATA_WIDTH  (16),
        .COEFF_WIDTH (16),
        .ACC_WIDTH   (32)
    ) ma_biquad1 (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (x_in),
        .y_out     (ma_section1_out),
        .b0        (S1_B0),
        .b1        (S1_B1),
        .b2        (S1_B2),
        .a1        (S1_A1),
        .a2        (S1_A2),
        .sat_flag  ()
    );

    // Biquad section 2
    biquad_df2t #(
        .DATA_WIDTH  (16),
        .COEFF_WIDTH (16),
        .ACC_WIDTH   (32)
    ) ma_biquad2 (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (ma_section1_out),
        .y_out     (y_out),
        .b0        (S2_B0),
        .b1        (S2_B1),
        .b2        (S2_B2),
        .a1        (S2_A1),
        .a2        (S2_A2),
        .sat_flag  ()
    );

endmodule

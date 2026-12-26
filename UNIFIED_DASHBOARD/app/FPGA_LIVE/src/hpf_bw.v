// ------------------------------------------------------------
// HPF_BW — Baseline Wander High-Pass Filter (0.5 Hz)
// 4th-order Butterworth HPF = 2 cascaded Direct Form II Transposed biquads
//
// Source SOS coefficients (from filters/hpf/outputs/hpf_sos_coeffs.npz):
//   fs = 128 Hz, fc = 0.5 Hz, order = 4
//   Section 1: b=[0.96843993, -1.93687986, 0.96843993], a=[1, -1.95507006, 0.95565907]
//   Section 2: b=[1.00000000, -2.00000000, 1.00000000], a=[1, -1.98079496, 0.98139172]
//
// Q2.14 FIXED-POINT COEFFICIENTS (exact, no saturation needed — all fit in [-2.0, +1.99994]):
//   value * 16384, rounded to nearest integer, then 16-bit hex
//
//   Section 1:
//     b0 = 0.96843993 -> 15867 -> 0x3DFB
//     b1 = -1.93687986 -> -31734 -> 0x840A
//     b2 = 0.96843993 -> 15867 -> 0x3DFB
//     a1 = -1.95507006 -> -32032 -> 0x82E0
//     a2 = 0.95565907 -> 15657 -> 0x3D2A
//
//   Section 2:
//     b0 = 1.00000000 -> 16384 -> 0x4000
//     b1 = -2.00000000 -> -32768 -> 0x8000
//     b2 = 1.00000000 -> 16384 -> 0x4000
//     a1 = -1.98079496 -> -32454 -> 0x813B
//     a2 = 0.98139172 -> 16080 -> 0x3ECF
//
// ------------------------------------------------------------

`timescale 1ns / 1ps

module hpf_bw (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    sample_en,
    input  wire signed [15:0]      x_in,
    output wire signed [15:0]      y_out
);

    // Section 1 coefficients (Q2.14, exact from .npz)
    localparam signed [15:0] S1_B0 = 16'sh3DFB;   //  0.9684
    localparam signed [15:0] S1_B1 = 16'sh840A;   // -1.9369
    localparam signed [15:0] S1_B2 = 16'sh3DFB;   //  0.9684
    localparam signed [15:0] S1_A1 = 16'sh82E0;   // -1.9551
    localparam signed [15:0] S1_A2 = 16'sh3D2A;   //  0.9557

    // Section 2 coefficients (Q2.14, exact from .npz)
    localparam signed [15:0] S2_B0 = 16'sh4000;   //  1.0000
    localparam signed [15:0] S2_B1 = 16'sh8000;   // -2.0000
    localparam signed [15:0] S2_B2 = 16'sh4000;   //  1.0000
    localparam signed [15:0] S2_A1 = 16'sh813B;   // -1.9808
    localparam signed [15:0] S2_A2 = 16'sh3ECF;   //  0.9814

    // Inter-biquad signal
    wire signed [15:0] bw_section1_out;

    // Biquad section 1
    biquad_df2t #(
        .DATA_WIDTH  (16),
        .COEFF_WIDTH (16),
        .ACC_WIDTH   (32)
    ) bw_biquad1 (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (x_in),
        .y_out     (bw_section1_out),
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
    ) bw_biquad2 (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (bw_section1_out),
        .y_out     (y_out),
        .b0        (S2_B0),
        .b1        (S2_B1),
        .b2        (S2_B2),
        .a1        (S2_A1),
        .a2        (S2_A2),
        .sat_flag  ()
    );

endmodule

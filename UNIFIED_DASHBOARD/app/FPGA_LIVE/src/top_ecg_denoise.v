`timescale 1ns / 1ps

// ------------------------------------------------------------
// TOP_ECG_DENOISE — Full ECG Denoising Filter Chain
//
// Chains: HPF_BW (0.5 Hz) -> NOTCH_PLI (50 Hz) -> HPF_MA (1.0 Hz)
//
// Each stage has a bypass enable driven by external pins:
//   sample_en : processing strobe (push button)
//   en_bw     : enable HPF_BW stage   (Baseline Wander removal)
//   en_pli    : enable NOTCH_PLI stage (Power Line Interference removal)
//   en_ma     : enable HPF_MA stage   (Motion Artifact removal)
//
// When a stage is bypassed, its input passes straight to output.
//
// Fixed-point: Q1.15 throughout.
// ------------------------------------------------------------

module top_ecg_denoise (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    sample_en,
    input  wire                    en_bw,   // enable HPF_BW (1 = active, 0 = bypass)
    input  wire                    en_pli,  // enable NOTCH_PLI (1 = active, 0 = bypass)
    input  wire                    en_ma,   // enable HPF_MA (1 = active, 0 = bypass)
    input  wire signed [15:0]      x_in,    // input ECG sample (Q1.15)
    output wire signed [15:0]      y_out    // denoised output (Q1.15)
);

    // --------------------------------------------------------
    // Stage 1: HPF_BW (Baseline Wander 0.5 Hz)
    // --------------------------------------------------------
    wire signed [15:0] bw_out;
    wire signed [15:0] bw_stage_out;

    hpf_bw bw_inst (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (x_in),
        .y_out     (bw_out)
    );

    // Bypass mux for stage 1
    assign bw_stage_out = en_bw ? bw_out : x_in;

    // --------------------------------------------------------
    // Stage 2: NOTCH_PLI (Power Line Interference 50 Hz)
    // --------------------------------------------------------
    wire signed [15:0] pli_out;
    wire signed [15:0] pli_stage_out;

    notch_pli pli_inst (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (bw_stage_out),
        .y_out     (pli_out)
    );

    // Bypass mux for stage 2
    assign pli_stage_out = en_pli ? pli_out : bw_stage_out;

    // --------------------------------------------------------
    // Stage 3: HPF_MA (Motion Artifact 1.0 Hz)
    // --------------------------------------------------------
    wire signed [15:0] ma_out;

    hpf_ma ma_inst (
        .clk       (clk),
        .rst_n     (rst_n),
        .sample_en (sample_en),
        .x_in      (pli_stage_out),
        .y_out     (ma_out)
    );

    // Bypass mux for stage 3
    assign y_out = en_ma ? ma_out : pli_stage_out;

endmodule
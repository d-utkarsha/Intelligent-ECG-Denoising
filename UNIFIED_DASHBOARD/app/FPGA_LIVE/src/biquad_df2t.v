// ------------------------------------------------------------
// Direct Form II Transposed Biquad Filter (Fixed-Point)
// Q1.15 DATA, Q2.14 COEFFICIENTS
//
// This format can represent ALL SOS coefficients from your .npz files:
//   -1.93, -2.0, 1.49, etc. (range [-2.0, +1.99994])
//
// Difference equation (DF2T):
//   y[n]   = b0*x[n] + v1[n-1]
//   v1[n]  = b1*x[n] - a1*y[n] + v2[n-1]
//   v2[n]  = b2*x[n] - a2*y[n]
//
// Fixed-point formats:
//   - data  : Q1.15 (1 sign, 15 frac), range [-1.0, +0.99997]
//   - coeffs: Q2.14 (2 sign/int, 14 frac), range [-2.0, +1.99994]
//   - product: Q3.29 (3 sign/int, 29 frac), 32-bit accumulator
//   - shift: >> 14 to get Q3.15, then saturate to Q1.15 for storage
//
// Parameters:
//   DATA_WIDTH  : width of input/output samples (default 16, Q1.15)
//   COEFF_WIDTH : width of filter coefficients (default 16, Q2.14)
//   ACC_WIDTH   : internal accumulator width (default 32)
// ------------------------------------------------------------

`timescale 1ns / 1ps

module biquad_df2t #(
    parameter DATA_WIDTH  = 16,
    parameter COEFF_WIDTH = 16,
    parameter ACC_WIDTH   = 36
) (
    input  wire                    clk,
    input  wire                    rst_n,      // active-low synchronous reset
    input  wire                    sample_en,  // sample strobe (1 cycle per new sample)
    input  wire signed [DATA_WIDTH-1:0] x_in,  // input sample (Q1.15)
    output reg  signed [DATA_WIDTH-1:0] y_out, // filtered output sample (Q1.15)
    output wire                    sat_flag,   // 1 if output saturated this cycle
    // Filter coefficients (SOS second-order section, Q2.14)
    input  wire signed [COEFF_WIDTH-1:0] b0,
    input  wire signed [COEFF_WIDTH-1:0] b1,
    input  wire signed [COEFF_WIDTH-1:0] b2,
    input  wire signed [COEFF_WIDTH-1:0] a1,
    input  wire signed [COEFF_WIDTH-1:0] a2
);

    // High-precision state variables (at least 36-bit Q.29) prevent IIR limit cycles & overflow
    localparam INT_WIDTH = (ACC_WIDTH >= 36) ? ACC_WIDTH : 36;
    reg signed [INT_WIDTH-1:0] v1_reg, v2_reg;
    reg signed [INT_WIDTH-1:0] v1_next, v2_next;

    // Combinational products & accumulator
    reg signed [INT_WIDTH-1:0] p_b0x, p_b1x, p_b2x, p_a1y, p_a2y;
    reg signed [INT_WIDTH-1:0] y_acc, y_shifted;
    reg signed [DATA_WIDTH-1:0] y_next;
    reg                         sat_next;

    localparam signed [INT_WIDTH-1:0] Q15_MAX =  36'sd32767;
    localparam signed [INT_WIDTH-1:0] Q15_MIN = -36'sd32768;

    assign sat_flag = sat_next;

    always @* begin
        // y[n] = b0*x[n] + v1[n-1], rounded from Q.29 to Q.15
        p_b0x     = $signed(b0) * $signed(x_in);
        y_acc     = p_b0x + v1_reg;
        y_shifted = (y_acc + 36'sd8192) >>> 14;

        if (y_shifted > Q15_MAX) begin
            y_next   = Q15_MAX[DATA_WIDTH-1:0];
            sat_next = 1'b1;
        end else if (y_shifted < Q15_MIN) begin
            y_next   = Q15_MIN[DATA_WIDTH-1:0];
            sat_next = 1'b1;
        end else begin
            y_next   = y_shifted[DATA_WIDTH-1:0];
            sat_next = 1'b0;
        end

        // v1[n] = b1*x[n] - a1*y[n] + v2[n-1] (full precision)
        p_b1x   = $signed(b1) * $signed(x_in);
        p_a1y   = $signed(a1) * $signed(y_next);
        v1_next = p_b1x - p_a1y + v2_reg;

        // v2[n] = b2*x[n] - a2*y[n] (full precision)
        p_b2x   = $signed(b2) * $signed(x_in);
        p_a2y   = $signed(a2) * $signed(y_next);
        v2_next = p_b2x - p_a2y;
    end

    // Sequential state update
    always @(posedge clk) begin
        if (!rst_n) begin
            v1_reg <= {INT_WIDTH{1'b0}};
            v2_reg <= {INT_WIDTH{1'b0}};
            y_out  <= {DATA_WIDTH{1'b0}};
        end else if (sample_en) begin
            v1_reg <= v1_next;
            v2_reg <= v2_next;
            y_out  <= y_next;
        end
    end

endmodule

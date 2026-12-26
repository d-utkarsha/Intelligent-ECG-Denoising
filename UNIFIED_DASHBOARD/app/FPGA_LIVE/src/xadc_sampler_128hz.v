`timescale 1ns / 1ps

// ============================================================================
// xadc_sampler_128hz — Deterministic 128 Hz XADC DRP Reader + 256x Oversampler
// ============================================================================
// Reads PYNQ-Z2 built-in Zynq XADC auxiliary channel VAUX1 (Arduino A0) via DRP
// (address 7'h11), averages 256 conversions evenly spaced across each 1/128 s
// interval (390,625 cycles @ 50 MHz), and subtracts dc_offset_u16 to output
// a DC-centered signed Q1.15 ECG sample.
// ============================================================================

module xadc_sampler_128hz #(
    parameter integer CLK_FREQ_HZ       = 20_000_000,
    parameter integer SAMPLE_RATE_HZ    = 128,
    parameter integer OVERSAMPLE_COUNT  = 256,
    parameter integer READ_INTERVAL_CLK = 600,        // 256 * 600 = 153,600 < 156,250
    parameter [6:0]   VAUX_DRP_ADDR     = 7'h11       // VAUXP1/VAUXN1 (PYNQ-Z2 A0)
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               enable,
    input  wire [15:0]        dc_offset_u16,          // Calibrated midpoint (default 32768)

    // XADC Wizard DRP Interface
    output reg  [6:0]         daddr_out,
    output reg                den_out,
    output wire               dwe_out,
    output wire [15:0]        di_out,
    input  wire [15:0]        do_in,
    input  wire               drdy_in,

    // 128 Hz Sample Output
    output reg                sample_valid,
    output reg  [15:0]        raw_adc_u16,            // 16-bit oversampled unsigned [0..65520]
    output reg  signed [15:0] x_adc_q15               // Signed Q1.15 centered sample
);

    localparam integer CYCLES_PER_SAMPLE = CLK_FREQ_HZ / SAMPLE_RATE_HZ; // 390,625 @ 50 MHz

    assign dwe_out = 1'b0;
    assign di_out  = 16'd0;

    reg [19:0] sample_cnt;
    reg [11:0] sub_cnt;
    reg [8:0]  read_cnt;
    reg [19:0] acc_u20;
    reg        drp_busy;

    // Combinational centering & saturation for end-of-period update
    reg [15:0] avg_u16_next;
    reg signed [16:0] diff_s17;
    reg signed [15:0] q15_next;

    always @* begin
        // acc_u20 holds sum of 256 x 12-bit readings -> [19:4] is 16-bit oversampled value
        if (read_cnt == OVERSAMPLE_COUNT[8:0]) begin
            avg_u16_next = acc_u20[19:4];
        end else if (read_cnt != 9'd0) begin
            // Fallback if fewer than 256 reads completed (e.g., short simulation test)
            avg_u16_next = {do_in[15:4], 4'b0000};
        end else begin
            avg_u16_next = raw_adc_u16;
        end

        // Apply 1-bit (/2) digital headroom so rail-to-rail AD8232 spikes (0..3.3V)
        // map to [-16384, +16383] in Q1.15 and never saturate downstream high-Q IIR biquads.
        diff_s17 = $signed({1'b0, avg_u16_next}) - $signed({1'b0, dc_offset_u16});
        q15_next = diff_s17[16:1];
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            daddr_out    <= VAUX_DRP_ADDR;
            den_out      <= 1'b0;
            sample_cnt   <= 20'd0;
            sub_cnt      <= 12'd0;
            read_cnt     <= 9'd0;
            acc_u20      <= 20'd0;
            drp_busy     <= 1'b0;
            sample_valid <= 1'b0;
            raw_adc_u16  <= 16'd32768;
            x_adc_q15    <= 16'sd0;
        end else begin
            den_out      <= 1'b0;
            sample_valid <= 1'b0;
            daddr_out    <= VAUX_DRP_ADDR;

            if (!enable) begin
                sample_cnt <= 20'd0;
                sub_cnt    <= 12'd0;
                read_cnt   <= 9'd0;
                acc_u20    <= 20'd0;
                drp_busy   <= 1'b0;
            end else begin
                // Handle incoming DRP conversion read
                if (drdy_in && drp_busy) begin
                    drp_busy <= 1'b0;
                    if (read_cnt < OVERSAMPLE_COUNT[8:0]) begin
                        acc_u20  <= acc_u20 + {8'd0, do_in[15:4]};
                        read_cnt <= read_cnt + 9'd1;
                    end
                end

                // Trigger evenly-spaced DRP reads across the 128 Hz frame
                if (sub_cnt == READ_INTERVAL_CLK[11:0] - 12'd1) begin
                    sub_cnt <= 12'd0;
                    if ((read_cnt < OVERSAMPLE_COUNT[8:0]) && !drp_busy) begin
                        den_out  <= 1'b1;
                        drp_busy <= 1'b1;
                    end
                end else begin
                    sub_cnt <= sub_cnt + 12'd1;
                end

                // Exact 128 Hz sample boundary
                if (sample_cnt >= CYCLES_PER_SAMPLE - 1) begin
                    sample_cnt   <= 20'd0;
                    sub_cnt      <= 12'd0;
                    read_cnt     <= 9'd0;
                    acc_u20      <= 20'd0;
                    drp_busy     <= 1'b0;
                    raw_adc_u16  <= avg_u16_next;
                    x_adc_q15    <= q15_next;
                    sample_valid <= 1'b1;
                end else begin
                    sample_cnt <= sample_cnt + 20'd1;
                end
            end
        end
    end

endmodule

`timescale 1ns / 1ps

// ============================================================================
// ecg_live_system — Top-Level Live Electrode Acquisition + FPGA Filter System
// ============================================================================
// Combines:
//   1. xadc_sampler_128hz : Reads PYNQ-Z2 XADC VAUX1 (Arduino A0) @ 128 Hz
//                           with 256x oversampling + DC centering to Q1.15
//   2. top_ecg_denoise    : Cascaded biquads (HPF_BW -> NOTCH_PLI -> HPF_MA)
//   3. sample_fifo_sync   : 256-sample hardware FIFO storing aligned (x_raw, y_filt)
//   4. axi_live_ctrl      : AXI4-Lite slave for Zynq ARM PS
// ============================================================================

module ecg_live_system #(
    parameter integer CLK_FREQ_HZ       = 20_000_000,
    parameter integer SAMPLE_RATE_HZ    = 128,
    parameter integer OVERSAMPLE_COUNT  = 256,
    parameter integer READ_INTERVAL_CLK = 600
) (
    // AXI4-Lite Slave Interface (connected to Zynq PS M_AXI_GP0)
    input  wire        s_axi_aclk,
    input  wire        s_axi_aresetn,
    input  wire [31:0] s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [31:0] s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // Clock & Reset
    input  wire        clk,
    input  wire        rst_n,

    // XADC Wizard DRP Interface (wired to xadc_wiz_0 in Vivado BD)
    output wire [6:0]  xadc_daddr,
    output wire        xadc_den,
    output wire        xadc_dwe,
    output wire [15:0] xadc_di,
    input  wire [15:0] xadc_do,
    input  wire        xadc_drdy,

    // AD8232 Leads-Off Digital Pins (AR3 = LO+, AR2 = LO-)
    input  wire        lo_plus,
    input  wire        lo_minus,

    // PYNQ-Z2 Status LEDs
    output wire [3:0]  led,
    output wire        led4_r,
    output wire        led4_g,
    output wire        led4_b,
    output wire        led5_r,
    output wire        led5_g,
    output wire        led5_b
);

    // Control signals from AXI4-Lite
    wire               ctrl_sample_en;
    wire               ctrl_en_bw;
    wire               ctrl_en_pli;
    wire               ctrl_en_ma;
    wire               ctrl_soft_rst;
    wire               ctrl_arm_busy;
    wire               ctrl_adc_mode;
    wire [15:0]        ctrl_dc_offset;
    wire signed [15:0] ctrl_x_in;

    wire               effective_rst_n = rst_n & ~ctrl_soft_rst;

    // XADC 128 Hz Sampler outputs
    wire               adc_sample_valid;
    wire [15:0]        adc_raw_u16;
    wire signed [15:0] adc_x_q15;

    xadc_sampler_128hz #(
        .CLK_FREQ_HZ       (CLK_FREQ_HZ),
        .SAMPLE_RATE_HZ    (SAMPLE_RATE_HZ),
        .OVERSAMPLE_COUNT  (OVERSAMPLE_COUNT),
        .READ_INTERVAL_CLK (READ_INTERVAL_CLK)
    ) adc_sampler_inst (
        .clk           (clk),
        .rst_n         (effective_rst_n),
        .enable        (ctrl_adc_mode),
        .dc_offset_u16 (ctrl_dc_offset),
        .daddr_out     (xadc_daddr),
        .den_out       (xadc_den),
        .dwe_out       (xadc_dwe),
        .di_out        (xadc_di),
        .do_in         (xadc_do),
        .drdy_in       (xadc_drdy),
        .sample_valid  (adc_sample_valid),
        .raw_adc_u16   (adc_raw_u16),
        .x_adc_q15     (adc_x_q15)
    );

    // Select input stream: Live XADC (adc_mode=1) or AXI manual replay (adc_mode=0)
    wire               filter_sample_en = ctrl_adc_mode ? adc_sample_valid : ctrl_sample_en;
    wire signed [15:0] filter_x_in      = ctrl_adc_mode ? adc_x_q15        : ctrl_x_in;
    wire signed [15:0] filter_y_out;

    top_ecg_denoise filter_chain (
        .clk       (clk),
        .rst_n     (effective_rst_n),
        .sample_en (filter_sample_en),
        .en_bw     (ctrl_en_bw),
        .en_pli    (ctrl_en_pli),
        .en_ma     (ctrl_en_ma),
        .x_in      (filter_x_in),
        .y_out     (filter_y_out)
    );

    // 1-clock pipeline alignment: top_ecg_denoise registers y_out on filter_sample_en
    reg               fifo_wr_en;
    reg signed [15:0] x_raw_d1;
    reg [15:0]        raw_u16_d1;
    reg [7:0]         seq_cnt;
    reg               lo_p_d1, lo_m_d1;
    reg               bw_d1, pli_d1, ma_d1;

    always @(posedge clk) begin
        if (!effective_rst_n) begin
            fifo_wr_en <= 1'b0;
            x_raw_d1   <= 16'sd0;
            raw_u16_d1 <= 16'd32768;
            seq_cnt    <= 8'd0;
            lo_p_d1    <= 1'b0;
            lo_m_d1    <= 1'b0;
            bw_d1      <= 1'b0;
            pli_d1     <= 1'b0;
            ma_d1      <= 1'b0;
        end else begin
            fifo_wr_en <= filter_sample_en;
            if (filter_sample_en) begin
                x_raw_d1   <= filter_x_in;
                raw_u16_d1 <= ctrl_adc_mode ? adc_raw_u16 : 16'd0;
                seq_cnt    <= seq_cnt + 8'd1;
                lo_p_d1    <= lo_plus;
                lo_m_d1    <= lo_minus;
                bw_d1      <= ctrl_en_bw;
                pli_d1     <= ctrl_en_pli;
                ma_d1      <= ctrl_en_ma;
            end
        end
    end

    wire [63:0] fifo_wr_word = {
        3'b000,
        ma_d1,
        pli_d1,
        bw_d1,
        lo_m_d1,
        lo_p_d1,
        seq_cnt,
        raw_u16_d1,
        filter_y_out,
        x_raw_d1
    };

    wire        fifo_rd_en;
    wire [63:0] fifo_rd_data;
    wire [8:0]  fifo_count;
    wire        fifo_empty;
    wire        fifo_full;
    wire        fifo_overflow;

    sample_fifo_sync #(
        .DATA_WIDTH (64),
        .ADDR_WIDTH (8)
    ) fifo_inst (
        .clk             (clk),
        .rst_n           (rst_n),
        .clear           (ctrl_soft_rst),
        .wr_en           (fifo_wr_en),
        .wr_data         (fifo_wr_word),
        .rd_en           (fifo_rd_en),
        .rd_data         (fifo_rd_data),
        .count           (fifo_count),
        .empty           (fifo_empty),
        .full            (fifo_full),
        .overflow_sticky (fifo_overflow)
    );

    axi_live_ctrl ctrl_inst (
        .s_axi_aclk         (s_axi_aclk),
        .s_axi_aresetn      (s_axi_aresetn),
        .s_axi_awaddr       (s_axi_awaddr),
        .s_axi_awvalid      (s_axi_awvalid),
        .s_axi_awready      (s_axi_awready),
        .s_axi_wdata        (s_axi_wdata),
        .s_axi_wvalid       (s_axi_wvalid),
        .s_axi_wready       (s_axi_wready),
        .s_axi_bresp        (s_axi_bresp),
        .s_axi_bvalid       (s_axi_bvalid),
        .s_axi_bready       (s_axi_bready),
        .s_axi_araddr       (s_axi_araddr),
        .s_axi_arvalid      (s_axi_arvalid),
        .s_axi_arready      (s_axi_arready),
        .s_axi_rdata        (s_axi_rdata),
        .s_axi_rresp        (s_axi_rresp),
        .s_axi_rvalid       (s_axi_rvalid),
        .s_axi_rready       (s_axi_rready),
        .ctrl_sample_en     (ctrl_sample_en),
        .ctrl_en_bw         (ctrl_en_bw),
        .ctrl_en_pli        (ctrl_en_pli),
        .ctrl_en_ma         (ctrl_en_ma),
        .ctrl_soft_rst      (ctrl_soft_rst),
        .ctrl_arm_busy      (ctrl_arm_busy),
        .ctrl_adc_mode      (ctrl_adc_mode),
        .ctrl_dc_offset     (ctrl_dc_offset),
        .ctrl_x_in          (ctrl_x_in),
        .filter_y_out       (filter_y_out),
        .fifo_rd_en         (fifo_rd_en),
        .fifo_rd_data       (fifo_rd_data),
        .fifo_count         (fifo_count),
        .fifo_empty         (fifo_empty),
        .fifo_full          (fifo_full),
        .fifo_overflow      (fifo_overflow),
        .lo_plus_live       (lo_plus),
        .lo_minus_live      (lo_minus),
        .latest_raw_adc_u16 (adc_raw_u16)
    );

    // ------------------------------------------------------------------------
    // Visual Hardware Status LEDs on PYNQ-Z2 (low-power: derived from 128 Hz seq_cnt)
    //   LD0 : 1 Hz sampling heartbeat
    //   LD1 : HPF_BW active
    //   LD2 : NOTCH_PLI active
    //   LD3 : HPF_MA active
    //   LD4 : RED = Leads-Off, GREEN = Live ECG Connected, BLUE = AXI Replay Mode
    //   LD5 : 4 Hz Cyan blink when ARM AI / Streaming active
    // ------------------------------------------------------------------------
    wire leads_off = lo_plus | lo_minus;

    assign led[0] = seq_cnt[6];
    assign led[1] = ctrl_en_bw;
    assign led[2] = ctrl_en_pli;
    assign led[3] = ctrl_en_ma;

    assign led4_r = ctrl_adc_mode & leads_off;
    assign led4_g = ctrl_adc_mode & ~leads_off;
    assign led4_b = ~ctrl_adc_mode;

    assign led5_r = 1'b0;
    assign led5_g = ctrl_arm_busy & seq_cnt[4];
    assign led5_b = ctrl_arm_busy & seq_cnt[4];

endmodule

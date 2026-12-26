`timescale 1ns / 1ps

// ============================================================================
// axi_live_ctrl — AXI4-Lite Slave for Live XADC + Cascaded FPGA ECG Denoiser
// ============================================================================
// Register map (byte offset decoded on addr[4:2]):
//   0x00 : REG_X_IN         (RW) [15:0] manual x_in (Q1.15); write pulses manual sample_en
//   0x04 : REG_Y_OUT        (RO) [15:0] latest filter y_out (sign-extended)
//   0x08 : REG_CTRL         (RW) [0] manual sample_en (auto-clears)
//                                [1] en_bw
//                                [2] en_pli
//                                [3] en_ma
//                                [4] soft_rst (auto-clears, resets filter + FIFO)
//                                [5] arm_busy (LED indicator)
//                                [6] adc_mode (1 = live 128 Hz XADC, 0 = manual AXI replay)
//   0x0C : REG_VERSION      (RO) 32'hEC61_0001
//   0x10 : REG_DC_OFFSET    (RW) [15:0] unsigned 16-bit XADC midpoint (default 32768)
//   0x14 : REG_FIFO_DATA_LO (RO) {y_filt_q15[15:0], x_raw_q15[15:0]}
//   0x18 : REG_FIFO_DATA_HI (RO) {flags[15:0], raw_adc_u16[15:0]} -- reading POPS FIFO
//   0x1C : REG_FIFO_STATUS  (RO) [8:0] count, [9] empty, [10] full, [11] overflow,
//                                [12] lo_plus, [13] lo_minus, [31:16] latest_raw_adc_u16
// ============================================================================

module axi_live_ctrl #(
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 32
) (
    input  wire                            s_axi_aclk,
    input  wire                            s_axi_aresetn,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]   s_axi_awaddr,
    input  wire                            s_axi_awvalid,
    output wire                            s_axi_awready,

    input  wire [C_S_AXI_DATA_WIDTH-1:0]   s_axi_wdata,
    input  wire                            s_axi_wvalid,
    output wire                            s_axi_wready,

    output wire [1:0]                      s_axi_bresp,
    output wire                            s_axi_bvalid,
    input  wire                            s_axi_bready,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]   s_axi_araddr,
    input  wire                            s_axi_arvalid,
    output wire                            s_axi_arready,

    output wire [C_S_AXI_DATA_WIDTH-1:0]   s_axi_rdata,
    output wire [1:0]                      s_axi_rresp,
    output wire                            s_axi_rvalid,
    input  wire                            s_axi_rready,

    // Control Outputs
    output reg                             ctrl_sample_en,
    output reg                             ctrl_en_bw,
    output reg                             ctrl_en_pli,
    output reg                             ctrl_en_ma,
    output reg                             ctrl_soft_rst,
    output reg                             ctrl_arm_busy,
    output reg                             ctrl_adc_mode,
    output reg  [15:0]                     ctrl_dc_offset,

    // Manual x_in / live y_out
    output reg  signed [15:0]              ctrl_x_in,
    input  wire signed [15:0]              filter_y_out,

    // FIFO Read Interface + Live Telemetry
    output reg                             fifo_rd_en,
    input  wire [63:0]                     fifo_rd_data,
    input  wire [8:0]                      fifo_count,
    input  wire                            fifo_empty,
    input  wire                            fifo_full,
    input  wire                            fifo_overflow,
    input  wire                            lo_plus_live,
    input  wire                            lo_minus_live,
    input  wire [15:0]                     latest_raw_adc_u16
);

    localparam [2:0] WORD_X_IN         = 3'd0; // 0x00
    localparam [2:0] WORD_Y_OUT        = 3'd1; // 0x04
    localparam [2:0] WORD_CTRL         = 3'd2; // 0x08
    localparam [2:0] WORD_VERSION      = 3'd3; // 0x0C
    localparam [2:0] WORD_DC_OFFSET    = 3'd4; // 0x10
    localparam [2:0] WORD_FIFO_DATA_LO = 3'd5; // 0x14
    localparam [2:0] WORD_FIFO_DATA_HI = 3'd6; // 0x18
    localparam [2:0] WORD_FIFO_STATUS  = 3'd7; // 0x1C

    localparam [31:0] HW_VERSION = 32'hEC61_0001;

    reg [31:0] reg_ctrl;
    reg [31:0] reg_x_in;
    reg [15:0] reg_dc_offset;
    reg        sample_pulse;
    reg        soft_rst_pulse;

    reg                          aw_received;
    reg                          w_received;
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_latched;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_latched;
    reg                          bvalid_reg;

    reg                          ar_received;
    reg [C_S_AXI_DATA_WIDTH-1:0] rdata_reg;

    wire aw_handshake = s_axi_awvalid && s_axi_awready;
    wire w_handshake  = s_axi_wvalid  && s_axi_wready;

    assign s_axi_awready = !aw_received && !bvalid_reg;
    assign s_axi_wready  = !w_received  && !bvalid_reg;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_bvalid  = bvalid_reg;

    assign s_axi_arready = !ar_received;
    assign s_axi_rdata   = rdata_reg;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_rvalid  = ar_received;

    // Write path
    always @(posedge s_axi_aclk) begin
        if (!s_axi_aresetn) begin
            aw_received    <= 1'b0;
            w_received     <= 1'b0;
            awaddr_latched <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            wdata_latched  <= {C_S_AXI_DATA_WIDTH{1'b0}};
            bvalid_reg     <= 1'b0;
            reg_ctrl       <= 32'h0000_0040; // Default: adc_mode = 1
            reg_x_in       <= 32'd0;
            reg_dc_offset  <= 16'd32768;
            sample_pulse   <= 1'b0;
            soft_rst_pulse <= 1'b0;
        end else begin
            sample_pulse   <= 1'b0;
            soft_rst_pulse <= 1'b0;

            if (aw_handshake) begin
                aw_received    <= 1'b1;
                awaddr_latched <= s_axi_awaddr;
            end
            if (w_handshake) begin
                w_received    <= 1'b1;
                wdata_latched <= s_axi_wdata;
            end

            if ((aw_received || aw_handshake) && (w_received || w_handshake) && !bvalid_reg) begin
                case (aw_handshake ? s_axi_awaddr[4:2] : awaddr_latched[4:2])
                    WORD_X_IN: begin
                        reg_x_in     <= (w_handshake ? s_axi_wdata : wdata_latched);
                        sample_pulse <= 1'b1;
                    end
                    WORD_CTRL: begin
                        reg_ctrl       <= (w_handshake ? s_axi_wdata : wdata_latched) & 32'hFFFFFFEE;
                        sample_pulse   <= (w_handshake ? s_axi_wdata[0] : wdata_latched[0]);
                        soft_rst_pulse <= (w_handshake ? s_axi_wdata[4] : wdata_latched[4]);
                    end
                    WORD_DC_OFFSET: begin
                        reg_dc_offset  <= (w_handshake ? s_axi_wdata[15:0] : wdata_latched[15:0]);
                    end
                    default: ;
                endcase
                bvalid_reg  <= 1'b1;
                aw_received <= 1'b0;
                w_received  <= 1'b0;
            end else if (bvalid_reg && s_axi_bready) begin
                bvalid_reg <= 1'b0;
            end
        end
    end

    // Read path + atomic FIFO pop on REG_FIFO_DATA_HI
    always @(posedge s_axi_aclk) begin
        if (!s_axi_aresetn) begin
            ar_received <= 1'b0;
            rdata_reg   <= 32'd0;
            fifo_rd_en  <= 1'b0;
        end else begin
            fifo_rd_en <= 1'b0;

            if (s_axi_arvalid && s_axi_arready) begin
                ar_received <= 1'b1;
                case (s_axi_araddr[4:2])
                    WORD_X_IN:         rdata_reg <= reg_x_in;
                    WORD_Y_OUT:        rdata_reg <= {{16{filter_y_out[15]}}, filter_y_out};
                    WORD_CTRL:         rdata_reg <= reg_ctrl;
                    WORD_VERSION:      rdata_reg <= HW_VERSION;
                    WORD_DC_OFFSET:    rdata_reg <= {16'd0, reg_dc_offset};
                    WORD_FIFO_DATA_LO: rdata_reg <= fifo_rd_data[31:0];
                    WORD_FIFO_DATA_HI: begin
                        rdata_reg  <= fifo_rd_data[63:32];
                        if (!fifo_empty)
                            fifo_rd_en <= 1'b1;
                    end
                    WORD_FIFO_STATUS: begin
                        rdata_reg <= {
                            latest_raw_adc_u16,
                            2'b00,
                            lo_minus_live,
                            lo_plus_live,
                            fifo_overflow,
                            fifo_full,
                            fifo_empty,
                            fifo_count
                        };
                    end
                    default: rdata_reg <= 32'd0;
                endcase
            end else if (ar_received && s_axi_rready) begin
                ar_received <= 1'b0;
            end
        end
    end

    // Registered control outputs
    always @(posedge s_axi_aclk) begin
        if (!s_axi_aresetn) begin
            ctrl_sample_en <= 1'b0;
            ctrl_en_bw     <= 1'b0;
            ctrl_en_pli    <= 1'b0;
            ctrl_en_ma     <= 1'b0;
            ctrl_soft_rst  <= 1'b0;
            ctrl_arm_busy  <= 1'b0;
            ctrl_adc_mode  <= 1'b1;
            ctrl_dc_offset <= 16'd32768;
            ctrl_x_in      <= 16'sd0;
        end else begin
            ctrl_sample_en <= sample_pulse;
            ctrl_en_bw     <= reg_ctrl[1];
            ctrl_en_pli    <= reg_ctrl[2];
            ctrl_en_ma     <= reg_ctrl[3];
            ctrl_soft_rst  <= soft_rst_pulse;
            ctrl_arm_busy  <= reg_ctrl[5];
            ctrl_adc_mode  <= reg_ctrl[6];
            ctrl_dc_offset <= reg_dc_offset;
            ctrl_x_in      <= reg_x_in[15:0];
        end
    end

endmodule

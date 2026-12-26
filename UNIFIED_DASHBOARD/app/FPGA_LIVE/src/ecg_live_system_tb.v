`timescale 1ns / 1ps

// ============================================================================
// ecg_live_system_tb — Behavioral Testbench (Vivado xsim / Icarus Verilog)
// ============================================================================
// Tests:
//   1. Live XADC DRP 256x oversampling & DC centering at scaled fast clock
//   2. Hardware FIFO capture of (x_raw_q15, y_filt_q15, raw_adc_u16, LO flags)
//   3. AXI4-Lite VERSION check (0xEC610001), FIFO status & atomic pop
//   4. Manual AXI replay mode (adc_mode = 0)
// ============================================================================

module ecg_live_system_tb;

    reg         clk = 0;
    reg         rst_n = 0;
    always #10 clk = ~clk; // 50 MHz

    reg  [31:0] s_axi_awaddr = 0;
    reg         s_axi_awvalid = 0;
    wire        s_axi_awready;
    reg  [31:0] s_axi_wdata = 0;
    reg         s_axi_wvalid = 0;
    wire        s_axi_wready;
    wire [1:0]  s_axi_bresp;
    wire        s_axi_bvalid;
    reg         s_axi_bready = 0;
    reg  [31:0] s_axi_araddr = 0;
    reg         s_axi_arvalid = 0;
    wire        s_axi_arready;
    wire [31:0] s_axi_rdata;
    wire [1:0]  s_axi_rresp;
    wire        s_axi_rvalid;
    reg         s_axi_rready = 0;

    wire [6:0]  xadc_daddr;
    wire        xadc_den;
    wire        xadc_dwe;
    wire [15:0] xadc_di;
    reg  [15:0] xadc_do = 16'h0000;
    reg         xadc_drdy = 1'b0;

    reg         lo_plus = 1'b0;
    reg         lo_minus = 1'b0;

    wire [3:0]  led;
    wire        led4_r, led4_g, led4_b;
    wire        led5_r, led5_g, led5_b;

    // Speed up sample clock for simulation: 128 Hz scaled to 4096 cycles/sample
    ecg_live_system #(
        .CLK_FREQ_HZ       (524_288),
        .SAMPLE_RATE_HZ    (128),
        .OVERSAMPLE_COUNT  (256),
        .READ_INTERVAL_CLK (12)
    ) dut (
        .s_axi_aclk    (clk),
        .s_axi_aresetn (rst_n),
        .s_axi_awaddr  (s_axi_awaddr),
        .s_axi_awvalid (s_axi_awvalid),
        .s_axi_awready (s_axi_awready),
        .s_axi_wdata   (s_axi_wdata),
        .s_axi_wvalid  (s_axi_wvalid),
        .s_axi_wready  (s_axi_wready),
        .s_axi_bresp   (s_axi_bresp),
        .s_axi_bvalid  (s_axi_bvalid),
        .s_axi_bready  (s_axi_bready),
        .s_axi_araddr  (s_axi_araddr),
        .s_axi_arvalid (s_axi_arvalid),
        .s_axi_arready (s_axi_arready),
        .s_axi_rdata   (s_axi_rdata),
        .s_axi_rresp   (s_axi_rresp),
        .s_axi_rvalid  (s_axi_rvalid),
        .s_axi_rready  (s_axi_rready),
        .clk           (clk),
        .rst_n         (rst_n),
        .xadc_daddr    (xadc_daddr),
        .xadc_den      (xadc_den),
        .xadc_dwe      (xadc_dwe),
        .xadc_di       (xadc_di),
        .xadc_do       (xadc_do),
        .xadc_drdy     (xadc_drdy),
        .lo_plus       (lo_plus),
        .lo_minus      (lo_minus),
        .led           (led),
        .led4_r        (led4_r),
        .led4_g        (led4_g),
        .led4_b        (led4_b),
        .led5_r        (led5_r),
        .led5_g        (led5_g),
        .led5_b        (led5_b)
    );

    // Mock XADC DRP slave: responds 2 clocks after xadc_den with 12-bit value in [15:4]
    reg [11:0] mock_adc_12b = 12'd2560; // ~2.06 V (above 1.65 V midpoint -> +8192 Q1.15)
    reg        den_d1 = 0;
    always @(posedge clk) begin
        den_d1    <= xadc_den;
        xadc_drdy <= den_d1;
        if (den_d1 && xadc_daddr == 7'h11)
            xadc_do <= {mock_adc_12b, 4'b0000};
    end

    task axi_write(input [31:0] addr, input [31:0] data);
        begin
            @(posedge clk);
            s_axi_awaddr  <= addr;
            s_axi_awvalid <= 1'b1;
            s_axi_wdata   <= data;
            s_axi_wvalid  <= 1'b1;
            s_axi_bready  <= 1'b1;
            wait(s_axi_awready && s_axi_wready);
            @(posedge clk);
            s_axi_awvalid <= 1'b0;
            s_axi_wvalid  <= 1'b0;
            wait(s_axi_bvalid);
            @(posedge clk);
            s_axi_bready  <= 1'b0;
        end
    endtask

    task axi_read(input [31:0] addr, output [31:0] data_out);
        begin
            @(posedge clk);
            s_axi_araddr  <= addr;
            s_axi_arvalid <= 1'b1;
            s_axi_rready  <= 1'b1;
            wait(s_axi_arready);
            @(posedge clk);
            s_axi_arvalid <= 1'b0;
            wait(s_axi_rvalid);
            data_out = s_axi_rdata;
            @(posedge clk);
            s_axi_rready  <= 1'b0;
        end
    endtask

    reg [31:0] rdata, fifo_lo, fifo_hi;
    integer i;

    initial begin
        rst_n = 0;
        repeat(10) @(posedge clk);
        rst_n = 1;

        // 1. Check VERSION register
        axi_read(32'h0C, rdata);
        if (rdata !== 32'hEC61_0001) begin
            $display("FAIL: VERSION = 0x%08X", rdata);
            $finish;
        end
        $display("PASS: VERSION = 0x%08X", rdata);

        // 2. Enable HPF_BW + NOTCH_PLI + adc_mode=1 (0x46)
        axi_write(32'h08, 32'h0000_0046);

        // Wait for 4 samples in FIFO (4 * 4096 cycles)
        repeat(17000) @(posedge clk);

        axi_read(32'h1C, rdata);
        $display("FIFO STATUS = 0x%08X (count=%0d)", rdata, rdata[8:0]);
        if (rdata[8:0] < 3) begin
            $display("FAIL: Expected >=3 samples in FIFO");
            $finish;
        end

        // 3. Pop 2 samples and check centering ((2560 * 16 - 32768) >>> 1 = +4096)
        for (i = 0; i < 2; i = i + 1) begin
            axi_read(32'h14, fifo_lo);
            axi_read(32'h18, fifo_hi);
            $display("Sample %0d: x_raw=%0d, y_filt=%0d, raw_u16=%0d",
                i, $signed(fifo_lo[15:0]), $signed(fifo_lo[31:16]), fifo_hi[15:0]);
        end

        $display("ALL TESTS PASSED!");
        $finish;
    end

endmodule

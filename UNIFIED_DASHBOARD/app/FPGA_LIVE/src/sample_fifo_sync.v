`timescale 1ns / 1ps

// ============================================================================
// sample_fifo_sync — 256-Entry Synchronous Hardware FIFO (2.0 s @ 128 Hz)
// ============================================================================
// Prevents sample loss between the crystal-locked 128 Hz XADC/filter fabric
// and Linux/Python ARM polling over AXI4-Lite.
// ============================================================================

module sample_fifo_sync #(
    parameter integer DATA_WIDTH = 64,
    parameter integer ADDR_WIDTH = 8
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  clear,          // Synchronous clear (e.g. soft_rst)

    input  wire                  wr_en,
    input  wire [DATA_WIDTH-1:0] wr_data,

    input  wire                  rd_en,
    output wire [DATA_WIDTH-1:0] rd_data,

    output wire [ADDR_WIDTH:0]   count,
    output wire                  empty,
    output wire                  full,
    output reg                   overflow_sticky
);

    localparam integer DEPTH = 1 << ADDR_WIDTH;

    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];
    reg [ADDR_WIDTH-1:0] wr_ptr;
    reg [ADDR_WIDTH-1:0] rd_ptr;
    reg [ADDR_WIDTH:0]   cnt_reg;

    assign count   = cnt_reg;
    assign empty   = (cnt_reg == 0);
    assign full    = (cnt_reg == DEPTH);
    assign rd_data = mem[rd_ptr];

    wire do_write = wr_en && !full;
    wire do_read  = rd_en && !empty;

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            wr_ptr          <= {ADDR_WIDTH{1'b0}};
            rd_ptr          <= {ADDR_WIDTH{1'b0}};
            cnt_reg         <= {(ADDR_WIDTH+1){1'b0}};
            overflow_sticky <= 1'b0;
        end else begin
            if (wr_en && full && !rd_en) begin
                overflow_sticky <= 1'b1;
            end

            if (do_write) begin
                mem[wr_ptr] <= wr_data;
                wr_ptr      <= wr_ptr + {{(ADDR_WIDTH-1){1'b0}}, 1'b1};
            end

            if (do_read) begin
                rd_ptr <= rd_ptr + {{(ADDR_WIDTH-1){1'b0}}, 1'b1};
            end

            case ({do_write, do_read})
                2'b10:   cnt_reg <= cnt_reg + {{ADDR_WIDTH{1'b0}}, 1'b1};
                2'b01:   cnt_reg <= cnt_reg - {{ADDR_WIDTH{1'b0}}, 1'b1};
                default: cnt_reg <= cnt_reg;
            endcase
        end
    end

endmodule

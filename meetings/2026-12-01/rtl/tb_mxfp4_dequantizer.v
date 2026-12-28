// Testbench of the MXFP4 dequantizer: sends every test group (E, then 32 codes) and compares each fp16 output with the
// expected answer of the Python golden model (test_vectors/, written by src/make_test_vectors.py).
// The groups are the quantizer's outputs for the 1,215 test groups (default setting) plus 14 "foreign" groups at chosen
// E values, most of which our quantizer never makes, to test results that are too large (infinity) or too small (subnormal).
`timescale 1ns / 1ps

module tb_mxfp4_dequantizer;
    localparam GROUPS = 1229;  // 1,215 groups from the quantizer test + 14 foreign groups
    localparam DIR = "C:/kv/meetings/2026-12-01/rtl/test_vectors/";

    reg         clk = 0;
    reg         rst = 1;
    reg         e_valid = 0;
    reg  [7:0]  e_in = 8'd0;
    reg         code_valid = 0;
    reg  [3:0]  code_in = 4'd0;
    wire        out_valid;
    wire [15:0] out_data;

    mxfp4_dequantizer dut (
        .clk(clk), .rst(rst), .e_valid(e_valid), .e_in(e_in),
        .code_valid(code_valid), .code_in(code_in), .out_valid(out_valid), .out_data(out_data)
    );

    always #5 clk = ~clk;  // one tick every 10 ns

    reg [7:0]  e_values [0:GROUPS-1];     // E of every group
    reg [3:0]  codes    [0:GROUPS*32-1];  // 32 codes per group
    reg [15:0] expected [0:GROUPS*32-1];  // expected fp16 output of every code

    integer g, i;
    integer errors = 0;

    // Wait for the next tick, then 1 ns more, so inputs never change exactly at the tick.
    task tick;
        begin
            @(posedge clk); #1;
        end
    endtask

    initial begin
        $readmemh({DIR, "dequant_in_e.hex"}, e_values);
        $readmemh({DIR, "dequant_in_codes.hex"}, codes);
        $readmemh({DIR, "dequant_expect.hex"}, expected);
        tick;
        tick;
        rst = 0;

        for (g = 0; g < GROUPS; g = g + 1) begin
            e_in    = e_values[g];             // first the group's E ...
            e_valid = 1;
            tick;
            e_valid = 0;
            for (i = 0; i < 32; i = i + 1) begin  // ... then its 32 codes, one per tick
                code_in    = codes[g * 32 + i];
                code_valid = 1;
                tick;                          // the result appears at this tick
                if (!out_valid || out_data !== expected[g * 32 + i]) begin
                    errors = errors + 1;
                    if (errors <= 10)
                        $display("MISMATCH: group %0d, code %0d (E %h, code %h): got %h, expected %h",
                                 g, i, e_values[g], codes[g * 32 + i], out_data, expected[g * 32 + i]);
                end
            end
            code_valid = 0;
        end

        if (errors == 0)
            $display("PASS: %0d groups, all %0d fp16 outputs match", GROUPS, GROUPS * 32);
        else
            $display("FAIL: %0d mismatches", errors);
        $finish;
    end
endmodule

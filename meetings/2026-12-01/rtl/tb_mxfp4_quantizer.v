// Testbench of the MXFP4 quantizer: sends every test group and compares the hardware's E and its 32 codes with the
// expected answers of the Python golden model (test_vectors/, written by src/make_test_vectors.py), for all 4 settings.
`timescale 1ns / 1ps

module tb_mxfp4_quantizer;
    localparam GROUPS = 1215;  // 1,200 real groups from the KV cache dumps + 15 hand-made edge groups
    localparam DIR = "C:/kv/meetings/2026-12-01/rtl/test_vectors/";

    reg         clk = 0;
    reg         rst = 1;
    reg         round_mode = 0;
    reg         expadj_en = 0;
    reg         in_valid = 0;
    reg  [15:0] in_data = 16'h0000;
    wire        ready, e_valid, code_valid;
    wire [7:0]  e_out;
    wire [3:0]  code_out;

    mxfp4_quantizer dut (
        .clk(clk), .rst(rst), .round_mode(round_mode), .expadj_en(expadj_en),
        .in_valid(in_valid), .in_data(in_data), .ready(ready),
        .e_out(e_out), .e_valid(e_valid), .code_out(code_out), .code_valid(code_valid)
    );

    always #5 clk = ~clk;  // one tick every 10 ns

    reg [15:0] numbers  [0:GROUPS*32-1];  // all input numbers, 32 per group
    reg [7:0]  expect_e [0:GROUPS-1];     // expected E of every group, for the current setting
    reg [3:0]  expect_c [0:GROUPS*32-1];  // expected codes, 32 per group, for the current setting

    integer setting, g, i;
    integer e_errors = 0;
    integer c_errors = 0;

    // Wait for the next tick, then 1 ns more, so inputs never change exactly at the tick.
    task tick;
        begin
            @(posedge clk); #1;
        end
    endtask

    // Choose one of the 4 settings and load its expected answers. Only between groups (when ready).
    task use_setting(input integer s);
        begin
            while (!ready) tick;
            case (s)
                0: begin round_mode = 0; expadj_en = 0;
                         $readmemh({DIR, "quant_expect_e_even.hex"}, expect_e);
                         $readmemh({DIR, "quant_expect_codes_even.hex"}, expect_c); end
                1: begin round_mode = 0; expadj_en = 1;
                         $readmemh({DIR, "quant_expect_e_even_expadj.hex"}, expect_e);
                         $readmemh({DIR, "quant_expect_codes_even_expadj.hex"}, expect_c); end
                2: begin round_mode = 1; expadj_en = 0;
                         $readmemh({DIR, "quant_expect_e_away.hex"}, expect_e);
                         $readmemh({DIR, "quant_expect_codes_away.hex"}, expect_c); end
                3: begin round_mode = 1; expadj_en = 1;
                         $readmemh({DIR, "quant_expect_e_away_expadj.hex"}, expect_e);
                         $readmemh({DIR, "quant_expect_codes_away_expadj.hex"}, expect_c); end
            endcase
        end
    endtask

    initial begin
        $readmemh({DIR, "quant_in.hex"}, numbers);
        tick;
        tick;
        rst = 0;

        for (setting = 0; setting < 4; setting = setting + 1) begin
            use_setting(setting);
            for (g = 0; g < GROUPS; g = g + 1) begin
                while (!ready) tick;            // wait until the quantizer takes a new group
                for (i = 0; i < 32; i = i + 1) begin
                    in_data  = numbers[g * 32 + i];
                    in_valid = 1;
                    tick;
                end
                in_valid = 0;
                while (!e_valid) tick;          // wait for the group's E
                if (e_out !== expect_e[g]) begin
                    e_errors = e_errors + 1;
                    if (e_errors <= 10)
                        $display("E MISMATCH: setting %0d, group %0d: got %h, expected %h", setting, g, e_out, expect_e[g]);
                end
                for (i = 0; i < 32; i = i + 1) begin
                    while (!code_valid) tick;   // wait for the next code
                    if (code_out !== expect_c[g * 32 + i]) begin
                        c_errors = c_errors + 1;
                        if (c_errors <= 10)
                            $display("CODE MISMATCH: setting %0d, group %0d, number %0d (input %h): got %h, expected %h",
                                     setting, g, i, numbers[g * 32 + i], code_out, expect_c[g * 32 + i]);
                    end
                    tick;
                end
            end
            $display("setting %0d (round_mode %0d, expadj_en %0d): %0d groups checked, mismatches so far: E %0d, codes %0d",
                     setting, round_mode, expadj_en, GROUPS, e_errors, c_errors);
        end

        if (e_errors == 0 && c_errors == 0)
            $display("PASS: %0d groups x 4 settings: all E and all %0d codes match", GROUPS, GROUPS * 32 * 4);
        else
            $display("FAIL: %0d E mismatches, %0d code mismatches", e_errors, c_errors);
        $finish;
    end
endmodule

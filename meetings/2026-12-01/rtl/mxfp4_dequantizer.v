// MXFP4 dequantizer (OCP MX specification v1.1): one 8-bit shared scale E and 32 4-bit codes in, 32 fp16 numbers out.
// A group is sent as: E (one tick with e_valid = 1), then its codes (one per tick with code_valid = 1).
// Each code is independent of the others, so there is no buffer and no state machine: every code comes out as an
// fp16 number one tick later. Output = FP4 size x 2^(E - 127), with the code's sign.
// Results outside the fp16 range follow the usual fp16 rules (as PyTorch's .to(float16)): too large -> infinity,
// too small -> rounded to the nearest tiny (subnormal) fp16 step, ties to even. E = 255 (NaN) -> NaN.
`timescale 1ns / 1ps

module mxfp4_dequantizer (
    input  wire        clk,
    input  wire        rst,
    input  wire        e_valid,     // 1 = e_in holds the E of a new group in this tick
    input  wire [7:0]  e_in,        // the group's shared scale E (UE8M0: exponent + 127, 255 = NaN)
    input  wire        code_valid,  // 1 = code_in holds a code in this tick
    input  wire [3:0]  code_in,     // one FP4 code: sign bit, then the 3-bit size (000 = 0 ... 111 = 6)
    output reg         out_valid,   // 1 = out_data holds a number in this tick
    output reg  [15:0] out_data     // the fp16 number
);
    reg [7:0] e_reg;  // the E of the current group

    // ---- size table: the fp16 exponent field and the one mantissa bit of each FP4 size (only wires) ----
    //   size code:  1    2    3    4    5    6    7
    //   value:      0.5  1    1.5  2    3    4    6
    //   = 1.h x 2^: -1   0    0    1    1    2    2     (h = 1 for 1.5, 3 and 6)
    //   fp16 exp:   14   15   15   16   16   17   17    (exponent + 15)
    wire       sign = code_in[3];
    wire [2:0] size = code_in[2:0];
    wire       half = (size == 3'd3) || (size == 3'd5) || (size == 3'd7);
    reg  [4:0] size_exp;
    always @(*) begin
        case (size)
            3'd1:          size_exp = 5'd14;
            3'd2, 3'd3:    size_exp = 5'd15;
            3'd4, 3'd5:    size_exp = 5'd16;
            default:       size_exp = 5'd17;  // sizes 6 and 7 (size 0 is handled separately)
        endcase
    end

    // ---- multiply by 2^(E - 127): add E to the exponent (sum = fp16 exponent field + 127) ----
    wire [8:0] sum = {4'd0, size_exp} + {1'b0, e_reg};
    wire       too_large = (sum >= 9'd158);  // exponent field would be 31 or more -> infinity
    wire       normal    = (sum >= 9'd128);  // exponent field 1 to 30 -> a normal fp16 number
    wire [4:0] out_exp   = sum[4:0] + 5'd1;  // = sum - 127 for normal results (the low 5 bits are enough)

    // ---- subnormal shifter: too small for a normal fp16 number ----
    // The significand 1.h (as 11 bits: 1, h, nine 0s) is shifted right by k = 128 - sum places, then rounded to
    // the nearest step, ties to even. Shifts above 15 give the same result as 15 (zero), so k is capped there.
    wire [10:0] significand = {1'b1, half, 9'd0};
    wire [8:0]  k_full = 9'd128 - sum;
    wire [3:0]  k = (k_full > 9'd15) ? 4'd15 : k_full[3:0];
    wire [23:0] shifted = {significand, 13'd0} >> k;   // bits 23..13: kept, bit 12: round bit, 11..0: the rest
    wire [10:0] kept      = shifted[23:13];
    wire        round_bit = shifted[12];
    wire        sticky    = (shifted[11:0] != 12'd0);
    wire        round_up  = round_bit && (sticky || kept[0]);  // above half, or exactly half and kept is odd
    wire [10:0] tiny      = kept + round_up;  // if this reaches 1024, it becomes the smallest normal number

    // ---- choose the result ----
    reg [15:0] result;
    always @(*) begin
        if (e_reg == 8'd255)  result = 16'h7E00;                      // NaN
        else if (size == 0)   result = {sign, 15'd0};                 // +0 or -0
        else if (too_large)   result = {sign, 5'b11111, 10'd0};       // +- infinity
        else if (normal)      result = {sign, out_exp, half, 9'd0};   // normal fp16 number
        else                  result = {sign, 4'd0, tiny};            // subnormal (or 0, or smallest normal)
    end

    // ---- the clocked part ----
    always @(posedge clk) begin
        out_valid <= 1'b0;  // default: no number in this tick
        if (rst) begin
            e_reg    <= 8'd0;
            out_data <= 16'd0;
        end else begin
            if (e_valid) e_reg <= e_in;
            if (code_valid) begin
                out_data  <= result;
                out_valid <= 1'b1;
            end
        end
    end
endmodule

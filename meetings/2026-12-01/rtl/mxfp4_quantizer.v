// MXFP4 quantizer (OCP MX specification v1.1): 32 fp16 numbers in, one 8-bit shared scale E and 32 4-bit codes out.
// One number per clock tick. Three phases, run by a small control unit (state machine):
//   LOAD     (32 ticks): store each number in the buffer, keep the largest |x| (peak) and a NaN/infinity flag
//   SCALE    ( 1 tick ): compute E from the peak
//   QUANTIZE (32 ticks): turn each stored number into its 4-bit code
`timescale 1ns / 1ps

module mxfp4_quantizer (
    input  wire        clk,
    input  wire        rst,         // 1 = go back to LOAD and clear everything
    input  wire        round_mode,  // setting: 0 = ties to even (MX), 1 = ties away from zero
    input  wire        expadj_en,   // setting: 1 = use the spec's optional scale adjustment (expAdj)
    input  wire        in_valid,    // 1 = in_data holds one number of the group in this tick
    input  wire [15:0] in_data,     // one fp16 number
    output wire        ready,       // 1 = waiting for (the rest of) a group
    output reg  [7:0]  e_out,       // the group's shared scale E (UE8M0: exponent + 127, 255 = NaN)
    output reg         e_valid,     // 1 for one tick when e_out is new
    output reg  [3:0]  code_out,    // one FP4 code: sign bit, then the 3-bit size (000 = 0 ... 111 = 6)
    output reg         code_valid   // 1 = code_out holds a code in this tick
);
    // ---- control unit ----
    localparam LOAD = 2'd0, SCALE = 2'd1, QUANTIZE = 2'd2;
    reg [1:0] state;
    reg [4:0] count;  // which number of the group (0 to 31); LOAD writes, QUANTIZE reads

    // ---- registers of the datapath ----
    reg [15:0] buffer [0:31];  // the 32 numbers of the group
    reg [14:0] peak;           // largest |x| so far: the fp16 bits without the sign bit
    reg        special;        // 1 = a NaN or an infinity arrived (exponent field 11111)

    assign ready = (state == LOAD);

    // ---- SCALE: E from the peak (only wires and small adders, no clock) ----
    // Position (0 to 9) of the highest 1-bit of a 10-bit mantissa: the "leading-one finder".
    function [3:0] leading_one;
        input [9:0] m;
        integer i;
        begin
            leading_one = 4'd0;
            for (i = 0; i < 10; i = i + 1)
                if (m[i]) leading_one = i;  // the last 1 found going up is the highest one
        end
    endfunction

    wire [4:0] peak_e = peak[14:10];        // exponent field of the peak
    wire [9:0] peak_m = peak[9:0];          // mantissa field of the peak
    wire [3:0] peak_p = leading_one(peak_m);
    wire       peak_subnormal = (peak_e == 5'd0);

    // E = floor(log2(peak)) - 2 + 127:
    //   normal peak:    floor(log2) = e - 15                 -> E = e + 110
    //   subnormal peak: floor(log2) = leading-one position - 24 -> E = p + 101
    wire [7:0] e_base = peak_subnormal ? ({4'd0, peak_p} + 8'd101) : ({3'd0, peak_e} + 8'd110);

    // expAdj (optional): +1 if the peak would round up to the next power of 2, which happens exactly when
    // the two mantissa bits after the leading 1 are 11 (significand 1.75 or more). For a subnormal peak,
    // shift the mantissa left first so that its leading 1 drops off the top (normalizing).
    wire [9:0] peak_norm = peak_subnormal ? (peak_m << (4'd10 - peak_p)) : peak_m;
    wire       adjust = expadj_en && (peak_norm[9:8] == 2'b11);

    wire [7:0] e_calc = special      ? 8'd255 :   // NaN or infinity in the group -> E = NaN
                        (peak == 0)  ? 8'd0   :   // all-zero group -> E code 0 (our choice)
                        e_base + adjust;

    // ---- QUANTIZE: the code of the stored number buffer[count] (only wires, no clock) ----
    wire [15:0] x      = buffer[count];
    wire        x_sign = x[15];
    wire [4:0]  x_e    = x[14:10];
    wire [9:0]  x_m    = x[9:0];
    wire        x_zero = (x[14:0] == 15'd0);  // +0 or -0
    wire        x_subnormal = (x_e == 5'd0);
    wire [3:0]  x_p    = leading_one(x_m);

    // Normalizer: a subnormal number 0.m x 2^-14 becomes 1.m' x 2^(p-24) (its leading 1 moves to the front).
    wire [9:0]  x_norm = x_subnormal ? (x_m << (4'd10 - x_p)) : x_m;

    // The number's exponent with the same +127 offset as E (so no negative numbers are needed):
    //   normal:    (e - 15) + 127 = e + 112        subnormal: (p - 24) + 127 = p + 103
    wire [7:0]  x_exp  = x_subnormal ? ({4'd0, x_p} + 8'd103) : ({3'd0, x_e} + 8'd112);

    // Dividing by the scale = subtracting E's exponent: d = x_exp - E picks the row of FP4 sizes.
    wire row_2  = (x_exp == e_out + 8'd2);  // scaled number between 4 and 8: size 4 or 6
    wire row_1  = (x_exp == e_out + 8'd1);  // between 2 and 4: size 2, 3 or 4
    wire row_0  = (x_exp == e_out);         // between 1 and 2: size 1, 1.5 or 2
    wire row_m1 = (x_exp + 8'd1 == e_out);  // between 0.5 and 1: size 0.5 or 1
    wire row_m2 = (x_exp + 8'd2 == e_out);  // between 0.25 and 0.5: size 0 or 0.5
                                            // any lower row: below 0.25, size 0

    // Inside a row, the mantissa decides. Tie points (scaled number exactly between two sizes):
    //   mantissa 0x100 = .01 (1.25), 0x200 = .10 (1.5), 0x300 = .11 (1.75), 0x000 (1.0, only in row -2).
    // On a tie, "to even" (round_mode 0) picks the size with an even code, "away" (1) the larger size.
    wire to_even = (round_mode == 1'b0);
    wire below_q = (x_norm < 10'h100) || (x_norm == 10'h100 && to_even);  // below 1.25, or the tie going down
    reg  [2:0] size;
    always @(*) begin
        if (x_zero)       size = 3'd0;                            // 0
        else if (row_2)   size = below_q ? 3'd6 : 3'd7;            // 4 | 6 (tie 5 -> 4 when even)
        else if (row_1)   size = below_q ? 3'd4 :                  // 2 | 3 | 4 (tie 2.5 -> 2 when even,
                                 (x_norm < 10'h300) ? 3'd5 : 3'd6; //            tie 3.5 -> 4 in both modes)
        else if (row_0)   size = below_q ? 3'd2 :                  // 1 | 1.5 | 2 (tie 1.25 -> 1 when even,
                                 (x_norm < 10'h300) ? 3'd3 : 3'd4; //              tie 1.75 -> 2 in both modes)
        else if (row_m1)  size = (x_norm < 10'h200) ? 3'd1 : 3'd2; // 0.5 | 1 (tie 0.75 -> 1 in both modes)
        else if (row_m2)  size = (x_norm == 10'd0 && to_even) ? 3'd0 : 3'd1;  // 0 | 0.5 (tie 0.25 -> 0 when even)
        else              size = 3'd0;                            // below 0.25 -> 0
    end

    // Special groups: E = 0 (all zero) or E = 255 (NaN/infinity) -> every code is 0 (our choice).
    wire       special_group = (e_out == 8'd0) || (e_out == 8'd255);
    wire [3:0] code_calc = special_group ? 4'd0 : {x_sign, size};

    // ---- the clocked part: everything that happens at a tick ----
    always @(posedge clk) begin
        e_valid    <= 1'b0;  // default: no new E in this tick
        code_valid <= 1'b0;  // default: no code in this tick
        if (rst) begin
            state    <= LOAD;
            count    <= 5'd0;
            peak     <= 15'd0;
            special  <= 1'b0;
            e_out    <= 8'd0;
            code_out <= 4'd0;
        end else begin
            case (state)
                LOAD: if (in_valid) begin
                    buffer[count] <= in_data;
                    if (in_data[14:0] > peak) peak <= in_data[14:0];  // the peak finder of the warm-up
                    if (in_data[14:10] == 5'b11111) special <= 1'b1;
                    count <= count + 5'd1;
                    if (count == 5'd31) state <= SCALE;  // the 32nd number arrived
                end

                SCALE: begin
                    e_out   <= e_calc;
                    e_valid <= 1'b1;
                    state   <= QUANTIZE;
                end

                QUANTIZE: begin
                    code_out   <= code_calc;  // the code of buffer[count]
                    code_valid <= 1'b1;
                    count      <= count + 5'd1;
                    if (count == 5'd31) begin  // the 32nd code: get ready for the next group
                        state   <= LOAD;
                        peak    <= 15'd0;
                        special <= 1'b0;
                    end
                end

                default: state <= LOAD;
            endcase
        end
    end
endmodule

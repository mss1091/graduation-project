# Timing constraints for synthesis and implementation of one block (quantizer or dequantizer).
# The clock input "clk" is asked to run at 100 MHz (10 ns period). Vivado then reports how much time is left over
# (slack); a positive slack means the design is fast enough, and 10 ns - slack is the longest path.
create_clock -period 10.000 -name clk [get_ports clk]
# The block is meant to sit inside a bigger chip, between other clocked registers: its inputs arrive right after a
# clock tick and its outputs must be ready by the next one. A delay of 0 times every path through the block.
set_input_delay  -clock clk -max 0.000 [get_ports -filter {DIRECTION == IN && NAME != clk}]
set_output_delay -clock clk -max 0.000 [all_outputs]

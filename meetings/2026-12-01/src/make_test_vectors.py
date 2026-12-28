"""Step 1: write the test files for the Verilog testbenches (expected answers from the Python golden model).

The testbenches run in Vivado's simulator, feed these inputs to the hardware and compare every output bit
with the expected answers below. Verilog reads them with $readmemh: one hexadecimal number per line.

Test groups (32 fp16 numbers each):
- real groups: a fixed random sample from the KV cache dumps of meeting 1 (Step 2c: layers 0, 13 and 27,
  8,192 tokens, WikiText-2 and C4). Keys are grouped per channel, values per token, as in the perplexity runs.
- edge groups: hand-made groups for the rare cases real data may never hit (ties, numbers above 6,
  all zeros, NaN, infinity, subnormal numbers, the largest fp16 number).
Dequantizer only: "foreign" groups at chosen E values, most of which our quantizer never makes from fp16 numbers,
to test the conversion to fp16 when the result is too large (-> inf) or too small (-> rounded to the nearest tiny step).

Also prints how often the settings change anything on the full dumps (exact ties, expAdj triggers).
Needs no GPU and no model. Run:
    python src/make_test_vectors.py
"""

import csv
import os

import torch

# The dumps were written by meeting 1 (Step 2c) to its own results folder on Google Drive.
DUMP_DIR = "/content/drive/MyDrive/kv-cache-project/meetings/2026-10-20/results"
DATASETS = ["wikitext2", "c4"]
SAMPLES_PER_TENSOR = 100  # random groups from each dump tensor (2 datasets x 3 layers x keys/values = 12)
SEED = 0  # fixed, so the same groups are picked every time
OUTPUT_DIR = "results/test_vectors"
GROUP_SIZE = 32

# The 8 sizes of an FP4 (E2M1) number. Its 3-bit size code is the position in this list (000 to 111).
FP4_SIZES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E_BIAS = 127  # E is stored as (scale exponent + 127)
E_NAN = 255  # the E code that means NaN (11111111)

# The 4 hardware settings: (file name part, ROUND_MODE, EXPADJ_EN).
SETTINGS = [("even", "even", False), ("even_expadj", "even", True),
            ("away", "away", False), ("away_expadj", "away", True)]


def mx_quantize(groups, round_mode, expadj):
    # The same function as in eval_mx_ppl.py.
    # groups: fp16 tensor [number of groups, 32]. Returns, exactly as the hardware outputs them:
    # e_codes [groups] (8-bit E, 0 to 255) and codes [groups, 32] (4-bit codes: sign bit, then 3-bit size).
    # float64 holds every fp16 number exactly, and every step below (dividing by a power of 2,
    # comparing distances) is exact in float64, so no rounding error sneaks in.
    x = groups.double()
    magnitude = x.abs()
    peak = magnitude.amax(dim=1)

    # floor(log2(peak)), exactly: frexp writes peak = mantissa x 2^exponent with mantissa in [0.5, 1).
    mantissa, exponent = torch.frexp(peak)
    floor_log2 = exponent - 1
    if expadj:
        # Spec, Eq. 4: +1 if rounding the peak to FP4 precision (1 mantissa bit) carries it to the next
        # power of 2. Its significand (2 x mantissa, between 1 and 2) then is 1.75 or more. Exactly 1.75 is
        # a tie between 1.5 and 2.0 that goes to 2.0 both with "even" and with "away".
        floor_log2 = floor_log2 + (2 * mantissa >= 1.75).long()
    scale_exponent = floor_log2 - 2  # 2 = the exponent of FP4's largest size (6 = 1.5 x 2^2)

    # Divide by the scale (a power of 2, so exact) and find the nearest FP4 size of every number.
    scaled = magnitude / torch.pow(2.0, scale_exponent.double()).unsqueeze(1)
    sizes = torch.tensor(FP4_SIZES, dtype=torch.float64, device=groups.device)
    distance = (scaled.unsqueeze(-1) - sizes).abs()  # [groups, 32, 8]
    is_nearest = distance == distance.amin(dim=-1, keepdim=True)
    # A tie is always between two neighbouring sizes: one with an even code, one with an odd code.
    # Among the nearest sizes, pick the one with the highest priority:
    position = torch.arange(8, device=groups.device)
    if round_mode == "even":
        priority = 2 - position % 2  # even codes 2, odd codes 1
    elif round_mode == "away":
        priority = position + 1  # the larger size
    else:  # "down", meeting 2's rule
        priority = 8 - position  # the smaller size
    size_code = (is_nearest * priority).argmax(dim=-1)
    # Numbers above 6 have 6 as their nearest size, so they are cut to 6 (the spec's clamping).

    sign = torch.signbit(x).long()  # the sign bit of the fp16 number (also 1 for -0)
    codes = sign * 8 + size_code
    e_codes = scale_exponent + E_BIAS

    # Special groups (the spec leaves the codes and the zero group's E to us; our choices):
    zero = peak == 0
    e_codes[zero] = 0
    codes[zero] = 0
    special = ~torch.isfinite(x).all(dim=1)  # a NaN or an infinity in the group
    e_codes[special] = E_NAN
    codes[special] = 0
    return e_codes, codes


def mx_dequantize(e_codes, codes):
    # The same function as in eval_mx_ppl.py.
    # e_codes [groups], codes [groups, 32] -> fp16 tensor [groups, 32]: FP4 size x 2^(E - 127), with the sign.
    sizes = torch.tensor(FP4_SIZES, dtype=torch.float64, device=codes.device)
    value = sizes[codes % 8] * torch.pow(2.0, (e_codes - E_BIAS).double()).unsqueeze(1)
    value = torch.where(codes >= 8, -value, value)  # -0.0 stays -0.0
    value[e_codes == E_NAN] = float("nan")
    # The conversion to fp16 rounds to the nearest fp16 number (ties to even), too large becomes +-inf.
    # For codes made by mx_quantize from fp16 numbers without expAdj, the result always fits fp16 exactly.
    # With expAdj, a peak of 57344 or more (significand 1.75 at the largest exponent) comes back as 65536 -> inf.
    return value.to(torch.float16)


def groups_of(tensor, kind):
    # tensor: one dump tensor [8 heads, 8192 tokens, 128 channels] -> [groups, 32].
    # keys: 32 consecutive tokens of one channel. values: 32 consecutive channels of one token.
    if kind == "keys":
        tensor = tensor.transpose(1, 2)
    return tensor.reshape(-1, GROUP_SIZE)


def padded(numbers, filler):
    # Fill a list of numbers up to GROUP_SIZE by repeating the filler list.
    numbers = list(numbers)
    while len(numbers) < GROUP_SIZE:
        numbers.append(filler[len(numbers) % len(filler)])
    return numbers


def edge_groups():
    # Returns a list of (name, 32 numbers). The tie, boundary and power-of-2 numbers are exact in fp16;
    # fillers like 0.1 are rounded to the nearest fp16 number when the group becomes an fp16 tensor.
    inf, nan = float("inf"), float("nan")
    tiny = 2.0**-24  # the smallest fp16 number (a subnormal)
    ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]  # the 7 tie points when the scale is 1 (peak 4 to 8)
    others = [0.1, 0.3, 0.6, 0.9, 1.1, 1.4, 1.6, 1.9, 2.2, 2.8, 3.2, 3.8, 4.4, 5.5, 5.9, 0.0]
    return [
        # Peak 5 -> scale 1, so the numbers hit every tie point exactly, also negative.
        ("ties", padded(ties + [-t for t in ties], others)),
        # Peak 7.5 -> scaled 7.5 is cut to 6. With expAdj the scale doubles (7.5 has significand 1.875).
        ("above 6", padded([7.5, 7.0, 6.5, 6.25, -7.5, -6.5], others)),
        # Peak exactly 7 (significand 1.75): the smallest peak that triggers expAdj.
        ("expadj boundary", padded([7.0, -3.5, 1.75], others)),
        # Peak 6.5 (significand 1.625): just below the expAdj boundary.
        ("below expadj boundary", padded([6.5, -3.25], others)),
        ("all zero", [0.0] * GROUP_SIZE),
        ("zeros and negative zeros", [0.0, -0.0] * (GROUP_SIZE // 2)),
        ("nan", padded([1.0, nan], others)),
        ("plus inf", padded([inf, 1.0], others)),
        ("minus inf", padded([-inf, 1.0], others)),
        # 65504 is the largest fp16 number: the largest E our quantizer can make.
        ("largest fp16", padded([65504.0, -32768.0, 1.0, 16384.0, 12288.0], others)),
        # All subnormal: k x 2^-24 for k = 1..32. Scale 2^-21, so the scaled numbers are k / 8 (many ties).
        ("subnormal ramp", [k * tiny for k in range(1, GROUP_SIZE + 1)]),
        # Peak is the smallest fp16 number: the smallest E our quantizer can make.
        ("smallest fp16", padded([tiny, -tiny, 0.0], [0.0, tiny])),
        # Peak 2^-14 (the smallest normal number), scale 2^-16: subnormals k x 2^-24 scale to k / 256.
        ("smallest normal peak", padded([2.0**-14, 64 * tiny, 192 * tiny, 320 * tiny, 448 * tiny,
                                         640 * tiny, 896 * tiny, 1000 * tiny, -100 * tiny, -32 * tiny],
                                        [0.0, tiny])),
        # A normal group with tiny numbers: they become 0, and -0 (code 1000) when negative.
        ("tiny next to normal", padded([1.0, tiny, -tiny, 0.001, -0.001, -0.0], [0.5, -0.25])),
        # All the same negative number: peak 1 -> scale 2^-2 -> scaled 4 -> code 1110.
        ("all minus one", [-1.0] * GROUP_SIZE),
    ]


def foreign_groups():
    # Dequantizer only: E values that our quantizer never makes from fp16 numbers (it makes 101 to 141, and 0 or 255
    # only for special groups, whose codes are all 0), plus a few normal ones. Each group has all 16 codes, twice.
    codes = list(range(16)) * 2
    return [(f"foreign E {e}", e, codes)
            for e in [0, 1, 99, 100, 101, 102, 126, 127, 140, 141, 142, 143, 200, 254]]


def fp16_hex(tensor):
    # fp16 tensor -> list of 4-digit hex strings of its 16 bits.
    bits = tensor.reshape(-1).view(torch.int16).int() & 0xFFFF
    return [f"{b:04x}" for b in bits.tolist()]


def write_lines(name, lines):
    with open(os.path.join(OUTPUT_DIR, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote {name} ({len(lines)} lines)")


# 1. Collect the test groups: real ones from the dumps, then the edge groups.
generator = torch.Generator().manual_seed(SEED)
names = []  # one description per group
inputs = []  # one fp16 tensor [32] per group
all_groups = []  # every group of every dump tensor, for the statistics in step 3
for dataset in DATASETS:
    dump = torch.load(os.path.join(DUMP_DIR, f"kv_dump_{dataset}.pt"))
    for layer, tensors in dump["layers"].items():
        for kind in ["keys", "values"]:
            groups = groups_of(tensors[kind], kind)
            all_groups.append(groups)
            picked = torch.randperm(groups.shape[0], generator=generator)[:SAMPLES_PER_TENSOR]
            for index in picked.tolist():
                names.append(f"{dataset} layer {layer} {kind} group {index}")
                inputs.append(groups[index])
for name, numbers in edge_groups():
    names.append(f"edge: {name}")
    inputs.append(torch.tensor(numbers, dtype=torch.float16))
quant_in = torch.stack(inputs)
print(f"{len(names)} quantizer test groups ({len(names) - len(edge_groups())} real, {len(edge_groups())} edge)")

# 2. Expected answers for every setting, and the files.
os.makedirs(OUTPUT_DIR, exist_ok=True)
write_lines("quant_in.hex", fp16_hex(quant_in))
expected = {}
for file_part, round_mode, expadj in SETTINGS:
    e_codes, codes = mx_quantize(quant_in, round_mode, expadj)
    expected[file_part] = (e_codes, codes)
    write_lines(f"quant_expect_e_{file_part}.hex", [f"{e:02x}" for e in e_codes.tolist()])
    write_lines(f"quant_expect_codes_{file_part}.hex", [f"{c:x}" for c in codes.reshape(-1).tolist()])

# Dequantizer: the default setting's outputs of all test groups, then the foreign groups.
dequant_e, dequant_codes = expected["even"]
dequant_names = list(names)
foreign = foreign_groups()
dequant_e = torch.cat([dequant_e, torch.tensor([e for _, e, _ in foreign])])
dequant_codes = torch.cat([dequant_codes, torch.tensor([c for _, _, c in foreign])])
dequant_names += [name for name, _, _ in foreign]
write_lines("dequant_in_e.hex", [f"{e:02x}" for e in dequant_e.tolist()])
write_lines("dequant_in_codes.hex", [f"{c:x}" for c in dequant_codes.reshape(-1).tolist()])
write_lines("dequant_expect.hex", fp16_hex(mx_dequantize(dequant_e, dequant_codes)))

# A readable list of the groups, with the expected E of every setting.
with open(os.path.join(OUTPUT_DIR, "groups.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["group", "description"] + [f"e_{part}" for part, _, _ in SETTINGS])
    for i, name in enumerate(dequant_names):
        if i < len(names):
            e_values = [expected[part][0][i].item() for part, _, _ in SETTINGS]
        else:
            e_values = [dequant_e[i].item()] * len(SETTINGS)  # foreign groups: E is an input
        writer.writerow([i, name] + e_values)
print("  wrote groups.csv")

# 3. How often do the settings change anything? Over every group of every dump tensor.
print("\nstatistics over all groups of the dumps (each code compared with plain MX, ties to even):")
numbers = 0
differs = {"away": 0, "down": 0, "even_expadj": 0}
expadj_groups = 0
group_count = 0
for groups in all_groups:
    for start in range(0, groups.shape[0], 32768):  # in parts, to keep memory small
        part = groups[start : start + 32768]
        e_even, c_even = mx_quantize(part, "even", False)
        e_adj, c_adj = mx_quantize(part, "even", True)
        numbers += c_even.numel()
        group_count += part.shape[0]
        differs["away"] += (mx_quantize(part, "away", False)[1] != c_even).sum().item()
        differs["down"] += (mx_quantize(part, "down", False)[1] != c_even).sum().item()
        differs["even_expadj"] += (c_adj != c_even).sum().item()
        expadj_groups += (e_adj != e_even).sum().item()
print(f"  {numbers} numbers in {group_count} groups")
print(f"  ties away from zero changes {differs['away']} codes ({100 * differs['away'] / numbers:.4f}%)")
print(f"  ties down (meeting 2's rule) changes {differs['down']} codes ({100 * differs['down'] / numbers:.4f}%)")
print(f"  expAdj changes E in {expadj_groups} groups ({100 * expadj_groups / group_count:.2f}%) "
      f"and {differs['even_expadj']} codes ({100 * differs['even_expadj'] / numbers:.2f}%)")

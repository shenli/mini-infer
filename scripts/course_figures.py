"""Original diagrams for the course. All coordinates are in SVG user units."""

import json
from pathlib import Path
from statistics import median

from figures import BLUE, GRAY, ICE, INK, MINT, PEACH, RULE, RUST, SLATE, TEAL, Figure


def plate(code, title, height):
    f = Figure(code, title, height)
    f.name = "course/" + code.lower()
    return f


def row(f, x, y, width, labels, fill=ICE, ink=BLUE, step=46):
    labels = labels.split("|")
    w = width / len(labels)
    for i, item in enumerate(labels):
        f.rect(x + i * w, y, w - 4, step - 4, fill, radius=3)
        f.mid(x + (i + 0.5) * w - 2, y + step / 2 + 5, item, 19, ink)


def note(f, y, label):
    f.text(26, y, label, 19, SLATE)


def basics():
    f = plate("F00.1", "What exactly comes back from a model?", 313)
    row(f, 28, 97, 180, "red| fox|es")
    f.arrow(219, 118, 282, 118)
    row(f, 292, 97, 180, "5|8|3")
    f.arrow(482, 118, 547, 118)
    row(f, 560, 97, 367, "4.2|3.9|−1", MINT, TEAL)
    for x, label in [
        (115, "Text pieces"),
        (380, "Input IDs"),
        (617, "ID 17"),
        (740, "ID 21"),
        (865, "ID 42"),
    ]:
        f.mid(x, 86, label, 17, SLATE)
    f.arrow(619, 144, 619, 189, TEAL)
    row(f, 559, 196, 124, "17", PEACH, RUST)
    f.text(698, 222, "Greedy choice", 20, INK)
    note(
        f,
        284,
        "Toy vocabulary   ·   Three candidate scores shown. All "
        "other candidates score lower.",
    )
    f.export()
    f = plate("F01.1", "Can a transpose leave all six values in place?", 377)
    for x, lab in [
        (147, "x   ·   strides 3, 1"),
        (479, "Storage order"),
        (800, "xᵀ   ·   strides 1, 3"),
    ]:
        f.mid(x, 103, lab, 20)
    for i in range(2):
        row(f, 25, 158 + 46 * i, 246, "|".join(str(3 * i + j) for j in range(3)))
    row(f, 322, 180, 322, "0|1|2|3|4|5", GRAY, INK)
    for i in range(3):
        row(f, 688, 135 + 46 * i, 231, f"{i}|{i + 3}", MINT, TEAL)
    f.arrow(274, 201, 316, 201, SLATE, True)
    f.arrow(684, 201, 646, 201, SLATE, True)
    note(
        f,
        317,
        "x[1, 2] and xᵀ[2, 1] both reach offset 5.   A reshape "
        "to [3, 2] would start with [0, 1].",
    )
    note(f, 349, "Offsets count elements. Multiply by 8 to get byte offsets for int64.")
    f.export()
    f = plate("F01.2", "Which positions exist in each sequence?", 322)
    f.text(26, 114, "Position   [1, 3]", 21, INK, bold=True)
    row(f, 284, 86, 635, "0|1|2")
    for i, n in enumerate((2, 3)):
        y = 155 + i * 53
        f.text(26, y + 28, f"Length  {n}", 21, INK, bold=True)
        for j in range(3):
            row(
                f,
                284 + j * 635 / 3,
                y,
                635 / 3,
                f"{j} < {n}    {'yes' if j < n else '× no'}",
                MINT if j < n else PEACH,
                TEAL if j < n else RUST,
            )
    note(
        f,
        293,
        "Lengths [2, 1]   ×   positions [1, 3]      →      one "
        "Boolean per cell, shape [2, 3]",
    )
    f.export()


def devices():
    f = plate("F02.1", "Which bytes cross the host boundary?", 390)
    f.line(368, 80, 368, 343, RULE, 2, True)
    f.mid(191, 103, "CPU   ·   host RAM", 21)
    f.mid(651, 103, "GPU   ·   device memory and execution", 21)
    for y, a, b in [
        (128, "Weights on CPU", "Resident weights"),
        (274, "Read an ID", "Sampled tensor"),
    ]:
        row(f, 39, y, 237, a)
        row(f, 462, y, 236, b, MINT, TEAL)
    f.arrow(278, 149, 456, 149)
    f.arrow(456, 295, 278, 295)
    f.mid(368, 211, "PCIe", 19, SLATE)
    row(f, 461, 202, 236, "Gather on device", PEACH, RUST)
    f.rect(768, 128, 160, 193, GRAY)
    for i, s in enumerate(("Caches", "SM", "Registers", "Shared memory")):
        f.mid(848, 162 + i * 41, s, 17, INK)
    for y in (149, 223, 295):
        f.arrow(702, y, 760, y) if y != 295 else f.arrow(760, y, 702, y)
    note(
        f,
        365,
        "Possible transfers on a discrete card. Arrows show "
        "payload direction, not relative costs.",
    )
    f.export()
    f = plate("F04.1", "Where does the next call find the weights?", 329)
    for x, lab in [(26, "Safetensors"), (364, "CPU state"), (695, "Device weights")]:
        row(f, x, 96, 239, lab)
    for x in (270, 608):
        f.arrow(x, 118, x + 82, 118)
    for i in range(3):
        x = 28 + i * 311
        row(f, x, 218, 280, f"Forward {i + 1}", MINT, TEAL)
        f.path(f"M813 144V178H{x + 135}V212", TEAL, 2, True)
        f.head(x + 135, 212, "down", TEAL)
    note(
        f,
        302,
        "Load once above. Each forward reads the same parameters "
        "through a device reference.",
    )
    f.export()
    f = plate("F04.2", "How do two 16-bit formats spend their bits?", 322)
    for i, (label, e, m) in enumerate(
        [("FP32", 8, 23), ("FP16", 5, 10), ("BF16", 8, 7)]
    ):
        y = 94 + i * 58
        f.text(27, y + 27, label, 20, INK, bold=True)
        x = 135
        for width, lab, bg, fg in [
            (1, "S", PEACH, RUST),
            (e, f"Exp  {e}", ICE, BLUE),
            (m, f"Fraction  {m}", MINT, TEAL),
        ]:
            row(f, x, y, 24.7 * width, lab, bg, fg)
            x += 24.7 * width
    note(
        f,
        292,
        "S = one sign bit.   Width is proportional to stored "
        "bits.   Normal values also have an implicit 1.",
    )
    f.export()
    f = plate("F05.1", "Which candidates survive both filters?", 367)
    for j, s in enumerate(
        ("Candidate ID", "Initial weight", "Keep top 3", "Mass before", "Keep to 0.75")
    ):
        f.text(24, 114 + j * 48, s, 19, INK, bold=True)
    for i, values in enumerate(
        [
            "0|1|2|3|4",
            "40|30|15|10|5",
            "40|30|15|×|×",
            "0|0.471|0.824|—|—",
            "40|30|×|×|×",
        ]
    ):
        for j, v in enumerate(values.split("|")):
            bg, fg = (
                (GRAY, SLATE)
                if v in ("×", "—")
                else ((MINT, TEAL) if i == 4 else (ICE, BLUE))
            )
            row(f, 225 + j * 142, 86 + i * 48, 142, v, bg, fg)
    note(
        f,
        342,
        "Top-k changes the denominator to 85.   Candidate 1 "
        "crosses the cutoff and stays.",
    )
    f.export()


def pool():
    f = plate("F11.1", "How can five positions occupy two layers?", 578)
    for i, (r, slots) in enumerate((("A", [3, 7, 2]), ("B", [5, 8]))):
        y = 92 + i * 55
        f.text(25, y + 26, f"Request {r}", 20, INK, bold=True)
        row(
            f,
            169,
            y,
            250,
            "|".join(f"{r.lower()}{j}" for j in range(len(slots))),
            GRAY,
            INK,
        )
        f.arrow(429, y + 21, 484, y + 21)
        row(
            f,
            495,
            y,
            250,
            "|".join(map(str, slots)),
            MINT if i else ICE,
            TEAL if i else BLUE,
        )
        f.text(764, y + 27, ("Offset [0, 3)", "Offset [3, 5)")[i], 19, SLATE)
    note(
        f,
        237,
        "Host maps above     ·     Device pool below     ·     "
        "Each column holds a key and a value per layer.",
    )
    f.line(24, 252, 936, 252, RULE)
    for i, s in enumerate(("Slot", "Layer 0", "Layer 1")):
        f.text(27, 300 + i * 49, s, 20, INK, bold=True)
    for j, s in enumerate(
        ("free", "free", "a2", "a0", "free", "b0", "free", "a1", "b1")
    ):
        x = 141 + j * 88
        f.mid(x + 42, 300, j, 19, SLATE)
        for layer in (0, 1):
            bg, fg = {"a": (ICE, BLUE), "b": (MINT, TEAL), "f": (GRAY, SLATE)}[s[0]]
            row(
                f,
                x,
                321 + layer * 49,
                88,
                s if s == "free" else f"{s} · L{layer}",
                bg,
                fg,
            )
    f.path("M447 424V435H266V473", TEAL, 2, True)
    f.head(266, 473, "down", TEAL)
    f.text(305, 454, "Read K and V by slot", 18, TEAL)
    row(f, 32, 479, 373, "Indexed attention", MINT, TEAL)
    f.arrow(504, 500, 416, 500, SLATE, True)
    f.text(515, 488, "Offsets [0,3,5]     Indices [3,7,2,5,8]", 19, INK)
    f.text(515, 517, "Valid lengths on final pages [1,1]", 19, INK)
    note(
        f,
        554,
        "The kernel receives both the device pool and integer "
        "metadata. No dense history is required.",
    )
    f.export()


def ragged():
    f = plate("F12.1", "How much of the rectangle is useful?", 345)
    for j in range(6):
        f.mid(264 + 120 * j, 99, j, 18, SLATE)
    for i, n in enumerate((6, 4, 5)):
        y = 114 + i * 52
        f.text(27, y + 27, f"{'ABC'[i]}    length {n}", 20, INK, bold=True)
        for j in range(6):
            s, bg, fg = (
                ("old", MINT, TEAL)
                if j < n - 1
                else (("new", PEACH, RUST) if j == n - 1 else ("× pad", GRAY, SLATE))
            )
            row(f, 205 + 120 * j, y, 120, s, bg, fg)
    note(
        f,
        308,
        "One decode call    ·    15 real key positions / 18 "
        "columns across rows    ·    3 new physical slots",
    )
    f.export()
    f = plate("F14.2", "Which three rows go to the vocabulary projection?", 371)
    for i, s in enumerate(("Request", "Packed row", "Position", "Last row?")):
        f.text(26, 118 + i * 49, s, 19, INK, bold=True)
    for j, pos in enumerate((4, 5, 3, 4, 5, 0, 1, 2, 3)):
        x = 182 + j * 83
        a = 0 if j < 2 else (1 if j < 5 else 2)
        for i, s in enumerate(
            ("ABC"[a], str(j), str(pos), "select" if j in (1, 4, 8) else "·")
        ):
            bg, fg = (
                (PEACH, RUST)
                if s == "select"
                else [(ICE, BLUE), (MINT, TEAL), (GRAY, INK)][a]
            )
            row(f, x, 90 + i * 49, 83, s, bg, fg)
    note(f, 316, "Query offsets   [0, 2, 5, 9]       ·       Current spans   2, 3, 4")
    note(
        f, 348, "KV offsets         [0, 6, 12, 16]   ·       Full lengths      6, 6, 4"
    )
    f.export()
    f = plate("F15.1", "Which physical rows survive a split?", 404)
    f.text(25, 116, "Before", 20, INK, bold=True)
    row(f, 183, 87, 350, "10|11|12")
    row(f, 183, 132, 350, "7|3|20", MINT, TEAL)
    f.text(557, 114, "Token IDs", 19, BLUE)
    f.text(557, 160, "Canonical slots", 19, TEAL)
    f.line(24, 189, 935, 189, RULE)
    f.text(25, 263, "After", 20, INK, bold=True)
    row(f, 183, 232, 234, "10|11")
    row(f, 183, 277, 234, "7|3", MINT, TEAL)
    for i, (token, slot) in enumerate(((12, 20), (13, 23))):
        x = 557 + 206 * i
        f.path(
            f"M422 276H{470 + i * 27}V{211 + i * 133}H{x + 57}V{232 if not i else 319}",
            SLATE,
            2,
            True,
        )
        row(f, x, 232, 118, str(token))
        row(f, x, 277, 118, str(slot), MINT, TEAL)
    note(
        f,
        380,
        "Second writer offered [21, 22, 23]. Only slot 23 joins "
        "the tree. No KV vectors move.",
    )
    f.export()


def advanced():
    f = plate("F18.2", "Where should the second sampled token go?", 365)
    for i, n in enumerate(("Packed input", "Select rows", "Task logits", "Sample ID")):
        f.text(27, 110 + 67 * i, n, 20, INK, bold=True)
    for j, lab in enumerate(("A · 4", "B · 7", "B · 8", "C · 11")):
        x = 211 + j * 181
        row(f, x, 82, 169, lab)
        if j == 1:
            f.mid(x + 82, 177, "inside B", 18, SLATE)
            continue
        k = [0, 2, 3].index(j)
        for i, s in enumerate(
            (
                f"row {j}",
                f"{'ABC'[k]} · logits {k}",
                ("A gets 20", "skip B", "C gets 30")[k],
            )
        ):
            bg, fg = (
                (GRAY, SLATE)
                if i == 2 and j == 2
                else ((MINT, TEAL) if i == 2 else (ICE, BLUE))
            )
            row(f, x, 149 + i * 67, 169, s, bg, fg)
            f.arrow(x + 82, 128 + i * 67, x + 82, 145 + i * 67)
    note(
        f,
        351,
        "Query offsets [0, 1, 3, 4]    ·    Three head rows    · "
        "   Two outputs in order A, C",
    )
    f.export()
    f = plate("F19.2", "How do two partial sums become one attention result?", 391)
    for i, (s, z, u, scale) in enumerate(
        [("0, ln 2", "1.5", "9", "× 0.5"), ("ln 4", "1", "10", "× 1")]
    ):
        x = 36 + i * 462
        row(f, x, 87, 428, "Scores    " + s)
        row(f, x, 137, 428, f"m = ln {2 + 2 * i}|z = {z}|u = {u}", MINT, TEAL)
        f.arrow(x + 211, 184, x + 211, 247)
        f.text(x + 236, 222, scale, 21, RUST, bold=True)
    row(f, 36, 255, 890, "z = 0.75 + 1|u = 4.5 + 10", PEACH, RUST)
    f.mid(
        480,
        342,
        "Shared maximum ln 4      ·      Answer = 14.5 / 1.75 = 58 / 7",
        22,
        INK,
    )
    f.export()
    f = plate("F21.1", "How many times does a layer call the cache?", 322)
    for x, title in ((338, "One request at a time"), (726, "All four rows together")):
        f.mid(x, 98, title, 20, INK)
    for i in range(2):
        y = 123 + i * 52
        f.text(26, y + 28, f"Layer {i}", 20, INK, bold=True)
        row(f, 155, y, 367, "4|18|24|40")
        row(f, 554, y, 367, "[ 4, 18, 24, 40 ]", MINT, TEAL)
    f.mid(338, 260, "8 logical updates", 20, BLUE)
    f.mid(726, 260, "2 logical updates", 20, TEAL)
    note(f, 300, "Numbers are slot IDs. Each update writes both K and V for one layer.")
    f.export()


def synthesis():
    f = plate("F22.2", "Which step completes each request?", 399)
    for i, (label, values) in enumerate(
        [
            ("Observed step", "1|2|3|4|5"),
            ("A", "decode|decode|finish|—|—"),
            ("B", "3 prompt|2 prompt|decode|decode|finish"),
            ("B outputs", "0|1|2|3|4"),
            ("Free slots", "24|21|19|18|17"),
            ("Tree slots", "2|2|7|7|15"),
        ]
    ):
        y = 83 + i * 46
        f.text(23, y + 27, label, 19, INK, bold=True)
        bg, fg = [
            (GRAY, INK),
            (ICE, BLUE),
            (MINT, TEAL),
            (MINT, TEAL),
            (GRAY, INK),
            (PEACH, RUST),
        ][i]
        row(f, 191, y, 748, values, bg, fg)
    note(
        f,
        384,
        "After each step   ·   A starts with one output. At the "
        "end 17 free + 15 retained = 32.",
    )
    f.export()
    f = plate("F23.1", "Where does a request spend its time?", 348)
    for t in range(0, 101, 10):
        x = 101 + t * 8
        f.line(x, 113, x, 270, RULE, 1)
        f.mid(x, 99, t, 17, SLATE)
    for y, label in ((140, "A"), (220, "B")):
        f.text(28, y + 24, label, 21, INK, bold=True)
    for a, b, s, bg, fg in [
        (10, 30, "Queue", GRAY, INK),
        (30, 65, "First prediction", ICE, BLUE),
        (71, 91, "20 ms", MINT, TEAL),
    ]:
        f.rect(101 + a * 8, 140, (b - a) * 8, 37, bg)
        f.mid(101 + (a + b) * 4, 165, s, 18, fg)
    f.rect(621, 140, 48, 37, PEACH)
    f.mid(645, 165, "6", 17, RUST)
    f.rect(101, 220, 800, 37, ICE)
    f.mid(501, 245, "Wait and compute one output", 18, BLUE)
    for t in (65, 71, 91, 100):
        y = 220 if t == 100 else 140
        x = 101 + 8 * t
        f.line(x, y - 4, x, y + 41, TEAL, 3)
        f.mid(x, y - 12, str(t), 16, TEAL)
    note(
        f,
        316,
        "Illustrative milliseconds    ·    Vertical marks "
        "indicate token arrivals. Both requests finish by 100.",
    )
    f.export()
    f = plate("F24.1", "Where would a second worker find the prefix?", 395)
    row(f, 25, 98, 275, "Client and API", GRAY, INK)
    f.arrow(306, 119, 383, 119)
    row(f, 390, 98, 535, "Router   ·   queues and cache locations", GRAY, INK)
    for x, name, bg, fg in [
        (27, "Busy worker", MINT, TEAL),
        (555, "Idle worker", GRAY, INK),
    ]:
        row(f, x, 216, 374, name, bg, fg)
        row(
            f,
            x,
            266,
            374,
            ("4,096 cached tokens" if x == 27 else "Independent pool"),
            bg,
            fg,
        )
    f.path("M641 145V179H212V207")
    f.head(212, 207, "down")
    f.arrow(746, 145, 746, 207)
    f.arrow(407, 286, 544, 286, TEAL, True)
    f.mid(474, 269, "448 MiB?", 18, TEAL)
    note(
        f,
        356,
        "Hypothetical BF16 transfer   ·   Routing and "
        "cross-worker movement are outside mini-infer.",
    )
    f.export()


def details():
    f = plate("F08.3", "Why can a 96-byte view keep 512 bytes alive?", 350)
    for pos in range(8):
        f.mid(288 + 84 * pos, 95, pos, 18, SLATE)
    for i in range(4):
        y = 105 + i * 45
        f.text(25, y + 26, f"Layer {i // 2}    head {i % 2}", 19, INK, bold=True)
        for pos in range(8):
            valid = i < 2 and pos < 3
            row(
                f,
                246 + pos * 84,
                y,
                84,
                "16 B" if valid else "·",
                MINT if valid else GRAY,
                TEAL if valid else SLATE,
                43,
            )
    note(
        f,
        321,
        "Keys only   ·   Each cell holds four FP32 numbers. Dots occupy storage too.",
    )
    f.export()

    f = plate("F13.3", "Where does slot 7 go when we add a page axis?", 345)
    for i, (name, shape, index, st) in enumerate(
        [
            ("Keys", "[2,9,2,4]", "[1,7,0,0]", "72, 8, 4, 1"),
            ("Layer 1", "[9,2,4]", "[7,0,0]", "8, 4, 1"),
            ("Page view", "[9,1,2,4]", "[7,0,0,0]", "8, 8, 4, 1"),
        ]
    ):
        x = 27 + i * 309
        f.mid(x + 140, 99, name, 21, INK)
        row(f, x, 116, 282, shape)
        row(f, x, 165, 282, "strides   " + st, GRAY, INK)
        row(f, x, 214, 282, index, MINT, TEAL)
        if i < 2:
            f.arrow(x + 281, 236, x + 305, 236, TEAL)
    note(
        f,
        301,
        "All three indices reach offset 72 + 7 × 8 = 128 in the original storage.",
    )
    f.export()

    f = plate("F13.4", "How much must survive the boundary between two tiles?", 330)
    for i, (title, v, w, s) in enumerate(
        [
            ("First two positions", "2|8", "1|2", "18 / 3"),
            ("Last position", "4", "1", "4 / 1"),
            (
                "Combine the sums",
                "Numerator   18 + 4",
                "Denominator   3 + 1",
                "22 / 4 = 5.5",
            ),
        ]
    ):
        x = 182 + i * 251
        f.mid(x + 119, 98, title, 19, INK)
        row(f, x, 116, 237, v)
        row(f, x, 167, 237, w, GRAY, INK)
        row(f, x, 218, 237, s, MINT, TEAL)
    for i, label in enumerate(["Values", "Weights", "Ratio"]):
        f.text(26, 144 + i * 51, label, 19, INK)
    note(
        f,
        301,
        "Keep both sums. The weights here share one scale.",
    )
    f.export()

    f = plate("F13.5", "Which work repeats at every layer?", 336)
    row(
        f,
        26,
        82,
        903,
        "Plan once for the current offsets, page IDs and head dimensions",
        GRAY,
        INK,
    )
    for i, label in enumerate(["Layer 0", "Layer 1", "Layer 27"]):
        x = [26, 316, 668][i]
        f.arrow(x + 130, 127, x + 130, 160)
        row(f, x, 166, 260, label + "   ·   write KV")
        row(f, x, 218, 260, "Run with Q" + str([0, 1, 27][i]), MINT, TEAL)
    f.mid(621, 214, "…", 28, INK)
    note(
        f,
        304,
        "Ordinary decode   ·   Same request layout, different layer views.",
    )
    f.export()

    f = plate("F21.3", "When is the fourth position part of the computed history?", 357)
    for i, (title, values) in enumerate(
        [
            ("Map length", "3|4|4|4|4"),
            ("Slot 24 · layer 0", "free|reserved|new KV|new KV|new KV"),
            ("Slot 24 · layer 1", "free|reserved|pending|new KV|new KV"),
            ("CPU lengths", "3, 3|3, 3|3, 3|3, 3|4, 4"),
        ]
    ):
        y = 114 + 46 * i
        f.text(25, y + 27, title, 19, INK)
        for j, value in enumerate(values.split("|")):
            x = 214 + 144 * j
            if i == 0:
                f.mid(
                    x + 70,
                    95,
                    ["Start", "Reserve", "Write 0", "Write 1", "Commit"][j],
                    19,
                )
            bg, fg = (
                (MINT, TEAL)
                if value in ("new KV", "4, 4")
                else (
                    (PEACH, RUST) if value in ("pending", "reserved") else (ICE, BLUE)
                )
            )
            row(f, x, y, 144, value, bg, fg)
    note(
        f,
        331,
        "Logical order   ·   CPU commit does not imply a device-wide barrier.",
    )
    f.export()


def measured_paths():
    data = json.loads(Path("benchmarks/results/validation/end-to-end.json").read_text())
    f = plate("F21.5", "Which decode path actually ran?", 338)
    labels = ["Eager batch calls", "Graph replays", "Batch time in ms"]
    for x, label in zip([336, 531, 793], labels, strict=True):
        f.mid(x, 98, label, 19, INK)
    for i, (name, mode) in enumerate(
        [("Ordinary paged", "paged"), ("Batched eager", "batched"), ("Graph", "graph")]
    ):
        rows = data["runs"][mode]
        y = 122 + i * 49
        f.text(24, y + 25, name, 20, INK)
        for x, field in [(242, "batched_writes"), (438, "replays")]:
            counts = {r[field] for r in rows}
            assert len(counts) == 1
            value = counts.pop()
            row(
                f,
                x,
                y,
                190,
                str(value),
                MINT if value else GRAY,
                TEAL if value else INK,
            )
        ms = 1000 * median(r["seconds"] for r in rows)
        f.rect(648, y + 3, ms / 10, 34, ICE)
        f.text(656, y + 26, f"{ms:,.2f}", 19, BLUE, bold=True)
    note(
        f,
        306,
        "BF16   ·   16 × 128 outputs   ·   Five runs. Decode counters only.",
    )
    f.export()


if __name__ == "__main__":
    details()
    measured_paths()
    basics()
    devices()
    pool()
    ragged()
    advanced()
    synthesis()

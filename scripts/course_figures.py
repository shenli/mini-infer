"""Original diagrams for the course. All coordinates are in SVG user units."""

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


if __name__ == "__main__":
    basics()
    devices()
    pool()
    ragged()

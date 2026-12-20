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


def synthesis():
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
    synthesis()

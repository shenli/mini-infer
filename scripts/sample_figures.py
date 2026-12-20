"""Generate chapter 07 and 20 figures using the first edition's print primitives."""

from figures import BLUE, GRAY, ICE, INK, MINT, PEACH, RULE, RUST, SLATE, TEAL, Figure

VIOLET, LILAC = "#60369e", "#ede7fc"
RED, PINK = "#972d28", "#fee6e3"


def plate(code, title, height):
    f = Figure(code, title, height)
    f.name = "samples/" + code.lower()
    f.nodes.insert(
        2,
        '<defs><pattern id="past" width="9" height="9" patternUnits="userSpaceOnUse">'
        '<rect width="9" height="9" fill="#e4f4ec"/>'
        '<path d="M0 9L9 0" stroke="#afdac8"/></pattern></defs>',
    )
    return f


def fresh(f, x, y, w, label):
    f.rect(x, y, w, 44, PEACH, "#d97706", 3)
    f.mid(x + w / 2, y + 30, label, 22, RUST)


def reuse():
    f = plate("F07.1", "Which tokens pass through the layers again?", 437)
    ids = [5, 8, 3, 17, 21, 42]
    f.label(24, 148, "Start over", "all inputs")
    f.label(24, 267, "Keep KV", "new inputs")
    for i in range(3):
        x = 167 + i * 260
        n = 3 + i
        f.mid(
            x + 119, 99, ["Prefill", "Decode 1", "Decode 2"][i] + f"   ·   T = {n}", 21
        )
        for j in range(n):
            u = x + j * 48
            f.cell(u, 124, 43, ids[j], ICE, BLUE)
            if i and j < n - 1:
                f.cell(u, 243, 43, ids[j], "url(#past)", TEAL)
            else:
                fresh(f, u, 243, 43, ids[j])
        f.mid(x + 119, 202, f"{n} rows", 19, BLUE)
        if i:
            last = x + (n - 1) * 48 + 21
            f.path(f"M{last} 291v15H{x + 21}v-13", TEAL)
            f.head(x + 21, 292, "up", TEAL)
        f.mid(
            x + 119,
            334,
            "3 new rows" if not i else f"1 new row reads {n} keys",
            18,
            RUST,
        )
        f.cell(x, 350, 235, f"Predict  {ids[n]}", LILAC, VIOLET, 35, 19)
    f.text(
        25,
        419,
        "Rows processed     3 + 4 + 5 = 12     vs     3 + 1 + 1 = 5",
        20,
        bold=True,
    )
    f.text(930, 419, "42 stays outside the cache", 19, VIOLET, "end", True)
    f.export()

    f = plate("F07.2", "Append 17. Which attention scores can change?", 396)
    for panel, n in enumerate([3, 4]):
        x = 28 + panel * 476
        f.text(
            x,
            98,
            ["Before     ·     prefill", "After     ·     one decode row"][panel],
            22,
            bold=True,
        )
        for j, token in enumerate(ids[:n]):
            f.mid(x + 136 + 79 * j, 142, f"K {token}", 19, TEAL)
        for r, token in enumerate(ids[:n]):
            y = 157 + 44 * r
            f.text(x, y + 26, f"Q {token}", 19, RUST if r == 3 else INK, bold=True)
            for j in range(n):
                label, fill, color = (
                    ("×", PINK, RED)
                    if j > r
                    else (
                        ("new", PEACH, RUST)
                        if r == 3
                        else (
                            ("same", "url(#past)", TEAL)
                            if panel
                            else ("score", ICE, BLUE)
                        )
                    )
                )
                f.cell(x + 99 + 79 * j, y, 74, label, fill, color, 39, 18)
        f.text(
            x,
            368,
            [
                "The first three rows have six visible pairs.",
                "Compute only the orange bottom row.",
            ][panel],
            19,
            SLATE,
        )
    f.export()

    f = plate("F07.3", "What survives after the model predicts 42?", 391)
    for j, token in enumerate(ids):
        x = 188 + 125 * j
        f.mid(x + 54, 94, f"pos {j}", 18, SLATE, False)
        f.cell(
            x,
            109,
            108,
            token,
            LILAC if j == 5 else ICE,
            VIOLET if j == 5 else BLUE,
            41,
            22,
        )
        for i in range(2):
            y = 181 + i * 82
            if j == 5:
                f.cell(x, y, 108, "absent", GRAY, SLATE, 60, 17)
            else:
                f.cell(
                    x,
                    y,
                    108,
                    f"K{i}[{j}]",
                    "url(#past)" if j < 4 else PEACH,
                    TEAL if j < 4 else RUST,
                    28,
                    18,
                )
                f.cell(
                    x,
                    y + 32,
                    108,
                    f"V{i}[{j}]",
                    "url(#past)" if j < 4 else PEACH,
                    TEAL if j < 4 else RUST,
                    28,
                    18,
                )
    for y, label in [(136, "Token ID"), (217, "Layer 0"), (299, "Layer 1")]:
        f.text(24, y, label, 21, bold=True)
    f.text(
        24,
        366,
        "Each layer stores five positions. The last write was for 21.",
        20,
        INK,
    )
    f.export()

    f = plate("F07.4", "Can the query at position 3 see position 4?", 378)
    f.bracket(217, 630, 109, "Three cached positions", TEAL)
    f.bracket(641, 912, 109, "Two new inputs", RUST)
    for j, token in enumerate(ids[:5]):
        x = 215 + 141 * j
        f.mid(x + 65, 151, f"{j}  ·  ID {token}", 19, TEAL if j < 3 else RUST)
        for r in range(2):
            ok = j <= 3 + r
            f.cell(
                x,
                171 + 66 * r,
                131,
                "read" if ok else "×  hidden",
                "url(#past)" if j < 3 else PEACH if ok else PINK,
                TEAL if j < 3 else RUST if ok else RED,
                56,
                20,
            )
    f.text(24, 150, "Key position", 18, SLATE)
    f.label(24, 193, "Row 0   ·   ID 17", "position 3")
    f.label(24, 259, "Row 1   ·   ID 21", "position 4")
    f.text(24, 344, "Visible when column ≤ 3 + row", 21, bold=True)
    f.text(928, 344, "tril(diagonal=5−2)", 21, BLUE, "end", mono=True)
    f.export()


def timeline():
    f = plate("F20.1", "When does a faster launch help?", 390)
    origin = 196
    for i in range(0, 18, 2):
        x = origin + i * 42
        f.line(x, 108, x, 313, RULE, 1)
        f.mid(x, 96, i, 17, SLATE, False)
    for i, (label, y) in enumerate(
        [
            ("CPU submits", 123),
            ("GPU eager", 176),
            ("CPU submits", 245),
            ("GPU replay", 298),
        ]
    ):
        f.text(25, y + 6, label, 19, bold=True)
        if i == 2:
            f.arrow(origin, y - 16, origin, y + 16, BLUE)
            f.text(origin + 15, y + 6, "One graph launch", 18, BLUE, bold=True)
        else:
            for j in range(4):
                x = origin + (j * 2 if i == 3 else j * 5) * 42
                if i == 0:
                    f.arrow(x, y - 16, x, y + 16, BLUE)
                else:
                    f.cell(x, y - 19, 82, f"K{j + 1}", LILAC, VIOLET, 38, 19)
                    if i == 1 and j < 3:
                        f.mid(x + 146, y + 6, "idle 3", 17, SLATE, False)
    f.text(
        25,
        363,
        "Illustrative µs. Each kernel takes 2 µs. Setup and launch time excluded.",
        19,
        SLATE,
    )
    f.export()


def addresses():
    f = plate("F20.3+4", "How can one graph serve four different requests?", 525)
    data = [
        (
            "Device allocation",
            "Capture · B = 2",
            "Replay 1 · A + B",
            "Replay 2 · C + D",
        ),
        ("IDs   [2,1]", "@A", "[21, 52]", "[11, 31]"),
        ("Positions   [2,1]", "@B", "[3, 7]", "[9, 5]"),
        ("Write slots   [2]", "@C", "[4, 18]", "[24, 40]"),
        ("Pool   ·   each layer", "@P", "rows 4, 18", "rows 24, 40"),
        ("Logits   [2,1,V]", "@O", "scores for A, B", "scores for C, D"),
    ]
    for i, row in enumerate(data):
        y = [85, 138, 187, 236, 322, 375][i]
        f.text(24, y + 27, row[0], 19, bold=True)
        for j, label in enumerate(row[1:]):
            x = 242 + j * 232
            fill, col = [
                (GRAY, INK),
                (ICE, BLUE),
                (ICE, BLUE),
                (PEACH, RUST),
                (MINT, TEAL),
                (LILAC, VIOLET),
            ][i]
            f.cell(x, y, 222, label, fill, col, 43, 19)
            if i == 3 and j > 0:
                f.arrow(x + 111, y + 44, x + 111, y + 84, TEAL, True)
    f.line(25, 437, 935, 437, RULE, 1)
    f.text(25, 465, "Outside capture", 19, bold=True)
    f.text(
        222, 465, "Reserve and prepare before replay. Commit and sample afterward.", 19
    )
    f.text(
        25,
        501,
        "@ marks a fixed address. Dashed arrows select rows in the pool.",
        18,
        SLATE,
    )
    f.export()


if __name__ == "__main__":
    reuse()
    timeline()
    addresses()

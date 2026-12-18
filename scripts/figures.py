"""Print illustrations for GitHub and the book. Dimensions are SVG user units."""

import json
import sys
from html import escape
from pathlib import Path

OUT = Path("docs/diagrams")
INK = "#152f43"
SLATE = "#50657a"
RULE = "#c7d4de"
TEAL = "#006954"
MINT = "#d5f2e8"
BLUE = "#2058a0"
ICE = "#e2edfd"
RUST = "#a63b13"
PEACH = "#ffead9"
GRAY = "#edf2f5"
PAPER = "#fff"
MONO = "Menlo, Consolas, monospace"


def save(path, data):
    if "--check" in sys.argv:
        if not path.is_file() or data != path.read_text():
            raise SystemExit(f"Stale output: {path}. Run make figures")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)


class Figure:
    def __init__(self, name, title, height):
        self.name = name
        self.nodes = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" '
            f'width="960" height="{height}" role="img">',
            f"<title>{escape(title)}</title>",
            '<defs><pattern id="skip" width="9" height="9" '
            'patternUnits="userSpaceOnUse">'
            '<rect width="9" height="9" fill="#f1f4f7"/>'
            '<path d="M0 9L9 0" stroke="#ced9e1"/></pattern></defs>',
            '<rect width="960" height="100%" fill="#fff"/>',
            '<g font-family="Helvetica Neue, Arial, sans-serif">',
        ]
        self.rect(24, 19, 5, 26, TEAL)
        self.text(44, 41, title, 26, bold=True)
        ref = name.split("-")[0].upper()
        self.text(
            932,
            40,
            "FIG. " + ref if ref.isnumeric() else ref,
            17,
            SLATE,
            "end",
            mono=True,
        )
        self.line(24, 61, 936, 61, RULE, 1)

    def text(
        self, x, y, text, size=19, color=INK, anchor="start", bold=False, mono=False
    ):
        font = f' font-family="{MONO}"' if mono else ""
        self.nodes.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}"'
            f'{font} font-weight="{700 if bold else 400}" fill="{color}">'
            f"{escape(str(text))}</text>"
        )

    def mid(self, x, y, label, size=18, color=INK, bold=True, mono=False):
        self.text(x, y, label, size, color, "middle", bold, mono)

    def rect(self, x, y, w, h, fill, stroke="none", radius=0):
        self.nodes.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{radius}" fill="{fill}" stroke="{stroke}"/>'
        )

    def line(self, x, y, u, v, color=SLATE, width=2, dashed=False):
        self.path(f"M{x} {y}L{u} {v}", color, width, dashed)

    def path(self, d, color=SLATE, width=2, dashed=False):
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        self.nodes.append(
            f'<path d="{d}" stroke="{color}" stroke-width="{width}" '
            f'fill="none" stroke-linejoin="round"{dash}/>'
        )

    def head(self, x, y, direction="right", color=SLATE):
        rotate = {"right": 0, "down": 90, "left": 180, "up": 270}[direction]
        self.nodes.append(
            f'<path transform="translate({x} {y}) rotate({rotate})" '
            f'fill="{color}" d="M0 0L-10 -5V5Z"/>'
        )

    def arrow(self, x, y, u, v, color=SLATE, dashed=False):
        assert x == u or y == v
        self.line(x, y, u, v, color, 2, dashed)
        self.head(
            u,
            v,
            ("right" if u > x else "left") if v == y else ("down" if v > y else "up"),
            color,
        )

    def cell(self, x, y, w, label, fill=ICE, color=BLUE, h=44, size=20):
        self.rect(x, y, w, h, fill, radius=3)
        if label != "":
            self.mid(x + w / 2, y + h / 2 + size * 0.34, label, size, color)

    def label(self, x, y, title, detail, color=INK):
        self.text(x, y, title, 20, color, bold=True)
        self.text(x, y + 25, detail, 17, SLATE)

    def dot(self, x, y, color=TEAL, r=5):
        self.nodes.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def bracket(self, x, u, y, label, color=SLATE):
        self.path(f"M{x} {y + 9}v-9H{u}v9", color, 1.6)
        self.mid((x + u) / 2, y - 8, label, 17, color)

    def export(self):
        save(OUT / f"{self.name}.svg", "\n".join(self.nodes + ["</g>", "</svg>", ""]))


def sequence(name):
    """Use the same Archify participants and messages at a printable type size."""
    spec = json.loads((OUT / "archify" / f"{name}.json").read_text())
    parts = spec["participants"]
    events = spec["messages"]
    height = 155 + len(events) * 43
    f = Figure(name, spec["meta"]["title"], height)
    xs = {}
    for i, p in enumerate(parts):
        x = 112 + 736 * i / (len(parts) - 1)
        xs[p["id"]] = x
        color = {"frontend": BLUE, "database": RUST}.get(p["type"], TEAL)
        f.rect(
            x - 85,
            76,
            170,
            57,
            {"frontend": ICE, "database": PEACH}.get(p["type"], MINT),
            radius=4,
        )
        f.mid(x, 99, p["label"], 19, color)
        f.mid(x, 121, p["sublabel"], 16, color, False)
        f.line(x, 133, x, height - 18, RULE, 2, True)
    for i, m in enumerate(events):
        x, u = xs[m["from"]], xs[m["to"]]
        y = 171 + i * 43
        back = m["variant"] == "return"
        color = SLATE if back else TEAL if m["variant"] == "emphasis" else INK
        f.arrow(x, y, u, y, color, back)
        f.dot(x, y, color, 3)
        w = 10 * len(m["label"]) + 6
        f.rect((x + u - w) / 2, y - 25, w, 21, PAPER)
        f.mid((x + u) / 2, y - 8, m["label"], 17, color, False)
    f.export()


def workflows():
    # Use the same branch semantics as the Archify files. Print layouts put
    # alternatives on parallel tracks so they can be compared at book width.
    for name, order in [
        ("11-batches", ["split", "mixed"]),
        ("15-paged", ["pad", "ref", "native"]),
    ]:
        spec = json.loads((OUT / "archify" / f"{name}.json").read_text())
        f = Figure(name, spec["meta"]["title"], 171 + 79 * len(order))
        nodes = spec["nodes"]
        f.text(
            28,
            99,
            nodes[0]["label"] + "    ·    " + nodes[0]["sublabel"],
            18,
            SLATE,
            bold=True,
        )
        f.line(97, 111, 97, 148 + 79 * (len(order) - 1), SLATE)
        for i, lane in enumerate(order):
            y = 148 + i * 79
            row = [n for n in nodes if n["lane"] == lane]
            color = TEAL if i == len(order) - 1 else INK
            f.dot(97, y, color)
            f.arrow(97, y, 194, y, color)
            for j, item in enumerate(row):
                x = 207 + j * 248
                f.label(x, y + 1, item["label"], item["sublabel"], color)
                if j < 2:
                    f.arrow(x + 188, y, x + 231, y, color)
        f.text(
            27,
            147 + 79 * len(order),
            "D decodes one token. P has two prompt tokens left."
            if len(order) == 2
            else "Only the native FlashInfer path avoids a separate gather.",
            18,
            SLATE,
        )
        f.export()
    name = "25-buckets"
    spec = json.loads((OUT / "archify" / f"{name}.json").read_text())
    f = Figure(name, spec["meta"]["title"], 338)
    f.label(27, 118, "Decode batch", "Check size and limits")
    f.arrow(214, 121, 265, 121)
    f.cell(266, 98, 157, "Eligible?", ICE, BLUE, 48)
    f.arrow(423, 121, 530, 121, TEAL)
    f.mid(476, 107, "B = 2", 17, TEAL)
    f.label(540, 118, "Find runner", "Exact size match", TEAL)
    f.arrow(701, 121, 778, 121, TEAL)
    f.mid(736, 105, "cold", 16, TEAL)
    f.label(789, 118, "Capture", "Warm up × 3", TEAL)
    f.arrow(850, 157, 850, 233, TEAL)
    f.path("M590 157V192H792V233", TEAL, 2, True)
    f.head(792, 233, "down", TEAL)
    f.mid(675, 181, "already warm", 17, TEAL)
    f.cell(748, 234, 184, "Copy inputs", MINT, TEAL)
    f.arrow(748, 256, 682, 256, TEAL)
    f.cell(516, 234, 166, "Replay", MINT, TEAL)
    f.arrow(344, 146, 344, 233, RUST)
    f.text(360, 196, "B = 3", 18, RUST, bold=True)
    f.cell(264, 234, 160, "Eager", PEACH, RUST)
    f.path("M344 278V308H599V278")
    f.arrow(344, 308, 215, 308)
    f.text(200, 314, "Next-token logits", 18, INK, "end", True)
    f.export()


def model():
    f = Figure("02-layer", "Inside one Qwen3 decoder layer", 325)
    f.text(28, 93, "Token IDs   →   Embedding", 19, BLUE, bold=True)
    f.text(
        932,
        93,
        "After layer 28   →   RMSNorm   →   LM head   →   Logits",
        18,
        BLUE,
        "end",
        True,
    )
    for x, label, foot in [
        (65, "x", "Input"),
        (478, "y", "Residual"),
        (892, "z", "Output"),
    ]:
        f.dot(x, 210, INK, 23)
        f.mid(x, 217, label, 21, PAPER)
        f.mid(x, 258, foot, 17)
    for x, title, detail in [
        (65, "Self-attention", "Q/K norm · RoPE · GQA"),
        (478, "Feed-forward", "SwiGLU · projection"),
    ]:
        f.path(f"M{x + 12} 191V140H{x + 401}V190", TEAL, 2)
        f.head(x + 401, 190, "down", TEAL)
        f.mid(x + 208, 131, "skip connection", 16, TEAL, False)
        f.arrow(x + 23, 210, x + 86, 210)
        f.arrow(x + 315, 210, x + 389, 210)
        f.rect(x + 86, 172, 229, 76, ICE, radius=5)
        f.mid(x + 201, 201, title, 20, BLUE)
        f.mid(x + 201, 228, detail, 17, BLUE, False)
        f.mid(x + 55, 196, "norm", 16, SLATE, False)
        f.mid(x + 384, 176, "+", 22, TEAL)
    f.mid(
        480, 300, "Both additions preserve the hidden width of 1,024.", 19, SLATE, False
    )
    f.export()

    f = Figure("03-heads", "Sixteen query heads share eight KV heads", 285)
    for i in range(8):
        x = 140 + i * 100
        for j in range(2):
            f.cell(x + j * 46, 94, 42, str(2 * i + j), ICE, BLUE, 40, 18)
            f.path(f"M{x + 21 + j * 46} 134V150L{x + 44} 173", TEAL)
        f.cell(x, 174, 88, str(i), MINT, TEAL, 42)
    f.text(26, 120, "Query", 19, BLUE, bold=True)
    f.text(26, 201, "KV head", 19, TEAL, bold=True)
    f.text(26, 259, "Head width = 128", 19, bold=True)
    f.text(
        930,
        259,
        "Q  [B, 16, T, 128]     K and V  [B, 8, T, 128]",
        18,
        SLATE,
        "end",
        mono=True,
    )
    f.export()

    f = Figure("04-generation", "The next prediction becomes the next input", 351)
    for i, label in enumerate(["Prefill", "Decode 1", "Decode 2"]):
        y = 115 + i * 72
        f.text(26, y + 30, label, 20, bold=True)
        for j, token in enumerate([5, 8, 3, 17, 21, 42][: 4 + i]):
            new = j == i + 3
            x = 202 + 114 * j
            f.cell(
                x, y, 88, token, PEACH if new else MINT, RUST if new else TEAL, 46, 23
            )
            if new:
                f.arrow(x - 25, y + 23, x - 2, y + 23, RUST)
                if i != 2:
                    f.arrow(x + 44, y + 47, x + 44, y + 71, RUST)
        f.text(930, y + 30, f"KV = {3 + i}", 18, SLATE, "end", True)
    f.bracket(202, 518, 99, "Prompt", TEAL)
    f.bracket(544, 860, 99, "Generated tokens", RUST)
    f.text(
        27,
        334,
        "Green positions have cached KV. The last prediction, 42, is never fed back.",
        18,
        SLATE,
    )
    f.export()


def caching():
    f = Figure("05-mask", "A causal mask with two cached positions", 299)
    f.bracket(166, 369, 109, "History", TEAL)
    f.bracket(378, 581, 109, "New keys", BLUE)
    for j in range(4):
        x = 166 + j * 106
        f.mid(x + 48, 141, f"K{j}", 17, SLATE)
        for i in range(2):
            visible = j <= i + 2
            f.cell(
                x,
                152 + i * 56,
                97,
                "read" if visible else "−∞",
                MINT if visible else "url(#skip)",
                TEAL if visible else SLATE,
                50,
            )
    for i in range(2):
        f.text(27, 184 + i * 56, f"Query {2 + i}", 19, bold=True)
    f.label(631, 126, "Position 2", "Key 3 is still in the future.", RUST)
    f.label(631, 216, "Position 3", "All four keys are visible.", TEAL)
    f.export()
    f = Figure("06-reuse", "Computing the fourth position", 293)
    for i, (title, detail) in enumerate(
        [
            ("Full pass", "4 projections"),
            ("Cached pass", "1 projection"),
            ("Last query", "4 keys read"),
        ]
    ):
        y = 89 + i * 66
        f.label(28, y + 14, title, detail)
        for j in range(4):
            old = i == 1 and j < 3
            read = i == 2
            f.cell(
                219 + j * 141,
                y,
                136,
                ("K" if read else "reuse " if old else "compute ") + str(j),
                MINT if old or read else ICE,
                TEAL if old or read else BLUE,
            )
        f.text(930, y + 28, ["4 new", "1 new", "4 reads"][i], 19, INK, "end", True)
    f.export()

    f = Figure("07-growth", "Append D to a three-token history", 307)
    for col, title in enumerate(["Concatenate", "Preallocate"]):
        x = 33 + col * 470
        f.text(x, 98, title, 20, bold=True)
        for j, token in enumerate("ABCD–"):
            a = x + j * 82
            if j < 3 or col:
                f.cell(
                    a,
                    122,
                    77,
                    token if j < 3 else "",
                    MINT if j < 3 else "url(#skip)",
                    TEAL,
                )
            if j < 3:
                f.arrow(a + 38, 169, a + 38, 203, TEAL if col else BLUE)
            if j < 4 or col:
                f.cell(
                    a,
                    205,
                    77,
                    token,
                    [ICE, MINT][col] if j < 3 else PEACH if j == 3 else "url(#skip)",
                    [BLUE, TEAL][col] if j < 3 else RUST,
                )
        f.text(
            x,
            283,
            [
                "Copy A, B and C into a new allocation.",
                "Keep the allocation. Write only D.",
            ][col],
            18,
            SLATE,
        )
    f.line(472, 80, 472, 289, RULE, 1)
    f.export()

    f = Figure("08-budget", "KV storage doubles when precision doubles", 301)
    for i, (name, n, color) in enumerate([("BF16", 3584, TEAL), ("FP32", 7168, BLUE)]):
        y = 97 + 69 * i
        f.text(29, y + 24, name, 20, color, bold=True)
        f.rect(137, y, n / 11.4, 32, color)
        f.text(151 + n / 11.4, y + 23, f"{n:,} MiB", 19, color, bold=True)
    f.text(
        27,
        248,
        "32,768 slots   ×   28 layers   ×   2 tensors   ×   "
        "8 KV heads   ×   128 values",
        19,
        bold=True,
    )
    f.text(
        27,
        277,
        "One slot holds 57,344 scalars. BF16 uses 112 KiB per slot "
        "and FP32 uses 224 KiB.",
        18,
        SLATE,
    )
    f.export()


def scheduling():
    f = Figure("09-wave", "Who gets the second running slot?", 350)
    for i in range(6):
        x = 210 + i * 118
        f.mid(x + 56, 94, "Step " + str(i + 1), 17, SLATE, False)
        f.line(x, 106, x, 313, RULE, 1, True)
    for y, title, note, ranges in [
        (107, "Wave", "Wait for A", [(0, 0, 4, "A"), (1, 0, 1, "B"), (0, 4, 2, "C")]),
        (
            220,
            "Continuous",
            "Refill after B",
            [(0, 0, 4, "A"), (1, 0, 1, "B"), (1, 1, 2, "C")],
        ),
    ]:
        f.label(27, y + 32, title, note)
        f.rect(210, y, 706, 91, "url(#skip)")
        for row, start, n, request in ranges:
            color = {"A": BLUE, "B": TEAL, "C": RUST}[request]
            f.cell(
                210 + 118 * start, y + row * 47, n * 118 - 3, request, color, PAPER, 44
            )
    f.bracket(685, 914, 337, "Two steps saved", TEAL)
    f.export()

    f = Figure("10-state", "A request has three states", 285)
    for x, w, title, fill, color in [
        (28, 166, "WAITING", ICE, BLUE),
        (308, 350, "RUNNING", MINT, TEAL),
        (762, 170, "FINISHED", GRAY, INK),
    ]:
        f.cell(x, 113, w, title, fill, color, 54)
    for x, u, title in [(194, 308, "admit"), (658, 762, "stop")]:
        f.mid((x + u) / 2, 126, title, 17, SLATE)
        f.arrow(x, 140, u, 140)
    f.path("M366 113V81H599V112", TEAL)
    f.head(599, 112, "down", TEAL)
    f.rect(415, 70, 136, 22, PAPER)
    f.mid(483, 87, "next step", 17, TEAL)
    f.text(29, 208, "FIFO queue", 18, BLUE)
    f.mid(483, 208, "Prompt chunks → first token → decode", 18, TEAL)
    f.text(930, 208, "Release or retain KV", 18, INK, "end")
    f.line(27, 228, 933, 228, RULE, 1)
    f.text(
        27,
        263,
        "A zero-output request finishes before it needs a place in the queue.",
        18,
        SLATE,
    )
    f.export()


def storage():
    f = Figure("12-pool", "A slot identifies one token across every layer", 314)
    for i, kind in enumerate(["Keys", "Values"]):
        x = 162 + 399 * i
        f.mid(x + 180, 95, kind, 19)
        for j, t in enumerate(["", "B₀", "", "A₀", "A₁"]):
            xx = x + 73 * j
            f.mid(xx + 34, 125, str(j), 17, SLATE)
            for k in range(3):
                bg, fg = (
                    (TEAL, PAPER)
                    if j == 3
                    else (ICE, BLUE)
                    if t
                    else ("url(#skip)", SLATE)
                )
                f.cell(xx, 137 + 39 * k, 69, t, bg, fg, 35, 18)
    for k, t in enumerate(["Layer 0", "Layer 1", "Layer L − 1"]):
        f.text(28, 161 + k * 39, t, 18, bold=True)
    f.text(
        28,
        290,
        "Slot 3 always belongs to A₀ here. Each layer stores its own key and value.",
        18,
        TEAL,
        bold=True,
    )
    f.export()

    f = Figure("13-slots", "Logical order and physical storage", 351)
    f.text(26, 121, "A reads", 19, bold=True)
    for j, (id, slot) in enumerate(zip(["A₀", "A₁", "A₂"], [3, 1, 5], strict=True)):
        x = 252 + j * 215
        u = 222 + 119 * slot
        f.cell(x - 48, 87, 96, id, MINT, TEAL)
        f.path(f"M{x} 131C{x} 174 {u} 158 {u} 204", PAPER, 9)
        f.path(f"M{x} 131C{x} 174 {u} 158 {u} 204", TEAL, 2.5)
        f.head(u, 204, "down", TEAL)
    f.text(28, 233, "Pool", 19, bold=True)
    f.text(28, 309, "After reuse", 19, bold=True)
    for j, t in enumerate(["B₁", "A₁", "", "A₀", "B₀", "A₂"]):
        x = 168 + j * 119
        f.mid(x + 54, 272, f"slot {j}", 16, SLATE, False)
        a = t.startswith("A")
        for k in [0, 1]:
            token = ("C₀" if j == 5 else "") if k and a else t
            bg, fg = (
                (PEACH, RUST)
                if token == "C₀"
                else (MINT, TEAL)
                if token.startswith("A")
                else (ICE, BLUE)
                if token
                else ("url(#skip)", SLATE)
            )
            f.cell(x, 206 + 75 * k, 108, token, bg, fg)

    f.export()

    f = Figure("14-padding", "Two histories share a dense attention call", 264)
    for i in range(4):
        x = 192 + i * 117
        f.mid(x + 55, 102, f"Key {i}", 17, SLATE)
        for r, end in enumerate([1, 3]):
            token, bg, fg = (
                ("new", PEACH, RUST)
                if i == end
                else ("past", MINT, TEAL)
                if i < end
                else ("mask", "url(#skip)", SLATE)
            )
            f.cell(x, 120 + r * 63, 111, token, bg, fg)
    for i, query in enumerate([1, 3]):
        f.text(26, 148 + i * 63, f"{'AB'[i]} · query {query}", 19, bold=True)
        f.text(700, 148 + i * 63, f"{query + 1} visible keys", 18, TEAL, bold=True)
    f.export()

    f = Figure("16-indices", "Offsets mark each request’s span of slot IDs", 324)
    for i, (a, b, key) in enumerate([(0, 3, "A"), (3, 5, "B")]):
        f.bracket(
            220 + a * 133,
            214 + b * 133,
            165,
            f"{key} reads [{a}, {b})",
            TEAL if not i else BLUE,
        )
    for i in [0, 3, 5]:
        x = 218 + 133 * i
        f.mid(x, 104, str(i), 21, INK, True, True)
        f.arrow(x, 111, x, 178)
    f.text(26, 104, "kv_indptr", 19, mono=True)
    f.text(26, 212, "kv_indices", 19, mono=True)
    for j, slot in enumerate([3, 1, 5, 4, 0]):
        x = 220 + j * 133
        f.cell(x, 181, 127, slot, MINT if j < 3 else ICE, TEAL if j < 3 else BLUE, 48)
        f.mid(x + 64, 256, "index " + str(j), 17, SLATE, False)
    f.text(
        26,
        300,
        "At index 3, request B starts with physical slot 4. Each page holds one token.",
        18,
        SLATE,
    )
    f.export()

    f = Figure("17-packed", "Two prompts, two independent attention masks", 370)
    for i, (token, pos, slot) in enumerate(
        zip([5, 8, 3, 7, 9], [0, 1, 2, 0, 1], [3, 1, 5, 4, 0], strict=True)
    ):
        row = 137 + i * 42
        f.mid(63, row + 6, i, 18, SLATE)
        for x, value in [(152, token), (247, pos), (336, slot)]:
            f.mid(x, row + 6, value, 19, INK, True, True)
        f.mid(470 + i * 57, 101, token, 17, SLATE)
        for j in range(5):
            visible = j <= i and (i < 3) == (j < 3)
            color = TEAL if i < 3 else BLUE
            f.rect(446 + j * 57, row - 18, 50, 36, color if visible else GRAY, radius=2)
            if visible:
                f.dot(471 + j * 57, row, PAPER, 4)
        if i in [2, 4]:
            f.arrow(737, row, 783, row, color)
            f.text(
                798, row + 6, "A logits" if i == 2 else "B logits", 19, color, bold=True
            )
    for x, t in [(63, "Row"), (152, "ID"), (247, "Position"), (336, "Slot")]:
        f.mid(x, 101, t, 17, SLATE)
    f.line(25, 242, 926, 242, RULE, 1)
    f.text(
        28,
        349,
        "Columns show input IDs. Each dot marks a visible key. "
        "Position resets at row 3.",
        18,
        SLATE,
    )
    f.export()

    f = Figure("18-radix", "A shared prefix splits one compressed edge", 354)
    f.label(25, 108, "Before", "One sequence")
    f.dot(230, 115, INK, 7)
    f.line(237, 115, 902, 115, SLATE)
    f.dot(909, 115, SLATE, 7)
    f.mid(562, 103, "tokens   10   11   12   13", 18, INK, True, True)
    f.mid(562, 141, "slots     7    3   20    9", 17, SLATE, False, True)
    f.line(25, 166, 931, 166, RULE, 1)
    f.label(25, 248, "After", "Two sequences")
    f.dot(230, 257, INK, 7)
    f.line(237, 257, 489, 257, TEAL, 3)
    f.dot(496, 257, TEAL, 7)
    f.mid(361, 243, "tokens 10, 11", 18, TEAL)
    f.mid(361, 284, "slots 7, 3", 18, TEAL, False)
    for y, color, tokens, slots in [
        (215, SLATE, "12, 13", "20, 9"),
        (302, RUST, "14, 15", "25, 26"),
    ]:
        f.path(f"M503 257H564V{y}H902", color, 2.5)
        f.dot(909, y, color, 7)
        f.mid(735, y - 12, "tokens " + tokens, 18, color)
        f.mid(735, y + 25, "slots " + slots, 18, color, False)
    f.export()


def chunking():
    f = Figure("20-chunks", "A four-token budget protects ongoing decode", 318)
    f.bracket(167, 649, 106, "Four query positions per step")
    for i in range(3):
        y = 125 + i * 59
        f.text(28, y + 27, f"Step {i + 1}", 19, bold=True)
        f.cell(167, y, 116, "A decode", PEACH, RUST, 43, 18)
        for k in range(3):
            pos = 3 * i + k
            f.cell(
                289 + k * 122,
                y,
                116,
                f"B{pos}" if pos < 7 else "spare",
                ICE if pos < 7 else "url(#skip)",
                BLUE if pos < 7 else SLATE,
                43,
                18,
            )
        f.arrow(657, y + 22, 709, y + 22)
        f.label(
            727,
            y + 13,
            ["3 of 7", "6 of 7", "7 of 7"][i],
            "B can sample" if i == 2 else "B waits",
            TEAL if i == 2 else SLATE,
        )
    f.export()

    f = Figure("21-mixed", "Two selected rows produce one sampled token", 347)
    f.bracket(204, 371, 111, "A decodes", RUST)
    f.bracket(383, 912, 111, "B starts a longer prompt", BLUE)
    for i, (tok, pos, slot) in enumerate([(17, 2, 5), (7, 0, 4), (8, 1, 0), (9, 2, 6)]):
        x = 204 + 179 * i
        f.cell(x, 128, 168, tok, ICE if i else PEACH, BLUE if i else RUST)
        f.mid(x + 84, 205, pos, 19, SLATE, False)
        f.mid(x + 84, 236, slot, 19, TEAL)
        if i in (0, 3):
            f.arrow(x + 84, 246, x + 84, 276, SLATE)
            f.cell(
                x - 4,
                277,
                176,
                ["Sample row 0", "Drop row 3"][i // 3],
                GRAY if i else MINT,
                SLATE if i else TEAL,
                42,
                18,
            )
    for y, title in [
        (157, "Input ID"),
        (205, "Position"),
        (236, "Write slot"),
        (304, "LM head"),
    ]:
        f.text(27, y, title, 19, bold=True)
    f.mid(556, 292, "Query offsets  [0, 1, 4]", 17, SLATE, False, True)
    f.mid(556, 317, "KV offsets     [0, 3, 6]", 17, SLATE, False, True)
    f.export()


def graphs():
    f = Figure("22-replay", "Replay reduces launches while preserving GPU work", 343)
    for i, title in enumerate(["Eager", "Replay"]):
        x = 25 + i * 465
        f.text(x, 103, title, 22, bold=True)
        f.text(x, 156, "CPU", 18, SLATE, bold=True)
        f.text(x, 259, "GPU", 18, SLATE, bold=True)
        if i:
            f.cell(x + 64, 127, 358, "Launch captured graph", MINT, TEAL)
            f.arrow(x + 92, 171, x + 92, 214, TEAL)
        for k, kernel in enumerate(["Q", "K", "V", "…"]):
            u = x + 64 + 91 * k
            if not i:
                f.cell(u, 127, 83, "launch", ICE, BLUE, 44, 17)
                f.arrow(u + 41, 171, u + 41, 228, BLUE)
            f.cell(u, 230, 83, kernel, INK, PAPER, 44)
        if i:
            f.bracket(x + 64, x + 420, 217, "recorded sequence", TEAL)
    f.line(470, 82, 470, 288, RULE, 1)
    f.text(
        27,
        318,
        "Capture records the operations once. "
        "The spacing here does not measure kernel time.",
        18,
        SLATE,
    )
    f.export()

    f = Figure("23-static", "A stable buffer can point to new slots", 369)
    f.text(28, 107, "Step", 18, SLATE, bold=True)
    f.mid(303, 107, "Write indices at 0xF000", 19, INK)
    f.mid(749, 107, "Physical slots receiving KV", 19, INK)
    for k in [0, 1]:
        y = 136 + k * 111
        f.text(32, y + 30, k + 1, 21, bold=True)
        for j, n in enumerate([128, 37, 256, 91]):
            x = 145 + j * 80
            f.cell(x, y, 77, n + k, PEACH if j == 0 else ICE, RUST if j == 0 else BLUE)
            if not k:
                f.arrow(x + 39, y + 45, x + 39, y + 109, BLUE, True)
        f.arrow(475, y + 22, 581, y + 22, TEAL)
        f.mid(529, y + 10, "replay", 16, TEAL)
        for j, n in enumerate([37, 91, 128, 256]):
            x = 600 + j * 85
            f.cell(
                x, y, 73, n + k, PEACH if n == 128 else MINT, RUST if n == 128 else TEAL
            )
            if j < 3:
                f.mid(x + 79, y + 27, "⋯", 15, SLATE)
    f.rect(221, 202, 185, 23, PAPER)
    f.mid(313, 219, "copy_ replaces IDs", 16, BLUE)
    f.text(
        28,
        342,
        "The first integer stays at 0xF000. "
        "Its value moves the write from slot 128 to 129.",
        18,
        SLATE,
    )
    f.export()

    f = Figure("24-write", "One indexed write per tensor and layer", 294)
    f.label(26, 118, "Per request", "Two separate updates")
    for j, t in enumerate(["A", "B"]):
        x = 286 + j * 148
        f.cell(x, 95, 64, t, ICE, BLUE)
        f.arrow(x + 64, 117, x + 90, 117)
        f.cell(x + 91, 95, 46, str(5 + j), MINT, TEAL)
    f.line(25, 176, 932, 176, RULE, 1)
    f.label(26, 223, "Batched", "One index vector")
    f.cell(286, 200, 122, "[A, B]", ICE, BLUE)
    f.arrow(408, 222, 450, 222)
    f.cell(451, 200, 121, "[5, 6]", MINT, TEAL)
    f.label(
        632, 118, "A writes 5, then B writes 6", "Each request advances its length."
    )
    f.label(632, 223, "index_copy_", "Commit lengths after all layers.", TEAL)
    f.export()

    f = Figure("26-members", "Request identity changes while the graph is reused", 291)
    for i, (tasks, slots) in enumerate(
        [("A + B", "5, 6"), ("A + C", "7, 12"), ("C + D", "13, 16"), ("D", "17")]
    ):
        x = 198 + i * 187
        f.mid(x + 86, 100, f"Call {i + 1}", 17, SLATE)
        f.cell(x, 117, 174, tasks, ICE, BLUE)
        f.mid(x + 86, 193, slots, 19, TEAL)
        f.arrow(x + 86, 204, x + 86, 226)
    for y, t in [(144, "Requests"), (193, "Slot IDs"), (255, "Graph runner")]:
        f.text(28, y, t, 19, bold=True)
    f.cell(198, 227, 548, "Same captured batch of 2", MINT, TEAL)
    f.cell(759, 227, 174, "Batch of 1", PEACH, RUST)
    f.export()


def modules():
    """Group responsibilities by module, independent of request execution order."""
    spec = json.loads((OUT / "archify/00-modules.json").read_text())
    names = {node["id"]: node["label"] for node in spec["components"]}
    f = Figure("00-modules", spec["meta"]["title"], 546)
    f.rect(24, 82, 912, 66, INK, radius=6)
    f.text(45, 123, names["engine"], 25, PAPER, bold=True)
    f.text(
        914, 122, "Configuration   /   tokenizer   /   shared model", 20, PAPER, "end"
    )
    # Plain branches denote composition. There is no sequencing between columns.
    f.line(174, 174, 786, 174, SLATE)
    f.line(480, 148, 480, 174, SLATE)
    groups = [
        (
            "scheduler",
            "Which requests fit?",
            ICE,
            BLUE,
            [
                ("Request", "Prompt cursor and output IDs"),
                ("Waiting and running", "Queue and active requests"),
                ("ScheduleBatch", "Work selected for one step"),
            ],
        ),
        (
            "runner",
            "How does a batch run?",
            MINT,
            TEAL,
            [
                ("ForwardBatch", "Inputs for one model call"),
                ("Qwen3 and attention", "Weights and backend choice"),
                ("Sampling", "Logits to output IDs"),
            ],
        ),
        (
            "manager",
            "Who owns each slot?",
            PEACH,
            RUST,
            [
                ("KVCacheAllocator", "Free physical slots"),
                ("ReqToTokenPool", "Request positions to slots"),
                ("TokenToKVPool", "Per-layer keys and values"),
            ],
        ),
    ]
    for i, (key, question, tint, ink, rows) in enumerate(groups):
        x = 24 + 306 * i
        mid = x + 150
        f.line(mid, 174, mid, 196, SLATE)
        f.rect(x, 196, 300, 260, PAPER, RULE, 6)
        f.rect(x, 196, 300, 75, tint, radius=5)
        f.mid(mid, 225, names[key], 21, ink)
        f.mid(mid, 252, question, 18, INK, False)
        for j, (label, text) in enumerate(rows):
            y = 296 + j * 60
            f.text(x + 18, y, label, 18, INK, bold=True)
            f.text(x + 18, y + 22, text, 17, SLATE)
    f.text(27, 500, "Optional", 19, SLATE, bold=True)
    f.label(348, 494, names["graph"], "Decode replay on CUDA", TEAL)
    f.label(654, 494, "RadixCache", "Reusable prompt prefixes", RUST)
    f.export()


def draw():
    modules()
    for name in ["01-engine", "19-ownership", "28-lifecycle"]:
        sequence(name)
    workflows()
    model()
    caching()
    scheduling()
    storage()
    chunking()
    graphs()


if __name__ == "__main__":
    draw()

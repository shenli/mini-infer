"""Print illustrations for GitHub and the book. Dimensions are SVG user units."""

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


def model():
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


if __name__ == "__main__":
    model()
    caching()
    storage()

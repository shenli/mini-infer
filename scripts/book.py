"""Check local documentation, assemble the volume and optionally print it."""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from functools import partial
from html import escape
from pathlib import Path

ROOT = Path.cwd()
DOCS = ROOT / "docs"
BOOK = DOCS / "tutorial"
OUT = ROOT / "build"
TITLE = "Building a Mini LLM Inference Engine"
SAMPLES = (
    BOOK / "basic-engine/07-kv-cache.md",
    BOOK / "scheduling-and-gpu/20-cuda-graphs.md",
)
SAMPLE_EXTRAS = (
    DOCS / "rewrite/evidence.md",
    ROOT / "examples/kv_reuse.py",
    ROOT / "examples/replay_slots.py",
    ROOT / "scripts/sample_evidence.py",
)
SAMPLE_BASE = "d0f6e7e1062b7ef6359393c547a81857f0b7e1be"

LINK = re.compile(r"(!?)\[([^\[\]\n]*)\]\(([^)\n]+)\)")
PAIR = re.compile(r"\[(!\[[^\]]+\]\(([^)]+\.svg)\))\]\(([^)]+\.svg)\)")


def unpack(match):
    image, original, target = match.groups()
    path = Path(original)
    assert Path(target) == path.parent / "archify" / path.name, target
    return f"{image}\n[Walkthrough]({target})"


def check():
    images = set()
    for file in [ROOT / "README.md", *DOCS.rglob("*.md")]:
        for image, label, url in LINK.findall(PAIR.sub(unpack, file.read_text())):
            if url.startswith("https://"):
                assert not image, url
                continue
            path, _, anchor = url.partition("#")
            target = (file.parent / path).resolve() if path else file
            assert target.exists() and target.is_relative_to(ROOT), (file, url)
            if anchor:
                headings = re.findall(r"^#+ (.*)$", target.read_text(), re.M)
                assert anchor in {
                    re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                    for h in headings
                }, (file, anchor)
            if image:
                assert label and target.suffix == ".svg"
                images.add(target)
    figures = DOCS / "diagrams"
    names = {p.stem for p in figures.glob("*.svg")}
    for ext in ("json", "svg"):
        assert names == {p.stem for p in (figures / "archify").glob("*." + ext)}
    for svg in figures.glob("*.svg"):
        assert svg in images, f"Unreferenced {svg}"
        assert ET.parse(svg).find("{http://www.w3.org/2000/svg}title") is not None
        companion = figures / "archify" / svg.name
        spec = json.loads(companion.with_suffix(".json").read_text())
        assert ET.parse(companion).find("{*}title").text == spec["meta"]["title"]
    samples = set((figures / "samples").glob("*.svg"))
    assert samples and samples <= images
    for svg in samples:
        assert ET.parse(svg).find("{*}title") is not None
    print(
        f"Links, {len(names)} figures with Archify exports "
        f"and {len(samples)} sample figures checked"
    )


def assemble(samples=False):
    chapters = sorted(BOOK.glob("[0-9][0-9]-*.md"))
    assert [int(p.name[:2]) for p in chapters] == list(range(12))
    parts = []
    sources = SAMPLES if samples else [*chapters, BOOK / "glossary.md"]
    for file in sources:
        text = file.read_text().split("\n[Contents]")[0].strip()
        move = partial(relocate, parent=file.parent, samples=samples)
        parts.append(LINK.sub(move, PAIR.sub(r"\1", text)))
    OUT.mkdir(exist_ok=True)
    manuscript = OUT / ("mini-infer-samples.md" if samples else "mini-infer.md")
    manuscript.write_text("\n\n".join(parts) + "\n")
    return manuscript


def relocate(match, *, parent, samples):
    image, label, url = match.groups()
    if url.startswith("https://"):
        return match[0]
    target = (parent / url).resolve()
    link = f"{image}[{label}]({os.path.relpath(target, OUT)})"
    if image and not samples:
        trace = target.parent / "archify" / target.name
        return f"[{link}]({os.path.relpath(trace, OUT)})"
    return link


def embed_walkthrough(match):
    path = DOCS / "diagrams" / "archify" / match[1]
    title = escape(ET.parse(path).find("{*}title").text)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"<p>{match[2]}</p>{match[3]}"
        f'<details class="trace"><summary>{title}</summary>'
        f'<img alt="{title}" src="data:image/svg+xml;base64,{encoded}"></details>'
    )


def embed_samples(text):
    # Resolve links to the unpublished experiments inside the portable edition.
    # Other supplemental links go to the audited commit, even if main moves.
    extras = []
    for i, path in enumerate(SAMPLE_EXTRAS):
        if i == 0:
            source = LINK.sub(
                partial(relocate, parent=path.parent, samples=True), path.read_text()
            )
            content = subprocess.check_output(
                ["pandoc", "-f", "gfm", "-t", "html5", "--wrap=none"],
                input=source,
                text=True,
            )
        else:
            content = (
                f"<h2>{path.name}</h2><pre><code>"
                f"{escape(path.read_text())}</code></pre>"
            )
        extras.append(f'<section id="extra-{i}">{content}</section>')
    text = text.replace("<body>", '<body class="samples">')
    text = text.replace(
        "</nav>",
        '<p><a href="#extra-0">Measurement notes</a> · '
        '<a href="#extra-1">KV lab</a> · <a href="#extra-2">Replay lab</a> · '
        '<a href="#extra-3">Recompute the tables</a></p></nav>',
    )
    text = text.replace("</body>", "".join(extras) + "</body>")
    for i, path in enumerate(SAMPLE_EXTRAS):
        text = text.replace(
            f'href="{os.path.relpath(path, OUT)}"', f'href="#extra-{i}"'
        )
    headings = re.findall(r'<h1 id="([^"]+)">', text)
    for path, anchor in zip(SAMPLES, headings[:2], strict=True):
        text = text.replace(f'href="{os.path.relpath(path, OUT)}"', f'href="#{anchor}"')
    return text.replace("<details>", "<details open>").replace(
        'href="../', f'href="https://github.com/shenli/mini-infer/blob/{SAMPLE_BASE}/'
    )


def render(manuscript, samples=False):
    # Local manuscript paths work in the repo. The portable HTML embeds images
    # and uses GitHub for supplementary source references.
    html = manuscript.with_suffix(".html")
    title = "Build an LLM Inference Engine from Scratch" if samples else TITLE
    subtitle = (
        "Reader review · 07 KV Cache and 20 CUDA Graphs"
        if samples
        else "From First Token to CUDA Graphs"
    )
    subprocess.run(
        [
            "pandoc",
            manuscript.name,
            "-f",
            "gfm",
            "-t",
            "html5",
            "--standalone",
            "--toc",
            "--toc-depth=1",
            "--embed-resources",
            "--syntax-highlighting=pygments"
            if samples
            else "--syntax-highlighting=none",
            "--metadata",
            f"title={title}",
            "--metadata",
            "lang=en",
            "--metadata",
            f"subtitle={subtitle}",
            "--css=../scripts/book.css",
            "-o",
            html.name,
        ],
        cwd=OUT,
        check=True,
    )
    # Keep the compact illustration on paper. Offer the full vector trace
    # below its caption on screen, even when the book is opened offline.
    text, count = re.subn(
        r'<p><a\s+href="../docs/diagrams/archify/([\w-]+\.svg)">'
        r"(<img\b[^>]+>)</a></p>(\s*<p><em>.*?</em></p>)",
        embed_walkthrough,
        html.read_text(),
        flags=re.S,
    )
    if samples:
        text = embed_samples(text)
    else:
        assert count == len(PAIR.findall(manuscript.read_text())), count
    text = text.replace(
        'href="../', 'href="https://github.com/shenli/mini-infer/blob/HEAD/'
    )
    assert '<img src="../' not in text
    for ref in re.findall(r'href="#([^"]+)"', text):
        assert f'id="{ref}"' in text, ref
    html.write_text(text)
    return html


def print_pdf(html):
    browser = (
        os.environ.get("CHROME")
        or shutil.which("chromium")
        or shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    pdf = html.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}",
                html.as_uri(),
            ],
            check=True,
        )
    assert pdf.read_bytes().startswith(b"%PDF")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", action="store_true", help="Build only the two review chapters"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        manuscript = assemble(args.samples)
        if not args.markdown:
            html = render(manuscript, args.samples)
            if args.pdf:
                print_pdf(html)

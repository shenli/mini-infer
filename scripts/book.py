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
from html import escape
from pathlib import Path

ROOT = Path.cwd()
DOCS = ROOT / "docs"
BOOK = DOCS / "tutorial"
OUT = ROOT / "build"
TITLE = "Building a Mini LLM Inference Engine"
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
    print(f"Local links, {len(names)} figures and their Archify exports checked")


def assemble():
    chapters = sorted(BOOK.glob("[0-9][0-9]-*.md"))
    assert [int(p.name[:2]) for p in chapters] == list(range(12))
    parts = []
    for file in [*chapters, BOOK / "glossary.md"]:
        text = file.read_text().split("\n[Contents]")[0].strip()
        parts.append(LINK.sub(relocate, PAIR.sub(r"\1", text)))
    OUT.mkdir(exist_ok=True)
    manuscript = OUT / "mini-infer.md"
    manuscript.write_text("\n\n".join(parts) + "\n")
    return manuscript


def relocate(match):
    image, label, url = match.groups()
    if url.startswith("https://"):
        return match[0]
    target = (BOOK / url).resolve()
    link = f"{image}[{label}]({os.path.relpath(target, OUT)})"
    if image:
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


def render(manuscript):
    # Local manuscript paths work in the repo. The portable HTML embeds images
    # and uses GitHub for supplementary source references.
    html = manuscript.with_suffix(".html")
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
            "--syntax-highlighting=none",
            "--metadata",
            f"title={TITLE}",
            "--metadata",
            "lang=en",
            "--metadata",
            "subtitle=From First Token to CUDA Graphs",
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
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        manuscript = assemble()
        if not args.markdown:
            html = render(manuscript)
            if args.pdf:
                print_pdf(html)

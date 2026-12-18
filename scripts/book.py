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
COURSE = tuple(sorted(BOOK.glob("part-[0-9][0-9]-*/chapter-[0-9][0-9]-*.md")))
EXTRAS = (
    DOCS / "rewrite/evidence.md",
    ROOT / "examples/kv_reuse.py",
    ROOT / "examples/replay_slots.py",
    ROOT / "scripts/sample_evidence.py",
    DOCS / "rewrite/review.md",
)
BASE = "d0f6e7e1062b7ef6359393c547a81857f0b7e1be"

LINK = re.compile(r"(!?)\[([^\[\]\n]*)\]\(([^)\n]+)\)")
PAIR = re.compile(r"\[(!\[[^\]]+\]\(([^)]+\.svg)\))\]\(([^)]+\.svg)\)")


def unpack(match):
    image, original, target = match.groups()
    path = Path(original)
    assert Path(target) == path.parent / "archify" / path.name, target
    return f"{image}\n[Walkthrough]({target})"


def slug(heading):
    return re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")


def anchors(path):
    source = path.read_text()
    headings = re.findall(r"^#+ (.*)$", source, re.M)
    aliases = re.findall(r'<a (?:id|name)="([^"]+)"', source)
    return {slug(h) for h in headings} | set(aliases)


def check_legacy():
    # Preserve published fragments even when the last local link disappears.
    inventory = json.loads((DOCS / "rewrite/legacy.json").read_text())
    for name, page in inventory["pages"].items():
        missing = {slug(h) for h in page["headings"]} - anchors(ROOT / name)
        assert not missing, (name, missing)
    for name, url in inventory["fragments"]:
        path, _, fragment = url.partition("#")
        target = ROOT / name
        if path:
            target = target.parent / path
        assert fragment in anchors(target), (name, url)


def check():
    check_legacy()
    images = set()
    for file in [ROOT / "README.md", ROOT / "AGENTS.md", *DOCS.rglob("*.md")]:
        for image, label, url in LINK.findall(PAIR.sub(unpack, file.read_text())):
            if url.startswith("https://"):
                assert not image, url
                continue
            path, _, anchor = url.partition("#")
            target = (file.parent / path).resolve() if path else file
            assert target.exists() and target.is_relative_to(ROOT), (file, url)
            if anchor:
                assert anchor in anchors(target), (file, anchor)
            if image:
                assert label and target.suffix == ".svg"
                images.add(target)
    figures = DOCS / "diagrams"
    names = {p.stem for p in figures.glob("*.svg")}
    for ext in ("json", "svg"):
        assert names == {p.stem for p in (figures / "archify").glob("*." + ext)}
    gallery = (figures / "index.md").read_text()
    for svg in figures.glob("*.svg"):
        assert f"]({svg.name})" in gallery, f"Missing gallery link for {svg}"
        assert ET.parse(svg).find("{http://www.w3.org/2000/svg}title") is not None
        companion = figures / "archify" / svg.name
        spec = json.loads(companion.with_suffix(".json").read_text())
        assert ET.parse(companion).find("{*}title").text == spec["meta"]["title"]
    samples = set((figures / "samples").glob("*.svg"))
    assert samples and samples <= images
    for svg in samples:
        assert ET.parse(svg).find("{*}title") is not None
    assert [p.name.split("-")[1] for p in COURSE] == [f"{i:02}" for i in range(25)]
    parts = sorted({p.parent.name for p in COURSE})
    assert [part.split("-")[1] for part in parts] == [f"{i:02}" for i in range(1, 7)]
    labs = [
        n for p in COURSE for n in re.findall(r"^## Lab (\d+) · ", p.read_text(), re.M)
    ]
    assert sorted(labs) == [f"{i:02}" for i in range(12)]
    index = (BOOK / "README.md").read_text()
    manifest = (figures / "course.md").read_text()
    placements = []
    for i, chapter in enumerate(COURSE):
        source = chapter.read_text()
        assert source.startswith(f"# {i:02} · "), chapter
        assert f"]({chapter.relative_to(BOOK)})" in index
        assert "<summary>" in source and "![" in source, chapter
        assert "[Contents](../README.md)" in source
        diagrams = [url for image, _, url in LINK.findall(source) if image]
        captions = re.findall(r"^\*(F\d+\.\d+(?: and F\d+\.\d+)?) ·", source, re.M)
        for url, caption in zip(diagrams, captions, strict=True):
            assert caption.startswith(f"F{i:02}."), (chapter, caption)
            path = (chapter.parent / url).resolve().relative_to(figures)
            placements.append(f"[{caption}]({path})")
        for adjacent in (i - 1, i + 1):
            if 0 <= adjacent < len(COURSE):
                link = os.path.relpath(COURSE[adjacent], chapter.parent)
                assert f"]({link})" in source, chapter
    assert placements == re.findall(r"\[F[\d. andF]+\]\([^)]+\)", manifest)
    course_images = set((figures / "course").glob("*.svg"))
    assert course_images and course_images <= images
    for svg in course_images:
        assert ET.parse(svg).find("{*}title") is not None
    print(
        f"Links, {len(COURSE)} chapters, {len(names)} figures with Archify exports "
        f"and {len(samples) + len(course_images)} new figures checked"
    )


def sources(edition):
    if edition == "legacy":
        # Both the chapter list and the text belong to the archived revision.
        entries = subprocess.check_output(
            ["git", "ls-tree", "--name-only", f"{BASE}:docs/tutorial"], text=True
        )
        chapters = [
            BOOK / name
            for name in entries.splitlines()
            if re.fullmatch(r"[0-9]{2}-.*\.md", name)
        ]
        assert [int(p.name[:2]) for p in chapters] == list(range(12))
        return [*chapters, BOOK / "glossary.md"]
    if edition == "samples":
        return COURSE[7], COURSE[20]
    return [*COURSE, BOOK / "glossary.md"]


def assemble(edition):
    parts = []
    for file in sources(edition):
        if edition == "legacy":
            text = subprocess.check_output(
                ["git", "show", f"{BASE}:{file.relative_to(ROOT)}"], text=True
            )
        else:
            text = file.read_text()
        text = text.split("\n[Contents]")[0].strip()
        move = partial(relocate, parent=file.parent, legacy=edition == "legacy")
        parts.append(LINK.sub(move, PAIR.sub(r"\1", text)))
    OUT.mkdir(exist_ok=True)
    suffix = "" if edition == "course" else "-" + edition
    manuscript = OUT / f"mini-infer{suffix}.md"
    manuscript.write_text("\n\n".join(parts) + "\n")
    return manuscript


def relocate(match, *, parent, legacy=False):
    image, label, url = match.groups()
    if url.startswith("https://"):
        return match[0]
    path, sep, fragment = url.partition("#")
    target = (parent / path).resolve()
    link = f"{image}[{label}]({os.path.relpath(target, OUT)}{sep}{fragment})"
    if image and legacy:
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


def embed_course(text, edition):
    # Resolve links to the unpublished experiments inside the portable edition.
    # Other supplemental links go to the audited commit, even if main moves.
    extras = []
    for i, path in enumerate(EXTRAS):
        if path.suffix == ".md":
            source = path.read_text()
            if path.name == "review.md":
                _, start, body = source.partition("<!-- validation:start -->")
                body, end, _ = body.partition("<!-- validation:end -->")
                if not (start and end):
                    raise ValueError(f"Missing validation markers in {path}")
                source = "# Prototype validation environment\n\n" + body.strip()
            source = LINK.sub(partial(relocate, parent=path.parent), source)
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
    text = text.replace("<body>", f'<body class="illustrated {edition}">')
    text = text.replace(
        "</nav>",
        '<p><a href="#extra-0">Measurement notes</a> · '
        '<a href="#extra-1">KV lab</a> · <a href="#extra-2">Replay lab</a> · '
        '<a href="#extra-3">Recompute the tables</a> · '
        '<a href="#extra-4">Validation</a></p></nav>',
    )
    text = text.replace("</body>", "".join(extras) + "</body>")
    for i, path in enumerate(EXTRAS):
        text = text.replace(
            f'href="{os.path.relpath(path, OUT)}"', f'href="#extra-{i}"'
        )
    headings = re.findall(r'<h1 id="([^"]+)">', text)
    files = sources(edition)
    for path, anchor in zip(files, headings[: len(files)], strict=True):
        text = text.replace(f'href="{os.path.relpath(path, OUT)}"', f'href="#{anchor}"')
    # The audited base predates the new course. Leave only unbundled
    # editorial pages on HEAD. Source and result links use the fixed base.
    for directory in ("docs/tutorial/", "docs/rewrite/"):
        prefix = "https://github.com/shenli/mini-infer/blob/HEAD/"
        text = text.replace(f'href="../{directory}', f'href="{prefix}{directory}')
    text = re.sub(
        r'(<h1 id="\d\d--[^"]+">.*?</h1>)',
        r'\1<p class="back"><a href="#TOC">Contents ↑</a></p>',
        text,
        flags=re.S,
    )
    return text.replace("<details>", "<details open>").replace(
        'href="../', f'href="https://github.com/shenli/mini-infer/blob/{BASE}/'
    )


def render(manuscript, edition):
    # Local manuscript paths work in the repo. The portable HTML embeds images
    # and uses GitHub for supplementary source references.
    html = manuscript.with_suffix(".html")
    legacy = edition == "legacy"
    title = TITLE if legacy else "Build an LLM Inference Engine from Scratch"
    subtitle = (
        "Reader review · 07 KV Cache and 20 CUDA Graphs"
        if edition == "samples"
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
            if not legacy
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
    if not legacy:
        text = embed_course(text, edition)
    else:
        assert count == len(PAIR.findall(manuscript.read_text())), count
    text = text.replace(
        'href="../', f'href="https://github.com/shenli/mini-infer/blob/{BASE}/'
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--legacy",
        action="store_true",
        help="Build the first edition from Git history at d0f6e7e",
    )
    mode.add_argument(
        "--samples", action="store_true", help="Build only the two review chapters"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        edition = "legacy" if args.legacy else "samples" if args.samples else "course"
        manuscript = assemble(edition)
        if not args.markdown:
            html = render(manuscript, edition)
            if args.pdf:
                print_pdf(html)

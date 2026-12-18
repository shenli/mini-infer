"""Build the optional offline diagram viewers with Archify 2.17 and Node."""

import argparse
import base64
import json
import os
import subprocess
from html import escape
from pathlib import Path

SOURCES = Path("docs/diagrams/archify")
OUT = Path("build/archify")
CLI = (
    Path(os.environ.get("ARCHIFY_HOME", "~/.codex/skills/archify")).expanduser()
    / "bin/archify.mjs"
)


def check(receipt, *args):
    with receipt.open("w") as stream:
        subprocess.run(["node", CLI, *args, "--json"], stdout=stream, check=True)
    return json.loads(receipt.read_text())


def build(source, visual):
    spec = json.loads(source.read_text())
    kind = spec["diagram_type"]
    evidence = ["--repo-root", "."] if "repository" in spec["meta"] else []
    base = OUT / source.stem
    html = base.with_suffix(".html")
    result = check(
        base.with_suffix(".check.json"),
        "validate",
        kind,
        source,
        "--quality",
        "showcase",
        *evidence,
    )
    assert result["ok"] and len(result["checks"]) == 9
    assert result["composition"]["summary"] == {"errors": 0, "warnings": 0}
    check(
        base.with_suffix(".delivery.json"),
        "deliver",
        kind,
        source,
        html,
        "--quality",
        "showcase",
        *evidence,
    )
    print(html, flush=True)
    if visual:
        check(base.with_suffix(".browser.json"), "visual-check", html)
    title = spec["meta"]["title"]
    figure = source.parent.parent / source.with_suffix(".svg").name
    image = base64.b64encode(figure.read_bytes()).decode("ascii")
    number = source.stem.split("-")[0].upper()
    return (
        f'<a href="{html.name}" data-search="{escape(source.stem)}">'
        f"<span>{number} &nbsp; / &nbsp; {kind}</span><strong>{escape(title)}</strong>"
        f'<img src="data:image/svg+xml;base64,{image}" alt=""></a>'
    )


def gallery(files, visual):
    groups = {
        "00": "Engine architecture",
        "01": "Model and generation",
        "05": "Caching and scheduling",
        "12": "Memory and attention",
        "17": "Packing and sharing",
        "22": "GPU execution and request lifetime",
        "m2": "Benchmark experiments",
    }
    items = []
    for source in files:
        group = groups.get(source.stem[:2])
        if group:
            items.append(f"<h2>{group}</h2>")
        items.append(build(source, visual))
    template = Path(__file__).with_name("gallery.html").read_text()
    (OUT / "index.html").write_text(
        template.replace("<!-- figures -->", "\n".join(items))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual", action="store_true", help="also run Chrome checks")
    options = parser.parse_args()
    if not CLI.is_file():
        parser.error("Set ARCHIFY_HOME to the Archify installation directory")
    OUT.mkdir(parents=True, exist_ok=True)
    gallery(sorted(SOURCES.glob("*.json")), options.visual)

"""Export the editable architecture and process diagrams for GitHub and the book."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

FIGURES = Path("docs/diagrams")
SOURCE = FIGURES / "src"
MARKER = b"\n<!-- drawio-sha256: "


def destination(source):
    name = source.stem
    folder = FIGURES
    if name.startswith("f20."):
        folder /= "samples"
    elif name.startswith("f"):
        folder /= "course"
    return folder / f"{name}.svg"


def stamp(source, svg):
    # Check both files offline, without depending on a particular Draw.io version.
    digest = hashlib.sha256(source.read_bytes() + b"\0" + svg).hexdigest()
    return svg + MARKER + digest.encode() + b" -->\n"


def current(source, output):
    if not output.exists():
        return False
    data = output.read_bytes()
    body, marker, _ = data.rpartition(MARKER)
    return marker and stamp(source, body) == data


def render(source, exported):
    drawing = ET.parse(source).find("diagram")
    title = escape(drawing.attrib["name"])
    data = exported.read_text().strip()
    root = ET.fromstring(data)
    if root.find(".//{*}text") is None or root.find(".//{*}foreignObject") is not None:
        raise SystemExit(f"{source}: use plain SVG text for portable labels")
    # Insert an accessible title while preserving the renderer's namespaces and styles.
    start = data.index(">", data.index("<svg ")) + 1
    body = data[:start] + f"<title>{title}</title>" + data[start:]
    return stamp(source, body.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="verify saved exports offline"
    )
    mode.add_argument("--force", action="store_true", help="render every drawing")
    args = parser.parse_args()
    sources = sorted(SOURCE.glob("*.drawio"))
    outputs = {destination(source) for source in sources}
    for folder in (FIGURES, FIGURES / "course", FIGURES / "samples"):
        for svg in folder.glob("*.svg"):
            if svg not in outputs and MARKER in svg.read_bytes():
                raise SystemExit(f"Missing editable source for {svg}")
    stale = [s for s in sources if args.force or not current(s, destination(s))]
    if not stale:
        print(f"Checked {len(sources)} Draw.io figures")
        return
    if args.check:
        raise SystemExit(
            f"Stale drawings: {', '.join(s.name for s in stale)}. Run make figures"
        )
    if not shutil.which("drawio"):
        raise SystemExit(
            "Install Draw.io Desktop and put drawio on PATH to export changed diagrams."
        )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        subprocess.run(
            [
                "drawio",
                "--export",
                "--format",
                "svg",
                "--crop",
                "--border",
                "20",
                "--output",
                str(folder),
                str(SOURCE),
            ],
            check=True,
        )
        for source in stale:
            output = destination(source)
            output.write_bytes(render(source, folder / output.name))


if __name__ == "__main__":
    main()

"""Use Archify's own SVG export to make offline walkthroughs visible on GitHub.

Optional authoring tool. Run make viewers first. Requires Playwright for
Python and local Chrome. No renderer internals or browser downloads are used.
"""

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path("docs/diagrams/archify")
OUT = Path("build/archify")


def export(page, source):
    html = OUT / source.with_suffix(".html").name
    receipt = json.loads(html.with_suffix(".delivery.json").read_text())
    for path, key in [(source, "specification"), (html, "artifact")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt[key]["sha256"]
    page.goto(html.resolve().as_uri())
    page.get_by_role("button", name="Export diagram", exact=True).click()
    with page.expect_download() as pending:
        page.locator('button[data-format="svg"]').click()
    raw = pending.value.path().read_bytes()
    # Chrome leaves trailing spaces in the exported CSS keyframes.
    raw = re.sub(rb"[ \t]+(?=\r?\n)", b"", raw)
    svg = ET.fromstring(raw)
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    assert not svg.findall(".//{*}script")
    assert b"file:///" not in raw
    source.with_suffix(".svg").write_bytes(raw)
    print(source.stem, len(raw), flush=True)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(
            viewport={"width": 1600, "height": 1000},
            color_scheme="light",
            offline=True,
        )
        page.set_default_timeout(6000)
        for spec in sorted(ROOT.glob("*.json")):
            export(page, spec)
        browser.close()

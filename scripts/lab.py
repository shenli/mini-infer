"""Run one of the book's self-contained Python experiments from the root."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def run(number):
    # Lab IDs stay fixed even when the reading order changes.
    heading = f"## Lab {number:02} · "
    chapters = Path("docs/tutorial").glob("part-*/chapter-*.md")
    (lab,) = (
        text.split(heading, 1)[1].split("\n## ", 1)[0]
        for path in chapters
        if heading in (text := path.read_text())
    )
    print(f"\n{number:02} · {lab.splitlines()[0]}", flush=True)
    if number == 11:
        args = ["-m", "examples.trace_request"]
    else:
        source = re.search(r"```python\n(.*?)\n```", lab, re.S)[1]
        print(source, "\n", flush=True)
        args = ["-c", source]
    subprocess.run([sys.executable, *args], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=range(12), nargs="?")
    choice = parser.parse_args().number
    for n in range(12) if choice is None else [choice]:
        run(n)

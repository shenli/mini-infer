"""Execute self-contained Python blocks in the course, independent of Lab IDs."""

import argparse
import os
import re
import subprocess
import sys

from scripts.book import COURSE, ROOT


def examples(path):
    # Fragments of larger functions are explicitly marked in the manuscript.
    text = path.read_text()
    for block in re.finditer(r"^```python\n(.*?)^```$", text, re.M | re.S):
        if text[: block.start()].rstrip().endswith("*Source excerpt*"):
            continue
        line = text.count("\n", 0, block.start()) + 2
        yield line, block[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", type=int, choices=range(25), nargs="?")
    chapter = parser.parse_args().chapter
    count = 0
    for number, path in enumerate(COURSE):
        if chapter is not None and number != chapter:
            continue
        for line, program in examples(path):
            print(f"{path.relative_to(ROOT)}:{line}", flush=True)
            subprocess.run(
                [sys.executable, "-c", program],
                cwd=ROOT,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                check=True,
            )
            count += 1
    if count:
        print(f"Ran {count} standalone blocks.")
    else:
        print("Use the chapter’s named example or test command.")


if __name__ == "__main__":
    main()

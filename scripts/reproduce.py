"""Print a current benchmark command without changing the historical artifact."""

import argparse
import json
import shlex
from pathlib import Path


def command(path):
    if path.name in ("end-to-end.json", "write-costs.json"):
        return [
            "uv",
            "run",
            "--frozen",
            "--extra",
            "cuda",
            "python",
            "-m",
            "scripts.compare_generation"
            if path.name == "end-to-end.json"
            else "scripts.diagnose_writes",
        ]
    data = json.loads(path.read_text())
    serving = "args" in data
    if not serving and "workload" not in data:
        raise ValueError("Use scripts.diagnose_m9 for a logit diagnostic")
    args = data["args"] if serving else data["workload"]
    if args["device"] == "cpu" and "without_cache" in data:
        args["cache_types"] = ["none", "contiguous"]
    module = "benchmark_serving" if serving else "benchmark_generation"
    cmd = [
        "uv",
        "run",
        "--frozen",
        "--extra",
        "cuda",
        "python",
        "-m",
        f"benchmarks.{module}",
    ]
    if args["device"] == "cpu":
        del cmd[3:5]
    for key, value in args.items():
        if key == "json" or value is None or value is False:
            continue
        cmd.append("--" + key.replace("_", "-"))
        if value is not True:
            cmd.extend(map(str, value if isinstance(value, list) else [value]))
    cmd.extend(["--json", f"build/{path.parent.name}-{path.name}"])
    return cmd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(shlex.join(command(parser.parse_args().path)))

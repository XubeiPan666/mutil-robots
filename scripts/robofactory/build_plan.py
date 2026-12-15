"""Compile the common atomic_v2 text and training duration priors offline."""
import argparse
import json
from pathlib import Path
from statistics import median


def compile_plan(source):
    result = {}
    for path in sorted(source.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        names = rows[0]["arm_ids"]
        if len(names) > 1 and names != [f"panda-{i}" for i in range(len(names))]:
            raise ValueError(names)
        phases = [p["instructions"] for p in rows[0]["intervals"]]
        durations = []
        for row in rows:
            intervals = row["intervals"]
            if (row["task"] != path.stem or row["arm_ids"] != names
                    or [p["instructions"] for p in intervals] != phases):
                raise ValueError(f"Inconsistent training labels in {path}")
            durations.append([p["end"] - p["start"] for p in intervals])
        result[path.stem] = [dict(duration=median(d), prompts=p) for p, d in zip(phases, zip(*durations))]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(compile_plan(args.source), indent=2))

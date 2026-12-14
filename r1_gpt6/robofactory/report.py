"""Summarize a seed directory without counting interrupted attempts twice."""
import json
from pathlib import Path
import argparse

from .tasks import TASKS


def scored(root):
    results = {}
    for task in TASKS:
        files = list((root / task).glob("attempt-*/episode/metrics.json"))
        if len(files) > 1:
            raise ValueError(f"Multiple completed runs for {task}")
        if files:
            results[task] = json.loads(files[0].read_text())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    results = scored(args.root)
    for task in TASKS:
        if task not in results:
            print(task, "unscored")
            continue
        result = results[task]
        print(task, result["reason"], result["steps"], result["calls"], round(result["seconds"]))
    print("Scored", len(results), "success", sum(r["success"] for r in results.values()))
    if args.baseline:
        baseline = scored(args.baseline)
        common = results.keys() & baseline.keys()
        for task in common:
            a, b = baseline[task], results[task]
            if (a.get("wrist_camera") or not b.get("wrist_camera")
                    or a.get("resolution", "320x240") != b["resolution"]
                    or any(a[k] != b[k] for k in ("task", "seed", "limit", "model", "effort", "smoke"))):
                raise ValueError(f"Unmatched settings for {task}")
        print("Paired", len(common), "fixed wins", sum(baseline[t]["success"] for t in common),
              "wrist wins", sum(results[t]["success"] for t in common))


if __name__ == "__main__":
    main()

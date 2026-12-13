"""Summarize a seed directory without counting interrupted attempts twice."""
import json
from pathlib import Path
import sys

from .tasks import TASKS


def main():
    root = Path(sys.argv[1])
    results = []
    for task in TASKS:
        files = list((root / task).glob("attempt-*/episode/metrics.json"))
        if len(files) > 1:
            raise ValueError(f"Multiple completed runs for {task}")
        if not files:
            print(task, "unscored")
            continue
        result = json.loads(files[0].read_text())
        results.append(result)
        print(task, result["reason"], result["steps"], result["calls"], round(result["seconds"]))
    print("Scored", len(results), "success", sum(r["success"] for r in results))


if __name__ == "__main__":
    main()

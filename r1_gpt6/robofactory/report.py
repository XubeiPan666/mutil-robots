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


def report_hybrid(root, seed, episodes):
    groups = [scored(root / str(i)) for i in range(seed, seed + episodes)]
    total = wins = calls = 0
    for task in TASKS:
        rows = [group[task] for group in groups if task in group]
        success = sum(m["success"] for m in rows)
        rate = f"{success/len(rows):.1%}" if rows else "--"
        print(f"{task:24s} {len(rows):2d}/{episodes}  success={success:2d}  rate={rate:>6s}")
        total += len(rows)
        wins += success
        calls += sum(m["calls"] for m in rows)
    print(f"Total {total}/{len(TASKS)*episodes}, success={wins}, GPT calls in completed episodes={calls}")
    if total:
        print(f"Success rate on completed episodes: {wins/total:.2%}")
        rows = [m for group in groups for m in group.values()]
        if all("semantic" in m for m in rows):
            steps = sum(m["steps"] for m in rows)
            skipped = sum(m["skipped_reviews"] for m in rows)
            decisions = sum(m["decisions"] for m in rows)
            seconds = sum(m["seconds"] for m in rows)
            print(f"GPT calls/100 ticks={100*calls/steps:.2f}  calls/episode={calls/total:.2f}  "
                  f"skipped reviews={skipped}/{decisions}  minutes/episode={seconds/total/60:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--live-root", action="store_true", help="Read seed directories directly below root")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    if args.episodes:
        return report_hybrid(args.root if args.live_root else args.root / "plan_correct/live", args.seed, args.episodes)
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

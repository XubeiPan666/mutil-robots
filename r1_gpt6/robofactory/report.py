"""Summarize a seed directory without counting interrupted attempts twice."""
import json
from collections import Counter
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


def report_tools(rows):
    def total(key):
        return sum(r[key] for r in rows)

    def ratio(n, d):
        return f"{n/d:.1%}" if d else "--"

    rounds = total("decisions")
    if all("multi_candidate_rounds" in r for r in rows):
        multi = total("multi_candidate_rounds")
        touched = sum(r["multi_candidate_rounds"] > 0 for r in rows)
        print(f"Multi-candidate rounds={multi}/{rounds}  episodes={touched}/{len(rows)}  "
              f"mixed Keep/change={ratio(total('mixed_keep_change_rounds'), multi)}  "
              f"per-arm reviews={total('arm_reviews')}")
    predictions = total("r1_predictions")
    print(f"Direct rounds={total('direct_decisions')}/{rounds}  R1 batches={total('tool_calls')}/{rounds} "
          f"({ratio(total('tool_calls'), rounds)})  arm proposals={predictions}")
    print(f"Direct waypoints={total('direct_points')}  direct ticks={total('direct_ticks')}  "
          f"tool ticks={total('tool_ticks')}  calls/episode={total('calls')/len(rows):.2f}  "
          f"minutes/episode={total('seconds')/len(rows)/60:.2f}  GPT wait={total('wait_s'):.1f}s  "
          f"R1 wait={total('r1_seconds'):.1f}s")
    tokens = [(r.get("tokens") or {}).get("totalTokens") for r in rows]
    if all(x is not None for x in tokens):
        print(f"Tokens/episode={sum(tokens)/len(rows):,.0f}")
    for key in ("proposal_modes", "tool_skills", "previous_outcomes", "recovery_outcomes"):
        counts = Counter()
        for r in rows:
            counts.update(r[key])
        print(key, dict(counts))
        if key == "proposal_modes":
            for mode in ("student", "edit", "eef", "generate", "raw_r1"):
                print(f"  {mode}: {ratio(counts[mode], predictions)}")
    failures = sum(r["previous_outcomes"].get("direct:failed", 0) for r in rows)
    print("R1 requests following GPT-reported direct failure:", ratio(total("tool_after_failed_direct"), failures))
    for n in range(1, 5):
        group = [r for r in rows if TASKS[r["task"]][0] == n]
        if group:
            print(f"{n} arm(s) R1 batch rate",
                  ratio(sum(r["tool_calls"] for r in group), sum(r["decisions"] for r in group)))


def report_hybrid(root, seed, episodes, tasks=None):
    groups = [scored(root / str(i)) for i in range(seed, seed + episodes)]
    tasks = tasks or TASKS
    groups = [{k: v for k, v in group.items() if k in tasks} for group in groups]
    total = wins = calls = 0
    for task in tasks:
        rows = [group[task] for group in groups if task in group]
        success = sum(m["success"] for m in rows)
        rate = f"{success/len(rows):.1%}" if rows else "--"
        print(f"{task:24s} {len(rows):2d}/{episodes}  success={success:2d}  rate={rate:>6s}")
        total += len(rows)
        wins += success
        calls += sum(m["calls"] for m in rows)
    print(f"Total {total}/{len(tasks)*episodes}, success={wins}, GPT calls in completed episodes={calls}")
    if total:
        print(f"Success rate on completed episodes: {wins/total:.2%}")
        rows = [m for group in groups for m in group.values()]
        if all("tool_calls" in m for m in rows):
            report_tools(rows)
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
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS))
    parser.add_argument("--live-root", action="store_true", help="Read seed directories directly below root")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    if args.episodes:
        return report_hybrid(args.root if args.live_root else args.root / "plan_correct/live",
                             args.seed, args.episodes, args.tasks)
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

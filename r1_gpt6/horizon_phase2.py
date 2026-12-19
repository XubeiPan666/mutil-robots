"""Settings and paired-seed reporting for the second stack-cubes study."""
import argparse
import json
from pathlib import Path

from .capacity_batch import main as run_batch


# (planned, executed) for direct generation. For edits R1 proposes 50 points.
GENERATION = {"gen10_run10": (10, 10), "gen25_run25": (25, 25),
              "gen100_run100": (100, 100), "gen50_run10": (50, 10),
              "gen100_run10": (100, 10)}
EDITS = {"edit10_run50": 10, "edit25_run50": 25}
REFERENCE = {"gen50_run50": "generate", "edit50_run50": "correct"}


def arguments(setting):
    if setting in GENERATION:
        plan, execute = GENERATION[setting]
        return ["--stage", "generate", "--plan-length", str(plan), "--execute-length", str(execute)]
    return ["--stage", "correct", "--release-policy", "matched50", "--edit-limit", str(EDITS[setting])]


def report(root):
    reference = Path((root / "reference_path.txt").read_text().strip())
    observed = {}
    print("setting           finished    successes    success_rate   policy_errors    source")
    for name in (*GENERATION, *EDITS, *REFERENCE):
        old = name in REFERENCE
        folder, key = (reference, REFERENCE[name]) if old else (root, name)
        scores = {}
        errors = 0
        for seed in range(1002, 1022):
            result = folder / f"{seed}_{key}" / "outcome.json"
            if result.exists():
                item = json.loads(result.read_text())
                scores[seed] = item["success"]
                errors += int("policy_error" in item)
        observed[name] = scores
        k, n = sum(scores.values()), len(scores)
        rate = f"{k/n:.1%}" if n else "--"
        print(f"{name:17} {n:2}/20       {k:2}          {rate:>5}         {errors:2}           "
              + ("phase 1" if old else "phase 2"))
    for a, b in (("gen100_run100", "gen100_run10"), ("gen50_run50", "gen50_run10"),
                 ("gen10_run10", "gen100_run10"), ("edit10_run50", "edit50_run50"),
                 ("edit25_run50", "edit50_run50")):
        u, v = observed[a], observed[b]
        seeds = u.keys() & v.keys()
        print(f"{a} -> {b}: paired={len(seeds)}, gained={sum(v[s] and not u[s] for s in seeds)}, "
              f"lost={sum(u[s] and not v[s] for s in seeds)}")
    import numpy as np
    for name, limit in (*EDITS.items(), ("edit50_run50", 50)):
        base = reference if name in REFERENCE else root
        counts = []
        for result in base.glob(f"1*_{REFERENCE.get(name, name)}/outcome.json"):
            outcome = json.loads(result.read_text())
            if "metrics" not in outcome:
                continue
            for record in Path(outcome["metrics"]).parent.glob("decision_*/execution.json"):
                decision = record.parent
                n = json.loads(record.read_text())["waypoints_started"]
                chosen = np.load(decision / "selected.npy")[:n]
                original = np.load(decision / "r1.npy")[:n]
                counts.append(int(np.any(abs(chosen-original) > 1e-5, axis=1).sum()))
        if counts:
            print(f"{name}: completed-rollout chunks={len(counts)}, changed={sum(n>0 for n in counts)}, "
                  f"maximum changed points={max(counts)}, reached edit cap={counts.count(limit)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["args", "run", "report"])
    parser.add_argument("value")
    args = parser.parse_args()
    if args.operation == "args":
        print(*arguments(args.value), sep="\n")
    elif args.operation == "run":
        run_batch(Path(args.value).resolve(), (*GENERATION, *EDITS))
    else:
        report(Path(args.value).resolve())

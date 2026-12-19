"""Report environment success and same-seed comparisons from the capacity batch."""
import json
from pathlib import Path
import sys

from .capacity_batch import STAGES


def report(root):
    scores = {}
    lines = ["group       finished  successes  observed_rate  Wilson_95%   policy_errors"]
    for stage in STAGES:
        scored = {}
        errors = 0
        for seed in range(1002, 1022):
            path = root / f"{seed}_{stage}" / "outcome.json"
            if path.exists():
                outcome = json.loads(path.read_text())
                scored[seed] = outcome["success"]
                errors += int("policy_error" in outcome)
        scores[stage] = scored
        n = len(scored)
        k = sum(scored.values())
        rate = interval = "--"
        if n:
            p = k/n
            z = 1.96
            den = 1 + z*z/n
            centre = (p + z*z/(2*n))/den
            half = z*(p*(1-p)/n + z*z/(4*n*n))**0.5/den
            rate = f"{p:.1%}"
            interval = f"{max(0,centre-half):.0%}..{min(1,centre+half):.0%}"
        lines.append(f"{stage:11s} {n:2d}/20      {k:2d}        {rate:>5s}       {interval:<11s} {errors}")
    for a,b in (("baseline","correct"),("continue10","generate"),("initial10","generate")):
        seeds = scores[a].keys() & scores[b].keys()
        wins = sum(scores[b][s] and not scores[a][s] for s in seeds)
        losses = sum(scores[a][s] and not scores[b][s] for s in seeds)
        lines.append(f"{a} -> {b}: paired={len(seeds)}, gained={wins}, lost={losses}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))

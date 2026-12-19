"""Run a seeded, paired 5 x 20 evaluation using isolated, GPU-bound one.sh workers."""

import concurrent.futures
import json
from pathlib import Path
import queue
import random
import subprocess
import sys
import time

STAGES = ("baseline", "correct", "continue10", "generate", "initial10")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main(root, stages=STAGES):
    rng = random.Random(31917)
    tasks = queue.Queue()
    schedule = []
    for seed in range(1002, 1022):
        for stage in rng.sample(stages, len(stages)):
            schedule.append([seed, stage])
            tasks.put((seed, stage))
    write(root/"schedule.json", schedule)
    def worker(gpu):
        while not (root/"pause").exists():
            try:
                seed, stage = tasks.get_nowait()
            except queue.Empty:
                return
            cell = root/f"{seed}_{stage}"
            cell.mkdir(exist_ok=True)
            if (cell/"outcome.json").is_file():
                continue
            for attempt in range(1, 4):
                output = cell/f"episode_{attempt}"
                if output.exists():
                    if (output/"metrics.json").is_file():
                        m = json.loads((output/"metrics.json").read_text())
                        write(cell/"outcome.json",dict(success=m["task_success"],metrics=str(output/"metrics.json")))
                        break
                    continue
                with (cell/f"attempt_{attempt}.log").open("w") as log:
                    p = subprocess.run(["bash", str(root/"one.sh"),str(gpu),stage,str(seed),str(output),"4000"],
                                       stdout=log, stderr=subprocess.STDOUT)
                if p.returncode == 0 and (output/"metrics.json").is_file():
                    m = json.loads((output/"metrics.json").read_text())
                    write(cell/"outcome.json",dict(success=m["task_success"],metrics=str(output/"metrics.json")))
                    break
                err = output/"error.json"
                detail = json.loads(err.read_text()) if err.exists() else {}
                if detail.get("type") in ("InvalidPolicyDecision", "JSONDecodeError"):
                    write(cell/"outcome.json",dict(success=False, policy_error=detail))
                    break
                msg = str(detail).lower()
                if any(t in msg for t in ("usage limit","quota","rate limit","usage_limit","too many requests","429")):
                    (root/"pause").touch()
                    write(cell/"infrastructure.json",detail)
                    return
                time.sleep(20*attempt)
            else:
                write(cell/"infrastructure.json",dict(reason="Infrastructure failure; inspect attempts before resuming"))
                (root/"pause").touch()
                return
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(8)))
    with (root/"results.txt").open("w") as final_report:
        subprocess.run(["bash", str(root/"report.sh")], stdout=final_report, check=True)
    if (root/"pause").exists():
        sys.exit("Batch paused; incomplete infrastructure cases are excluded from scoring")
    print("Completed", len(list(root.glob("1*_*/outcome.json"))), "paired-design cells", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

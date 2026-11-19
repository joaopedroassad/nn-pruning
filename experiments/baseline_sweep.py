"""Run every baseline on all 27 final networks.

Run:  .venv/bin/python experiments/baseline_sweep.py

Needs nets/. Results are appended to results/baselines.csv, and finished runs are
skipped, so the sweep can be stopped and restarted at any time.
"""
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate import SWEEP_FIELDS, append_row, finished_runs, read_rows, run_key, sweep_row
from prune import METHODS, MODES, SPARSITIES, prune_net
from train_nets import CBS_NAME, EPOCHS, NETS, NETS_DIR, accuracy, load_net, net_name

SMOKE = False
SMOKE_SPARSITIES = (0.9, 0.98)
RESULTS = ROOT / "results" / ("baselines_smoke.csv" if SMOKE else "baselines.csv")


def final_net_names():
    names = [net_name(dataset, hidden, activation, seed, EPOCHS)
             for _, dataset, hidden, activation, seeds in NETS for seed in seeds]
    return names + [CBS_NAME]


def sweep_net(name, runs, done):
    """Run everything not done yet on one network and return how many runs were added."""
    net, calib = load_net(name)
    dense_acc = accuracy(net, net["config"]["dataset"], train=False)
    todo = [run for run in runs if run_key(name, run) not in done]
    for run in todo:
        pruned, info = prune_net(net, calib, run["method"], run["sparsity"], run["sequential"], run["fix"])
        append_row(RESULTS, sweep_row(name, net, run, dense_acc, pruned, info), SWEEP_FIELDS)
    return len(todo)


def print_runs_beating_dense():
    beating = [row for row in read_rows(RESULTS) if row["beats_dense"] == "True"]
    print(f"\nDone. {len(beating)} runs beat their dense accuracy:")
    for row in beating:
        print(f"  {row['net']} {row['method']} {row['sparsity']} {row['sequential']} fix={row['fix']}: "
              f"{row['test_acc']} > {row['dense_acc']}")


def main():
    names = final_net_names()[:1] if SMOKE else final_net_names()
    missing = [name for name in names if not (NETS_DIR / f"{name}.pt").exists()]
    if missing:
        sys.exit(f"Missing networks in {NETS_DIR}: {missing}")

    sparsities = SMOKE_SPARSITIES if SMOKE else SPARSITIES
    runs = [{"method": method, "sparsity": sparsity, "sequential": sequential, "fix": fix}
            for sparsity, method, (sequential, fix) in itertools.product(sparsities, METHODS, MODES)]

    done = finished_runs(RESULTS)
    total = len(names) * len(runs)
    finished = sum(run_key(name, run) in done for name in names for run in runs)
    print(f"{finished}/{total} runs already in {RESULTS.name}", flush=True)

    sweep_start = time.perf_counter()
    for name in names:
        net_start = time.perf_counter()
        finished += sweep_net(name, runs, done)
        now = time.perf_counter()
        print(f"{name}: {now - net_start:.0f}s  ({finished}/{total} runs, "
              f"{(now - sweep_start) / 60:.1f} min so far)", flush=True)

    print_runs_beating_dense()


if __name__ == "__main__":
    main()

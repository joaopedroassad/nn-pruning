"""Test accuracy of networks pruned with ConsFormer masks, compared with greedy, Wanda and magnitude.

Run:  .venv/bin/python experiments/consformer_accuracy.py

Needs nets/, nets/consformer/ and results/baselines.csv, which holds the baselines' accuracies from the
same pipeline. Prunes the validation and test networks without the fix and with the error-correcting fix.
Results are appended to results/consformer_accuracy.csv and finished runs are skipped. The summary per
group of networks goes to results/consformer_accuracy_summary.csv.
"""
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from consformer_vs_baselines import BASELINES, GROUPS, row_groups, seen_in_training
from evaluate import SWEEP_FIELDS, append_row, finished_runs, read_rows, run_key, sweep_row, write_rows
from prune import SPARSITIES, prune_net
from train_consformer import load_best_model
from train_nets import EPOCHS, NETS, accuracy, load_net, net_name

SPLITS = ("val", "test")
PIPELINES = (("none", False), ("error_correcting", True))
METHODS = ("consformer",) + BASELINES

BASELINES_CSV = ROOT / "results" / "baselines.csv"
RESULTS = ROOT / "results" / "consformer_accuracy.csv"
SUMMARY_CSV = ROOT / "results" / "consformer_accuracy_summary.csv"


def eval_net_names():
    return [net_name(dataset, hidden, activation, seed, EPOCHS)
            for split, dataset, hidden, activation, seeds in NETS if split in SPLITS for seed in seeds]


def sweep_net(name, runs, done, model):
    """Prune one network with ConsFormer for every run not done yet."""
    todo = [run for run in runs if run_key(name, run) not in done]
    if not todo:
        return
    net, calib = load_net(name)
    dense_acc = accuracy(net, net["config"]["dataset"], train=False)
    for run in todo:
        start = time.perf_counter()
        pruned, info = prune_net(net, calib, "consformer", run["sparsity"], run["sequential"], run["fix"],
                                 model=model)
        row = sweep_row(name, net, run, dense_acc, pruned, info)
        append_row(RESULTS, row, SWEEP_FIELDS)
        print(f"{name} {run['sparsity']:.0%} {run['sequential']} fix={run['fix']}: "
              f"{row['test_acc']:.2f}% ({time.perf_counter() - start:.0f}s)", flush=True)


def compare(nets):
    """Median accuracy of each method, and ConsFormer's median gain and wins against greedy and Wanda."""
    result = {"nets": len(nets), **{f"acc_{method}": statistics.median(net[method] for net in nets)
                                    for method in METHODS}}
    for method in ("greedy", "wanda"):
        gains = [net["consformer"] - net[method] for net in nets]
        result[f"gain_vs_{method}"] = statistics.median(gains)
        result[f"wins_vs_{method}"] = sum(gain > 0 for gain in gains)
    return result


def summarise(rows, baseline_rows):
    accuracies = {tuple(row[field] for field in ("net", "method", "sparsity", "sequential", "fix")):
                  float(row["test_acc"]) for row in baseline_rows + rows}
    seen = seen_in_training()
    buckets = defaultdict(list)
    for row in rows:
        setting = (row["sparsity"], row["sequential"], row["fix"])
        net = {method: accuracies[(row["net"], method, *setting)] for method in METHODS}
        kinds = {"split": row["split"], "dataset": row["dataset"], "activation": row["activation"],
                 "width": int(row["hidden"].split("-")[0])}
        for group in row_groups(kinds, seen):
            buckets[(group, *setting)].append(net)
    pipelines = [(sequential, str(fix)) for sequential, fix in PIPELINES]
    keys = sorted(buckets, key=lambda key: (pipelines.index(key[2:]), GROUPS.index(key[0]), float(key[1])))
    return [{"group": group, "sparsity": float(sparsity), "sequential": sequential, "fix": fix,
             **compare(buckets[group, sparsity, sequential, fix])}
            for group, sparsity, sequential, fix in keys]


def print_summary(summary):
    print(f"\n{'pipeline':26} {'group':24} {'sparsity':>8} {'nets':>4} "
          + " ".join(f"{method:>10}" for method in METHODS) + f" {'vs greedy':>13} {'vs Wanda':>13}")
    for entry in summary:
        print(f"{entry['sequential'] + ' fix=' + entry['fix']:26} {entry['group']:24} {entry['sparsity']:>8.0%} "
              f"{entry['nets']:>4} " + " ".join(f"{entry[f'acc_{method}']:>10.2f}" for method in METHODS)
              + f" {entry['gain_vs_greedy']:>+7.2f} ({entry['wins_vs_greedy']:>2}) "
              f"{entry['gain_vs_wanda']:>+7.2f} ({entry['wins_vs_wanda']:>2})")


def main():
    model, name = load_best_model()
    names = eval_net_names()
    runs = [{"method": "consformer", "sparsity": sparsity, "sequential": sequential, "fix": fix}
            for sparsity in SPARSITIES for sequential, fix in PIPELINES]
    done = finished_runs(RESULTS)
    finished = sum(run_key(net, run) in done for net in names for run in runs)
    print(f"Model: {name}. {finished}/{len(names) * len(runs)} runs already in {RESULTS.name}", flush=True)
    for net in names:
        sweep_net(net, runs, done, model)

    summary = summarise(read_rows(RESULTS), read_rows(BASELINES_CSV))
    write_rows(SUMMARY_CSV, summary)
    print_summary(summary)
    print(f"\nWrote {RESULTS.name} and {SUMMARY_CSV.name} in results/")


if __name__ == "__main__":
    main()

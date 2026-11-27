"""Compare every method with the best mask on the damage left after the least-squares fix.

Run:  .venv/bin/python experiments/fix_aware_gaps.py

Toy rows of 20 inputs are solved by brute force. Full layers have no known optimum, so there
greedy and fix-aware greedy are compared on test accuracy.
"""
import csv
import itertools
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

import baselines
import scores
from exact import all_masks, brute_force
from exact_gaps import NET_NAMES, is_optimal
from prune import METHODS, SPARSITIES, prune_net, select
from train_nets import accuracy, layer_inputs, load_net

TOY_N = 20
PATCH = (4, 5)
ROWS_PER_LAYER = 20
TOY_SPARSITIES = (0.5, 0.7, 0.8, 0.9, 0.95)
TOY_METHODS = METHODS + ("best_for_S", "fix_aware_greedy")
FULL_METHODS = ("greedy", "fix_aware_greedy")
SEED = 0

TOY_CSV = ROOT / "results" / "fix_aware_gaps_rows.csv"
TABLE_CSV = ROOT / "results" / "fix_aware_gaps_table.csv"
ACCURACY_CSV = ROOT / "results" / "fix_aware_accuracy.csv"


def fixed_damage(W, M, C):
    return scores.damage(W, scores.fix(W, M, C), C)


def randint(high, generator):
    return torch.randint(high, (1,), generator=generator).item()


def patch_inputs(n_pixels, generator):
    side = round(n_pixels ** 0.5)
    top = randint(side - PATCH[0] + 1, generator)
    left = randint(side - PATCH[1] + 1, generator)
    return torch.tensor([(top + i) * side + left + j for i in range(PATCH[0]) for j in range(PATCH[1])])


def sample_rows(W, live, first_layer, generator):
    """Pick rows restricted to 20 live inputs: a pixel patch in the first layer, random inputs elsewhere."""
    live_ids = live.nonzero().squeeze(1)
    picks = []
    while len(picks) < ROWS_PER_LAYER:
        if first_layer:
            inputs = patch_inputs(W.shape[1], generator)
        else:
            inputs = live_ids[torch.randperm(len(live_ids), generator=generator)[:TOY_N]].sort().values
        if live[inputs].all():
            picks.append((randint(W.shape[0], generator), inputs))
    return picks


def solve_toy_row(w, C, sparsity, seed):
    k = baselines.keep_count(TOY_N, sparsity)
    masks = {method: select(method, w, C, k, seed) for method in METHODS}
    masks["best_for_S"] = brute_force(w, C, k)[0][None]
    masks["fix_aware_greedy"] = baselines.fix_aware_greedy_mask(w, C, k)

    candidates = all_masks(TOY_N, k)
    S_all = fixed_damage(w.expand(len(candidates), -1), candidates, C)
    best = candidates[S_all.argmin()]
    return {"k": k,
            **{f"S_fix_{method}": fixed_damage(w, mask, C).item() for method, mask in masks.items()},
            "S_fix_optimum": S_all.min().item(),
            "shared_kept": int((masks["best_for_S"][0] & best).sum())}


def toy_rows_of_net(name, generator):
    net, calib = load_net(name)
    rows = []
    for layer, ((W, _), X) in enumerate(zip(net["layers"], layer_inputs(net, calib)[0]), start=1):
        X = X.double()
        live = X.var(0) > 0
        if live.sum() < TOY_N:
            continue
        for row, inputs in sample_rows(W, live, layer == 1, generator):
            w, C = W[row:row + 1, inputs], scores.covariance(X[:, inputs])
            for sparsity in TOY_SPARSITIES:
                rows.append({"net": name, "layer": layer, "inputs": "patch" if layer == 1 else "random",
                             "row": row, "sparsity": sparsity,
                             **solve_toy_row(w, C, sparsity, seed=len(rows)),
                             "input_ids": "-".join(map(str, inputs.tolist()))})
    return rows


def gap_stats(rows, method):
    gaps = []
    optimal = 0
    for row in rows:
        S, best = float(row[f"S_fix_{method}"]), float(row["S_fix_optimum"])
        optimal += is_optimal(S, best)
        if best > 0:
            gaps.append(S / best - 1)
    return {"rows": len(rows),
            "median_gap": statistics.median(gaps) if gaps else 0.0,
            "mean_gap": statistics.fmean(gaps) if gaps else 0.0,
            "pct_optimal": 100 * optimal / len(rows)}


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[("first" if int(row["layer"]) == 1 else "hidden", float(row["sparsity"]))].append(row)
    return [{"layers": layers, "sparsity": sparsity, "method": method, **gap_stats(group, method)}
            for (layers, sparsity), group in sorted(groups.items()) for method in TOY_METHODS]


def full_layer_runs(name):
    net, calib = load_net(name)
    dataset = net["config"]["dataset"]
    dense_acc = accuracy(net, dataset, train=False)
    runs = []
    for sparsity, method in itertools.product(SPARSITIES, FULL_METHODS):
        pruned, info = prune_net(net, calib, method, sparsity, fix=True)
        runs.append({"net": name, "sparsity": sparsity, "method": method,
                     "dense_acc": round(dense_acc, 4),
                     "test_acc": round(accuracy(pruned, dataset, train=False), 4),
                     "objective_total": sum(info["objective"]),
                     "output_error_total": sum(info["output_error"]),
                     "time_select": round(info["time_select"], 4)})
    return runs


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_gap_table(table):
    by_setting = defaultdict(dict)
    for entry in table:
        by_setting[(entry["layers"], entry["sparsity"])][entry["method"]] = entry

    print("\nToy rows: median gap to the best mask after the fix (% of rows where the method is optimal)")
    print(f"{'layers':7} {'sparsity':>8} " + " ".join(f"{method:>18}" for method in TOY_METHODS))
    for (layers, sparsity), entries in by_setting.items():
        cells = " ".join(f"{entries[method]['median_gap']:>10.1%} ({entries[method]['pct_optimal']:3.0f}%)"
                         for method in TOY_METHODS)
        print(f"{layers:7} {sparsity:>8.0%} {cells}")


def print_accuracy_table(runs):
    by_setting = defaultdict(dict)
    for run in runs:
        by_setting[(run["net"], run["sparsity"])][run["method"]] = run

    print("\nFull layers with the fix: test accuracy (total damage)")
    print(f"{'net':24} {'sparsity':>8} {'dense':>6} " + " ".join(f"{method:>22}" for method in FULL_METHODS))
    for (net, sparsity), entries in by_setting.items():
        cells = " ".join(f"{entries[method]['test_acc']:>8.2f} ({entries[method]['objective_total']:>10.4g})"
                         for method in FULL_METHODS)
        print(f"{net:24} {sparsity:>8.0%} {entries['greedy']['dense_acc']:>6.2f} {cells}")


def main():
    start = time.perf_counter()
    generator = torch.Generator().manual_seed(SEED)
    toy_rows = []
    for name in NET_NAMES:
        toy_rows += toy_rows_of_net(name, generator)
        print(f"toy rows {name}: {len(toy_rows)} so far, {time.perf_counter() - start:.0f}s", flush=True)
    write_rows(TOY_CSV, toy_rows)
    table = summarise(toy_rows)
    write_rows(TABLE_CSV, table)
    print_gap_table(table)

    runs = []
    for name in NET_NAMES:
        runs += full_layer_runs(name)
        print(f"full layers {name}: {time.perf_counter() - start:.0f}s", flush=True)
    write_rows(ACCURACY_CSV, runs)
    print_accuracy_table(runs)
    print(f"\nWrote {TOY_CSV.name}, {TABLE_CSV.name} and {ACCURACY_CSV.name} in results/")


if __name__ == "__main__":
    main()

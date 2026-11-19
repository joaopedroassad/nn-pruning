"""Measure how far each baseline is from Gurobi's optimum, row by row.

Run:  .venv/bin/python experiments/exact_gaps.py

Rows are appended to results/exact_gaps_rows.csv and finished rows are skipped. The summary
goes to results/exact_gaps_table.csv. First-layer rows need a full Gurobi licence.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import gurobipy as gp

import baselines
import scores
from evaluate import append_row, read_rows
from exact import gurobi_row
from prune import METHODS, SPARSITIES, select
from train_nets import CBS_NAME, layer_inputs, load_net

NET_NAMES = ("mnist_relu128_s0_ep20", "fashion_relu128_s0_ep20", "kmnist_relu128_s0_ep20",
             CBS_NAME, "mnist14_relu32_s0_ep20")
FIRST_LAYER = True
FIRST_LAYER_SPARSITIES = (0.8, 0.9, 0.95, 0.98)

ROWS_CSV = ROOT / "results" / "exact_gaps_rows.csv"
TABLE_CSV = ROOT / "results" / "exact_gaps_table.csv"
FIELDS = (["net", "layer", "n", "row", "sparsity", "k"] + [f"S_{method}" for method in METHODS]
          + ["S_gurobi", "bound", "gap", "status", "time_gurobi", "gurobi"])
SOLVERS = METHODS + ("gurobi",)
REL_TOL = 1e-9
GUROBI_VERSION = ".".join(map(str, gp.gurobi.version()))


def solve_layer(name, layer, W, C, sparsity, done):
    """Solve every unfinished row of one layer at one sparsity and return how many were solved."""
    n = W.shape[1]
    k = baselines.keep_count(n, sparsity)
    masks = {method: select(method, W, C, k, seed=layer - 1) for method in METHODS}
    damages = {method: scores.damage(W, W.double() * mask, C) for method, mask in masks.items()}

    todo = [row for row in range(W.shape[0]) if (name, str(layer), str(row), str(sparsity)) not in done]
    for row in todo:
        result = gurobi_row(W[row:row + 1], C, k, masks["greedy"][row])
        append_row(ROWS_CSV, {"net": name, "layer": layer, "n": n, "row": row, "sparsity": sparsity, "k": k,
                              **{f"S_{method}": damages[method][row].item() for method in METHODS},
                              "S_gurobi": result["S"], "bound": result["bound"], "gap": result["gap"],
                              "status": result["status"], "time_gurobi": round(result["time"], 4),
                              "gurobi": GUROBI_VERSION}, FIELDS)
    return len(todo)


def solve_net(name, done):
    net, calib = load_net(name)
    inputs = layer_inputs(net, calib)[0]
    for layer, ((W, _), X) in enumerate(zip(net["layers"], inputs), start=1):
        if layer == 1 and not FIRST_LAYER:
            continue
        C = scores.covariance(X)
        for sparsity in FIRST_LAYER_SPARSITIES if layer == 1 else SPARSITIES:
            solved = solve_layer(name, layer, W, C, sparsity, done)
            if solved:
                print(f"{name} layer {layer} (n={W.shape[1]}) {sparsity:.0%}: {solved} rows", flush=True)


def is_optimal(S, best):
    return S <= best * (1 + REL_TOL)


def method_stats(rows, method):
    gaps = []
    optimal = 0
    zero_excluded = 0
    for row in rows:
        S, best = float(row[f"S_{method}"]), float(row["S_gurobi"])
        optimal += is_optimal(S, best)
        if best > 0:
            gaps.append(S / best - 1)
        elif S > 0:
            zero_excluded += 1

    return {"rows": len(rows),
            "median_gap": statistics.median(gaps) if gaps else 0.0,
            "mean_gap": statistics.fmean(gaps) if gaps else 0.0,
            "pct_optimal": 100 * optimal / len(rows),
            "pct_gurobi_proved": 100 * sum(row["status"] == "optimal" for row in rows) / len(rows),
            "median_gurobi_time": statistics.median(float(row["time_gurobi"]) for row in rows),
            "zero_optimum_excluded": zero_excluded}


def summarise():
    groups = defaultdict(list)
    for row in read_rows(ROWS_CSV):
        groups[(row["net"], int(row["layer"]), float(row["sparsity"]))].append(row)

    table = [{"net": net, "layer": layer, "sparsity": sparsity, "method": method, **method_stats(rows, method)}
             for (net, layer, sparsity), rows in sorted(groups.items()) for method in SOLVERS]
    with open(TABLE_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def print_table(table):
    by_setting = defaultdict(dict)
    for entry in table:
        by_setting[(entry["net"], entry["layer"], entry["sparsity"])][entry["method"]] = entry

    print("\nMedian gap to Gurobi's best (% of rows where the method is optimal)")
    print(f"{'net':24} {'layer':>5} {'sparsity':>8} " + " ".join(f"{method:>16}" for method in METHODS)
          + f" {'proved':>7} {'t_med':>6}")
    for (net, layer, sparsity), entries in by_setting.items():
        cells = " ".join(f"{entries[method]['median_gap']:>8.1%} ({entries[method]['pct_optimal']:3.0f}%)"
                         for method in METHODS)
        gurobi = entries["gurobi"]
        print(f"{net:24} {layer:>5} {sparsity:>8.0%} {cells} "
              f"{gurobi['pct_gurobi_proved']:>6.0f}% {gurobi['median_gurobi_time']:>5.2f}s")


def main():
    done = {(row["net"], row["layer"], row["row"], row["sparsity"]) for row in read_rows(ROWS_CSV)}
    for name in NET_NAMES:
        solve_net(name, done)
    print_table(summarise())
    print(f"\nWrote {ROWS_CSV.name} and {TABLE_CSV.name} in results/")


if __name__ == "__main__":
    main()

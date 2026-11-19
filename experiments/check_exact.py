"""Sanity checks for the exact solver. Run experiments/exact_gaps.py first.

Run:  .venv/bin/python experiments/check_exact.py
"""
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import baselines
import scores
from evaluate import read_rows
from exact import brute_force, gurobi_row, sample_toy_rows
from exact_gaps import REL_TOL, ROWS_CSV, TABLE_CSV, is_optimal
from prune import METHODS
from train_nets import CBS_NAME, layer_inputs, load_net

TOY_NETS = ("mnist_relu128_s0_ep20", CBS_NAME)
N_TOY, TOY_N, TOY_K = 200, 12, 6
EXACT_K_SPARSITIES = (0.5, 0.9, 0.98)
EXACT_K_MAX_INPUTS = 128
EXACT_K_ROWS = 5


def verdict(ok):
    return "PASS" if ok else "FAIL"


def load_layers():
    layers = []
    for name in TOY_NETS:
        net, calib = load_net(name)
        inputs = layer_inputs(net, calib)[0]
        layers += [(W, X.double()) for (W, _), X in zip(net["layers"], inputs)]
    return layers


def check_matches_brute_force(layers):
    print(f"1. Gurobi matches brute force on {N_TOY} toy rows (n = {TOY_N}, k = {TOY_K})")
    worst = 0.0
    for w, C in sample_toy_rows(layers, N_TOY, TOY_N):
        best = brute_force(w, C, TOY_K)[1]
        worst = max(worst, abs(gurobi_row(w, C, TOY_K)["S"] - best) / max(best, 1e-300))
    ok = worst <= REL_TOL
    print(f"   worst relative difference {worst:.2e}  {verdict(ok)}")
    return ok


def check_exact_k(layers):
    print("2. every Gurobi mask keeps exactly k weights")
    ok = True
    for w, C in sample_toy_rows(layers, 20, TOY_N, seed=1):
        ok &= int(gurobi_row(w, C, TOY_K)["mask"].sum()) == TOY_K

    for W, X in layers:
        if W.shape[1] > EXACT_K_MAX_INPUTS:
            continue
        C = scores.covariance(X)
        for sparsity in EXACT_K_SPARSITIES:
            k = baselines.keep_count(W.shape[1], sparsity)
            for row in range(min(EXACT_K_ROWS, W.shape[0])):
                ok &= int(gurobi_row(W[row:row + 1], C, k)["mask"].sum()) == k
    print(f"   {verdict(ok)}")
    return ok


def check_never_worse(rows):
    print(f"3. on all {len(rows)} real rows, Gurobi's damage <= every baseline's damage")
    worse = [row for row in rows for method in METHODS
             if not is_optimal(float(row["S_gurobi"]), float(row[f"S_{method}"]))]
    for row in worse[:5]:
        print(f"   FAIL {row['net']} layer {row['layer']} row {row['row']} sparsity {row['sparsity']}")
    print(f"   {verdict(not worse)}")
    return not worse


def check_magnitude_gap_grows(table):
    print("4. magnitude's median gap grows with sparsity, per layer")
    series = defaultdict(list)
    for entry in table:
        if entry["method"] == "magnitude":
            series[(entry["net"], entry["layer"])].append((float(entry["sparsity"]), float(entry["median_gap"])))

    ok = True
    for (net, layer), points in series.items():
        gaps = [gap for _, gap in sorted(points)]
        grows = all(after >= before for before, after in zip(gaps, gaps[1:]))
        ok &= grows
        trend = " -> ".join(f"{gap:.1%}" for gap in gaps)
        print(f"   {net} layer {layer}: {trend}" + ("" if grows else "  (not monotone)"))
    print(f"   {verdict(ok)}")
    return ok


def main():
    if not ROWS_CSV.exists() or not TABLE_CSV.exists():
        sys.exit("Run experiments/exact_gaps.py first.")

    layers = load_layers()
    results = [check_matches_brute_force(layers),
               check_exact_k(layers),
               check_never_worse(read_rows(ROWS_CSV)),
               check_magnitude_gap_grows(read_rows(TABLE_CSV))]
    print(f"\nExact solver check: {verdict(all(results))}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

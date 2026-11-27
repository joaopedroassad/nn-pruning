"""Sanity checks for fix-aware greedy. Run experiments/fix_aware_gaps.py first.

Run:  .venv/bin/python experiments/check_fix_aware.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

import baselines
import scores
from evaluate import read_rows
from exact import sample_toy_rows
from exact_gaps import REL_TOL
from fix_aware_gaps import TOY_CSV, TOY_METHODS
from train_nets import CBS_NAME, layer_inputs, load_net

TOY_NETS = ("mnist_relu128_s0_ep20", CBS_NAME)
N_TOY, TOY_N = 50, 12
EXACT_K_SPARSITIES = (0.5, 0.9, 0.98)
EXACT_K_ROWS = 8


def verdict(ok):
    return "PASS" if ok else "FAIL"


def load_layers():
    layers = []
    for name in TOY_NETS:
        net, calib = load_net(name)
        layers += [(W, X.double()) for (W, _), X in zip(net["layers"], layer_inputs(net, calib)[0])]
    return layers


def refit_objective(w, M, C):
    """The quantity the fix minimises: damage plus the damping penalty on the kept weights."""
    delta = scores.DAMPING * C.diagonal().mean()
    v = scores.fix(w, M, C)
    return (scores.damage(w, v, C) + delta * ((v - w.double()) * M).pow(2).sum(1)).item()


def slow_fix_aware_greedy(w, C, k):
    """Try every candidate with a full refit at each step."""
    M = torch.ones(w.shape, dtype=torch.bool)
    for _ in range(w.shape[1] - k):
        costs = {}
        for q in M[0].nonzero().squeeze(1).tolist():
            candidate = M.clone()
            candidate[0, q] = False
            costs[q] = refit_objective(w, candidate, C)
        M[0, min(costs, key=costs.get)] = False
    return M


def check_matches_slow_version(layers):
    print(f"1. fast fix-aware greedy matches a slow version on {N_TOY} toy rows (n = {TOY_N}, every k)")
    matches = total = 0
    for w, C in sample_toy_rows(layers, N_TOY, TOY_N, seed=2):
        for k in range(1, TOY_N):
            matches += torch.equal(baselines.fix_aware_greedy_mask(w, C, k), slow_fix_aware_greedy(w, C, k))
            total += 1
    ok = matches == total
    print(f"   same mask on {matches}/{total}: {verdict(ok)}")
    return ok


def check_none_below_optimum():
    rows = read_rows(TOY_CSV)
    print(f"2. no method scores below the brute-force optimum after the fix ({len(rows)} toy rows)")
    below = sum(float(row[f"S_fix_{method}"]) < float(row["S_fix_optimum"]) * (1 - REL_TOL)
                for row in rows for method in TOY_METHODS)
    ok = bool(rows) and below == 0
    print(f"   method results below the optimum: {below}: {verdict(ok)}")
    return ok


def check_exact_k(layers):
    print(f"3. fix-aware greedy keeps exactly k weights per row ({EXACT_K_ROWS} rows per layer)")
    ok = True
    for W, X in layers:
        C = scores.covariance(X)
        for sparsity in EXACT_K_SPARSITIES:
            k = baselines.keep_count(W.shape[1], sparsity)
            ok &= bool((baselines.fix_aware_greedy_mask(W[:EXACT_K_ROWS], C, k).sum(1) == k).all())
    print(f"   {verdict(ok)}")
    return ok


def main():
    layers = load_layers()
    results = [check_matches_slow_version(layers), check_none_below_optimum(), check_exact_k(layers)]
    print(f"\nFix-aware greedy check: {verdict(all(results))}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

"""Sanity checks for the scores, baselines and pruning pipeline.

Run:  .venv/bin/python experiments/check_baselines.py
"""
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import baselines
import scores
from exact import brute_force, sample_toy_rows
from prune import METHODS, MODES, SPARSITIES, prune_net, select
from train_nets import CBS_NAME, accuracy, layer_inputs, load_net

NET_NAMES = ("mnist_relu128_s0_ep20", CBS_NAME)
WANDA_SPARSITIES = (0.9, 0.95, 0.98)
N_TOY, TOY_N, TOY_K = 200, 12, 6
GREEDY_MIN_OPTIMAL = 0.8
CBS_PAPER_MAGNITUDE = {0.9: 90.30, 0.98: 32.25}
CBS_TOL = 0.5


def verdict(ok):
    return "PASS" if ok else "FAIL"


def load(name):
    net, calib = load_net(name)
    return net, calib, [X.double() for X in layer_inputs(net, calib)[0]]


def layer_problems(net, inputs):
    for (W, _), X in zip(net["layers"], inputs):
        yield W, X, scores.covariance(X)


def test_accuracy(net):
    return accuracy(net, net["config"]["dataset"], train=False)


def check_score_identity(nets):
    print("1. S = d^T C d matches the measured mean ||X d||^2, and layer-1 objective = output error")
    worst = 0.0
    for net, calib, inputs in nets.values():
        for i, (W, X, C) in enumerate(layer_problems(net, inputs)):
            M = baselines.random_mask(W, baselines.keep_count(W.shape[1], 0.9), seed=i)
            S = scores.damage(W, W.double() * M, C)
            measured = (X @ (W.double() * ~M).T).pow(2).mean(0)
            worst = max(worst, ((S - measured).abs() / measured.clamp(min=1e-300)).max().item())

        _, info = prune_net(net, calib, "greedy", 0.9, "none", fix=True)
        objective, output_error = info["objective"][0], info["output_error"][0]
        worst = max(worst, abs(objective - output_error) / output_error)

    ok = worst < 1e-10
    print(f"   worst relative error {worst:.2e}  {verdict(ok)}")
    return ok


def check_exact_k(nets):
    print("2. every mask keeps exactly k weights per row")
    ok = True
    for net, _, inputs in nets.values():
        for W, _, C in layer_problems(net, inputs):
            for method, sparsity in itertools.product(METHODS, (0.0,) + SPARSITIES):
                k = baselines.keep_count(W.shape[1], sparsity)
                ok &= bool((select(method, W, C, k, seed=0).sum(1) == k).all())
    print(f"   {verdict(ok)}")
    return ok


def check_zero_sparsity(nets):
    print("3. at 0% sparsity every method and mode reproduces the dense accuracy")
    ok = True
    for name, (net, calib, _) in nets.items():
        dense_acc = test_accuracy(net)
        for method, (sequential, fix) in itertools.product(METHODS, MODES):
            pruned, _ = prune_net(net, calib, method, 0.0, sequential, fix)
            acc = test_accuracy(pruned)
            if acc != dense_acc:
                print(f"   FAIL {name} {method} {sequential} fix={fix}: {acc:.2f} vs {dense_acc:.2f}")
                ok = False
    print(f"   {verdict(ok)}")
    return ok


def check_fix_never_increases(nets):
    print("4. the fix never increases S")
    worst = -float("inf")
    for net, _, inputs in nets.values():
        for W, _, C in layer_problems(net, inputs):
            for method, sparsity in itertools.product(METHODS, SPARSITIES):
                M = select(method, W, C, baselines.keep_count(W.shape[1], sparsity), seed=0)
                before = scores.damage(W, W.double() * M, C)
                after = scores.damage(W, scores.fix(W, M, C), C)
                worst = max(worst, ((after - before) / before.clamp(min=1e-300)).max().item())
    ok = worst <= 1e-9
    print(f"   largest relative increase {worst:.2e} (negative = always decreased)  {verdict(ok)}")
    return ok


def wanda_win_rate(W, C, sparsity):
    k = baselines.keep_count(W.shape[1], sparsity)
    S_wanda = scores.damage(W, W.double() * baselines.wanda_mask(W, C, k), C)
    S_magnitude = scores.damage(W, W.double() * baselines.magnitude_mask(W, k), C)
    return (S_wanda <= S_magnitude).double().mean().item()


def check_wanda_vs_magnitude(nets):
    print("5. Wanda's S <= magnitude's S on most rows at high sparsity")
    ok = True
    for name, (net, _, inputs) in nets.items():
        for layer, (W, _, C) in enumerate(layer_problems(net, inputs), start=1):
            rates = [wanda_win_rate(W, C, sparsity) for sparsity in WANDA_SPARSITIES]
            ok &= all(rate > 0.5 for rate in rates)
            summary = ", ".join(f"{sparsity:.0%}: {rate:.0%}" for sparsity, rate in zip(WANDA_SPARSITIES, rates))
            print(f"   {name} layer {layer}: {summary}")
    print(f"   {verdict(ok)}")
    return ok


def check_toy_rows(nets):
    print(f"6. brute force on {N_TOY} toy rows (n = {TOY_N}, k = {TOY_K}, all 924 masks)")
    layers = [(W, X) for net, _, inputs in nets.values() for W, X, _ in layer_problems(net, inputs)]
    ok = True
    optimal = {method: 0 for method in METHODS}
    gaps = {method: [] for method in METHODS}
    for w, C in sample_toy_rows(layers, N_TOY, TOY_N):
        best = brute_force(w, C, TOY_K)[1]
        for method in METHODS:
            S = scores.damage(w, w.double() * select(method, w, C, TOY_K, seed=0), C).item()
            ok &= S >= best * (1 - 1e-9)
            optimal[method] += S <= best * (1 + 1e-9)
            gaps[method].append(S / best - 1)

    for method in METHODS:
        print(f"   {method:9}: optimal on {optimal[method] / N_TOY:4.0%} of rows, "
              f"mean gap {sum(gaps[method]) / N_TOY:7.2%}")
    greedy_rate = optimal["greedy"] / N_TOY
    if greedy_rate < GREEDY_MIN_OPTIMAL:
        print(f"   WARNING greedy optimal on only {greedy_rate:.0%} (expected >= {GREEDY_MIN_OPTIMAL:.0%})")
    print(f"   no method below the brute-force optimum: {verdict(ok)}")
    return ok


def check_cbs_anchor(nets):
    print("7. global magnitude on the CBS net reproduces the paper's magnitude numbers")
    net = nets[CBS_NAME][0]
    ok = True
    for sparsity, paper_acc in CBS_PAPER_MAGNITUDE.items():
        masks = baselines.global_magnitude_masks(net["layers"], sparsity)
        pruned = {**net, "layers": [(W * M, b) for (W, b), M in zip(net["layers"], masks)]}
        acc = test_accuracy(pruned)
        passed = abs(acc - paper_acc) <= CBS_TOL
        ok &= passed
        print(f"   {sparsity:.0%} sparsity: {acc:.2f}% (paper {paper_acc:.2f}%)  {verdict(passed)}")
    return ok


def check_beats_dense(nets):
    print("8. pruned runs that beat their dense accuracy (warning only)")
    flagged = []
    for name, (net, calib, _) in nets.items():
        dense_acc = test_accuracy(net)
        for method, sparsity, fix in itertools.product(METHODS, SPARSITIES, (False, True)):
            pruned, _ = prune_net(net, calib, method, sparsity, "none", fix)
            acc = test_accuracy(pruned)
            if acc > dense_acc:
                flagged.append(f"{name} {method} {sparsity:.0%} fix={fix}: {acc:.2f} > {dense_acc:.2f}")
    for line in flagged:
        print(f"   WARNING {line}")
    print(f"   {len(flagged)} flagged")
    return True


def main():
    nets = {name: load(name) for name in NET_NAMES}
    checks = [check_score_identity, check_exact_k, check_zero_sparsity, check_fix_never_increases,
              check_wanda_vs_magnitude, check_toy_rows, check_cbs_anchor, check_beats_dense]
    results = [check(nets) for check in checks]
    print(f"\nBaselines check: {verdict(all(results))}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

"""Layer-by-layer pruning.

Sequential modes:
    none              masks are chosen from the dense network's inputs
    simple            masks and fix use the inputs produced by the already pruned layers
    error_correcting  like simple, but the fix targets the dense network's output
"""
import time
from contextlib import contextmanager

import baselines
import scores
from consformer import improve_masks
from train_nets import ACTIVATIONS, layer_inputs

METHODS = ("random", "magnitude", "wanda", "greedy")
SPARSITIES = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)
MODES = (("none", False), ("none", True), ("simple", False), ("simple", True), ("error_correcting", True))
CONSFORMER_STEPS = 200


@contextmanager
def timed(info, key):
    start = time.perf_counter()
    yield
    info[key] += time.perf_counter() - start


def select(method, W, C, k, seed, model=None, first_layer=False):
    if method == "random":
        return baselines.random_mask(W, k, seed)
    if method == "magnitude":
        return baselines.magnitude_mask(W, k)
    if method == "wanda":
        return baselines.wanda_mask(W, C, k)
    if method == "greedy":
        return baselines.greedy_mask(W, C, k)
    if method == "fix_aware_greedy":
        return baselines.fix_aware_greedy_mask(W, C, k)
    if method == "consformer":
        return improve_masks(model, W, C, k, CONSFORMER_STEPS, first_layer, seed=seed)[0]
    raise ValueError(f"Unknown method: {method}")


def pre_activation(h, W, b):
    z = h @ W.T
    return z if b is None else z + b.double()


def prune_net(net, calib_x, method, sparsity, sequential="none", fix=False, seed=0, model=None):
    """Return the pruned network and its per-layer damage, weight counts and timings."""
    info = {"objective": [], "output_error": [], "kept": 0, "total": 0,
            "time_setup": 0.0, "time_select": 0.0, "time_fix": 0.0}
    with timed(info, "time_setup"):
        dense_inputs, _ = layer_inputs(net, calib_x)

    activation = ACTIVATIONS[net["activation"]]
    h = dense_inputs[0].double()
    layers = []

    for i, (W, b) in enumerate(net["layers"]):
        with timed(info, "time_setup"):
            X = dense_inputs[i].double()
            X_selected = X if sequential == "none" else h
            C = scores.covariance(X_selected)
            k = baselines.keep_count(W.shape[1], sparsity)

        with timed(info, "time_select"):
            M = select(method, W, C, k, seed + i, model, first_layer=i == 0)

        with timed(info, "time_fix"):
            W_new = W.double() * M
            if fix:
                C_cross = scores.covariance(X_selected, X) if sequential == "error_correcting" else None
                W_new = scores.fix(W, M, C, C_cross)

        z_dense = pre_activation(X, W.double(), b)
        z_pruned = pre_activation(h, W_new, b)
        info["objective"].append(scores.damage(W, W_new, C).sum().item())
        info["output_error"].append((z_pruned - z_dense).pow(2).mean(0).sum().item())
        info["kept"] += int(M.sum())
        info["total"] += M.numel()

        layers.append((W_new.float(), b))
        h = activation(z_pruned)

    return {**net, "layers": layers}, info

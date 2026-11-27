"""Exact solvers for a single row: brute force for toy rows, Gurobi for real ones."""
import functools
import itertools
import time

import gurobipy as gp
import torch
from gurobipy import GRB

import scores

TIME_LIMIT = 60
STATUS_NAMES = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit"}


@functools.cache
def gurobi_env():
    return gp.Env(params={"OutputFlag": 0})


@functools.cache
def all_masks(n, k):
    """Every mask keeping k of n weights, one per row."""
    kept_sets = list(itertools.combinations(range(n), k))
    masks = torch.zeros(len(kept_sets), n, dtype=torch.bool)
    for i, kept in enumerate(kept_sets):
        masks[i, list(kept)] = True
    return masks


def brute_force(w, C, k):
    """Return the best mask keeping k of the weights in w (1, n), and its damage."""
    masks = all_masks(w.shape[1], k)
    S = scores.damage(w.expand(len(masks), -1), w.double() * masks, C)
    best = S.argmin()
    return masks[best].clone(), S[best].item()


def sample_toy_rows(layers, count, n, seed=0):
    """Sample small problems: n non-constant inputs of a random row, from (W, X) pairs."""
    generator = torch.Generator().manual_seed(seed)
    layers = [(W, X) for W, X in layers if W.shape[1] >= 2 * n]

    rows = []
    for _ in range(count):
        W, X = layers[torch.randint(len(layers), (1,), generator=generator).item()]
        live = (X.pow(2).mean(0) > 0).nonzero().squeeze(1)
        inputs = live[torch.randperm(len(live), generator=generator)[:n]]
        row = torch.randint(W.shape[0], (1,), generator=generator).item()
        rows.append((W[row:row + 1, inputs], scores.covariance(X[:, inputs])))
    return rows


def gurobi_row(w, C, k, start_mask=None, time_limit=TIME_LIMIT):
    """Find the mask with the least damage, optionally warm-started from start_mask."""
    w = w.double().reshape(-1)
    n = len(w)
    A = w[:, None] * C * w[None, :]
    scale = A.sum().item()
    if scale <= 0:
        mask = start_mask.clone() if start_mask is not None else torch.arange(n) < k
        return {"mask": mask, "S": 0.0, "bound": 0.0, "gap": 0.0, "status": "optimal", "time": 0.0}

    model = gp.Model(env=gurobi_env())
    removed = model.addMVar(n, vtype=GRB.BINARY)
    model.addConstr(removed.sum() == n - k)
    model.setObjective(removed @ (A / scale).numpy() @ removed, GRB.MINIMIZE)
    if start_mask is not None:
        removed.Start = (~start_mask).double().numpy()
    model.Params.TimeLimit = time_limit
    model.Params.Seed = 0

    start = time.perf_counter()
    model.optimize()
    elapsed = time.perf_counter() - start

    mask = torch.tensor(removed.X < 0.5)
    result = {"mask": mask,
              "S": scores.damage(w[None], (w * mask)[None], C).item(),
              "bound": model.ObjBound * scale,
              "gap": model.MIPGap,
              "status": STATUS_NAMES.get(model.Status, f"status_{model.Status}"),
              "time": elapsed}
    model.dispose()
    return result

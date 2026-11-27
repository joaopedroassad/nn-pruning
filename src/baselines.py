"""Baseline pruning masks. Each keeps exactly k weights in every row of W (rows, n)."""
import torch

import scores


def keep_count(n, sparsity):
    return max(1, round((1 - sparsity) * n))


def top_k_mask(scores, k):
    indices = scores.topk(k, dim=1).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)


def random_mask(W, k, seed):
    generator = torch.Generator().manual_seed(seed)
    return top_k_mask(torch.rand(W.shape, generator=generator), k)


def magnitude_mask(W, k):
    return top_k_mask(W.abs().double(), k)


def wanda_mask(W, C, k):
    """Rank weights by |w| times the norm of their input."""
    input_norms = C.diagonal().clamp(min=0).sqrt()
    return top_k_mask(W.abs().double() * input_norms, k)


def greedy_mask(W, C, k):
    """Repeatedly remove the weight that adds the least damage, in every row at once."""
    W = W.double()
    rows, n = W.shape
    removed = torch.zeros(rows, n, dtype=torch.bool)
    C_d = torch.zeros(rows, n, dtype=torch.float64)
    variances = C.diagonal()
    row_ids = torch.arange(rows)

    for _ in range(n - k):
        cost = 2 * W * C_d + W ** 2 * variances
        cost[removed] = float("inf")
        cheapest = cost.argmin(dim=1)
        removed[row_ids, cheapest] = True
        C_d += W[row_ids, cheapest][:, None] * C[cheapest]
    return ~removed


def fix_aware_greedy_mask(W, C, k):
    """Repeatedly remove the weight that adds the least damage once the kept weights are refitted."""
    W = W.double()
    delta = scores.DAMPING * C.diagonal().mean()
    H_inv = torch.linalg.inv(C + delta * torch.eye(C.shape[0], dtype=torch.float64))
    return torch.cat([remove_with_refit(w, H_inv, delta, k) for w in W.split(scores.FIX_CHUNK)])


def remove_with_refit(W, H_inv, delta, k):
    rows, n = W.shape
    H_inv = H_inv.expand(rows, n, n).clone()
    v = W.clone()
    removed = torch.zeros(rows, n, dtype=torch.bool)
    row_ids = torch.arange(rows)

    for _ in range(n - k):
        cost = v ** 2 / H_inv.diagonal(dim1=1, dim2=2) - delta * W ** 2
        cost[removed] = float("inf")
        cheapest = cost.argmin(dim=1)
        column = H_inv[row_ids, :, cheapest]
        pivot = column[row_ids, cheapest]
        v -= (v[row_ids, cheapest] / pivot)[:, None] * column
        H_inv -= column[:, :, None] * column[:, None, :] / pivot[:, None, None]
        removed[row_ids, cheapest] = True
    return ~removed


def global_magnitude_masks(layers, sparsity):
    """Masks from a single magnitude threshold shared by all layers."""
    magnitudes = torch.cat([W.abs().flatten() for W, _ in layers])
    keep = int(len(magnitudes) * (1 - sparsity))
    threshold = magnitudes.topk(keep).values[-1]
    return [W.abs() >= threshold for W, _ in layers]

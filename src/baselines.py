"""Baseline pruning masks. Each keeps exactly k weights in every row of W (rows, n)."""
import torch


def keep_count(n, sparsity):
    return max(1, round((1 - sparsity) * n))


def top_k_mask(scores, k):
    indices = scores.topk(k, dim=1).indices
    return torch.zeros(scores.shape, dtype=torch.bool).scatter_(1, indices, True)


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


def global_magnitude_masks(layers, sparsity):
    """Masks from a single magnitude threshold shared by all layers."""
    magnitudes = torch.cat([W.abs().flatten() for W, _ in layers])
    keep = int(len(magnitudes) * (1 - sparsity))
    threshold = magnitudes.topk(keep).values[-1]
    return [W.abs() >= threshold for W, _ in layers]

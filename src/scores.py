"""Damage score, input covariance and the least-squares weight fix, all in float64."""
import torch

DAMPING = 1e-3
FIX_CHUNK = 32


def covariance(X, Y=None):
    """X^T Y / B, with Y = X by default."""
    X = X.double()
    Y = X if Y is None else Y.double()
    return X.T @ Y / X.shape[0]


def damage(W, W_new, C):
    """Mean squared change in each row's pre-activation."""
    D = W.double() - W_new.double()
    return torch.einsum("rn,nm,rm->r", D, C, D)


def fix(W, M, C, C_cross=None):
    """Refit each row's kept weights by least squares, damped towards the original weights.

    Pass C_cross = X_pruned^T X_dense / B to target the dense network's output.
    """
    W = W.double()
    M = M.double()
    delta = DAMPING * C.diagonal().mean()
    targets = W @ (C if C_cross is None else C_cross.T)
    eye = torch.eye(W.shape[1], dtype=torch.float64)

    fixed = []
    for w, m, target in zip(W.split(FIX_CHUNK), M.split(FIX_CHUNK), targets.split(FIX_CHUNK)):
        A = m[:, :, None] * C * m[:, None, :] + eye * (delta * m + (1 - m))[:, None, :]
        fixed.append(torch.linalg.solve(A, m * (target + delta * w)))
    return torch.cat(fixed)

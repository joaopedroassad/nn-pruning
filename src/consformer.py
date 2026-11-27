"""ConsFormer adapted to pruning: a Transformer that repeatedly edits the keep/remove mask of a row.

The structure follows github.com/khalil-research/ConsFormer (MIT licence).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import baselines
import scores


class FeedForward(nn.Module):
    def __init__(self, hidden_size, expand_size, drop=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, expand_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(expand_size, hidden_size)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class MultiHeadAttention(nn.Module):
    """Attention whose logits get the interaction matrix A added, scaled by a learned factor per head."""

    def __init__(self, hidden_size, head_count, dropout=0.1, use_bias=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_count = head_count
        self.dropout = dropout

        self.Q = nn.Linear(hidden_size, hidden_size * head_count)
        self.K = nn.Linear(hidden_size, hidden_size * head_count)
        self.V = nn.Linear(hidden_size, hidden_size * head_count)
        self.projection = nn.Linear(hidden_size * head_count, hidden_size)
        self.bias_scale = nn.Parameter(torch.ones(head_count)) if use_bias else None

    def forward(self, x, A):
        batch_size, seq_len, _ = x.size()
        queries = self.reshape_qkv(self.Q(x), batch_size, seq_len)
        keys = self.reshape_qkv(self.K(x), batch_size, seq_len)
        values = self.reshape_qkv(self.V(x), batch_size, seq_len)

        bias = None if self.bias_scale is None else self.bias_scale.view(1, -1, 1, 1) * A[:, None]
        out = F.scaled_dot_product_attention(queries, keys, values, attn_mask=bias,
                                             dropout_p=self.dropout if self.training else 0.0)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, self.hidden_size * self.head_count)
        return self.projection(out)

    def reshape_qkv(self, x, batch_size, seq_len):
        return x.reshape(batch_size, seq_len, self.head_count, self.hidden_size).permute(0, 2, 1, 3)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, expand_size, drop=0.1, use_bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = MultiHeadAttention(hidden_size, num_heads, drop, use_bias)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = FeedForward(hidden_size, expand_size, drop)

    def forward(self, x, A):
        x = x + self.attn(self.norm1(x), A)
        return x + self.ffn(self.norm2(x))


class FixedAbsolutePositionalEmbedding(nn.Module):
    def __init__(self, dim, max_positions=64):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        sinusoid = torch.arange(max_positions).float()[:, None] * inv_freq[None, :]
        self.embed = nn.Embedding.from_pretrained(torch.cat((sinusoid.sin(), sinusoid.cos()), dim=-1))

    def forward(self, position_ids):
        return self.embed(position_ids)


class ConsFormer(nn.Module):
    def __init__(self, hidden_size=128, num_heads=3, num_layers=1, drop_out=0.1,
                 subset_prob=0.3, tau=0.1, decode="gumbel", use_bias=True):
        super().__init__()
        self.subset_prob = subset_prob
        self.tau = tau
        self.decode = decode

        self.value_embedding = nn.Embedding(2, hidden_size)
        self.feature_layer = nn.Linear(3, hidden_size)
        self.mask_embedding = nn.Parameter(torch.empty(hidden_size).uniform_(-1, 1))
        self.positional_encoding = FixedAbsolutePositionalEmbedding(hidden_size // 2)
        self.token_weight = nn.Parameter(torch.ones(1))
        self.position_weight = nn.Parameter(torch.ones(1))
        self.mask_weight = nn.Parameter(torch.ones(1))

        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(hidden_size, num_heads, hidden_size, drop_out, use_bias) for _ in range(num_layers))
        self.head = nn.Linear(hidden_size, 2)

    def _sample_subset(self, m):
        return torch.rand(m.shape, device=m.device) < self.subset_prob

    def _decode(self, logits):
        if self.decode == "softmax":
            return F.softmax(logits / self.tau, dim=-1)
        return F.gumbel_softmax(logits, tau=self.tau, hard=self.decode == "straight_through", dim=-1)

    def _get_pos_embedding(self, n, device):
        """Row and column of each pixel of a square image, as in their 2D Sudoku encoding."""
        side = math.isqrt(n)
        pixel = torch.arange(n, device=device)
        return torch.cat((self.positional_encoding(pixel // side), self.positional_encoding(pixel % side)), dim=-1)

    def forward(self, m, features, A, first_layer):
        """Return new keep-probabilities for a random subset of weights (old values elsewhere), and all of them."""
        x = self.token_weight * (self.value_embedding((m > 0.5).long()) + self.feature_layer(features))
        if first_layer:
            x = x + self.position_weight * self._get_pos_embedding(m.shape[1], m.device)
        selected = self._sample_subset(m)
        x = x + self.mask_weight * selected[..., None] * self.mask_embedding

        for block in self.transformer_blocks:
            x = block(x, A)

        keep = self._decode(self.head(x))[..., 1]
        return torch.where(selected, keep, m), keep


def row_inputs(W, C, k):
    """Token features (rows, n, 3) and the normalised interaction matrix A (rows, n, n) of a batch of rows."""
    w = W / W.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-12)
    input_scale = C.diagonal().clamp(min=0).sqrt()
    input_scale = input_scale / input_scale.pow(2).mean().sqrt().clamp(min=1e-12)
    features = torch.stack([w, input_scale.expand_as(w), torch.full_like(w, k / W.shape[1])], dim=-1)

    A = W[:, :, None] * C * W[:, None, :]
    A = A / A.diagonal(dim1=1, dim2=2).mean(1).clamp(min=1e-12)[:, None, None]
    return features.float(), A.float()


def pruning_loss(W, C, m, k, card_weight):
    """Normalised damage S(m) / S(all removed) plus a squared penalty on the number kept."""
    d = W * (1 - m)
    S = torch.einsum("rn,nm,rm->r", d, C, d)
    S_all = torch.einsum("rn,nm,rm->r", W, C, W)
    card_error = (m.sum(1) - k) / W.shape[1]
    return (S / S_all + card_weight * card_error ** 2).mean(), card_error.abs().mean().item()


def start_masks(W, k, start):
    """Exact-k starting masks: random, magnitude, or magnitude with log-normal noise."""
    if start == "random":
        return baselines.top_k_mask(torch.rand(W.shape, device=W.device), k)
    if start == "magnitude":
        return baselines.magnitude_mask(W, k)
    if start == "noisy_magnitude":
        return baselines.top_k_mask(W.abs() * torch.exp(0.5 * torch.randn_like(W)), k)
    raise ValueError(f"Unknown start: {start}")


def project(m, keep, k):
    """Keep the k largest values of m, breaking ties by the model's own keep-probability."""
    return baselines.top_k_mask(m + 1e-3 * keep, k)


@torch.no_grad()
def improve_masks(model, W, C, k, steps, first_layer, start="random", seed=0):
    """Run the model for a number of steps and return the best exact-k masks and the best S after each step."""
    model.eval()
    W, C = W.double(), C.double()
    features, A = row_inputs(W, C, k)
    devices = [W.device] if W.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        mask = start_masks(W, k, start)
        best, best_S = mask, scores.damage(W, W * mask, C)
        history = [best_S]
        for _ in range(steps):
            m, keep = model(mask.float(), features, A, first_layer)
            mask = project(m, keep, k)
            S = scores.damage(W, W * mask, C)
            improved = S < best_S
            best = torch.where(improved[:, None], mask, best)
            best_S = torch.where(improved, S, best_S)
            history.append(best_S)
    return best, torch.stack(history)

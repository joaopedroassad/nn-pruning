"""Sanity checks for a trained ConsFormer, on the validation networks.

Run:  .venv/bin/python experiments/check_consformer.py

Checks the best run with attention bias in results/consformer_runs.csv, or the run named in RUN.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

import baselines
import scores
from consformer import ConsFormer, improve_masks
from evaluate import read_rows
from prune import SPARSITIES
from train_consformer import CHECKPOINTS, DEVICE, RUNS_CSV, load_layers, model_args

RUN = None
FIRST_LAYER_ROWS = 32
DROP_SPARSITY = 0.9
DROP_STEPS = (1, 10, 50, 200)
RANDOM_STEPS = 50


def verdict(ok):
    return "PASS" if ok else "FAIL"


def load_model():
    rows = [row for row in read_rows(RUNS_CSV) if row["use_bias"] == "True"]
    name = RUN or min(rows, key=lambda row: float(row["val_ratio"]))["run"]
    checkpoint = torch.load(CHECKPOINTS / f"{name}.pt", map_location=DEVICE, weights_only=True)
    model = ConsFormer(**model_args(checkpoint["config"])).to(DEVICE)
    model.load_state_dict(checkpoint["state"]["best_model"])
    print(f"Checking {name} (best validation S/S_greedy {checkpoint['state']['best_ratio']:.3f})\n")
    return model


def validation_layers():
    layers = load_layers("val")
    for layer in layers:
        if layer["first_layer"]:
            layer["W"] = layer["W"][:FIRST_LAYER_ROWS]
    return layers


def check_damage_drops(model, layers, all_masks):
    print(f"1. median best S drops over iterations ({DROP_SPARSITY:.0%} sparsity, random start)")
    histories = []
    for layer in layers:
        k = baselines.keep_count(layer["W"].shape[1], DROP_SPARSITY)
        masks, history = improve_masks(model, layer["W"], layer["C"], k, max(DROP_STEPS), layer["first_layer"])
        all_masks.append((masks, k))
        histories.append(history / history[0])
    medians = torch.cat(histories, dim=1).median(dim=1).values
    for step in DROP_STEPS:
        print(f"   step {step:>3}: {medians[step].item():.4f} of the starting damage")
    ok = all(medians[later] < medians[earlier] for earlier, later in zip(DROP_STEPS, DROP_STEPS[1:]))
    print(f"   {verdict(ok)}")
    return ok


def check_beats_random(model, layers, all_masks):
    print(f"2. beats a random mask at every sparsity ({RANDOM_STEPS} iterations, median S ratio)")
    ok = True
    for sparsity in SPARSITIES:
        ratios = []
        for seed, layer in enumerate(layers):
            W, C = layer["W"], layer["C"]
            k = baselines.keep_count(W.shape[1], sparsity)
            masks, history = improve_masks(model, W, C, k, RANDOM_STEPS, layer["first_layer"], seed=seed)
            all_masks.append((masks, k))
            random = baselines.random_mask(W.cpu(), k, seed).to(DEVICE)
            S_random = scores.damage(W, W * random, C)
            positive = S_random > 0
            ratios.append((history[-1][positive] / S_random[positive]).cpu())
        median = torch.cat(ratios).median().item()
        ok &= median < 1
        print(f"   {sparsity:.0%}: S / S_random = {median:.4f}")
    print(f"   {verdict(ok)}")
    return ok


def check_exact_k(all_masks):
    print(f"3. every mask keeps exactly k per row ({sum(len(masks) for masks, _ in all_masks)} masks)")
    ok = all(bool((masks.sum(1) == k).all()) for masks, k in all_masks)
    print(f"   {verdict(ok)}")
    return ok


def main():
    model = load_model()
    layers = validation_layers()
    all_masks = []
    results = [check_damage_drops(model, layers, all_masks), check_beats_random(model, layers, all_masks),
               check_exact_k(all_masks)]
    print(f"\nConsFormer check: {verdict(all(results))}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

"""Compare the trained ConsFormer with greedy, Wanda and magnitude on the validation and test networks.

Run:  .venv/bin/python experiments/consformer_vs_baselines.py

Needs nets/ and nets/consformer/. Test networks are grouped by what the training networks never had:
their dataset, activation or width. Writes one line per row to results/consformer_vs_baselines_rows.csv
and a summary per group to results/consformer_vs_baselines.csv.
"""
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import baselines
import scores
from consformer import improve_masks
from evaluate import write_rows
from prune import SPARSITIES
from train_consformer import load_best_model, load_layers
from train_nets import NETS

RUN = None
STEPS = 200
FIRST_LAYER_ROWS = 64
BASELINES = ("greedy", "wanda", "magnitude")
UNSEEN_KINDS = ("dataset", "activation", "width")
GROUPS = ("validation", "test: all", "test: any unseen", "test: unseen dataset", "test: unseen activation",
          "test: unseen width")
LAYERS = ("first", "hidden", "all")

ROWS_CSV = ROOT / "results" / "consformer_vs_baselines_rows.csv"
SUMMARY_CSV = ROOT / "results" / "consformer_vs_baselines.csv"


def seen_in_training():
    pool = [(dataset, activation, hidden[0]) for split, dataset, hidden, activation, _ in NETS if split == "train"]
    return {kind: {net[i] for net in pool} for i, kind in enumerate(UNSEEN_KINDS)}


def layer_damages(model, layer, k):
    """Damage of every row under ConsFormer and each baseline."""
    W, C = layer["W"], layer["C"]
    if layer["first_layer"]:
        W = W[:FIRST_LAYER_ROWS]
    _, history = improve_masks(model, W, C, k, STEPS, layer["first_layer"])
    masks = {"greedy": baselines.greedy_mask(W.cpu(), C.cpu(), k).to(W.device),
             "wanda": baselines.wanda_mask(W, C, k),
             "magnitude": baselines.magnitude_mask(W, k)}
    S = {"consformer": history[-1], **{method: scores.damage(W, W * mask, C) for method, mask in masks.items()}}
    return [{method: values[row].item() for method, values in S.items()} for row in range(len(W))]


def row_groups(row, seen):
    if row["split"] == "val":
        return ["validation"]
    unseen = [kind for kind in UNSEEN_KINDS if row[kind] not in seen[kind]]
    return ["test: all"] + (["test: any unseen"] if unseen else []) + [f"test: unseen {kind}" for kind in unseen]


def compare(rows):
    """Median reduction in damage against each baseline, and the share of rows where ConsFormer is lower."""
    result = {"rows": len(rows)}
    for method in ("wanda", "magnitude"):
        ratios = [row["consformer"] / row[method] for row in rows]
        result[f"below_{method}"] = 1 - statistics.median(ratios)
        result[f"rows_below_{method}"] = sum(ratio < 1 for ratio in ratios) / len(ratios)
    result["times_greedy"] = statistics.median(row["consformer"] / row["greedy"] for row in rows)
    result["wanda_times_greedy"] = statistics.median(row["wanda"] / row["greedy"] for row in rows)
    return result


def summarise(rows, seen):
    buckets = defaultdict(list)
    for row in rows:
        if min(row[method] for method in BASELINES) <= 0:
            continue
        for group in row_groups(row, seen):
            for layers in ("first" if row["layer"] == 1 else "hidden", "all"):
                buckets[(group, row["sparsity"], layers)].append(row)
    keys = sorted(buckets, key=lambda key: (GROUPS.index(key[0]), key[1], LAYERS.index(key[2])))
    return [{"group": group, "sparsity": sparsity, "layers": layers, **compare(buckets[group, sparsity, layers])}
            for group, sparsity, layers in keys]


def print_summary(summary):
    print(f"\n{'group':24} {'sparsity':>8} {'layers':>7} {'rows':>5} {'below Wanda':>17} "
          f"{'below magnitude':>17} {'x greedy':>9} {'Wanda x greedy':>15}")
    for entry in summary:
        print(f"{entry['group']:24} {entry['sparsity']:>8.0%} {entry['layers']:>7} {entry['rows']:>5} "
              f"{entry['below_wanda']:>9.1%} ({entry['rows_below_wanda']:>4.0%}) "
              f"{entry['below_magnitude']:>9.1%} ({entry['rows_below_magnitude']:>4.0%}) "
              f"{entry['times_greedy']:>9.3f} {entry['wanda_times_greedy']:>15.3f}")


def main():
    model, name = load_best_model(RUN)
    print(f"Model: {name}, {STEPS} steps from a random start", flush=True)
    rows = []
    for split in ("val", "test"):
        for layer in load_layers(split):
            config = layer["config"]
            n = layer["W"].shape[1]
            for sparsity in SPARSITIES:
                k = baselines.keep_count(n, sparsity)
                for damages in layer_damages(model, layer, k):
                    rows.append({"split": split, "net": layer["net"], "dataset": config["dataset"],
                                 "activation": config["activation"], "width": config["hidden"][0],
                                 "layer": layer["layer"], "n": n, "sparsity": sparsity, "k": k, **damages})
            print(f"{layer['net']} layer {layer['layer']} done", flush=True)

    write_rows(ROWS_CSV, rows)
    summary = summarise(rows, seen_in_training())
    write_rows(SUMMARY_CSV, summary)
    print_summary(summary)
    print(f"\nWrote {ROWS_CSV.name} and {SUMMARY_CSV.name} in results/")


if __name__ == "__main__":
    main()

"""CSV helpers and the result row written for each run of the baseline sweep."""
import csv
import platform

import torch

from train_nets import accuracy

MAX_LAYERS = 3
SWEEP_FIELDS = (["net", "split", "dataset", "hidden", "activation", "method", "sparsity", "real_sparsity",
                 "sequential", "fix", "dense_acc", "test_acc", "beats_dense", "objective_total",
                 "output_error_total"]
                + [f"objective_l{i + 1}" for i in range(MAX_LAYERS)]
                + [f"output_error_l{i + 1}" for i in range(MAX_LAYERS)]
                + ["time_setup", "time_select", "time_fix", "torch", "platform"])
RUN_KEY = ("net", "method", "sparsity", "sequential", "fix")


def sweep_row(name, net, run, dense_acc, pruned, info):
    config = net["config"]
    acc = accuracy(pruned, config["dataset"], train=False)
    row = {**run,
           "net": name,
           "split": config["split"],
           "dataset": config["dataset"],
           "hidden": "-".join(map(str, config["hidden"])),
           "activation": config["activation"],
           "real_sparsity": round(1 - info["kept"] / info["total"], 6),
           "dense_acc": round(dense_acc, 4),
           "test_acc": round(acc, 4),
           "beats_dense": acc > dense_acc,
           "objective_total": sum(info["objective"]),
           "output_error_total": sum(info["output_error"]),
           "time_setup": round(info["time_setup"], 4),
           "time_select": round(info["time_select"], 4),
           "time_fix": round(info["time_fix"], 4),
           "torch": torch.__version__,
           "platform": f"{platform.system()}-{platform.machine()}"}
    for i in range(MAX_LAYERS):
        has_layer = i < len(info["objective"])
        row[f"objective_l{i + 1}"] = info["objective"][i] if has_layer else ""
        row[f"output_error_l{i + 1}"] = info["output_error"][i] if has_layer else ""
    return row


def run_key(name, run):
    return (name, *(str(run[field]) for field in RUN_KEY[1:]))


def finished_runs(path):
    return {tuple(row[field] for field in RUN_KEY) for row in read_rows(path)}


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_row(path, row, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow(row)

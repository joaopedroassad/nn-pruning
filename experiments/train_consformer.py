"""Train ConsFormer on the per-row score, choosing every setting on the validation networks.

Run:  .venv/bin/python experiments/train_consformer.py

Needs nets/. Uses the GPU when there is one. Three stages, 11 runs in total:
    1. depth (1 or 3 layers) x decoding (Gumbel-softmax or straight-through)
    2. around the best of stage 1: p = 0.1, p = 0.5, and no attention bias
    3. the best setting with attention bias, retrained with seeds 1-4
Each run is checkpointed in nets/consformer/ and resumes after a restart. Finished runs are
listed in results/consformer_runs.csv and skipped.
"""
import math
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

import baselines
import scores
from consformer import ConsFormer, improve_masks, pruning_loss, row_inputs, start_masks
from evaluate import append_row, read_rows
from train_nets import EPOCHS, NETS, NETS_DIR, layer_inputs, load_net, net_name

SMOKE = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_ROWS = 64
LR = 1e-4
CARD_WEIGHT = 100.0
SPARSITY_RANGE = (0.5, 0.98)
STARTS = ("random", "random", "magnitude", "noisy_magnitude")
MAX_STEPS = 60 if SMOKE else 40_000
EVAL_EVERY = 20 if SMOKE else 1_000
PATIENCE = 8

VAL_SPARSITIES = (0.8, 0.9, 0.95, 0.98)
VAL_STEPS = 5 if SMOKE else 50
VAL_FIRST_LAYER_ROWS = 8 if SMOKE else 64

BASE = {"num_layers": 1, "decode": "gumbel", "subset_prob": 0.3, "use_bias": True, "seed": 0}
SUFFIX = "_smoke" if SMOKE else ""
CHECKPOINTS = NETS_DIR / f"consformer{SUFFIX}"
RUNS_CSV = ROOT / "results" / f"consformer_runs{SUFFIX}.csv"
CURVES_CSV = ROOT / "results" / f"consformer_curves{SUFFIX}.csv"
RUN_FIELDS = (["run", "stage", *BASE, "val_ratio", "best_step", "steps", "minutes", "batch_rows", "lr",
               "card_weight", "device", "torch", "platform"])
CURVE_FIELDS = ["run", "step", "train_loss", "card_error", "val_ratio", "minutes"]


def run_name(config):
    bias = "bias" if config["use_bias"] else "nobias"
    return f"layers{config['num_layers']}_{config['decode']}_p{config['subset_prob']}_{bias}_seed{config['seed']}"


def model_args(config):
    return {key: value for key, value in config.items() if key != "seed"}


def load_layers(split):
    """Every layer of every network in a split, without rows whose output is always zero."""
    names = [net_name(dataset, hidden, activation, seed, EPOCHS)
             for net_split, dataset, hidden, activation, seeds in NETS if net_split == split for seed in seeds]
    layers = []
    for name in names:
        net, calib = load_net(name)
        for i, ((W, _), X) in enumerate(zip(net["layers"], layer_inputs(net, calib)[0])):
            W, C = W.double(), scores.covariance(X)
            live = torch.einsum("rn,nm,rm->r", W, C, W) > 0
            layers.append({"net": name, "config": net["config"], "layer": i + 1,
                           "W": W[live].to(DEVICE), "C": C.to(DEVICE), "first_layer": i == 0})
    return layers


def load_best_model(run=None):
    """The best weights of a run; by default the run with attention bias that validated best."""
    rows = [row for row in read_rows(RUNS_CSV) if row["use_bias"] == "True"]
    name = run or min(rows, key=lambda row: float(row["val_ratio"]))["run"]
    checkpoint = torch.load(CHECKPOINTS / f"{name}.pt", map_location=DEVICE, weights_only=True)
    model = ConsFormer(**model_args(checkpoint["config"])).to(DEVICE)
    model.load_state_dict(checkpoint["state"]["best_model"])
    return model, name


def validation_problems():
    """Validation rows at each sparsity, with greedy's damage to compare against."""
    generator = torch.Generator().manual_seed(0)
    problems = []
    for layer in load_layers("val"):
        W, C = layer["W"], layer["C"]
        if layer["first_layer"]:
            W = W[torch.randperm(len(W), generator=generator)[:VAL_FIRST_LAYER_ROWS].to(DEVICE)]
        for sparsity in VAL_SPARSITIES:
            k = baselines.keep_count(W.shape[1], sparsity)
            greedy = baselines.greedy_mask(W.cpu(), C.cpu(), k).to(DEVICE)
            problems.append({"W": W, "C": C, "k": k, "first_layer": layer["first_layer"],
                             "S_greedy": scores.damage(W, W * greedy, C)})
    return problems


def validate(model, problems):
    """Median over validation rows of S / S_greedy after VAL_STEPS iterations from a random start."""
    ratios = []
    for problem in problems:
        _, history = improve_masks(model, problem["W"], problem["C"], problem["k"], VAL_STEPS,
                                   problem["first_layer"])
        positive = problem["S_greedy"] > 0
        ratios.append((history[-1][positive] / problem["S_greedy"][positive]).cpu())
    model.train()
    return torch.cat(ratios).median().item()


def train_step(model, optimizer, layers, row_counts):
    layer = layers[torch.multinomial(row_counts, 1).item()]
    W = layer["W"][torch.randperm(len(layer["W"]))[:BATCH_ROWS].to(DEVICE)]
    low, high = SPARSITY_RANGE
    k = baselines.keep_count(W.shape[1], low + (high - low) * torch.rand(1).item())
    mask = start_masks(W, k, STARTS[torch.randint(len(STARTS), (1,)).item()])

    features, A = row_inputs(W, layer["C"], k)
    m, _ = model(mask.float(), features, A, layer["first_layer"])
    loss, card_error = pruning_loss(W.float(), layer["C"].float(), m, k, CARD_WEIGHT)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item(), card_error


def save_checkpoint(path, config, model, optimizer, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "state": state, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if DEVICE == "cuda" else []}, path)


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng"])
    if DEVICE == "cuda":
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return checkpoint["state"]


def train_run(config, stage, layers, problems):
    """Train one setting until the validation ratio stops improving, and return its best ratio."""
    name = run_name(config)
    path = CHECKPOINTS / f"{name}.pt"
    torch.manual_seed(config["seed"])
    model = ConsFormer(**model_args(config)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    state = {"step": 0, "best_ratio": math.inf, "best_step": 0, "best_model": {}, "minutes": 0.0}
    if path.exists():
        state = load_checkpoint(path, model, optimizer)
        print(f"{name}: resuming at step {state['step']}", flush=True)

    row_counts = torch.tensor([float(len(layer["W"])) for layer in layers])
    losses, card_errors = [], []
    last_save = time.perf_counter()
    while state["step"] < MAX_STEPS and state["step"] - state["best_step"] < PATIENCE * EVAL_EVERY:
        loss, card_error = train_step(model, optimizer, layers, row_counts)
        losses.append(loss)
        card_errors.append(card_error)
        state["step"] += 1
        if state["step"] % EVAL_EVERY:
            continue

        ratio = validate(model, problems)
        if ratio < state["best_ratio"]:
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            state.update(best_ratio=ratio, best_step=state["step"], best_model=best_model)
        now = time.perf_counter()
        state["minutes"] += (now - last_save) / 60
        last_save = now
        save_checkpoint(path, config, model, optimizer, state)

        curve = {"run": name, "step": state["step"], "train_loss": sum(losses) / len(losses),
                 "card_error": sum(card_errors) / len(card_errors), "val_ratio": ratio,
                 "minutes": round(state["minutes"], 2)}
        append_row(CURVES_CSV, curve, CURVE_FIELDS)
        losses, card_errors = [], []
        print(f"{name} step {state['step']}: loss {curve['train_loss']:.4f}, card error "
              f"{curve['card_error']:.3f}, S/S_greedy {ratio:.3f} (best {state['best_ratio']:.3f}), "
              f"{state['minutes']:.0f} min", flush=True)

    append_row(RUNS_CSV, {"run": name, "stage": stage, **config, "val_ratio": state["best_ratio"],
                          "best_step": state["best_step"], "steps": state["step"],
                          "minutes": round(state["minutes"], 2), "batch_rows": BATCH_ROWS, "lr": LR,
                          "card_weight": CARD_WEIGHT, "device": DEVICE, "torch": torch.__version__,
                          "platform": f"{platform.system()}-{platform.machine()}"}, RUN_FIELDS)
    return state["best_ratio"]


def run_stage(stage, configs, layers, problems):
    finished = {row["run"]: float(row["val_ratio"]) for row in read_rows(RUNS_CSV)}
    results = []
    for config in configs:
        name = run_name(config)
        ratio = finished[name] if name in finished else train_run(config, stage, layers, problems)
        print(f"stage {stage} {name}: best S/S_greedy {ratio:.3f}", flush=True)
        results.append((config, ratio))
    return results


def best_config(results):
    return min(results, key=lambda result: result[1])[0]


def main():
    print(f"Device: {DEVICE}", flush=True)
    layers = load_layers("train")
    problems = validation_problems()

    grid = run_stage(1, [dict(BASE, num_layers=num_layers, decode=decode)
                         for num_layers in (1, 3) for decode in ("gumbel", "straight_through")], layers, problems)
    winner = best_config(grid)
    ablations = run_stage(2, [dict(winner, subset_prob=0.1), dict(winner, subset_prob=0.5),
                              dict(winner, use_bias=False)], layers, problems)
    best = best_config([result for result in grid + ablations if result[0]["use_bias"]])
    run_stage(3, [dict(best, seed=seed) for seed in (1, 2, 3, 4)], layers, problems)
    print(f"\nDone. Best setting: {run_name(best)}. Send back {RUNS_CSV.name}, {CURVES_CSV.name} "
          f"and nets/{CHECKPOINTS.name}/")


if __name__ == "__main__":
    main()

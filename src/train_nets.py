"""Train the networks that get pruned, then check them.

Run:  .venv/bin/python src/train_nets.py

Networks already in nets/ are skipped. Each one is saved as a plain dict:
    layers      list of (W, b), with W (n_out, n_in) and b (n_out,) or None
    activation  "relu", "gelu" or "tanh"
    input_mean, input_std
    config      dataset, split, seed, epoch, training settings and accuracies
"""
import csv
import functools
import hashlib
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NETS_DIR = ROOT / "nets"

EPOCHS = 20
LR = 1e-3
BATCH_SIZE = 128
CHECKPOINT_EPOCHS = (1, 5, 20)
N_CALIB = 1024
CALIB_SEED = 0

NETS = [
    ("train", "mnist",   (128, 64), "relu", [0, 1, 2, 3, 4]),
    ("train", "fashion", (128, 64), "relu", [0, 1, 2, 3, 4]),
    ("train", "fashion", (64, 32),  "relu", [0]),
    ("train", "fashion", (64, 32),  "gelu", [0]),
    ("train", "fashion", (128, 64), "gelu", [0]),
    ("val",   "mnist",   (128, 64), "relu", [5]),
    ("val",   "fashion", (128, 64), "relu", [5]),
    ("test",  "fashion", (128, 64), "relu", [6, 7]),
    ("test",  "kmnist",  (128, 64), "relu", [0, 1, 2]),
    ("test",  "fashion", (64, 32),  "tanh", [0]),
    ("test",  "fashion", (128, 64), "tanh", [0]),
    ("test",  "fashion", (256, 128), "tanh", [0]),
    ("test",  "fashion", (256, 128), "relu", [0]),
    ("test",  "fashion", (256, 128), "gelu", [0]),
    ("tiny",  "mnist14", (32,),     "relu", [0]),
]

MIN_TEST_ACC = {"mnist": 97.5, "fashion": 87.5, "kmnist": 89.0, "mnist14": 95.0}

CBS_CKPT = NETS_DIR / "mnist_25_epoch_93.97.ckpt"
CBS_NAME = "cbs_mnist"
CBS_ACC = 93.97
CBS_TOL = 0.05

DATASETS = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST, "kmnist": datasets.KMNIST}
ACTIVATIONS = {"relu": torch.relu, "gelu": F.gelu, "tanh": torch.tanh}


@functools.cache
def load_dataset(name, train):
    """Return flattened images in [0, 1] and their labels."""
    base = "mnist" if name == "mnist14" else name
    dataset = DATASETS[base](DATA_DIR, train=train, download=True)
    images = dataset.data.float().div(255)
    if name == "mnist14":
        images = F.avg_pool2d(images[:, None], 2)[:, 0]
    return images.flatten(1), dataset.targets


def load_net(name):
    """Return a saved network and the calibration images of its dataset."""
    net = torch.load(NETS_DIR / f"{name}.pt", weights_only=True)
    calib = torch.load(NETS_DIR / f"calib_{net['config']['dataset']}.pt", weights_only=True)["x"]
    return net, calib


def net_name(dataset, hidden, activation, seed, epoch):
    return f"{dataset}_{activation}{hidden[0]}_s{seed}_ep{epoch}"


def layer_inputs(net, x):
    """Return the input of every linear layer, and the final logits."""
    activation = ACTIVATIONS[net["activation"]]
    h = (x - net["input_mean"]) / net["input_std"]
    last = len(net["layers"]) - 1
    inputs = []
    for i, (W, b) in enumerate(net["layers"]):
        inputs.append(h)
        h = h @ W.T
        if b is not None:
            h = h + b
        if i < last:
            h = activation(h)
    return inputs, h


def forward(net, x):
    return layer_inputs(net, x)[1]


@torch.no_grad()
def accuracy(net, dataset, train):
    x, y = load_dataset(dataset, train)
    return 100 * (forward(net, x).argmax(1) == y).float().mean().item()


def init_net(n_in, hidden, activation):
    sizes = [n_in, *hidden, 10]
    layers = []
    for n_from, n_to in zip(sizes[:-1], sizes[1:]):
        linear = torch.nn.Linear(n_from, n_to)
        layers.append((linear.weight.detach().clone().requires_grad_(),
                       linear.bias.detach().clone().requires_grad_()))
    return {"layers": layers, "activation": activation, "input_mean": 0.0, "input_std": 1.0}


def snapshot(net):
    return {**net, "layers": [(W.detach().clone(), b.detach().clone()) for W, b in net["layers"]]}


def train_net(dataset, hidden, activation, seed, save_epochs):
    """Train one network on the CPU and return a copy of it at each epoch in save_epochs."""
    torch.manual_seed(seed)
    x, y = load_dataset(dataset, train=True)
    net = init_net(x.shape[1], hidden, activation)

    optimizer = torch.optim.Adam([p for W, b in net["layers"] for p in (W, b)], lr=LR)
    steps_per_epoch = math.ceil(len(x) / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * steps_per_epoch)

    snapshots = {}
    for epoch in range(1, max(save_epochs) + 1):
        for batch in torch.randperm(len(x)).split(BATCH_SIZE):
            loss = F.cross_entropy(forward(net, x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        if epoch in save_epochs:
            snapshots[epoch] = snapshot(net)
    return snapshots


def train_population():
    for split, dataset, hidden, activation, seeds in NETS:
        save_epochs = CHECKPOINT_EPOCHS if split == "train" else (EPOCHS,)
        for seed in seeds:
            paths = {epoch: NETS_DIR / f"{net_name(dataset, hidden, activation, seed, epoch)}.pt"
                     for epoch in save_epochs}
            if all(path.exists() for path in paths.values()):
                continue

            print(f"training {paths[EPOCHS].stem}", flush=True)
            for epoch, net in train_net(dataset, hidden, activation, seed, save_epochs).items():
                net["config"] = {"split": split, "dataset": dataset, "hidden": hidden,
                                 "activation": activation, "seed": seed, "epoch": epoch,
                                 "lr": LR, "lr_schedule": "cosine", "epochs": EPOCHS,
                                 "batch_size": BATCH_SIZE, "optimizer": "Adam",
                                 "train_acc": accuracy(net, dataset, True),
                                 "test_acc": accuracy(net, dataset, False)}
                torch.save(net, paths[epoch])


def make_calibration(dataset):
    path = NETS_DIR / f"calib_{dataset}.pt"
    if path.exists():
        return
    x, _ = load_dataset(dataset, train=True)
    generator = torch.Generator().manual_seed(CALIB_SEED)
    indices = torch.randperm(len(x), generator=generator)[:N_CALIB]
    torch.save({"x": x[indices], "indices": indices}, path)


def load_cbs_layers():
    """Read the layers of the published CBS checkpoint, which has no biases."""
    try:
        with torch.serialization.safe_globals([torch.optim.SGD, torch.optim.lr_scheduler.ExponentialLR]):
            checkpoint = torch.load(CBS_CKPT, map_location="cpu", weights_only=True)
    except Exception as error:
        sys.exit(f"Safe load of {CBS_CKPT.name} failed; inspect the file before loading it fully.\n{error}")

    state = checkpoint["model_state_dict"]
    expected = {f"module.fc{i}.{part}" for i in (1, 2, 3) for part in ("_layer.weight", "_weight_mask")}
    if set(state) != expected:
        sys.exit(f"Unexpected keys in {CBS_CKPT.name}: {list(state)}")
    return [((state[f"module.fc{i}._layer.weight"] * state[f"module.fc{i}._weight_mask"]).float(), None)
            for i in (1, 2, 3)]


def import_cbs():
    out = NETS_DIR / f"{CBS_NAME}.pt"
    if out.exists() or not CBS_CKPT.exists():
        return
    net = {"layers": load_cbs_layers(), "activation": "relu", "input_mean": 0.1307, "input_std": 0.3081}
    net["config"] = {"split": "reference", "dataset": "mnist", "hidden": (40, 20),
                     "activation": "relu", "seed": None, "epoch": 25, "source": CBS_CKPT.name,
                     "train_acc": accuracy(net, "mnist", True),
                     "test_acc": accuracy(net, "mnist", False)}
    torch.save(net, out)
    print(f"imported {CBS_NAME}")


def write_index():
    rows = []
    for path in sorted(NETS_DIR.glob("*.pt")):
        if path.name.startswith("calib_"):
            continue
        config = torch.load(path, weights_only=True)["config"]
        rows.append({"name": path.stem, "split": config["split"], "dataset": config["dataset"],
                     "hidden": "-".join(map(str, config["hidden"])), "activation": config["activation"],
                     "seed": config["seed"], "epoch": config["epoch"],
                     "train_acc": f"{config['train_acc']:.2f}", "test_acc": f"{config['test_acc']:.2f}"})
    with open(NETS_DIR / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_index(rows):
    print(f"\n{'name':30} {'split':9} {'hidden':8} {'train':>6} {'test':>6}")
    for row in rows:
        print(f"{row['name']:30} {row['split']:9} {row['hidden']:8} {row['train_acc']:>6} {row['test_acc']:>6}")


def check_accuracies(rows):
    print("\nAccuracy (final checkpoints):")
    ok = True
    checked = 0
    for row in rows:
        acc = float(row["test_acc"])
        if row["name"] == CBS_NAME:
            passed, target = abs(acc - CBS_ACC) <= CBS_TOL, f"{CBS_ACC} +/- {CBS_TOL}"
        elif int(row["epoch"]) == EPOCHS:
            minimum = MIN_TEST_ACC[row["dataset"]]
            passed, target = acc >= minimum, f">= {minimum}"
        else:
            continue
        checked += 1
        if not passed:
            print(f"  FAIL {row['name']}: {acc:.2f} (expected {target})")
            ok = False

    print(f"  {checked} final nets checked" + ("" if ok else ", with failures above"))
    if not (NETS_DIR / f"{CBS_NAME}.pt").exists():
        print(f"  (CBS reference not imported yet: download {CBS_CKPT.name} into nets/)")
    return ok


def image_hash(image):
    return hashlib.sha1(image.numpy().tobytes()).hexdigest()


def check_calibration_overlap():
    print("\nCalibration/test overlap (exact duplicate images):")
    ok = True
    for dataset in MIN_TEST_ACC:
        calib = torch.load(NETS_DIR / f"calib_{dataset}.pt", weights_only=True)["x"]
        test_images, _ = load_dataset(dataset, train=False)
        test_hashes = {image_hash(image) for image in test_images}
        shared = sum(image_hash(image) in test_hashes for image in calib)
        print(f"  {dataset}: {shared} of {len(calib)} calibration images also in the test set")
        ok &= shared == 0
    return ok


def check_reproducibility():
    print("\nReproducibility (retrain mnist relu128 seed 0 for 1 epoch, compare with saved):")
    saved = torch.load(NETS_DIR / f"{net_name('mnist', (128, 64), 'relu', 0, 1)}.pt", weights_only=True)
    fresh = train_net("mnist", (128, 64), "relu", 0, save_epochs=(1,))[1]
    identical = all(torch.equal(W_saved, W_fresh) and torch.equal(b_saved, b_fresh)
                    for (W_saved, b_saved), (W_fresh, b_fresh) in zip(saved["layers"], fresh["layers"]))
    print(f"  bit-for-bit identical: {identical}")
    return identical


def check():
    rows = write_index()
    print_index(rows)
    results = [check_accuracies(rows), check_calibration_overlap(), check_reproducibility()]
    print(f"\nNetwork population check: {'PASS' if all(results) else 'FAIL'}")
    return all(results)


def main():
    NETS_DIR.mkdir(exist_ok=True)
    for dataset in MIN_TEST_ACC:
        make_calibration(dataset)
    train_population()
    import_cbs()
    sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()

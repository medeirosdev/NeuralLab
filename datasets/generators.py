# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Dataset Generators — Toy Datasets for Educational Visualization
# ==============================================================================

import numpy as np


def generate_xor(n_samples=200):
    """Classic XOR problem — 4 clusters, 2 classes."""
    n_per = n_samples // 4
    X = np.vstack([
        np.random.randn(n_per, 2) * 0.25 + [0, 0],
        np.random.randn(n_per, 2) * 0.25 + [1, 1],
        np.random.randn(n_per, 2) * 0.25 + [0, 1],
        np.random.randn(n_per, 2) * 0.25 + [1, 0],
    ])
    y = np.array([0] * n_per + [0] * n_per + [1] * n_per + [1] * n_per,
                  dtype=np.float64).reshape(-1, 1)
    return X, y


def generate_circles(n_samples=300):
    """Concentric circles — 2 classes."""
    n_per = n_samples // 2
    theta_outer = np.random.uniform(0, 2 * np.pi, n_per)
    theta_inner = np.random.uniform(0, 2 * np.pi, n_per)

    r_outer = 1.0 + np.random.randn(n_per) * 0.1
    r_inner = 0.4 + np.random.randn(n_per) * 0.1

    X_outer = np.column_stack([r_outer * np.cos(theta_outer), r_outer * np.sin(theta_outer)])
    X_inner = np.column_stack([r_inner * np.cos(theta_inner), r_inner * np.sin(theta_inner)])

    X = np.vstack([X_outer, X_inner])
    y = np.array([0] * n_per + [1] * n_per, dtype=np.float64).reshape(-1, 1)
    return X, y


def generate_moons(n_samples=300):
    """Two interleaving crescents — 2 classes."""
    n_per = n_samples // 2
    theta1 = np.linspace(0, np.pi, n_per)
    theta2 = np.linspace(0, np.pi, n_per)

    X1 = np.column_stack([np.cos(theta1), np.sin(theta1)]) + np.random.randn(n_per, 2) * 0.1
    X2 = np.column_stack([np.cos(theta2) + 0.5, -np.sin(theta2) + 0.5]) + np.random.randn(n_per, 2) * 0.1

    X = np.vstack([X1, X2])
    y = np.array([0] * n_per + [1] * n_per, dtype=np.float64).reshape(-1, 1)
    return X, y


def generate_spiral(n_samples=300, n_classes=2):
    """Spiral dataset — n_classes interleaved spirals."""
    n_per = n_samples // n_classes
    X_list = []
    y_list = []

    for c in range(n_classes):
        theta = np.linspace(c * 4, (c + 1) * 4, n_per) + np.random.randn(n_per) * 0.2
        r = np.linspace(0.2, 1.0, n_per)
        x1 = r * np.cos(theta)
        x2 = r * np.sin(theta)
        X_list.append(np.column_stack([x1, x2]))
        y_list.extend([c] * n_per)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float64).reshape(-1, 1)
    return X, y


def generate_gaussian(n_samples=300, n_clusters=3):
    """Gaussian blobs — configurable number of clusters."""
    n_per = n_samples // n_clusters
    X_list = []
    y_list = []

    # Generate cluster centers spread around a circle
    for c in range(n_clusters):
        angle = 2 * np.pi * c / n_clusters
        center = [2 * np.cos(angle), 2 * np.sin(angle)]
        points = np.random.randn(n_per, 2) * 0.4 + center
        X_list.append(points)
        y_list.extend([c] * n_per)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float64).reshape(-1, 1)
    return X, y


# ─── Dataset Registry ────────────────────────────────────────────────────────

DATASETS = {
    "xor": {
        "generator": generate_xor,
        "input_dim": 2,
        "output_dim": 1,
        "task": "binary",
        "default_loss": "binary_cross_entropy",
        "default_output_act": "sigmoid",
    },
    "circles": {
        "generator": generate_circles,
        "input_dim": 2,
        "output_dim": 1,
        "task": "binary",
        "default_loss": "binary_cross_entropy",
        "default_output_act": "sigmoid",
    },
    "moons": {
        "generator": generate_moons,
        "input_dim": 2,
        "output_dim": 1,
        "task": "binary",
        "default_loss": "binary_cross_entropy",
        "default_output_act": "sigmoid",
    },
    "spiral": {
        "generator": lambda n=300: generate_spiral(n, n_classes=3),
        "input_dim": 2,
        "output_dim": 3,
        "task": "multiclass",
        "default_loss": "cross_entropy",
        "default_output_act": "softmax",
    },
    "gaussian": {
        "generator": lambda n=300: generate_gaussian(n, n_clusters=3),
        "input_dim": 2,
        "output_dim": 3,
        "task": "multiclass",
        "default_loss": "cross_entropy",
        "default_output_act": "softmax",
    },
    "mnist": {
        "generator": None,  # Handled separately
        "input_dim": 784,
        "output_dim": 10,
        "task": "multiclass",
        "default_loss": "cross_entropy",
        "default_output_act": "softmax",
    },
}


def get_dataset(name, n_samples=300):
    """Get a dataset by name. Returns (X, y, info)."""
    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASETS.keys())}")

    info = DATASETS[name]

    if name == "mnist":
        return load_mnist()

    X, y = info["generator"](n_samples)
    return X, y, info


def list_datasets():
    """Return available dataset names."""
    return list(DATASETS.keys())


# ─── MNIST Loader ─────────────────────────────────────────────────────────────

_mnist_cache = {}


def load_mnist():
    """Load MNIST using torchvision. Returns (X, y, info)."""
    if "train" in _mnist_cache:
        return _mnist_cache["train"]

    try:
        import torchvision
        import torchvision.transforms as transforms
        import os

        data_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(data_dir, exist_ok=True)

        train_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=True, download=True,
            transform=transforms.ToTensor()
        )

        # Convert to numpy — use a subset for interactive speed
        n_samples = 5000  # Use 5k for interactive mode
        X = train_dataset.data[:n_samples].numpy().reshape(n_samples, -1).astype(np.float64) / 255.0
        y = train_dataset.targets[:n_samples].numpy().reshape(-1, 1).astype(np.float64)

        info = DATASETS["mnist"]
        result = (X, y, info)
        _mnist_cache["train"] = result
        return result

    except Exception as e:
        print(f"Error loading MNIST: {e}")
        # Fallback: generate random digit-like data
        X = np.random.rand(1000, 784)
        y = np.random.randint(0, 10, (1000, 1)).astype(np.float64)
        info = DATASETS["mnist"]
        return X, y, info


def get_mnist_sample(digit=None):
    """Get a single MNIST sample, optionally of a specific digit."""
    X, y, _ = load_mnist()
    if digit is not None:
        mask = y.flatten() == digit
        indices = np.where(mask)[0]
        if len(indices) > 0:
            idx = np.random.choice(indices)
            return X[idx], y[idx]
    idx = np.random.randint(len(X))
    return X[idx], y[idx]

# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# PyTorch Mirror Network — For Validation & Alternative Mode
# ==============================================================================

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


class PyTorchNetwork:
    """
    PyTorch-based neural network that mirrors the NumPy implementation.
    Used for:
      1. Validation — ensure NumPy results match
      2. Alternative mode — train faster (especially MNIST)
    """

    def __init__(self):
        if not PYTORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed.")

        self.model = None
        self.optimizer = None
        self.loss_fn = None
        self.device = torch.device("cpu")

        self.epoch = 0
        self.loss_history = []
        self.accuracy_history = []

    def build(self, layer_sizes, activations):
        """Build a PyTorch Sequential model matching the given architecture."""
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

            act = activations[i + 1] if i + 1 < len(activations) else "relu"
            act_module = self._get_activation_module(act)
            if act_module is not None:
                layers.append(act_module)

        self.model = nn.Sequential(*layers).to(self.device)
        self._layer_sizes = list(layer_sizes)
        self._layer_activations = list(activations)

    def _get_activation_module(self, name):
        mapping = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.01),
            "sigmoid": nn.Sigmoid(),
            "tanh": nn.Tanh(),
            "softmax": nn.Softmax(dim=1),
            "linear": None,
            "none": None,
        }
        return mapping.get(name.lower(), nn.ReLU())

    def from_numpy_network(self, np_network):
        """Copy architecture and weights from a NumPy NeuralNetwork."""
        self.build(np_network.layer_sizes, np_network.layer_activations)

        # Copy weights
        linear_idx = 0
        for module in self.model:
            if isinstance(module, nn.Linear):
                if linear_idx < len(np_network.layers):
                    np_layer = np_network.layers[linear_idx]
                    module.weight.data = torch.tensor(
                        np_layer.weights.T, dtype=torch.float32
                    ).to(self.device)
                    module.bias.data = torch.tensor(
                        np_layer.biases.flatten(), dtype=torch.float32
                    ).to(self.device)
                    linear_idx += 1

    def set_loss(self, loss_name):
        mapping = {
            "mse": nn.MSELoss(),
            "cross_entropy": nn.CrossEntropyLoss(),
            "binary_cross_entropy": nn.BCELoss(),
        }
        self.loss_fn = mapping.get(loss_name, nn.MSELoss())

    def set_optimizer(self, optimizer_name, learning_rate=0.01):
        if self.model is None:
            return
        mapping = {
            "sgd": lambda: optim.SGD(self.model.parameters(), lr=learning_rate),
            "sgd_momentum": lambda: optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9),
            "adam": lambda: optim.Adam(self.model.parameters(), lr=learning_rate),
        }
        factory = mapping.get(optimizer_name, mapping["adam"])
        self.optimizer = factory()

    def forward(self, X):
        """Forward pass."""
        self.model.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
            output = self.model(x_tensor)
            return output.cpu().numpy()

    def train_step(self, X, y):
        """One training step."""
        self.model.train()
        x_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y, dtype=torch.float32).to(self.device)

        # Adjust target shape for cross-entropy
        if isinstance(self.loss_fn, nn.CrossEntropyLoss):
            y_tensor = y_tensor.long().squeeze()

        self.optimizer.zero_grad()
        output = self.model(x_tensor)
        loss = self.loss_fn(output, y_tensor)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def train_epoch(self, X, y, batch_size=None):
        """Train one epoch."""
        n_samples = X.shape[0]

        if batch_size is None or batch_size >= n_samples:
            loss = self.train_step(X, y)
            self.epoch += 1
            self.loss_history.append(loss)
            return loss

        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            loss = self.train_step(X_shuffled[start:end], y_shuffled[start:end])
            total_loss += loss
            n_batches += 1

        avg_loss = total_loss / n_batches
        self.epoch += 1
        self.loss_history.append(avg_loss)
        return avg_loss

    def predict(self, X):
        return self.forward(X)

    def compute_accuracy(self, X, y):
        output = self.forward(X)
        if output.shape[1] == 1:
            predictions = (output > 0.5).astype(int)
            targets = y.reshape(-1, 1).astype(int)
        else:
            predictions = np.argmax(output, axis=1)
            targets = y.flatten().astype(int)
        return np.mean(predictions.flatten() == targets.flatten())

    def reset_weights(self):
        """Reset all weights."""
        for module in self.model:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        self.epoch = 0
        self.loss_history = []
        self.accuracy_history = []

    def reset_training(self):
        self.epoch = 0
        self.loss_history = []
        self.accuracy_history = []

    # ─── Comparison ───────────────────────────────────────────────────────

    def compare_forward(self, np_network, X):
        """Compare forward pass output between NumPy and PyTorch networks."""
        # Sync weights from NumPy to PyTorch
        self.from_numpy_network(np_network)

        np_output = np_network.predict(X)
        pt_output = self.forward(X)

        diff = np.abs(np_output - pt_output)
        return {
            "numpy_output": np_output,
            "pytorch_output": pt_output,
            "max_diff": np.max(diff),
            "mean_diff": np.mean(diff),
            "match": np.allclose(np_output, pt_output, atol=1e-5),
        }

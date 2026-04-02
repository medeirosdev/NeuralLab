# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Neural Network — NumPy Implementation (From Scratch)
# ==============================================================================

import numpy as np
from engine.layers import DenseLayer
from engine.losses import get_loss
from engine.optimizers import get_optimizer


class NeuralNetwork:
    """
    A fully-connected neural network built from scratch with NumPy.

    Supports dynamic architecture modification, full forward/backward pass,
    and exposes all intermediate values for educational visualization.
    """

    def __init__(self):
        self.layers = []
        self._layer_sizes = []  # track [input, hidden..., output] sizes
        self._layer_activations = []

        # Training state
        self.loss_fn = None
        self.optimizer = None
        self.epoch = 0
        self.loss_history = []
        self.accuracy_history = []
        self.gradient_norm_history = []   # list of [norm_layer0, norm_layer1, ...]

    # ─── Architecture ─────────────────────────────────────────────────────

    def build(self, layer_sizes, activations):
        """
        Build network from layer sizes and activation specs.

        layer_sizes: [input_dim, hidden1, ..., output_dim]
        activations: ["none", "relu", ..., "sigmoid"]  (one per layer)
        """
        self.layers = []
        self._layer_sizes = list(layer_sizes)
        self._layer_activations = list(activations)

        for i in range(len(layer_sizes) - 1):
            act = activations[i + 1] if i + 1 < len(activations) else "relu"
            layer = DenseLayer(layer_sizes[i], layer_sizes[i + 1], activation=act)
            self.layers.append(layer)

    def add_layer(self, units, activation="relu", position=None):
        """
        Add a hidden layer. Position is index in layer_sizes (1-based for hidden).
        If None, adds before the output layer.
        """
        if position is None:
            position = len(self._layer_sizes) - 1  # before output

        # Insert into sizes
        self._layer_sizes.insert(position, units)
        self._layer_activations.insert(position, activation)

        # Rebuild all layers (simplest approach for dynamic modification)
        self.build(self._layer_sizes, self._layer_activations)

    def remove_layer(self, position):
        """Remove a hidden layer by position in layer_sizes."""
        if position <= 0 or position >= len(self._layer_sizes) - 1:
            return  # Can't remove input or output
        self._layer_sizes.pop(position)
        self._layer_activations.pop(position)
        self.build(self._layer_sizes, self._layer_activations)

    def set_neurons(self, layer_index, count):
        """Set the number of neurons in a specific layer."""
        if 0 <= layer_index < len(self._layer_sizes):
            self._layer_sizes[layer_index] = count
            self.build(self._layer_sizes, self._layer_activations)

    def set_activation(self, layer_index, activation_name):
        """Change the activation function of a layer."""
        if 0 < layer_index < len(self._layer_activations):
            self._layer_activations[layer_index] = activation_name
            if layer_index - 1 < len(self.layers):
                self.layers[layer_index - 1].set_activation(activation_name)

    @property
    def layer_sizes(self):
        return list(self._layer_sizes)

    @property
    def layer_activations(self):
        return list(self._layer_activations)

    @property
    def total_params(self):
        return sum(
            l.input_size * l.output_size + l.output_size
            for l in self.layers
        )

    # ─── Forward / Backward ───────────────────────────────────────────────

    def forward(self, X):
        """
        Forward pass through all layers.
        X: (batch_size, input_size)
        Returns: output of last layer
        """
        self._input = X.copy()
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, loss_grad):
        """
        Backward pass through all layers (reverse order).
        loss_grad: gradient from loss function
        """
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def train_step(self, X, y):
        """
        One complete training step: forward → loss → backward → update.
        Returns: loss value
        """
        # Forward
        output = self.forward(X)

        # Loss
        loss_val = self.loss_fn.forward(output, y)

        # Backward
        loss_grad = self.loss_fn.backward()
        self.backward(loss_grad)

        # Update weights
        self.optimizer.step(self.layers)

        return loss_val

    def train_epoch(self, X, y, batch_size=None):
        """
        Train one full epoch, optionally with mini-batches.
        Returns: average loss for the epoch
        """
        n_samples = X.shape[0]

        if batch_size is None or batch_size >= n_samples:
            loss = self.train_step(X, y)
            self.epoch += 1
            self.loss_history.append(loss)
            self._record_gradient_norms()
            return loss

        # Shuffle data
        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            loss = self.train_step(X_batch, y_batch)
            total_loss += loss
            n_batches += 1

        avg_loss = total_loss / n_batches
        self.epoch += 1
        self.loss_history.append(avg_loss)
        self._record_gradient_norms()
        return avg_loss

    def predict(self, X):
        """Inference — forward pass without gradient tracking."""
        return self.forward(X)

    def compute_accuracy(self, X, y):
        """Compute classification accuracy."""
        output = self.predict(X)
        if output.shape[1] == 1:
            # Binary classification
            predictions = (output > 0.5).astype(int)
            targets = y.reshape(-1, 1).astype(int)
        else:
            # Multi-class
            predictions = np.argmax(output, axis=1)
            targets = y.flatten().astype(int) if y.ndim > 1 and y.shape[1] == 1 else y.flatten().astype(int)
            if y.ndim == 2 and y.shape[1] > 1:
                targets = np.argmax(y, axis=1)

        accuracy = np.mean(predictions.flatten() == targets.flatten())
        return accuracy

    # ─── Setup ────────────────────────────────────────────────────────────

    def set_loss(self, loss_name):
        self.loss_fn = get_loss(loss_name)

    def set_optimizer(self, optimizer_name, learning_rate=0.01):
        self.optimizer = get_optimizer(optimizer_name, learning_rate)

    def _record_gradient_norms(self):
        """Store L2 norm of dW for each layer after a training step."""
        norms = []
        for layer in self.layers:
            if layer.dW is not None:
                norms.append(float(np.linalg.norm(layer.dW)))
            else:
                norms.append(0.0)
        if norms:
            self.gradient_norm_history.append(norms)
            # Keep at most 500 entries to avoid unbounded memory
            if len(self.gradient_norm_history) > 500:
                self.gradient_norm_history = self.gradient_norm_history[-500:]

    def run_lr_finder(self, X, y, batch_size=32, num_steps=80,
                      start_lr=1e-6, end_lr=1.0):
        """
        LR range test: gradually increase LR and record smoothed loss.
        Returns list of (lr, loss) pairs. Restores original weights after.
        """
        from engine.optimizers import SGD

        # Save weights and biases
        saved_w = [l.weights.copy() for l in self.layers]
        saved_b = [l.biases.copy() for l in self.layers]
        saved_opt = self.optimizer

        # Use a clean SGD for controlled LR sweep
        self.optimizer = SGD(learning_rate=start_lr)

        lr_mult = (end_lr / start_lr) ** (1.0 / num_steps)
        current_lr = start_lr
        results = []
        smoothed = None
        best = float("inf")
        beta = 0.98

        for step in range(num_steps):
            self.optimizer.learning_rate = current_lr
            idx = np.random.choice(X.shape[0], min(batch_size, X.shape[0]), replace=False)
            loss = self.train_step(X[idx], y[idx])

            smoothed = beta * (smoothed if smoothed is not None else loss) + (1 - beta) * loss
            debiased = smoothed / (1 - beta ** (step + 1))
            results.append((current_lr, debiased))

            if debiased < best:
                best = debiased
            if step > 10 and debiased > 5 * best:
                break

            current_lr *= lr_mult

        # Restore everything
        for i, layer in enumerate(self.layers):
            layer.weights = saved_w[i]
            layer.biases = saved_b[i]
            layer.dW = None
            layer.db = None
        self.optimizer = saved_opt

        return results

    def reset_weights(self):
        """Re-initialize all weights."""
        for layer in self.layers:
            layer.reset_weights()
        self.epoch = 0
        self.loss_history = []
        self.accuracy_history = []
        self.gradient_norm_history = []
        if self.optimizer:
            self.optimizer.reset()

    def reset_training(self):
        """Reset training state but keep weights."""
        self.epoch = 0
        self.loss_history = []
        self.accuracy_history = []
        if self.optimizer:
            self.optimizer.reset()

    # ─── Snapshot for Visualization ───────────────────────────────────────

    def get_snapshot(self):
        """
        Return complete network state for visualization.
        Includes all weights, activations, and gradients.
        """
        snapshot = {
            "layer_sizes": self._layer_sizes.copy(),
            "layer_activations": self._layer_activations.copy(),
            "epoch": self.epoch,
            "total_params": self.total_params,
            "layers": [],
        }

        for i, layer in enumerate(self.layers):
            snapshot["layers"].append(layer.get_snapshot())

        if self.loss_history:
            snapshot["last_loss"] = self.loss_history[-1]

        return snapshot

    def get_layer_snapshot(self, layer_index):
        """Get snapshot of a single layer."""
        if 0 <= layer_index < len(self.layers):
            return self.layers[layer_index].get_snapshot()
        return None

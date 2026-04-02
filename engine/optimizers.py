# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Optimizers — NumPy Implementation
# ==============================================================================

import numpy as np


class Optimizer:
    """Base class for optimizers."""

    name = "base"

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, layers):
        """Update parameters of all layers."""
        raise NotImplementedError

    def reset(self):
        """Reset optimizer state (momentum, etc.)."""
        pass


class SGD(Optimizer):
    """
    Vanilla Stochastic Gradient Descent.
    W = W - lr * dW
    """
    name = "sgd"

    def step(self, layers):
        for layer in layers:
            if layer.dW is not None:
                layer.weights -= self.learning_rate * layer.dW
                layer.biases -= self.learning_rate * layer.db


class SGDMomentum(Optimizer):
    """
    SGD with Momentum.
    v = β * v - lr * dW
    W = W + v
    """
    name = "sgd_momentum"

    def __init__(self, learning_rate=0.01, momentum=0.9):
        super().__init__(learning_rate)
        self.momentum = momentum
        self._velocities = {}

    def step(self, layers):
        for i, layer in enumerate(layers):
            if layer.dW is None:
                continue

            if i not in self._velocities:
                self._velocities[i] = {
                    "vW": np.zeros_like(layer.weights),
                    "vb": np.zeros_like(layer.biases),
                }

            v = self._velocities[i]
            v["vW"] = self.momentum * v["vW"] - self.learning_rate * layer.dW
            v["vb"] = self.momentum * v["vb"] - self.learning_rate * layer.db

            layer.weights += v["vW"]
            layer.biases += v["vb"]

    def reset(self):
        self._velocities = {}


class Adam(Optimizer):
    """
    Adam optimizer.
    m = β₁ * m + (1-β₁) * dW
    v = β₂ * v + (1-β₂) * dW²
    m̂ = m / (1-β₁ᵗ)
    v̂ = v / (1-β₂ᵗ)
    W = W - lr * m̂ / (√v̂ + ε)
    """
    name = "adam"

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._t = 0
        self._moments = {}

    def step(self, layers):
        self._t += 1

        for i, layer in enumerate(layers):
            if layer.dW is None:
                continue

            if i not in self._moments:
                self._moments[i] = {
                    "mW": np.zeros_like(layer.weights),
                    "mb": np.zeros_like(layer.biases),
                    "vW": np.zeros_like(layer.weights),
                    "vb": np.zeros_like(layer.biases),
                }

            m = self._moments[i]

            # Update biased first moment
            m["mW"] = self.beta1 * m["mW"] + (1 - self.beta1) * layer.dW
            m["mb"] = self.beta1 * m["mb"] + (1 - self.beta1) * layer.db

            # Update biased second moment
            m["vW"] = self.beta2 * m["vW"] + (1 - self.beta2) * (layer.dW ** 2)
            m["vb"] = self.beta2 * m["vb"] + (1 - self.beta2) * (layer.db ** 2)

            # Bias correction
            mW_hat = m["mW"] / (1 - self.beta1 ** self._t)
            mb_hat = m["mb"] / (1 - self.beta1 ** self._t)
            vW_hat = m["vW"] / (1 - self.beta2 ** self._t)
            vb_hat = m["vb"] / (1 - self.beta2 ** self._t)

            # Update parameters
            layer.weights -= self.learning_rate * mW_hat / (np.sqrt(vW_hat) + self.epsilon)
            layer.biases -= self.learning_rate * mb_hat / (np.sqrt(vb_hat) + self.epsilon)

    def reset(self):
        self._t = 0
        self._moments = {}


# ─── Registry ────────────────────────────────────────────────────────────────

OPTIMIZERS = {
    "sgd": SGD,
    "sgd_momentum": SGDMomentum,
    "adam": Adam,
}


def get_optimizer(name, learning_rate=0.01):
    """Get an optimizer instance by name."""
    name = name.lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {name}. Available: {list(OPTIMIZERS.keys())}")
    if name == "adam":
        return OPTIMIZERS[name](learning_rate=learning_rate)
    return OPTIMIZERS[name](learning_rate=learning_rate)


def list_optimizers():
    """Return list of available optimizer names."""
    return list(OPTIMIZERS.keys())

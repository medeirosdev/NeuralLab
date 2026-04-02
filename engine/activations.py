# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Activation Functions — NumPy Implementation
# ==============================================================================

import numpy as np


class Activation:
    """Base class for activation functions."""

    name = "base"
    formula = ""

    def forward(self, z):
        """Apply activation. Stores input for backward pass."""
        self._z = z
        return self._forward(z)

    def backward(self, grad_output):
        """Compute gradient through activation."""
        return grad_output * self._derivative(self._z)

    def _forward(self, z):
        raise NotImplementedError

    def _derivative(self, z):
        raise NotImplementedError


class Linear(Activation):
    name = "linear"
    formula = "a = z"

    def _forward(self, z):
        return z.copy()

    def _derivative(self, z):
        return np.ones_like(z)


class ReLU(Activation):
    name = "relu"
    formula = "a = max(0, z)"

    def _forward(self, z):
        return np.maximum(0, z)

    def _derivative(self, z):
        return (z > 0).astype(np.float64)


class LeakyReLU(Activation):
    name = "leaky_relu"
    formula = "a = max(αz, z)"

    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def _forward(self, z):
        return np.where(z > 0, z, self.alpha * z)

    def _derivative(self, z):
        return np.where(z > 0, 1.0, self.alpha)


class Sigmoid(Activation):
    name = "sigmoid"
    formula = "a = 1 / (1 + e^(-z))"

    def _forward(self, z):
        # Numerically stable sigmoid
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def _derivative(self, z):
        s = self._forward(z)
        return s * (1.0 - s)


class Tanh(Activation):
    name = "tanh"
    formula = "a = tanh(z)"

    def _forward(self, z):
        return np.tanh(z)

    def _derivative(self, z):
        t = np.tanh(z)
        return 1.0 - t ** 2


class Softmax(Activation):
    name = "softmax"
    formula = "a_i = e^(z_i) / Σe^(z_j)"

    def forward(self, z):
        self._z = z
        # Numerically stable softmax
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        self._output = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self._output

    def backward(self, grad_output):
        # For softmax + cross-entropy, the gradient is simplified
        # This is the general Jacobian-based gradient
        batch_size = grad_output.shape[0]
        d = np.zeros_like(grad_output)
        for i in range(batch_size):
            s = self._output[i].reshape(-1, 1)
            jacobian = np.diagflat(s) - s @ s.T
            d[i] = jacobian @ grad_output[i]
        return d

    def _forward(self, z):
        pass  # Not used, overridden forward()

    def _derivative(self, z):
        pass  # Not used, overridden backward()


# ─── Registry ────────────────────────────────────────────────────────────────

ACTIVATIONS = {
    "none": Linear,
    "linear": Linear,
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "softmax": Softmax,
}


def get_activation(name):
    """Get an activation function instance by name."""
    name = name.lower()
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation: {name}. Available: {list(ACTIVATIONS.keys())}")
    return ACTIVATIONS[name]()


def list_activations():
    """Return list of available activation names."""
    return list(ACTIVATIONS.keys())

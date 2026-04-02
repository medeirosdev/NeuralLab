# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Loss Functions — NumPy Implementation
# ==============================================================================

import numpy as np


class Loss:
    """Base class for loss functions."""

    name = "base"

    def forward(self, predicted, target):
        raise NotImplementedError

    def backward(self, predicted, target):
        raise NotImplementedError


class MSELoss(Loss):
    """
    Mean Squared Error Loss.
    L = (1/n) * Σ(yᵢ - ŷᵢ)²
    """
    name = "mse"

    def forward(self, predicted, target):
        self._predicted = predicted
        self._target = target
        return np.mean((predicted - target) ** 2)

    def backward(self, predicted=None, target=None):
        p = predicted if predicted is not None else self._predicted
        t = target if target is not None else self._target
        n = p.shape[0]
        return 2.0 * (p - t) / n


class CrossEntropyLoss(Loss):
    """
    Cross-Entropy Loss (works with softmax output).
    L = -(1/n) * Σ Σ yᵢⱼ * log(ŷᵢⱼ)

    For binary classification with sigmoid output, use BinaryCrossEntropyLoss.
    """
    name = "cross_entropy"

    def forward(self, predicted, target):
        self._predicted = predicted
        self._target = target
        # Clip to avoid log(0)
        p_clipped = np.clip(predicted, 1e-12, 1.0 - 1e-12)

        if target.ndim == 1 or (target.ndim == 2 and target.shape[1] == 1):
            # Sparse labels → convert to one-hot
            n_classes = predicted.shape[1]
            target_flat = target.flatten().astype(int)
            one_hot = np.zeros_like(predicted)
            one_hot[np.arange(len(target_flat)), target_flat] = 1.0
            self._target_one_hot = one_hot
        else:
            self._target_one_hot = target

        return -np.mean(np.sum(self._target_one_hot * np.log(p_clipped), axis=1))

    def backward(self, predicted=None, target=None):
        p = predicted if predicted is not None else self._predicted
        p_clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
        n = p.shape[0]
        return (p_clipped - self._target_one_hot) / n


class BinaryCrossEntropyLoss(Loss):
    """
    Binary Cross-Entropy Loss (for sigmoid output).
    L = -(1/n) * Σ [y * log(ŷ) + (1-y) * log(1-ŷ)]
    """
    name = "binary_cross_entropy"

    def forward(self, predicted, target):
        self._predicted = predicted
        self._target = target
        p_clipped = np.clip(predicted, 1e-12, 1.0 - 1e-12)
        return -np.mean(target * np.log(p_clipped) + (1 - target) * np.log(1 - p_clipped))

    def backward(self, predicted=None, target=None):
        p = predicted if predicted is not None else self._predicted
        t = target if target is not None else self._target
        p_clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
        n = p.shape[0]
        return (p_clipped - t) / (p_clipped * (1 - p_clipped)) / n


# ─── Registry ────────────────────────────────────────────────────────────────

LOSSES = {
    "mse": MSELoss,
    "cross_entropy": CrossEntropyLoss,
    "binary_cross_entropy": BinaryCrossEntropyLoss,
}


def get_loss(name):
    """Get a loss function instance by name."""
    name = name.lower()
    if name not in LOSSES:
        raise ValueError(f"Unknown loss: {name}. Available: {list(LOSSES.keys())}")
    return LOSSES[name]()


def list_losses():
    """Return list of available loss names."""
    return list(LOSSES.keys())

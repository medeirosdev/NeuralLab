# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Dense Layer — NumPy Implementation
# ==============================================================================

import numpy as np
from engine.activations import get_activation


class DenseLayer:
    """
    Fully connected (dense) layer with activation function.

    Forward:  z = X @ W + b,  a = activation(z)
    Backward: computes dW, db, dX for gradient descent
    """

    def __init__(self, input_size, output_size, activation="relu"):
        self.input_size = input_size
        self.output_size = output_size

        # Xavier/Glorot initialization
        limit = np.sqrt(6.0 / (input_size + output_size))
        self.weights = np.random.uniform(-limit, limit, (input_size, output_size))
        self.biases = np.zeros((1, output_size))

        # Activation function
        self.activation = get_activation(activation)
        self.activation_name = activation

        # ─── Stored values for visualization ──────────────────────────────
        self.x_input = None       # input to this layer
        self.z_pre = None         # pre-activation (z = Xw + b)
        self.a_post = None        # post-activation (a = act(z))

        # ─── Gradients ───────────────────────────────────────────────────
        self.dW = None            # gradient of loss w.r.t. weights
        self.db = None            # gradient of loss w.r.t. biases
        self.dX = None            # gradient of loss w.r.t. input (for prev layer)

    def forward(self, X):
        """
        Forward pass.
        X: (batch_size, input_size)
        Returns: (batch_size, output_size)
        """
        self.x_input = X.copy()
        self.z_pre = X @ self.weights + self.biases
        self.a_post = self.activation.forward(self.z_pre)
        return self.a_post

    def backward(self, grad_output):
        """
        Backward pass.
        grad_output: gradient from next layer, shape (batch_size, output_size)
        Returns: gradient for previous layer, shape (batch_size, input_size)
        """
        batch_size = grad_output.shape[0]

        # Gradient through activation
        grad_z = self.activation.backward(grad_output)

        # Gradient of weights: dL/dW = X^T @ grad_z
        self.dW = self.x_input.T @ grad_z / batch_size

        # Gradient of biases: dL/db = sum(grad_z) / batch_size
        self.db = np.sum(grad_z, axis=0, keepdims=True) / batch_size

        # Gradient for previous layer: dL/dX = grad_z @ W^T
        self.dX = grad_z @ self.weights.T

        return self.dX

    def set_activation(self, activation_name):
        """Change activation function."""
        self.activation = get_activation(activation_name)
        self.activation_name = activation_name

    def get_info(self):
        """Return layer info for visualization."""
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "activation": self.activation_name,
            "num_params": self.input_size * self.output_size + self.output_size,
            "weights_shape": self.weights.shape,
            "biases_shape": self.biases.shape,
        }

    def get_snapshot(self):
        """Return complete state snapshot for visualization."""
        return {
            "weights": self.weights.copy(),
            "biases": self.biases.copy(),
            "x_input": self.x_input.copy() if self.x_input is not None else None,
            "z_pre": self.z_pre.copy() if self.z_pre is not None else None,
            "a_post": self.a_post.copy() if self.a_post is not None else None,
            "dW": self.dW.copy() if self.dW is not None else None,
            "db": self.db.copy() if self.db is not None else None,
            "activation": self.activation_name,
            "activation_formula": self.activation.formula,
        }

    def reset_weights(self):
        """Re-initialize weights."""
        limit = np.sqrt(6.0 / (self.input_size + self.output_size))
        self.weights = np.random.uniform(-limit, limit, (self.input_size, self.output_size))
        self.biases = np.zeros((1, self.output_size))
        self.dW = None
        self.db = None

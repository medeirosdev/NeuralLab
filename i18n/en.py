# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# English Strings
# ==============================================================================

STRINGS = {
    # ─── General ──────────────────────────────────────────────────────────
    "app_title": "Neural Network Simulator",
    "language": "Language",

    # ─── Panel Sections ──────────────────────────────────────────────────
    "section_architecture": "Architecture",
    "section_training": "Training",
    "section_dataset": "Dataset",
    "section_controls": "Controls",
    "section_info": "Info",
    "section_mode": "Engine Mode",
    "section_visualization": "Visualization",

    # ─── Architecture ────────────────────────────────────────────────────
    "layers": "Layers",
    "neurons": "Neurons",
    "add_layer": "+ Add Layer",
    "remove_layer": "Remove",
    "layer_n": "Layer {n}",
    "input_layer": "Input",
    "output_layer": "Output",
    "hidden_layer": "Hidden {n}",
    "activation": "Activation",

    # ─── Activations ─────────────────────────────────────────────────────
    "act_relu": "ReLU",
    "act_leaky_relu": "Leaky ReLU",
    "act_sigmoid": "Sigmoid",
    "act_tanh": "Tanh",
    "act_softmax": "Softmax",
    "act_linear": "Linear",
    "act_none": "None",

    # ─── Training ────────────────────────────────────────────────────────
    "learning_rate": "Learning Rate",
    "optimizer": "Optimizer",
    "loss_function": "Loss Function",
    "batch_size": "Batch Size",
    "epochs": "Epochs",
    "opt_sgd": "SGD",
    "opt_sgd_momentum": "SGD + Momentum",
    "opt_adam": "Adam",
    "loss_mse": "MSE",
    "loss_cross_entropy": "Cross-Entropy",

    # ─── Datasets ────────────────────────────────────────────────────────
    "dataset_xor": "XOR",
    "dataset_circles": "Circles",
    "dataset_moons": "Moons",
    "dataset_spiral": "Spiral",
    "dataset_gaussian": "Gaussian Blobs",
    "dataset_mnist": "MNIST Digits",
    "loading_mnist": "Downloading MNIST...",
    "samples": "Samples",

    # ─── Controls ────────────────────────────────────────────────────────
    "train": "Train",
    "stop": "Stop",
    "step": "Step",
    "reset": "Reset",
    "reset_weights": "Reset Weights",
    "pause": "Pause",
    "resume": "Resume",
    "predict": "Predict",
    "speed": "Speed",
    "auto_train": "Auto Train",

    # ─── Info ────────────────────────────────────────────────────────────
    "epoch": "Epoch",
    "loss": "Loss",
    "accuracy": "Accuracy",
    "total_params": "Parameters",
    "training_time": "Time",
    "status_idle": "Idle",
    "status_training": "Training...",
    "status_done": "Done",
    "status_paused": "Paused",

    # ─── Mode ────────────────────────────────────────────────────────────
    "mode_numpy": "NumPy (From Scratch)",
    "mode_pytorch": "PyTorch",
    "compare_results": "Compare Results",
    "validation_match": "✓ Results match!",
    "validation_mismatch": "✗ Results differ!",

    # ─── Visualization ───────────────────────────────────────────────────
    "show_weights": "Show Weights",
    "show_gradients": "Show Gradients",
    "show_activations": "Show Activations",
    "animate_forward": "Animate Forward",
    "animate_backward": "Animate Backward",
    "decision_boundary": "Decision Boundary",
    "step_by_step": "Step-by-Step Mode",

    # ─── Tooltips ────────────────────────────────────────────────────────
    "tooltip_neuron": "Neuron {layer},{index}",
    "tooltip_pre_activation": "z = Σ(wᵢxᵢ) + b",
    "tooltip_post_activation": "a = {fn}(z)",
    "tooltip_weight": "w = {value:.4f}",
    "tooltip_gradient": "∂L/∂w = {value:.6f}",
    "tooltip_bias": "b = {value:.4f}",

    # ─── Modals ──────────────────────────────────────────────────────────
    "modal_compare_title": "NumPy vs PyTorch Comparison",
    "modal_input_title": "Custom Input",
    "modal_help_title": "Keyboard Shortcuts",
    "close": "Close",

    # ─── Help ────────────────────────────────────────────────────────────
    "help_space": "Space — Train / Pause",
    "help_s": "S — Single Step",
    "help_r": "R — Reset Weights",
    "help_l": "L — Toggle Language",
    "help_m": "M — Toggle NumPy/PyTorch",
    "help_h": "H — Show Help",
    "help_esc": "Esc — Close Modal",
    "help_scroll": "Scroll — Zoom Network",
}

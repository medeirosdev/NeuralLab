# Neural Network Simulator

An interactive, educational neural network simulator with real-time visualization of training dynamics, network architecture, weight distributions, gradient flow, and decision boundaries. Built from scratch in Python using NumPy and Pygame, with optional PyTorch backend.

**Author:** Guilherme de Medeiros Ellena  
**Institution:** IMECC — Institute of Mathematics, Statistics and Scientific Computing, UNICAMP  
**License:** MIT

---

## Overview

This project aims to make the internals of neural networks visible and tangible. Every forward pass, every weight update, every gradient flowing backward can be observed in real time. It is designed as an educational tool for students and researchers who want to build intuition about deep learning — not just use it as a black box.

The entire learning algorithm (forward pass, backpropagation, SGD, Adam) is implemented from scratch in NumPy, with no deep learning framework dependency. An optional PyTorch backend is provided for comparison.

---

## Screenshots

The interface is divided into three areas:

- **Left/center canvas** — live neural network graph with color-coded neurons and weighted connections
- **Bottom strip** — real-time loss curve, accuracy curve, and decision boundary visualization
- **Right panel** — scrollable control panel with all training parameters, architecture editor, and analysis tools

---

## Features

### Network Visualization
- Live graph rendering of all layers, neurons, and weighted connections
- Neurons are color-coded by activation value (blue = inactive, orange = active)
- Connections are color-coded by weight sign and magnitude (blue = positive, red = negative, thickness = magnitude)
- Glow effect on hovered neurons with a tooltip showing pre-activation `z`, post-activation `a`, bias, and gradient magnitude

### Training Controls
- Start, pause, resume, and single-step training
- Adjustable learning rate (log scale, 0.0001 to 1.0)
- Adjustable training speed (1x to 10x steps per frame)
- Adjustable batch size (1 to 256)
- Optimizers: SGD, SGD with Momentum, Adam
- Loss functions: MSE, Binary Cross-Entropy, Cross-Entropy

### Architecture Editor
- Add and remove hidden layers at runtime
- Adjust neuron count per layer (1 to 128)
- Change activation function per layer: None, ReLU, Leaky ReLU, Sigmoid, Tanh, Softmax
- Network supports up to 10 layers total
- Architecture changes take effect immediately without restarting

### Datasets
| Dataset | Type | Inputs | Classes | Notes |
|---|---|---|---|---|
| XOR | Binary | 2 | 2 | Classic non-linearly separable problem |
| Circles | Binary | 2 | 2 | Concentric rings, requires curved boundary |
| Moons | Binary | 2 | 2 | Interleaving crescents, S-shaped boundary |
| Spiral | Multi-class | 2 | 3 | Highly non-linear, requires deeper networks |
| Gaussian | Multi-class | 2 | 3 | Separable blobs, good for optimizer comparison |
| MNIST | Multi-class | 784 | 10 | Real handwritten digit images (5000 samples) |

### Real-time Charts
- **Loss curve** — scrolling chart with area fill and color-coded health indicator
- **Accuracy curve** — scrolling chart with area fill
- **Decision boundary** — live heatmap with data point overlay (2D datasets only)

### Analysis Tools (press keys or click panel buttons)

| Tool | Key | Description |
|---|---|---|
| Weight Histogram | `W` | Distribution of weights per layer. Detects dead weights (mean abs < 0.005), weak weights (< 0.05), healthy weights. Color-coded bars (blue = positive, red = negative). |
| Confusion Matrix | `C` | N×N classification accuracy grid. Green diagonal = correct predictions, red off-diagonal = errors. Per-class accuracy bars on the side. |
| Gradient Chart | `G` | L2 norm of gradients per layer on a log scale. Threshold markers for vanishing (< 1e-4) and exploding (> 10) gradients. Historical line chart of gradient norms across epochs. |
| Activation Heatmap | `A` | 2D heatmap: columns = layers (Input to Output), rows = neurons. Color follows the same blue-white-orange activation scale used in the network graph. |
| LR Finder | `F` | Runs a learning rate range test from 1e-6 to 1.0 (80 steps). Plots smoothed loss vs LR on a log scale. Marks the suggested LR at the point of steepest descent. Restores original weights automatically. |

### Dual Engine
- **NumPy engine** — fully implemented from scratch: forward pass, backpropagation, all optimizers and loss functions
- **PyTorch engine** — wraps the same architecture using `torch.nn` and autograd
- Toggle between engines at runtime with `M`; weights are synchronized on switch

### Animations
- Particle effects along connections during forward pass (blue) and backward pass (purple)
- Step-by-step mode: pause between each training step and advance manually

### Interface
- English and Brazilian Portuguese (`L` to toggle)
- Scrollable control panel with hover tooltips on all dropdown options (datasets, optimizers, loss functions)
- In-app keyboard shortcut reference (`H`)
- Resizable window (minimum 1024 × 700)
- Dot-grid background, styled layer-type chips, semi-transparent info overlay

---

## Requirements

- Python 3.10 or higher
- `pygame >= 2.5`
- `numpy >= 1.24`
- `torch >= 2.0` *(optional — required only for PyTorch engine)*
- `torchvision >= 0.15` *(optional — required only for MNIST dataset)*

---

## Installation

```bash
git clone https://github.com/your-username/RedeNeuralSimulator.git
cd RedeNeuralSimulator

python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

To install without PyTorch (NumPy engine only):

```bash
pip install pygame numpy
```

---

## Running

```bash
python main.py
```

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Start / Pause training |
| `S` | Single training step |
| `R` | Reset weights |
| `L` | Toggle language (EN / PT-BR) |
| `M` | Toggle engine (NumPy / PyTorch) |
| `H` | Show / hide help modal |
| `W` | Open weight histogram |
| `C` | Open confusion matrix |
| `G` | Open gradient chart |
| `A` | Open activation heatmap |
| `F` | Run LR Finder and open results |
| `Esc` | Close any open modal |
| `Scroll` | Scroll control panel |

---

## Project Structure

```
RedeNeuralSimulator/
├── main.py                         Entry point
├── app.py                          Central application controller and render loop
├── config.py                       Global constants, colors, layout sizes
├── requirements.txt
├── LICENSE
│
├── engine/
│   ├── network.py                  NumPy neural network (forward, backward, LR finder)
│   ├── pytorch_network.py          PyTorch wrapper
│   ├── layers.py                   Dense layer with forward/backward pass
│   ├── activations.py              ReLU, Leaky ReLU, Sigmoid, Tanh, Softmax
│   ├── losses.py                   MSE, Binary Cross-Entropy, Cross-Entropy
│   └── optimizers.py               SGD, SGD+Momentum, Adam
│
├── visualization/
│   ├── network_view.py             Neural network graph renderer
│   ├── animation.py                Forward/backward particle animations
│   ├── charts.py                   Loss, accuracy, and decision boundary charts
│   ├── analysis.py                 Weight histogram, confusion matrix, gradient chart,
│   │                               activation heatmap, LR finder visualizations
│   └── theme.py                    Color utilities, font manager, shared draw helpers
│
├── ui/
│   ├── panel.py                    Right-side scrollable control panel
│   └── widgets.py                  Button, Slider, Dropdown (with tooltips), Toggle, NumberInput
│
├── datasets/
│   └── generators.py               XOR, Circles, Moons, Spiral, Gaussian, MNIST loader
│
└── i18n/
    ├── en.py                       English strings
    └── pt_br.py                    Brazilian Portuguese strings
```

---

## Architecture

The application follows a clean MVC-like separation:

- **`App`** (`app.py`) is the central controller. It owns all subsystems and drives the main loop at 60 FPS.
- **Engine** (`engine/`) handles all numerical computation. After each training step it exposes a `get_snapshot()` dict of the full network state (weights, biases, pre/post activations, gradients) so the visualizer can consume it without coupling to the engine internals.
- **Visualization** (`visualization/`) is purely stateless rendering. It reads snapshots and draws to a Pygame surface; it never mutates any state.
- **UI** (`ui/`) manages widget state and fires typed callbacks into `App` when the user interacts.
- **Datasets** (`datasets/`) are pure functions that return NumPy arrays; no state.

This separation means the engine can be swapped (NumPy ↔ PyTorch) without changing any visualization or UI code.

### NumPy Engine

The NumPy engine implements the full deep learning stack from scratch:

- **Forward pass** — `z = X @ W + b`, `a = activation(z)` per layer
- **Backward pass** — chain rule: `dW = X.T @ dz / batch_size`, `dX = dz @ W.T`
- **Xavier initialization** — `limit = sqrt(6 / (fan_in + fan_out))`
- **Adam** — bias-corrected first and second moment estimates
- **LR Finder** — exponential LR sweep with exponential moving average loss smoothing

---

## Educational Use

This simulator is intended as a companion to courses on machine learning and neural networks. Suggested experiments:

1. **XOR with 0 hidden layers** — observe that a linear network cannot solve XOR. Add one hidden layer and watch it converge.
2. **Vanishing gradients** — use Sigmoid activation on a deep network and open the Gradient Chart `[G]` to see gradient norms collapse toward the input layers.
3. **Dead neurons** — train with a very high learning rate and ReLU; open the Weight Histogram `[W]` to see weights cluster near zero.
4. **Optimizer comparison** — switch between SGD and Adam on the Spiral dataset and compare convergence speed.
5. **LR Finder** — press `[F]` before training to find a good learning rate automatically.
6. **Decision boundary evolution** — use the Moons or Spiral dataset and watch the boundary adapt in real time.

---

## Contributing

Contributions are welcome. Please open an issue before submitting a pull request for significant changes.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

Copyright (c) 2026 Guilherme de Medeiros Ellena — IMECC, UNICAMP

# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Neural Network Simulator — Global Configuration
# ==============================================================================

import os

# ─── Window ───────────────────────────────────────────────────────────────────
WINDOW_WIDTH = 1440
WINDOW_HEIGHT = 900
FPS = 60
WINDOW_TITLE = "Neural Network Simulator"
RESIZABLE = True
MIN_WIDTH = 1024
MIN_HEIGHT = 700

# ─── Layout ───────────────────────────────────────────────────────────────────
PANEL_WIDTH = 320
CHART_HEIGHT = 200
NETWORK_AREA_PADDING = 40

# ─── Theme Colors (Dark) ─────────────────────────────────────────────────────
class Colors:
    # Backgrounds
    BG_PRIMARY = (13, 17, 23)          # #0D1117
    BG_SECONDARY = (22, 27, 34)        # #161B22
    BG_TERTIARY = (33, 38, 45)         # #21262D
    BG_PANEL = (22, 27, 34)            # #161B22
    BG_HOVER = (48, 54, 61)            # #30363D

    # Borders
    BORDER = (48, 54, 61)              # #30363D
    BORDER_LIGHT = (68, 76, 86)        # #444C56

    # Text
    TEXT_PRIMARY = (230, 237, 243)      # #E6EDF3
    TEXT_SECONDARY = (139, 148, 158)    # #8B949E
    TEXT_MUTED = (110, 118, 129)        # #6E7681

    # Accents
    ACCENT_BLUE = (88, 166, 255)       # #58A6FF
    ACCENT_GREEN = (63, 185, 80)       # #3FB950
    ACCENT_ORANGE = (247, 129, 102)    # #F78166
    ACCENT_RED = (248, 81, 73)         # #F85149
    ACCENT_PURPLE = (188, 140, 255)    # #BC8CFF
    ACCENT_YELLOW = (210, 153, 34)     # #D29922
    ACCENT_CYAN = (57, 211, 211)       # #39D3D3

    # Neurons
    NEURON_INACTIVE = (31, 111, 235)   # #1F6FEB
    NEURON_ACTIVE = (240, 136, 62)     # #F0883E
    NEURON_BORDER = (88, 166, 255)     # #58A6FF
    NEURON_GLOW = (88, 166, 255, 60)   # blue glow with alpha

    # Weights
    WEIGHT_POSITIVE = (88, 166, 255)   # blue
    WEIGHT_NEGATIVE = (248, 81, 73)    # red
    WEIGHT_ZERO = (68, 76, 86)         # gray

    # Gradients (backprop)
    GRADIENT_COLOR = (188, 140, 255)   # purple
    GRADIENT_GLOW = (188, 140, 255, 60)

    # Charts
    CHART_BG = (13, 17, 23)
    CHART_GRID = (33, 38, 45)
    CHART_LINE_LOSS = (248, 81, 73)
    CHART_LINE_ACC = (63, 185, 80)

    # Particles
    PARTICLE_FORWARD = (88, 166, 255)
    PARTICLE_BACKWARD = (188, 140, 255)

    # Buttons
    BTN_PRIMARY = (35, 134, 54)        # green
    BTN_PRIMARY_HOVER = (46, 160, 67)
    BTN_DANGER = (218, 54, 51)         # red
    BTN_DANGER_HOVER = (248, 81, 73)
    BTN_SECONDARY = (48, 54, 61)
    BTN_SECONDARY_HOVER = (68, 76, 86)


# ─── Fonts ────────────────────────────────────────────────────────────────────
FONT_DIR = os.path.join(os.path.dirname(__file__), "assets", "fonts")
FONT_SIZES = {
    "title": 28,
    "heading": 22,
    "subheading": 18,
    "body": 15,
    "small": 13,
    "tiny": 11,
    "math": 14,
}

# ─── Network Defaults ────────────────────────────────────────────────────────
DEFAULT_LAYERS = [2, 4, 4, 1]   # input=2, 2 hidden of 4, output=1
DEFAULT_ACTIVATIONS = ["none", "relu", "relu", "sigmoid"]
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_OPTIMIZER = "adam"
DEFAULT_LOSS = "mse"
DEFAULT_DATASET = "xor"
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 1000

MAX_LAYERS = 10
MAX_NEURONS_PER_LAYER = 128
MIN_NEURONS_PER_LAYER = 1

# ─── Animation ────────────────────────────────────────────────────────────────
ANIMATION_SPEED_DEFAULT = 1.0
ANIMATION_SPEED_MIN = 0.1
ANIMATION_SPEED_MAX = 5.0
PARTICLE_COUNT = 8
PARTICLE_SPEED = 4.0
PULSE_DURATION = 0.5  # seconds

# ─── Neuron Drawing ──────────────────────────────────────────────────────────
NEURON_RADIUS_MAX = 22
NEURON_RADIUS_MIN = 8
MAX_VISIBLE_NEURONS = 50  # per layer, beyond this use compressed view
CONNECTION_WIDTH_MAX = 4.0
CONNECTION_WIDTH_MIN = 0.5

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "datasets", "data")

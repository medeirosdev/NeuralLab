# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Network View — Draws the Neural Network Graph
# Fixed: single surface for connections (performance), safer array access
# ==============================================================================

import numpy as np
import pygame
from config import (
    Colors, NEURON_RADIUS_MAX, NEURON_RADIUS_MIN,
    MAX_VISIBLE_NEURONS, NETWORK_AREA_PADDING
)
from visualization.theme import (
    activation_color, weight_color, weight_width,
    draw_glow_circle, render_text, get_font, draw_rounded_rect
)


class NetworkView:
    """Renders the neural network architecture with neurons, connections, and labels."""

    def __init__(self):
        self.neuron_positions = []
        self.hovered_neuron = None
        self.hovered_connection = None
        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self._conn_surface = None  # reusable alpha surface for connections

    def compute_layout(self, layer_sizes, area_rect):
        """Compute neuron positions based on network architecture and available area."""
        x, y, w, h = area_rect
        n_layers = len(layer_sizes)
        if n_layers == 0:
            self.neuron_positions = []
            return

        pad = NETWORK_AREA_PADDING
        usable_w = w - 2 * pad
        usable_h = h - 2 * pad - 50  # leave room for labels at bottom

        layer_spacing = usable_w / (n_layers - 1) if n_layers > 1 else 0

        self.neuron_positions = []

        for li, n_neurons in enumerate(layer_sizes):
            layer_x = x + pad + li * layer_spacing

            visible = min(n_neurons, MAX_VISIBLE_NEURONS)
            neuron_spacing = usable_h / (visible + 1) if visible > 0 else usable_h / 2

            positions = []
            for ni in range(visible):
                neuron_y = y + pad + (ni + 1) * neuron_spacing
                positions.append({"x": layer_x, "y": neuron_y, "original_idx": ni})

            if n_neurons > MAX_VISIBLE_NEURONS:
                positions.append({
                    "x": layer_x,
                    "y": y + pad + (visible + 1) * neuron_spacing,
                    "original_idx": -1,
                    "truncated": True,
                    "total": n_neurons,
                })

            self.neuron_positions.append(positions)

    def get_neuron_radius(self, layer_sizes):
        """Compute appropriate neuron radius based on max neurons in any layer."""
        max_neurons = max(min(s, MAX_VISIBLE_NEURONS) for s in layer_sizes) if layer_sizes else 1
        radius = max(NEURON_RADIUS_MIN, min(NEURON_RADIUS_MAX, 200 // (max_neurons + 1)))
        return int(radius * self.zoom)

    def draw(self, surface, snapshot, area_rect, mouse_pos=None):
        """Draw the complete network visualization."""
        if not snapshot or "layer_sizes" not in snapshot:
            return

        layer_sizes = snapshot["layer_sizes"]
        self.compute_layout(layer_sizes, area_rect)

        if not self.neuron_positions:
            return

        radius = self.get_neuron_radius(layer_sizes)
        layers_data = snapshot.get("layers", [])

        self.hovered_neuron = None

        # 1) Draw connections (single alpha surface)
        self._draw_connections(surface, layers_data, radius, area_rect)

        # 2) Draw neurons
        self._draw_neurons(surface, layers_data, layer_sizes, radius, mouse_pos)

        # 3) Draw layer labels
        self._draw_layer_labels(surface, layer_sizes, snapshot, area_rect)

        # 4) Draw tooltip
        if self.hovered_neuron and mouse_pos:
            self._draw_tooltip(surface, mouse_pos, snapshot)

    def _draw_connections(self, surface, layers_data, radius, area_rect):
        """Draw weight connections using a single alpha surface for all of them."""
        # Create/resize reusable alpha surface
        sw, sh = surface.get_size()
        if self._conn_surface is None or self._conn_surface.get_size() != (sw, sh):
            self._conn_surface = pygame.Surface((sw, sh), pygame.SRCALPHA)

        self._conn_surface.fill((0, 0, 0, 0))

        for li in range(len(self.neuron_positions) - 1):
            layer_a = self.neuron_positions[li]
            layer_b = self.neuron_positions[li + 1]

            weights = None
            wmax = 1.0
            if li < len(layers_data) and layers_data[li].get("weights") is not None:
                weights = layers_data[li]["weights"]
                wmax = max(np.max(np.abs(weights)), 0.01)

            for ni_a, pos_a in enumerate(layer_a):
                if pos_a.get("truncated"):
                    continue
                for ni_b, pos_b in enumerate(layer_b):
                    if pos_b.get("truncated"):
                        continue

                    w_val = 0.0
                    if weights is not None and ni_a < weights.shape[0] and ni_b < weights.shape[1]:
                        w_val = weights[ni_a, ni_b]

                    color = weight_color(w_val, wmax)
                    width = max(1, int(weight_width(w_val, wmax) * self.zoom))
                    alpha = max(30, min(220, int(abs(w_val / (wmax + 1e-8)) * 200 + 30)))

                    start = (int(pos_a["x"]), int(pos_a["y"]))
                    end = (int(pos_b["x"]), int(pos_b["y"]))

                    pygame.draw.line(self._conn_surface, (*color, alpha), start, end, width)

        surface.blit(self._conn_surface, (0, 0))

    def _draw_neurons(self, surface, layers_data, layer_sizes, radius, mouse_pos):
        """Draw all neurons with activation-based coloring."""
        for li, layer_positions in enumerate(self.neuron_positions):
            for ni, pos in enumerate(layer_positions):
                if pos.get("truncated"):
                    render_text(surface, f"... +{pos['total'] - MAX_VISIBLE_NEURONS}",
                               (int(pos["x"]) - 20, int(pos["y"]) - 6),
                               color=Colors.TEXT_MUTED, size=11)
                    continue

                center = (int(pos["x"]), int(pos["y"]))

                # Get activation value
                act_value = self._get_activation_value(li, ni, layers_data)

                # Color based on activation
                color = activation_color(act_value, -1.0, 1.0)

                # Check hover
                if mouse_pos:
                    dx = mouse_pos[0] - center[0]
                    dy = mouse_pos[1] - center[1]
                    if dx * dx + dy * dy <= (radius + 4) ** 2:
                        self.hovered_neuron = (li, ni, act_value)
                        draw_glow_circle(surface, Colors.ACCENT_CYAN, center, radius + 2, radius + 14, alpha=60)

                # Draw neuron
                pygame.draw.circle(surface, color, center, radius)
                pygame.draw.circle(surface, Colors.NEURON_BORDER, center, radius, 2)

                # Show value text inside neuron if large enough
                if radius >= 16:
                    val_text = f"{act_value:.2f}"
                    render_text(surface, val_text, center, Colors.TEXT_PRIMARY,
                               size=max(9, radius - 6), center=True)

    def _get_activation_value(self, li, ni, layers_data):
        """Safely get activation value for a neuron."""
        try:
            if li == 0:
                if layers_data and layers_data[0].get("x_input") is not None:
                    inp = layers_data[0]["x_input"]
                    if inp.ndim > 1 and ni < inp.shape[1]:
                        return float(inp[0, ni])
                    elif inp.ndim == 1 and ni < inp.shape[0]:
                        return float(inp[ni])
            elif li - 1 < len(layers_data):
                a_post = layers_data[li - 1].get("a_post")
                if a_post is not None:
                    if a_post.ndim > 1 and ni < a_post.shape[1]:
                        return float(a_post[0, ni])
                    elif a_post.ndim == 1 and ni < a_post.shape[0]:
                        return float(a_post[ni])
        except (IndexError, ValueError):
            pass
        return 0.0

    def _draw_layer_labels(self, surface, layer_sizes, snapshot, area_rect):
        """Draw labels below each layer."""
        activations = snapshot.get("layer_activations", [])

        for li, positions in enumerate(self.neuron_positions):
            if not positions:
                continue

            x = int(positions[0]["x"])
            y_bottom = area_rect[1] + area_rect[3] - 10

            if li == 0:
                label = "Input"
            elif li == len(self.neuron_positions) - 1:
                label = "Output"
            else:
                label = f"Hidden {li}"

            # Chip color per layer type
            if li == 0:
                chip_color = Colors.ACCENT_GREEN
            elif li == len(self.neuron_positions) - 1:
                chip_color = Colors.ACCENT_ORANGE
            else:
                chip_color = Colors.ACCENT_BLUE

            chip_font = get_font(10, bold=True)
            label_w = chip_font.size(label)[0]
            chip_w = label_w + 14
            chip_h = 17
            chip_x = x - chip_w // 2
            chip_y = y_bottom - 38
            chip_surf = pygame.Surface((chip_w, chip_h), pygame.SRCALPHA)
            pygame.draw.rect(chip_surf, (*chip_color, 30), (0, 0, chip_w, chip_h), border_radius=8)
            pygame.draw.rect(chip_surf, (*chip_color, 120), (0, 0, chip_w, chip_h), 1, border_radius=8)
            surface.blit(chip_surf, (chip_x, chip_y))
            render_text(surface, label, (x, chip_y + 2), chip_color, size=10, center=True, bold=True)

            render_text(surface, f"{layer_sizes[li]}",
                       (x, y_bottom - 18),
                       Colors.TEXT_MUTED, size=10, center=True)

            if li < len(activations) and activations[li] != "none":
                render_text(surface, activations[li],
                           (x, y_bottom - 5),
                           Colors.ACCENT_CYAN, size=10, center=True)

    def _draw_tooltip(self, surface, mouse_pos, snapshot):
        """Draw math tooltip when hovering over a neuron."""
        if not self.hovered_neuron:
            return

        li, ni, act_value = self.hovered_neuron
        layers_data = snapshot.get("layers", [])
        activations = snapshot.get("layer_activations", [])

        lines = []
        lines.append(f"Layer {li}, Neuron {ni}")

        if li == 0:
            lines.append(f"Input value: {act_value:.4f}")
        else:
            layer_data = layers_data[li - 1] if li - 1 < len(layers_data) else {}
            z_pre = layer_data.get("z_pre")
            a_post = layer_data.get("a_post")
            act_name = activations[li] if li < len(activations) else "?"

            try:
                if z_pre is not None and z_pre.ndim > 1 and ni < z_pre.shape[1]:
                    lines.append(f"z = Σ(wᵢxᵢ) + b = {z_pre[0, ni]:.4f}")
                if a_post is not None and a_post.ndim > 1 and ni < a_post.shape[1]:
                    lines.append(f"a = {act_name}(z) = {a_post[0, ni]:.4f}")

                biases = layer_data.get("biases")
                if biases is not None and ni < biases.shape[1]:
                    lines.append(f"bias = {biases[0, ni]:.4f}")

                dW = layer_data.get("dW")
                if dW is not None and ni < dW.shape[1]:
                    grad_mag = np.mean(np.abs(dW[:, ni]))
                    lines.append(f"avg |∂L/∂w| = {grad_mag:.6f}")
            except (IndexError, ValueError):
                pass

        # Render tooltip box
        font = get_font(12)
        padding = 10
        line_height = 18
        max_w = max(font.size(line)[0] for line in lines) + padding * 2
        box_h = len(lines) * line_height + padding * 2

        tx = mouse_pos[0] + 15
        ty = mouse_pos[1] - box_h // 2

        # Keep tooltip on screen
        sw, sh = surface.get_size()
        if tx + max_w > sw:
            tx = mouse_pos[0] - max_w - 15
        ty = max(5, min(sh - box_h - 5, ty))

        # Shadow
        shadow_surf = pygame.Surface((max_w + 8, box_h + 8), pygame.SRCALPHA)
        pygame.draw.rect(shadow_surf, (0, 0, 0, 70), (4, 4, max_w, box_h), border_radius=10)
        surface.blit(shadow_surf, (tx - 4, ty - 4))

        tooltip_surf = pygame.Surface((max_w, box_h), pygame.SRCALPHA)
        pygame.draw.rect(tooltip_surf, (18, 24, 32, 240), (0, 0, max_w, box_h), border_radius=8)
        pygame.draw.rect(tooltip_surf, (*Colors.ACCENT_BLUE, 160), (0, 0, max_w, box_h), 1, border_radius=8)
        # Header accent
        pygame.draw.rect(tooltip_surf, (*Colors.ACCENT_BLUE, 30),
                        (0, 0, max_w, line_height + padding), border_radius=8)
        surface.blit(tooltip_surf, (tx, ty))

        for i, line in enumerate(lines):
            color = Colors.ACCENT_CYAN if i == 0 else Colors.TEXT_SECONDARY if i > 0 else Colors.TEXT_PRIMARY
            render_text(surface, line, (tx + padding, ty + padding + i * line_height),
                       color=color, size=12, bold=(i == 0))

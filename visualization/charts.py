# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Charts — Loss, Accuracy, Decision Boundary
# ==============================================================================

import numpy as np
import pygame
from config import Colors
from visualization.theme import render_text, draw_rounded_rect, get_font, lerp_color


class LossChart:
    """Real-time scrolling loss chart."""

    def __init__(self):
        self.max_points = 200

    def draw(self, surface, rect, loss_history, label="Loss"):
        """Draw loss curve."""
        x, y, w, h = rect

        # Background
        draw_rounded_rect(surface, Colors.BG_SECONDARY, rect, radius=8,
                         border=1, border_color=Colors.BORDER)

        if not loss_history:
            render_text(surface, label, (x + 10, y + 6), Colors.TEXT_MUTED, size=12, bold=True)
            render_text(surface, "No data yet", (x + w // 2, y + h // 2),
                       Colors.TEXT_MUTED, size=13, center=True)
            return

        pad = 40
        chart_x = x + pad
        chart_y = y + 24
        chart_w = w - pad - 10
        chart_h = h - 34

        # Title and current value
        render_text(surface, label, (x + 10, y + 6), Colors.TEXT_SECONDARY, size=12, bold=True)
        current_val = loss_history[-1]
        val_color = Colors.ACCENT_GREEN if current_val < 0.1 else Colors.ACCENT_ORANGE if current_val < 0.5 else Colors.ACCENT_RED
        render_text(surface, f"{current_val:.4f}", (x + w - 80, y + 6), val_color, size=12, bold=True)

        # Data points (last max_points)
        data = loss_history[-self.max_points:]
        if len(data) < 2:
            return

        y_min = min(data) * 0.9
        y_max = max(data) * 1.1
        if abs(y_max - y_min) < 1e-8:
            y_max = y_min + 1.0

        # Grid lines
        for i in range(5):
            gy = chart_y + chart_h * i / 4
            pygame.draw.line(surface, Colors.CHART_GRID,
                           (chart_x, int(gy)), (chart_x + chart_w, int(gy)), 1)
            val = y_max - (y_max - y_min) * i / 4
            render_text(surface, f"{val:.2f}", (x + 4, int(gy) - 6), Colors.TEXT_MUTED, size=9)

        # Plot line
        points = []
        for i, val in enumerate(data):
            px = chart_x + (i / (len(data) - 1)) * chart_w
            py = chart_y + (1.0 - (val - y_min) / (y_max - y_min)) * chart_h
            points.append((int(px), int(py)))

        if len(points) >= 2:
            # Area fill under curve
            fill_pts = ([(chart_x, chart_y + chart_h)] +
                        list(points) +
                        [(chart_x + chart_w, chart_y + chart_h)])
            area_surf = pygame.Surface((w, h), pygame.SRCALPHA)
            local_fill = [(p[0] - x, p[1] - y) for p in fill_pts]
            pygame.draw.polygon(area_surf, (*Colors.CHART_LINE_LOSS, 40), local_fill)
            surface.blit(area_surf, (x, y))

            pygame.draw.lines(surface, Colors.CHART_LINE_LOSS, False, points, 2)

            # Glow on last point
            last = points[-1]
            glow = pygame.Surface((20, 20), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*Colors.CHART_LINE_LOSS, 80), (10, 10), 8)
            pygame.draw.circle(glow, Colors.CHART_LINE_LOSS, (10, 10), 3)
            surface.blit(glow, (last[0] - 10, last[1] - 10))


class AccuracyChart:
    """Real-time accuracy chart."""

    def __init__(self):
        self.max_points = 200

    def draw(self, surface, rect, accuracy_history, label="Accuracy"):
        x, y, w, h = rect

        draw_rounded_rect(surface, Colors.BG_SECONDARY, rect, radius=8,
                         border=1, border_color=Colors.BORDER)

        if not accuracy_history:
            render_text(surface, label, (x + 10, y + 6), Colors.TEXT_MUTED, size=12, bold=True)
            render_text(surface, "No data yet", (x + w // 2, y + h // 2),
                       Colors.TEXT_MUTED, size=13, center=True)
            return

        pad = 40
        chart_x = x + pad
        chart_y = y + 24
        chart_w = w - pad - 10
        chart_h = h - 34

        render_text(surface, label, (x + 10, y + 6), Colors.TEXT_SECONDARY, size=12, bold=True)
        current_val = accuracy_history[-1]
        render_text(surface, f"{current_val:.1%}", (x + w - 60, y + 6),
                   Colors.ACCENT_GREEN, size=12, bold=True)

        data = accuracy_history[-self.max_points:]
        if len(data) < 2:
            return

        # Fixed 0-1 range for accuracy
        for i in range(5):
            gy = chart_y + chart_h * i / 4
            pygame.draw.line(surface, Colors.CHART_GRID,
                           (chart_x, int(gy)), (chart_x + chart_w, int(gy)), 1)
            val = 1.0 - i / 4
            render_text(surface, f"{val:.0%}", (x + 8, int(gy) - 6), Colors.TEXT_MUTED, size=9)

        points = []
        for i, val in enumerate(data):
            px = chart_x + (i / (len(data) - 1)) * chart_w
            py = chart_y + (1.0 - val) * chart_h
            points.append((int(px), int(py)))

        if len(points) >= 2:
            # Area fill under curve
            fill_pts = ([(chart_x, chart_y + chart_h)] +
                        list(points) +
                        [(chart_x + chart_w, chart_y + chart_h)])
            area_surf = pygame.Surface((w, h), pygame.SRCALPHA)
            local_fill = [(p[0] - x, p[1] - y) for p in fill_pts]
            pygame.draw.polygon(area_surf, (*Colors.CHART_LINE_ACC, 40), local_fill)
            surface.blit(area_surf, (x, y))

            pygame.draw.lines(surface, Colors.CHART_LINE_ACC, False, points, 2)
            last = points[-1]
            glow = pygame.Surface((20, 20), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*Colors.CHART_LINE_ACC, 80), (10, 10), 8)
            pygame.draw.circle(glow, Colors.CHART_LINE_ACC, (10, 10), 3)
            surface.blit(glow, (last[0] - 10, last[1] - 10))


class DecisionBoundaryChart:
    """2D decision boundary visualization for toy datasets."""

    def __init__(self):
        self.resolution = 60
        self._cached_surface = None
        self._cache_epoch = -1

    def draw(self, surface, rect, network, X_data, y_data, epoch, update_interval=5):
        """Draw decision boundary heatmap with data points overlaid."""
        x, y, w, h = rect

        draw_rounded_rect(surface, Colors.BG_SECONDARY, rect, radius=8,
                         border=1, border_color=Colors.BORDER)
        render_text(surface, "Decision Boundary", (x + 10, y + 6),
                   Colors.TEXT_SECONDARY, size=12, bold=True)

        inner_x = x + 10
        inner_y = y + 24
        inner_w = w - 20
        inner_h = h - 34

        if X_data is None or X_data.shape[1] != 2:
            render_text(surface, "2D data only", (x + w // 2, y + h // 2),
                       Colors.TEXT_MUTED, size=13, center=True)
            return

        # Update cache periodically
        if self._cached_surface is None or epoch - self._cache_epoch >= update_interval:
            self._update_boundary(network, X_data, inner_w, inner_h)
            self._cache_epoch = epoch

        if self._cached_surface:
            surface.blit(self._cached_surface, (inner_x, inner_y))

        # Draw data points
        x_min, x_max = X_data[:, 0].min() - 0.5, X_data[:, 0].max() + 0.5
        y_min, y_max = X_data[:, 1].min() - 0.5, X_data[:, 1].max() + 0.5

        for i in range(len(X_data)):
            px = inner_x + int((X_data[i, 0] - x_min) / (x_max - x_min) * inner_w)
            py = inner_y + int((1 - (X_data[i, 1] - y_min) / (y_max - y_min)) * inner_h)
            label = int(y_data[i].flatten()[0]) if y_data[i].size == 1 else int(np.argmax(y_data[i]))

            point_colors = [
                Colors.ACCENT_BLUE, Colors.ACCENT_ORANGE, Colors.ACCENT_GREEN,
                Colors.ACCENT_PURPLE, Colors.ACCENT_CYAN
            ]
            color = point_colors[label % len(point_colors)]
            pygame.draw.circle(surface, color, (px, py), 4)
            pygame.draw.circle(surface, Colors.BG_PRIMARY, (px, py), 4, 1)

    def _update_boundary(self, network, X_data, w, h):
        """Recompute the decision boundary surface."""
        if network is None or not network.layers:
            self._cached_surface = None
            return

        x_min, x_max = X_data[:, 0].min() - 0.5, X_data[:, 0].max() + 0.5
        y_min, y_max = X_data[:, 1].min() - 0.5, X_data[:, 1].max() + 0.5

        res = self.resolution
        xx = np.linspace(x_min, x_max, res)
        yy = np.linspace(y_min, y_max, res)
        grid_x, grid_y = np.meshgrid(xx, yy)
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        try:
            predictions = network.predict(grid_points)
        except Exception:
            self._cached_surface = None
            return

        self._cached_surface = pygame.Surface((w, h), pygame.SRCALPHA)

        bg_colors = [
            (31, 111, 235, 80),   # blue
            (240, 136, 62, 80),   # orange
            (63, 185, 80, 80),    # green
            (188, 140, 255, 80),  # purple
            (57, 211, 211, 80),   # cyan
        ]

        cell_w = w / res
        cell_h = h / res

        for i in range(res):
            for j in range(res):
                idx = (res - 1 - i) * res + j
                if idx >= len(predictions):
                    continue

                pred = predictions[idx].flatten()
                if pred.size == 1:
                    # Binary
                    val = float(pred[0])
                    color = lerp_color(bg_colors[0][:3], bg_colors[1][:3], val)
                    alpha = int(60 + 40 * abs(val - 0.5) * 2)
                else:
                    # Multi-class
                    cls = int(np.argmax(pred))
                    confidence = float(np.max(pred))
                    color = bg_colors[cls % len(bg_colors)][:3]
                    alpha = int(40 + 60 * confidence)

                px = int(j * cell_w)
                py = int(i * cell_h)
                pw = max(1, int(cell_w) + 1)
                ph = max(1, int(cell_h) + 1)

                pygame.draw.rect(self._cached_surface, (*color, alpha),
                               (px, py, pw, ph))

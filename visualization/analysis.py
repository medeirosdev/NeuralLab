# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Analysis Views — Weight Histogram, Confusion Matrix, Gradient Chart,
#                  Activation Heatmap, LR Finder
# ==============================================================================

import math
import numpy as np
import pygame
from config import Colors
from visualization.theme import render_text, draw_rounded_rect, get_font, lerp_color

MODAL_W = 860
MODAL_H = 560


# ─── Shared modal base ────────────────────────────────────────────────────────

def _modal_base(surface, title, subtitle=""):
    sw, sh = surface.get_size()

    # Dim overlay
    overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 175))
    surface.blit(overlay, (0, 0))

    mx = (sw - MODAL_W) // 2
    my = (sh - MODAL_H) // 2

    # Drop shadow
    shad = pygame.Surface((MODAL_W + 24, MODAL_H + 24), pygame.SRCALPHA)
    pygame.draw.rect(shad, (0, 0, 0, 90), (12, 12, MODAL_W, MODAL_H), border_radius=14)
    surface.blit(shad, (mx - 12, my - 12))

    # Main box
    draw_rounded_rect(surface, Colors.BG_SECONDARY,
                     (mx, my, MODAL_W, MODAL_H), radius=12,
                     border=1, border_color=Colors.BORDER_LIGHT)

    # Header tint
    hdr = pygame.Surface((MODAL_W, 48), pygame.SRCALPHA)
    pygame.draw.rect(hdr, (88, 166, 255, 22), (0, 0, MODAL_W, 48), border_radius=12)
    surface.blit(hdr, (mx, my))
    pygame.draw.line(surface, Colors.BORDER,
                    (mx + 16, my + 48), (mx + MODAL_W - 16, my + 48), 1)

    render_text(surface, title,
               (mx + MODAL_W // 2, my + 10),
               Colors.ACCENT_BLUE, size=17, center=True, bold=True)
    if subtitle:
        render_text(surface, subtitle,
                   (mx + MODAL_W // 2, my + 30),
                   Colors.TEXT_MUTED, size=11, center=True)

    # Footer
    pygame.draw.line(surface, Colors.BORDER,
                    (mx + 16, my + MODAL_H - 34), (mx + MODAL_W - 16, my + MODAL_H - 34), 1)
    render_text(surface, "Fechar  [Esc]",
               (mx + MODAL_W // 2, my + MODAL_H - 20),
               Colors.TEXT_MUTED, size=11, center=True)

    return mx, my


def _content_area(mx, my, subtitle=""):
    """Returns (cx, cy, cw, ch) for the content area inside a modal."""
    top = my + 52
    bot = my + MODAL_H - 38
    return mx + 16, top, MODAL_W - 32, bot - top


# ─── 1. Weight Histogram ──────────────────────────────────────────────────────

class WeightHistogram:
    """Distribution of weights per layer — detect dead/saturated neurons."""

    def draw(self, surface, snapshot):
        if not snapshot:
            return
        mx, my = _modal_base(surface, "Histograma de Pesos por Camada",
                              "Azul = pesos positivos  |  Vermelho = pesos negativos  |  Verde = saudavel")
        cx, cy, cw, ch = _content_area(mx, my, subtitle=True)

        layers_data = snapshot.get("layers", [])
        weight_layers = [(i, l) for i, l in enumerate(layers_data)
                         if l.get("weights") is not None]

        if not weight_layers:
            render_text(surface, "Sem dados de pesos disponíveis.",
                       (mx + MODAL_W // 2, my + MODAL_H // 2),
                       Colors.TEXT_MUTED, size=14, center=True)
            return

        n = len(weight_layers)
        cols = 2 if n > 1 else 1
        rows = math.ceil(n / cols)
        cell_w = cw // cols
        cell_h = ch // max(rows, 1)

        for plot_idx, (layer_idx, ldata) in enumerate(weight_layers):
            col = plot_idx % cols
            row = plot_idx // cols

            px = cx + col * cell_w + 4
            py = cy + row * cell_h + 4
            pw = cell_w - 8
            ph = cell_h - 8

            weights_flat = ldata["weights"].flatten()
            w_mean_abs = float(np.mean(np.abs(weights_flat)))
            w_std = float(np.std(weights_flat))
            w_min = float(np.min(weights_flat))
            w_max = float(np.max(weights_flat))

            # Health
            if w_mean_abs < 0.005:
                health_color, health_label = Colors.ACCENT_RED, "MORTOS"
            elif w_mean_abs < 0.05:
                health_color, health_label = Colors.ACCENT_YELLOW, "FRACOS"
            else:
                health_color, health_label = Colors.ACCENT_GREEN, "SAUDAVEL"

            # Cell background
            draw_rounded_rect(surface, Colors.BG_TERTIARY, (px, py, pw, ph), radius=6)

            # Title row
            act = ldata.get("activation", "?")
            shape = ldata["weights"].shape
            title_text = f"Layer {layer_idx + 1}  ({act})  {shape[0]}×{shape[1]}"
            render_text(surface, title_text, (px + 8, py + 7),
                       Colors.TEXT_SECONDARY, size=11, bold=True)

            # Health badge
            hf = get_font(10, bold=True)
            hw = hf.size(health_label)[0] + 12
            draw_rounded_rect(surface, Colors.BG_SECONDARY,
                             (px + pw - hw - 4, py + 4, hw, 17), radius=8)
            render_text(surface, health_label,
                       (px + pw - hw // 2 - 4, py + 5),
                       health_color, size=10, center=True, bold=True)

            # Histogram area
            hx = px + 6
            hy = py + 26
            hw2 = pw - 12
            hh = ph - 46

            if hh < 20 or hw2 < 20:
                continue

            n_bins = min(32, max(10, hw2 // 7))
            if abs(w_max - w_min) < 1e-8:
                w_min -= 0.1; w_max += 0.1

            counts, bin_edges = np.histogram(weights_flat, bins=n_bins,
                                             range=(w_min, w_max))
            max_count = max(int(counts.max()), 1)
            bar_w = max(1, hw2 // n_bins - 1)

            for b in range(n_bins):
                bh = max(1, int((counts[b] / max_count) * hh))
                bx2 = hx + b * (hw2 // n_bins)
                by2 = hy + hh - bh
                center = (bin_edges[b] + bin_edges[b + 1]) / 2
                if center >= 0:
                    t = min(1.0, abs(center) / (abs(w_max) + 1e-8))
                    bc = lerp_color(Colors.BG_HOVER, Colors.ACCENT_BLUE, t)
                else:
                    t = min(1.0, abs(center) / (abs(w_min) + 1e-8))
                    bc = lerp_color(Colors.BG_HOVER, Colors.ACCENT_RED, t)
                pygame.draw.rect(surface, bc, (bx2, by2, bar_w, bh), border_radius=1)

            # Zero line
            zero_x = hx + int((-w_min) / (w_max - w_min + 1e-8) * hw2)
            if hx <= zero_x <= hx + hw2:
                pygame.draw.line(surface, Colors.TEXT_MUTED,
                                (zero_x, hy), (zero_x, hy + hh), 1)
                render_text(surface, "0", (zero_x - 3, hy + hh + 1),
                           Colors.TEXT_MUTED, size=8, center=True)

            # Range labels + stats
            render_text(surface, f"{w_min:.3f}", (hx, hy + hh + 1), Colors.TEXT_MUTED, size=8)
            render_text(surface, f"{w_max:.3f}", (hx + hw2 - 24, hy + hh + 1), Colors.TEXT_MUTED, size=8)
            render_text(surface, f"μ|w|={w_mean_abs:.4f}  σ={w_std:.4f}",
                       (px + pw // 2, py + ph - 10), Colors.TEXT_MUTED, size=9, center=True)


# ─── 2. Confusion Matrix ─────────────────────────────────────────────────────

class ConfusionMatrix:
    """N×N confusion matrix for classification tasks."""

    def draw(self, surface, network, X_data, y_data, class_names=None):
        if X_data is None or y_data is None:
            return

        try:
            preds_raw = network.predict(X_data)
        except Exception:
            return

        if preds_raw.shape[1] == 1:
            preds = (preds_raw > 0.5).astype(int).flatten()
            true = y_data.astype(int).flatten()
            n_classes = 2
        else:
            preds = np.argmax(preds_raw, axis=1)
            true = y_data.flatten().astype(int)
            n_classes = preds_raw.shape[1]

        # Build matrix
        mat = np.zeros((n_classes, n_classes), dtype=int)
        for t, p in zip(true, preds):
            if 0 <= t < n_classes and 0 <= p < n_classes:
                mat[t, p] += 1

        overall_acc = float(np.trace(mat)) / max(mat.sum(), 1)

        mx, my = _modal_base(surface, "Matriz de Confusão",
                              f"Acurácia geral: {overall_acc:.1%}  |  {n_classes} classes  |  {len(true)} amostras")
        cx, cy, cw, ch = _content_area(mx, my, subtitle=True)

        # Per-class accuracy sidebar
        per_class_w = 110
        grid_w = cw - per_class_w - 12
        grid_h = ch

        # Fit cell size
        label_margin = min(28, grid_w // (n_classes + 1))
        avail_w = grid_w - label_margin
        avail_h = grid_h - label_margin
        cell_size = min(avail_w // n_classes, avail_h // n_classes, 52)
        cell_size = max(cell_size, 14)

        gx = cx + (grid_w - cell_size * n_classes - label_margin) // 2 + label_margin
        gy = cy + (grid_h - cell_size * n_classes - label_margin) // 2 + label_margin

        row_totals = mat.sum(axis=1)
        col_totals = mat.sum(axis=0)

        # Column headers (Predicted)
        render_text(surface, "Previsto →",
                   (gx + cell_size * n_classes // 2, gy - label_margin - 2),
                   Colors.TEXT_MUTED, size=10, center=True)
        for j in range(n_classes):
            lbl = class_names[j] if class_names else str(j)
            render_text(surface, lbl,
                       (gx + j * cell_size + cell_size // 2, gy - label_margin // 2 - 2),
                       Colors.TEXT_SECONDARY, size=max(8, min(11, cell_size - 4)),
                       center=True, bold=True)

        # Row headers (True)
        render_text(surface, "Real ↓",
                   (gx - label_margin // 2, gy + cell_size * n_classes // 2),
                   Colors.TEXT_MUTED, size=10, center=True)
        for i in range(n_classes):
            lbl = class_names[i] if class_names else str(i)
            render_text(surface, lbl,
                       (gx - 5, gy + i * cell_size + cell_size // 2),
                       Colors.TEXT_SECONDARY, size=max(8, min(11, cell_size - 4)),
                       center=True, bold=True)

        # Draw cells
        for i in range(n_classes):
            for j in range(n_classes):
                val = mat[i, j]
                total = max(row_totals[i], 1)
                ratio = val / total

                cell_x = gx + j * cell_size
                cell_y = gy + i * cell_size

                if i == j:
                    # Diagonal — correct predictions — green
                    bg = lerp_color(Colors.BG_TERTIARY, (35, 120, 50), ratio)
                    border = (*Colors.ACCENT_GREEN, 180) if ratio > 0.5 else (*Colors.BORDER, 80)
                else:
                    # Off-diagonal — errors — red tint
                    bg = lerp_color(Colors.BG_TERTIARY, (110, 30, 25), min(ratio * 3, 1.0))
                    border = (*Colors.ACCENT_RED, 150) if ratio > 0.1 else (*Colors.BORDER, 60)

                pygame.draw.rect(surface, bg, (cell_x + 1, cell_y + 1, cell_size - 2, cell_size - 2),
                                border_radius=3)
                # Thin border
                pygame.draw.rect(surface, border[:3], (cell_x + 1, cell_y + 1, cell_size - 2, cell_size - 2),
                                1, border_radius=3)

                if cell_size >= 18:
                    txt_color = Colors.TEXT_PRIMARY if ratio > 0.3 else Colors.TEXT_MUTED
                    render_text(surface, str(val),
                               (cell_x + cell_size // 2, cell_y + cell_size // 2),
                               txt_color, size=max(8, min(12, cell_size - 6)),
                               center=True, bold=(i == j))

        # Per-class stats panel
        sx = cx + grid_w + 12
        sy = cy + 6
        sw2 = per_class_w - 4

        render_text(surface, "Por Classe", (sx + sw2 // 2, sy),
                   Colors.TEXT_SECONDARY, size=11, center=True, bold=True)
        sy += 18

        for i in range(min(n_classes, int((ch - 22) // 20))):
            correct = mat[i, i]
            total = max(row_totals[i], 1)
            acc_i = correct / total
            bar_fill = int(acc_i * (sw2 - 30))

            lbl = class_names[i] if class_names else f"C{i}"
            render_text(surface, f"{lbl}", (sx, sy + 2), Colors.TEXT_MUTED, size=9)
            pygame.draw.rect(surface, Colors.BG_TERTIARY, (sx + 20, sy + 3, sw2 - 22, 10), border_radius=4)
            bar_color = (Colors.ACCENT_GREEN if acc_i > 0.8 else
                        Colors.ACCENT_YELLOW if acc_i > 0.5 else
                        Colors.ACCENT_RED)
            if bar_fill > 0:
                pygame.draw.rect(surface, bar_color, (sx + 20, sy + 3, bar_fill, 10), border_radius=4)
            render_text(surface, f"{acc_i:.0%}",
                       (sx + sw2 - 1, sy + 2), Colors.TEXT_MUTED, size=9)
            sy += 20


# ─── 3. Gradient Chart ────────────────────────────────────────────────────────

class GradientChart:
    """Per-layer gradient norms — detect vanishing/exploding gradients."""

    def draw(self, surface, snapshot, gradient_norm_history):
        mx, my = _modal_base(surface, "Gradientes por Camada",
                              "< 1e-4 = desvanecendo  |  > 10 = explodindo  |  barra = épocas recentes")
        cx, cy, cw, ch = _content_area(mx, my, subtitle=True)

        layers_data = snapshot.get("layers", []) if snapshot else []
        weight_layers = [(i, l) for i, l in enumerate(layers_data)
                         if l.get("dW") is not None]

        if not weight_layers:
            render_text(surface, "Execute ao menos 1 passo de treinamento para ver gradientes.",
                       (mx + MODAL_W // 2, my + MODAL_H // 2),
                       Colors.TEXT_MUTED, size=13, center=True)
            return

        # Split: top = current bar chart, bottom = history if available
        has_history = gradient_norm_history and len(gradient_norm_history) > 1
        bar_h = ch // 2 if has_history else ch
        hist_h = ch - bar_h - 8 if has_history else 0

        # ── Current gradient norms bar chart ──
        n_layers = len(weight_layers)
        bar_zone_w = cw
        bar_w = max(20, min(80, (bar_zone_w - 40) // n_layers - 8))
        bar_spacing = (bar_zone_w - 40) // n_layers

        norms = []
        for layer_idx, ldata in weight_layers:
            norm = float(np.linalg.norm(ldata["dW"]))
            norms.append((layer_idx, norm))

        max_norm = max(n for _, n in norms) if norms else 1.0
        max_norm = max(max_norm, 1e-6)

        # Log scale: map norm to height
        log_max = math.log10(max(max_norm, 1e-6)) + 0.5
        log_min = log_max - 8  # 8 decades range

        bar_area_y = cy + 16
        bar_area_h = bar_h - 40

        for plot_idx, (layer_idx, norm) in enumerate(norms):
            bx = cx + 20 + plot_idx * bar_spacing + (bar_spacing - bar_w) // 2
            log_val = math.log10(max(norm, 1e-10))
            t = max(0.0, min(1.0, (log_val - log_min) / (log_max - log_min)))
            bh = max(2, int(t * bar_area_h))
            by = bar_area_y + bar_area_h - bh

            # Color by health
            if norm < 1e-4:
                bar_color = Colors.ACCENT_RED
                status = "VANISH"
            elif norm > 10:
                bar_color = Colors.ACCENT_RED
                status = "EXPLODE"
            elif norm < 1e-3:
                bar_color = Colors.ACCENT_YELLOW
                status = "FRACO"
            else:
                bar_color = Colors.ACCENT_GREEN
                status = "OK"

            pygame.draw.rect(surface, bar_color, (bx, by, bar_w, bh), border_radius=4)
            # Glow top
            glow_s = pygame.Surface((bar_w, 6), pygame.SRCALPHA)
            pygame.draw.rect(glow_s, (*bar_color, 100), (0, 0, bar_w, 6), border_radius=3)
            surface.blit(glow_s, (bx, by))

            # Labels
            ldata = weight_layers[plot_idx][1]
            act = ldata.get("activation", "?")
            render_text(surface, f"L{layer_idx + 1}", (bx + bar_w // 2, bar_area_y + bar_area_h + 4),
                       Colors.TEXT_SECONDARY, size=11, center=True, bold=True)
            render_text(surface, act, (bx + bar_w // 2, bar_area_y + bar_area_h + 18),
                       Colors.TEXT_MUTED, size=9, center=True)
            render_text(surface, f"{norm:.2e}", (bx + bar_w // 2, by - 14),
                       bar_color, size=9, center=True)
            # Status badge
            sf = get_font(8, bold=True)
            sw2 = sf.size(status)[0] + 6
            draw_rounded_rect(surface, Colors.BG_SECONDARY,
                             (bx + bar_w // 2 - sw2 // 2, by - 27, sw2, 13), radius=4)
            render_text(surface, status, (bx + bar_w // 2, by - 25),
                       bar_color, size=8, center=True, bold=True)

        # Threshold lines
        for threshold, label in [(1e-4, "1e-4 vanish"), (10.0, "10 explode")]:
            log_t = math.log10(threshold)
            t = max(0.0, min(1.0, (log_t - log_min) / (log_max - log_min)))
            ty2 = bar_area_y + bar_area_h - int(t * bar_area_h)
            if cy < ty2 < cy + bar_h:
                pygame.draw.line(surface, Colors.BORDER,
                                (cx + 10, ty2), (cx + cw - 10, ty2), 1)
                render_text(surface, label, (cx + 12, ty2 - 12),
                           Colors.TEXT_MUTED, size=9)

        # ── History line chart ──
        if has_history:
            history_y = cy + bar_h + 8
            hy2 = hist_h - 24

            render_text(surface, "Histórico (norma L2 por camada, últimas épocas)",
                       (cx + cw // 2, history_y),
                       Colors.TEXT_MUTED, size=10, center=True)

            chart_y = history_y + 14
            chart_h2 = hy2
            chart_x = cx + 30
            chart_w2 = cw - 40

            max_epochs = min(len(gradient_norm_history), 200)
            history_slice = gradient_norm_history[-max_epochs:]

            layer_colors = [Colors.ACCENT_BLUE, Colors.ACCENT_GREEN,
                           Colors.ACCENT_ORANGE, Colors.ACCENT_PURPLE,
                           Colors.ACCENT_CYAN, Colors.ACCENT_RED]

            all_vals = [v for epoch_norms in history_slice for v in epoch_norms if v > 0]
            if not all_vals:
                return
            log_hmax = math.log10(max(all_vals) + 1e-10) + 0.5
            log_hmin = log_hmax - 6

            n_history_layers = len(history_slice[0]) if history_slice else 0
            for li in range(n_history_layers):
                color = layer_colors[li % len(layer_colors)]
                pts = []
                for ei, epoch_norms in enumerate(history_slice):
                    if li >= len(epoch_norms):
                        continue
                    v = epoch_norms[li]
                    if v <= 0:
                        continue
                    log_v = math.log10(v + 1e-10)
                    t_x = ei / max(len(history_slice) - 1, 1)
                    t_y = max(0.0, min(1.0, (log_v - log_hmin) / (log_hmax - log_hmin + 1e-10)))
                    px2 = chart_x + int(t_x * chart_w2)
                    py2 = chart_y + chart_h2 - int(t_y * chart_h2)
                    pts.append((px2, py2))
                if len(pts) >= 2:
                    pygame.draw.lines(surface, color, False, pts, 2)
                    # Legend dot
                    pygame.draw.circle(surface, color, (cx + 8 + li * 14, chart_y + chart_h2 + 6), 3)
                    render_text(surface, f"L{li + 1}",
                               (cx + 8 + li * 14, chart_y + chart_h2 + 10),
                               color, size=8, center=True)


# ─── 4. Activation Heatmap ────────────────────────────────────────────────────

class ActivationHeatmap:
    """Per-layer activation values shown as a 2D heatmap."""

    MAX_NEURONS = 48

    def draw(self, surface, snapshot):
        if not snapshot:
            return
        mx, my = _modal_base(surface, "Heatmap de Ativações por Camada",
                              "Azul = inativo  |  Branco = neutro  |  Laranja = ativo  |  Cada coluna = uma camada")
        cx, cy, cw, ch = _content_area(mx, my, subtitle=True)

        layers_data = snapshot.get("layers", [])
        layer_sizes = snapshot.get("layer_sizes", [])
        activations_names = snapshot.get("layer_activations", [])

        # Collect activation arrays for each layer (including input)
        columns = []
        col_labels = []
        col_acts = []

        # Layer 0 = input
        if layers_data and layers_data[0].get("x_input") is not None:
            inp = layers_data[0]["x_input"]
            arr = inp[0] if inp.ndim > 1 else inp
            columns.append(arr.flatten())
            col_labels.append("Input")
            col_acts.append(activations_names[0] if activations_names else "none")

        for i, ldata in enumerate(layers_data):
            a = ldata.get("a_post")
            if a is None:
                continue
            arr = a[0] if a.ndim > 1 else a
            columns.append(arr.flatten())
            act_name = activations_names[i + 1] if i + 1 < len(activations_names) else "?"
            is_output = (i == len(layers_data) - 1)
            col_labels.append("Output" if is_output else f"Hidden {i + 1}")
            col_acts.append(act_name)

        if not columns:
            render_text(surface, "Execute um forward pass para ver as ativações.",
                       (mx + MODAL_W // 2, my + MODAL_H // 2),
                       Colors.TEXT_MUTED, size=13, center=True)
            return

        n_cols = len(columns)
        max_neurons = min(self.MAX_NEURONS, max(len(c) for c in columns))

        label_h = 30
        act_label_h = 16
        available_h = ch - label_h - act_label_h - 8
        available_w = cw

        cell_w = available_w // n_cols
        cell_h = max(4, available_h // max_neurons)
        cell_h = min(cell_h, 18)

        for ci, (col_data, label, act_name) in enumerate(zip(columns, col_labels, col_acts)):
            cx2 = cx + ci * cell_w
            n = len(col_data)
            display_n = min(n, self.MAX_NEURONS)

            # Sample neurons if too many
            if n > self.MAX_NEURONS:
                indices = np.linspace(0, n - 1, self.MAX_NEURONS, dtype=int)
                display_data = col_data[indices]
            else:
                display_data = col_data[:display_n]

            # Column label
            is_output = (label == "Output")
            is_input = (label == "Input")
            lbl_color = (Colors.ACCENT_GREEN if is_input else
                        Colors.ACCENT_ORANGE if is_output else
                        Colors.ACCENT_BLUE)
            render_text(surface, label,
                       (cx2 + cell_w // 2, cy + label_h // 2 - 6),
                       lbl_color, size=11, center=True, bold=True)
            render_text(surface, f"{n}n",
                       (cx2 + cell_w // 2, cy + label_h // 2 + 6),
                       Colors.TEXT_MUTED, size=9, center=True)

            # Activation name
            render_text(surface, act_name,
                       (cx2 + cell_w // 2, cy + ch - act_label_h),
                       Colors.ACCENT_CYAN, size=9, center=True)

            # Cells
            heatmap_y = cy + label_h
            for ni in range(display_n):
                val = float(display_data[ni])

                # Color mapping: blue→white→orange (same as neurons)
                t = (val - (-1.0)) / (1.0 - (-1.0) + 1e-8)
                t = max(0.0, min(1.0, t))
                if t < 0.5:
                    color = lerp_color((31, 111, 235), (210, 215, 230), t * 2)
                else:
                    color = lerp_color((210, 215, 230), (240, 136, 62), (t - 0.5) * 2)

                rect_x = cx2 + 2
                rect_y = heatmap_y + ni * cell_h
                rect_w = cell_w - 4
                rect_h = cell_h - 1

                pygame.draw.rect(surface, color, (rect_x, rect_y, rect_w, rect_h), border_radius=1)

                # Show value text if cell is large enough
                if cell_h >= 14 and cell_w >= 30:
                    txt_color = Colors.BG_PRIMARY if t > 0.3 else Colors.TEXT_SECONDARY
                    render_text(surface, f"{val:.2f}",
                               (cx2 + cell_w // 2, rect_y + cell_h // 2),
                               txt_color, size=8, center=True)

            # Separator between columns
            if ci < n_cols - 1:
                pygame.draw.line(surface, Colors.BORDER,
                                (cx2 + cell_w - 1, cy),
                                (cx2 + cell_w - 1, cy + ch - act_label_h - 4), 1)

            # Truncation notice
            if n > self.MAX_NEURONS:
                render_text(surface, f"mostrando {self.MAX_NEURONS}/{n}",
                           (cx2 + cell_w // 2, cy + label_h + display_n * cell_h + 2),
                           Colors.TEXT_MUTED, size=8, center=True)

        # Color scale legend
        scale_x = mx + MODAL_W - 90
        scale_y = my + 54
        scale_w = 70
        scale_h = 10
        for px2 in range(scale_w):
            t = px2 / scale_w
            if t < 0.5:
                c = lerp_color((31, 111, 235), (210, 215, 230), t * 2)
            else:
                c = lerp_color((210, 215, 230), (240, 136, 62), (t - 0.5) * 2)
            pygame.draw.line(surface, c, (scale_x + px2, scale_y), (scale_x + px2, scale_y + scale_h))
        pygame.draw.rect(surface, Colors.BORDER, (scale_x, scale_y, scale_w, scale_h), 1)
        render_text(surface, "-1", (scale_x - 2, scale_y + 2), Colors.TEXT_MUTED, size=8)
        render_text(surface, "+1", (scale_x + scale_w + 1, scale_y + 2), Colors.TEXT_MUTED, size=8)


# ─── 5. LR Finder ─────────────────────────────────────────────────────────────

class LRFinder:
    """Learning rate finder curve — find optimal LR before training."""

    def draw(self, surface, lr_results, suggested_lr=None):
        mx, my = _modal_base(surface, "LR Finder — Taxa de Aprendizado vs. Loss",
                              "Escolha o LR no ponto de maior declive (antes do mínimo)")
        cx, cy, cw, ch = _content_area(mx, my, subtitle=True)

        if not lr_results or len(lr_results) < 3:
            render_text(surface, "Pressione [F] para executar o LR Finder.",
                       (mx + MODAL_W // 2, my + MODAL_H // 2),
                       Colors.TEXT_MUTED, size=14, center=True)
            render_text(surface, "Os pesos originais serão restaurados automaticamente.",
                       (mx + MODAL_W // 2, my + MODAL_H // 2 + 22),
                       Colors.TEXT_MUTED, size=11, center=True)
            return

        lrs = [r[0] for r in lr_results]
        losses = [r[1] for r in lr_results]

        # Chart area
        pad_l, pad_r, pad_t, pad_b = 52, 24, 16, 36
        chart_x = cx + pad_l
        chart_y = cy + pad_t
        chart_w2 = cw - pad_l - pad_r
        chart_h2 = ch - pad_t - pad_b

        # Log scale for LR on X axis
        log_lrs = [math.log10(max(lr, 1e-10)) for lr in lrs]
        lr_min_log = min(log_lrs)
        lr_max_log = max(log_lrs)

        loss_min = min(losses) * 0.95
        loss_max = max(losses) * 1.05
        if abs(loss_max - loss_min) < 1e-8:
            loss_max = loss_min + 1.0

        def to_screen(lr, loss):
            tx = (math.log10(max(lr, 1e-10)) - lr_min_log) / max(lr_max_log - lr_min_log, 1e-8)
            ty = 1.0 - (loss - loss_min) / max(loss_max - loss_min, 1e-8)
            return (int(chart_x + tx * chart_w2), int(chart_y + ty * chart_h2))

        # Grid
        for i in range(5):
            gy2 = chart_y + int(i / 4 * chart_h2)
            pygame.draw.line(surface, Colors.CHART_GRID,
                           (chart_x, gy2), (chart_x + chart_w2, gy2), 1)
            loss_val = loss_max - (loss_max - loss_min) * i / 4
            render_text(surface, f"{loss_val:.3f}", (cx, gy2 - 5), Colors.TEXT_MUTED, size=9)

        n_x_ticks = min(5, len(lr_results))
        for i in range(n_x_ticks):
            log_lr = lr_min_log + (lr_max_log - lr_min_log) * i / max(n_x_ticks - 1, 1)
            gx2 = chart_x + int((log_lr - lr_min_log) / max(lr_max_log - lr_min_log, 1e-8) * chart_w2)
            pygame.draw.line(surface, Colors.CHART_GRID,
                           (gx2, chart_y), (gx2, chart_y + chart_h2), 1)
            render_text(surface, f"1e{int(log_lr)}", (gx2, chart_y + chart_h2 + 4),
                       Colors.TEXT_MUTED, size=9, center=True)

        # Axis labels
        render_text(surface, "Loss", (cx, cy + pad_t + chart_h2 // 2),
                   Colors.TEXT_SECONDARY, size=11, center=True)
        render_text(surface, "← Learning Rate (log scale) →",
                   (chart_x + chart_w2 // 2, cy + ch - 6),
                   Colors.TEXT_SECONDARY, size=10, center=True)

        # Area fill
        pts = [to_screen(lr, loss) for lr, loss in lr_results]
        valid = [(p, lr_results[i]) for i, p in enumerate(pts)
                 if chart_y <= p[1] <= chart_y + chart_h2]
        if len(valid) >= 2:
            fill_pts = ([(chart_x, chart_y + chart_h2)] +
                       [p for p, _ in valid] +
                       [(valid[-1][0][0], chart_y + chart_h2)])
            fill_surf = pygame.Surface((cw + pad_l, ch), pygame.SRCALPHA)
            local = [(p[0] - cx, p[1] - cy) for p in fill_pts]
            pygame.draw.polygon(fill_surf, (*Colors.ACCENT_RED, 30), local)
            surface.blit(fill_surf, (cx, cy))

        # Loss curve
        if len(pts) >= 2:
            clipped = [(max(chart_x, min(chart_x + chart_w2, p[0])),
                        max(chart_y, min(chart_y + chart_h2, p[1])))
                       for p in pts]
            pygame.draw.lines(surface, Colors.ACCENT_RED, False, clipped, 2)

        # Suggested LR marker
        if suggested_lr is not None:
            sx2, _ = to_screen(suggested_lr, loss_min)
            pygame.draw.line(surface, Colors.ACCENT_GREEN,
                           (sx2, chart_y), (sx2, chart_y + chart_h2), 2)
            render_text(surface, f"Sugerido: {suggested_lr:.1e}",
                       (sx2 + 6, chart_y + 4), Colors.ACCENT_GREEN, size=11, bold=True)

            # Badge
            badge_w = 170
            draw_rounded_rect(surface, (30, 60, 40), (cx + cw - badge_w - 4, cy + 6, badge_w, 22), radius=6)
            render_text(surface, f"LR Sugerido: {suggested_lr:.2e}",
                       (cx + cw - badge_w // 2 - 4, cy + 10),
                       Colors.ACCENT_GREEN, size=12, center=True, bold=True)

        # Min loss marker
        min_idx = int(np.argmin(losses))
        min_pt = to_screen(lrs[min_idx], losses[min_idx])
        glow_s = pygame.Surface((16, 16), pygame.SRCALPHA)
        pygame.draw.circle(glow_s, (*Colors.ACCENT_BLUE, 80), (8, 8), 8)
        surface.blit(glow_s, (min_pt[0] - 8, min_pt[1] - 8))
        pygame.draw.circle(surface, Colors.ACCENT_BLUE, min_pt, 4)
        render_text(surface, f"min loss\n{losses[min_idx]:.3f}",
                   (min_pt[0] + 8, min_pt[1] - 10), Colors.ACCENT_BLUE, size=9)

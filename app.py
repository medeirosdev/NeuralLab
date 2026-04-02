# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Application Controller — Central Coordinator
# ==============================================================================

import time
import numpy as np
import pygame

from config import (
    Colors, PANEL_WIDTH, CHART_HEIGHT, FPS,
    DEFAULT_LAYERS, DEFAULT_ACTIVATIONS, DEFAULT_LEARNING_RATE,
    DEFAULT_OPTIMIZER, DEFAULT_LOSS, DEFAULT_DATASET, DEFAULT_BATCH_SIZE,
    WINDOW_WIDTH, WINDOW_HEIGHT
)
from engine.network import NeuralNetwork
from engine.pytorch_network import PyTorchNetwork, PYTORCH_AVAILABLE
from datasets.generators import get_dataset, DATASETS
from i18n import I18N
from visualization.network_view import NetworkView
from visualization.animation import AnimationController
from visualization.charts import LossChart, AccuracyChart, DecisionBoundaryChart
from visualization.theme import render_text, draw_rounded_rect
from visualization.analysis import WeightHistogram, ConfusionMatrix, GradientChart, ActivationHeatmap, LRFinder
from ui.panel import ControlPanel


class App:
    """Central application controller managing all modules."""

    def __init__(self, screen):
        self.screen = screen
        self.clock = pygame.time.Clock()
        self.running = True
        self.dt = 0

        # ─── State ────────────────────────────────────────────────────
        self.is_training = False
        self.use_pytorch = False
        self.step_mode = False
        self.training_speed = 1  # Steps per frame
        self.batch_size = DEFAULT_BATCH_SIZE

        # ─── I18N ─────────────────────────────────────────────────────
        self.i18n = I18N("en")

        # ─── Engine ───────────────────────────────────────────────────
        self.network = NeuralNetwork()
        self.pt_network = PyTorchNetwork() if PYTORCH_AVAILABLE else None

        # Build default network
        self.network.build(DEFAULT_LAYERS, DEFAULT_ACTIVATIONS)
        self.network.set_loss(DEFAULT_LOSS)
        self.network.set_optimizer(DEFAULT_OPTIMIZER, DEFAULT_LEARNING_RATE)

        # ─── Visualization ────────────────────────────────────────────
        self.network_view = NetworkView()
        self.animation = AnimationController()
        self.loss_chart = LossChart()
        self.accuracy_chart = AccuracyChart()
        self.decision_chart = DecisionBoundaryChart()

        # ─── UI ───────────────────────────────────────────────────────
        self._build_panel()

        # ─── Dataset ──────────────────────────────────────────────────
        self.dataset_name = DEFAULT_DATASET
        self.X_data = None
        self.y_data = None
        self.dataset_info = None
        self._load_dataset(DEFAULT_DATASET)

        # ─── Initial forward pass for visualization ───────────────────
        self._do_initial_forward()

        # ─── Analysis views ───────────────────────────────────────────
        self.weight_histogram = WeightHistogram()
        self.confusion_matrix_view = ConfusionMatrix()
        self.gradient_chart = GradientChart()
        self.activation_heatmap = ActivationHeatmap()
        self.lr_finder_view = LRFinder()
        self.lr_finder_results = None
        self.lr_finder_suggested = None

        # Active modal: None | "help" | "weights" | "confusion" | "gradients" | "activations" | "lr_finder"
        self.active_modal = None

    def _build_panel(self):
        """Build or rebuild the control panel."""
        sw, sh = self.screen.get_size()
        callbacks = {
            "train": self._toggle_training,
            "stop": self._stop_training,
            "step": self._do_step,
            "reset": self._reset_network,
            "set_lr": self._set_learning_rate,
            "set_speed": self._set_speed,
            "set_batch_size": self._set_batch_size,
            "set_optimizer": self._set_optimizer,
            "set_loss": self._set_loss,
            "set_dataset": self._set_dataset,
            "add_layer": self._add_layer,
            "remove_layer": self._remove_layer,
            "set_neurons": self._set_neurons,
            "set_activation": self._set_activation,
            "toggle_mode": self._toggle_mode,
            "toggle_step_mode": self._toggle_step_mode,
            "toggle_language": self._toggle_language,
            # Analysis
            "show_weights": lambda: self._open_modal("weights"),
            "show_confusion": lambda: self._open_modal("confusion"),
            "show_gradients": lambda: self._open_modal("gradients"),
            "show_activations": lambda: self._open_modal("activations"),
            "run_lr_finder": self._run_lr_finder,
        }

        self.panel = ControlPanel(
            sw - PANEL_WIDTH, 0, PANEL_WIDTH, sh,
            self.i18n, callbacks
        )
        self._update_layer_widgets()

    def _update_layer_widgets(self):
        """Rebuild layer widgets when architecture changes."""
        self.panel.build_layer_widgets(
            self.network.layer_sizes,
            self.network.layer_activations
        )

    def _load_dataset(self, name):
        """Load a dataset by name."""
        self.dataset_name = name
        try:
            self.X_data, self.y_data, self.dataset_info = get_dataset(name, n_samples=300)
        except Exception as e:
            print(f"Error loading dataset {name}: {e}")
            # Fallback to XOR
            self.X_data, self.y_data, self.dataset_info = get_dataset("xor", n_samples=200)
            self.dataset_name = "xor"

        # Adjust network input/output to match dataset
        info = self.dataset_info
        current_sizes = self.network.layer_sizes
        new_sizes = list(current_sizes)
        new_acts = list(self.network.layer_activations)

        # Update input dim
        new_sizes[0] = info["input_dim"]
        new_acts[0] = "none"

        # Update output dim
        new_sizes[-1] = info["output_dim"]
        new_acts[-1] = info["default_output_act"]

        # Update loss
        self.network.build(new_sizes, new_acts)
        self.network.set_loss(info["default_loss"])
        self.network.set_optimizer(
            self.panel.dropdown_optimizer.selected_value if hasattr(self, 'panel') else DEFAULT_OPTIMIZER,
            self.panel.slider_lr.value if hasattr(self, 'panel') else DEFAULT_LEARNING_RATE
        )

        # Update loss dropdown
        if hasattr(self, 'panel'):
            self.panel.dropdown_loss.set_selected_by_value(info["default_loss"])
            self._update_layer_widgets()

        self.decision_chart._cached_surface = None

    def _do_initial_forward(self):
        """Run a single forward pass so we have activation values to visualize."""
        if self.X_data is not None and len(self.X_data) > 0:
            sample = self.X_data[:1]
            try:
                self.network.predict(sample)
            except Exception:
                pass

    # ─── Callbacks ────────────────────────────────────────────────────────

    def _toggle_training(self):
        self.is_training = not self.is_training

    def _stop_training(self):
        self.is_training = False

    def _do_step(self):
        """Do a single training step."""
        if self.step_mode and self.animation.step_waiting:
            self.animation.advance_step()
        else:
            self._train_one_step()
            # Trigger forward animation
            self.animation.start_forward(self.network_view, len(self.network.layer_sizes))

    def _reset_network(self):
        self.is_training = False
        self.network.reset_weights()
        if self.pt_network:
            try:
                self.pt_network.reset_weights()
            except Exception:
                pass
        self.decision_chart._cached_surface = None
        self._do_initial_forward()

    def _set_learning_rate(self, value):
        self.network.set_optimizer(
            self.panel.dropdown_optimizer.selected_value,
            value
        )

    def _set_speed(self, value):
        self.training_speed = max(1, int(value))

    def _set_batch_size(self, value):
        self.batch_size = max(1, int(value))

    def _set_optimizer(self, name):
        self.network.set_optimizer(name, self.panel.slider_lr.value)

    def _set_loss(self, name):
        self.network.set_loss(name)

    def _set_dataset(self, name):
        self.is_training = False
        self._load_dataset(name)
        self._do_initial_forward()

    def _add_layer(self):
        sizes = self.network.layer_sizes
        if len(sizes) >= 10:
            return
        # Add a hidden layer with 4 neurons before output
        self.network.add_layer(4, "relu")
        self.network.set_loss(self.panel.dropdown_loss.selected_value)
        self.network.set_optimizer(self.panel.dropdown_optimizer.selected_value,
                                    self.panel.slider_lr.value)
        self._update_layer_widgets()
        self._do_initial_forward()

    def _remove_layer(self, index):
        self.network.remove_layer(index)
        self.network.set_loss(self.panel.dropdown_loss.selected_value)
        self.network.set_optimizer(self.panel.dropdown_optimizer.selected_value,
                                    self.panel.slider_lr.value)
        self._update_layer_widgets()
        self._do_initial_forward()

    def _set_neurons(self, layer_index, count):
        self.network.set_neurons(layer_index, count)
        self.network.set_loss(self.panel.dropdown_loss.selected_value)
        self.network.set_optimizer(self.panel.dropdown_optimizer.selected_value,
                                    self.panel.slider_lr.value)
        self._update_layer_widgets()
        self._do_initial_forward()

    def _set_activation(self, layer_index, activation):
        self.network.set_activation(layer_index, activation)
        self._update_layer_widgets()

    def _toggle_mode(self, value):
        self.use_pytorch = value
        if value and self.pt_network:
            self.pt_network.from_numpy_network(self.network)
            self.pt_network.set_loss(self.panel.dropdown_loss.selected_value)
            self.pt_network.set_optimizer(
                self.panel.dropdown_optimizer.selected_value,
                self.panel.slider_lr.value
            )

    def _toggle_step_mode(self, value):
        self.step_mode = value
        self.animation.step_mode = value

    def _toggle_language(self):
        self.i18n.toggle_language()
        self._build_panel()

    def _open_modal(self, name):
        self.active_modal = None if self.active_modal == name else name

    def _run_lr_finder(self):
        """Run the LR finder and open the results modal."""
        if self.X_data is None:
            return
        self.is_training = False
        try:
            results = self.network.run_lr_finder(
                self.X_data, self.y_data,
                batch_size=max(16, self.batch_size),
                num_steps=80
            )
            self.lr_finder_results = results
            # Suggested LR: steepest descent point (max negative gradient)
            if len(results) > 4:
                losses = [r[1] for r in results]
                grads = [losses[i + 1] - losses[i] for i in range(len(losses) - 1)]
                best_idx = int(np.argmin(grads))
                self.lr_finder_suggested = results[best_idx][0]
        except Exception as e:
            print(f"LR Finder error: {e}")
            self.lr_finder_results = None
        self.active_modal = "lr_finder"

    # ─── Training Logic ───────────────────────────────────────────────────

    def _train_one_step(self):
        """Execute one training step on the active engine."""
        if self.X_data is None:
            return

        try:
            if self.use_pytorch and self.pt_network:
                loss = self.pt_network.train_epoch(self.X_data, self.y_data, self.batch_size)
                # Sync back for visualization
                self.network.forward(self.X_data[:1])
            else:
                loss = self.network.train_epoch(self.X_data, self.y_data, self.batch_size)

            # Compute accuracy for classification
            acc = self.network.compute_accuracy(self.X_data, self.y_data)
            self.network.accuracy_history.append(acc)

        except Exception as e:
            print(f"Training error: {e}")
            self.is_training = False

    # ─── Main Loop ────────────────────────────────────────────────────────

    def run(self):
        """Main application loop."""
        while self.running:
            self.dt = self.clock.tick(FPS) / 1000.0

            # Events
            self._handle_events()

            # Training
            if self.is_training:
                steps = max(1, self.training_speed)
                for _ in range(steps):
                    self._train_one_step()

            # Update
            self._update()

            # Render
            self._render()

            pygame.display.flip()

    def _handle_events(self):
        """Handle all pygame events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode(
                    (event.w, event.h), pygame.RESIZABLE
                )
                self._build_panel()

            # Keyboard shortcuts
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.active_modal = None
                elif self.active_modal:
                    pass  # any other key ignored while modal is open
                elif event.key == pygame.K_SPACE:
                    self._toggle_training()
                elif event.key == pygame.K_s:
                    self._do_step()
                elif event.key == pygame.K_r:
                    self._reset_network()
                elif event.key == pygame.K_l:
                    self._toggle_language()
                elif event.key == pygame.K_m:
                    self.use_pytorch = not self.use_pytorch
                    self.panel.toggle_pytorch.value = self.use_pytorch
                    self._toggle_mode(self.use_pytorch)
                elif event.key == pygame.K_h:
                    self._open_modal("help")
                elif event.key == pygame.K_w:
                    self._open_modal("weights")
                elif event.key == pygame.K_c:
                    self._open_modal("confusion")
                elif event.key == pygame.K_g:
                    self._open_modal("gradients")
                elif event.key == pygame.K_a:
                    self._open_modal("activations")
                elif event.key == pygame.K_f:
                    self._run_lr_finder()

            # Panel events
            if self.panel.handle_event(event):
                continue

    def _update(self):
        """Update state."""
        mouse_pos = pygame.mouse.get_pos()
        self.panel.update(mouse_pos)
        self.animation.update(self.dt, self.network_view)

    def _render(self):
        """Render everything."""
        sw, sh = self.screen.get_size()
        self.screen.fill(Colors.BG_PRIMARY)

        # ─── Layout areas ─────────────────────────────────────────────
        net_area = (0, 0, sw - PANEL_WIDTH, sh - CHART_HEIGHT)
        chart_area_x = 0
        chart_area_y = sh - CHART_HEIGHT
        chart_w = (sw - PANEL_WIDTH) // 2
        chart_area_loss = (chart_area_x, chart_area_y, chart_w, CHART_HEIGHT)

        is_2d = self.X_data is not None and self.X_data.shape[1] == 2
        if is_2d:
            chart_area_acc = (chart_area_x + chart_w, chart_area_y,
                             chart_w // 2, CHART_HEIGHT)
            chart_area_decision = (chart_area_x + chart_w + chart_w // 2, chart_area_y,
                                  chart_w // 2, CHART_HEIGHT)
        else:
            chart_area_acc = (chart_area_x + chart_w, chart_area_y,
                             chart_w, CHART_HEIGHT)
            chart_area_decision = None

        # ─── Subtle dot grid on network canvas ───────────────────────
        net_w = sw - PANEL_WIDTH
        net_h = sh - CHART_HEIGHT
        grid_spacing = 40
        for gx in range(grid_spacing, net_w, grid_spacing):
            for gy in range(grid_spacing, net_h, grid_spacing):
                pygame.draw.circle(self.screen, Colors.BG_TERTIARY, (gx, gy), 1)

        # ─── Network visualization ────────────────────────────────────
        snapshot = self.network.get_snapshot()
        mouse_pos = pygame.mouse.get_pos()

        # Only pass mouse for network area
        net_mouse = mouse_pos if (0 <= mouse_pos[0] < sw - PANEL_WIDTH and
                                   0 <= mouse_pos[1] < sh - CHART_HEIGHT) else None

        self.network_view.draw(self.screen, snapshot, net_area, net_mouse)

        # ─── Animation ────────────────────────────────────────────────
        self.animation.draw(self.screen, self.network_view)

        # ─── Charts ───────────────────────────────────────────────────
        self.loss_chart.draw(self.screen, chart_area_loss,
                            self.network.loss_history, self.i18n.t("loss"))

        self.accuracy_chart.draw(self.screen, chart_area_acc,
                                self.network.accuracy_history, self.i18n.t("accuracy"))

        if chart_area_decision and is_2d:
            self.decision_chart.draw(self.screen, chart_area_decision,
                                    self.network, self.X_data, self.y_data,
                                    self.network.epoch)

        # ─── Info overlay card ────────────────────────────────────────
        from visualization.theme import get_font
        mode = "PyTorch" if self.use_pytorch else "NumPy"
        mode_color = Colors.ACCENT_ORANGE if self.use_pytorch else Colors.ACCENT_BLUE
        mode_bg = (55, 38, 20, 200) if self.use_pytorch else (20, 38, 65, 200)

        # Engine badge
        mf = get_font(12, bold=True)
        mode_label = f"  {mode}  "
        mw = mf.size(mode_label)[0]
        badge_surf = pygame.Surface((mw + 2, 22), pygame.SRCALPHA)
        pygame.draw.rect(badge_surf, mode_bg, (0, 0, mw + 2, 22), border_radius=5)
        pygame.draw.rect(badge_surf, (*mode_color, 100), (0, 0, mw + 2, 22), 1, border_radius=5)
        self.screen.blit(badge_surf, (10, 10))
        render_text(self.screen, mode_label, (11, 13), mode_color, size=12, bold=True)

        # Epoch/Loss info card
        if self.network.loss_history:
            loss_val = self.network.loss_history[-1]
            info_parts = [f"Epoch {self.network.epoch}", f"Loss {loss_val:.4f}"]
            if self.network.accuracy_history:
                info_parts.append(f"Acc {self.network.accuracy_history[-1]:.1%}")
            info_text = "  ·  ".join(info_parts)
            info_font = get_font(12)
            iw = info_font.size(info_text)[0]
            card = pygame.Surface((iw + 20, 22), pygame.SRCALPHA)
            pygame.draw.rect(card, (22, 27, 34, 190), (0, 0, iw + 20, 22), border_radius=5)
            pygame.draw.rect(card, (*Colors.BORDER, 100), (0, 0, iw + 20, 22), 1, border_radius=5)
            self.screen.blit(card, (10, 36))
            render_text(self.screen, info_text, (20, 39), Colors.TEXT_SECONDARY, size=12)

        # ─── Chart area separator ─────────────────────────────────────
        pygame.draw.line(self.screen, Colors.BORDER,
                        (0, sh - CHART_HEIGHT), (sw - PANEL_WIDTH, sh - CHART_HEIGHT), 1)

        # ─── Control Panel ────────────────────────────────────────────
        self.panel.rect.x = sw - PANEL_WIDTH
        self.panel.rect.w = PANEL_WIDTH
        self.panel.rect.h = sh

        network_info = {
            "epoch": self.network.epoch,
            "loss": self.network.loss_history[-1] if self.network.loss_history else 0.0,
            "accuracy": self.network.accuracy_history[-1] if self.network.accuracy_history else None,
            "total_params": self.network.total_params,
            "is_training": self.is_training,
            "status": "training" if self.is_training else ("idle" if self.network.epoch == 0 else "paused"),
        }

        self.panel.draw(self.screen, network_info)

        # ─── Modals ───────────────────────────────────────────────────
        if self.active_modal == "help":
            self._draw_help_modal()
        elif self.active_modal == "weights":
            snapshot = self.network.get_snapshot()
            self.weight_histogram.draw(self.screen, snapshot)
        elif self.active_modal == "confusion":
            self.confusion_matrix_view.draw(self.screen, self.network,
                                             self.X_data, self.y_data)
        elif self.active_modal == "gradients":
            snapshot = self.network.get_snapshot()
            self.gradient_chart.draw(self.screen, snapshot,
                                     self.network.gradient_norm_history)
        elif self.active_modal == "activations":
            snapshot = self.network.get_snapshot()
            self.activation_heatmap.draw(self.screen, snapshot)
        elif self.active_modal == "lr_finder":
            self.lr_finder_view.draw(self.screen, self.lr_finder_results,
                                     self.lr_finder_suggested)

    def _draw_help_modal(self):
        """Draw help/keyboard shortcuts modal."""
        from visualization.theme import get_font
        sw, sh = self.screen.get_size()
        t = self.i18n.t

        # Overlay
        overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 170))
        self.screen.blit(overlay, (0, 0))

        # Modal box
        mw, mh = 420, 360
        mx = (sw - mw) // 2
        my = (sh - mh) // 2

        # Shadow
        shadow = pygame.Surface((mw + 20, mh + 20), pygame.SRCALPHA)
        pygame.draw.rect(shadow, (0, 0, 0, 80), (10, 10, mw, mh), border_radius=14)
        self.screen.blit(shadow, (mx - 10, my - 10))

        draw_rounded_rect(self.screen, Colors.BG_SECONDARY,
                         (mx, my, mw, mh), radius=12, border=1,
                         border_color=Colors.ACCENT_BLUE)

        # Header accent bar
        header_surf = pygame.Surface((mw, 44), pygame.SRCALPHA)
        pygame.draw.rect(header_surf, (88, 166, 255, 25), (0, 0, mw, 44), border_radius=12)
        self.screen.blit(header_surf, (mx, my))
        pygame.draw.line(self.screen, Colors.BORDER,
                        (mx + 12, my + 44), (mx + mw - 12, my + 44), 1)

        render_text(self.screen, t("modal_help_title"),
                   (mx + mw // 2, my + 12), Colors.ACCENT_BLUE, size=17, center=True, bold=True)

        shortcuts = [
            "help_space", "help_s", "help_r", "help_l",
            "help_m", "help_h", "help_esc", "help_scroll",
        ]

        for i, key in enumerate(shortcuts):
            row_y = my + 58 + i * 32
            if i % 2 == 0:
                row_surf = pygame.Surface((mw - 24, 28), pygame.SRCALPHA)
                pygame.draw.rect(row_surf, (255, 255, 255, 6), (0, 0, mw - 24, 28), border_radius=4)
                self.screen.blit(row_surf, (mx + 12, row_y - 2))
            render_text(self.screen, t(key), (mx + 24, row_y),
                       Colors.TEXT_PRIMARY, size=13)

        # Close hint
        pygame.draw.line(self.screen, Colors.BORDER,
                        (mx + 12, my + mh - 36), (mx + mw - 12, my + mh - 36), 1)
        render_text(self.screen, t("close") + "  [Esc]",
                   (mx + mw // 2, my + mh - 24), Colors.TEXT_MUTED, size=11, center=True)

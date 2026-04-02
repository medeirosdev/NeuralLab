# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Control Panel — Right-side Panel with All Controls
# Fixed: uses absolute screen coordinates, clip rect for scroll,
# proper event/draw coordinate consistency
# ==============================================================================

import pygame
from config import Colors, PANEL_WIDTH, MAX_LAYERS, MAX_NEURONS_PER_LAYER
from visualization.theme import render_text, draw_rounded_rect, get_font
from ui.widgets import Button, Slider, Dropdown, Toggle, NumberInput


class ControlPanel:
    """
    Right-side control panel. All widget positions are in absolute
    screen coordinates so event handling (collidepoint) works correctly.
    Scroll is handled via pygame clip rect, not subsurface.
    """

    def __init__(self, x, y, w, h, i18n, callbacks):
        self.rect = pygame.Rect(x, y, w, h)
        self.i18n = i18n
        self.callbacks = callbacks
        self.scroll_y = 0
        self.max_scroll = 0
        self._content_height = 0

        self._widgets = []
        self._layer_widgets = []

        self._build_widgets()

    def _build_widgets(self):
        """Create all panel widgets (positions set during layout)."""
        self._widgets = []

        self.btn_train = Button(0, 0, 100, 34, "▶ Train",
                                self.callbacks.get("train"),
                                color=Colors.BTN_PRIMARY,
                                hover_color=Colors.BTN_PRIMARY_HOVER)

        self.btn_stop = Button(0, 0, 100, 34, "■ Stop",
                               self.callbacks.get("stop"),
                               color=Colors.BTN_DANGER,
                               hover_color=Colors.BTN_DANGER_HOVER)

        self.btn_step = Button(0, 0, 100, 30, "⏭ Step",
                               self.callbacks.get("step"))

        self.btn_reset = Button(0, 0, 100, 30, "↺ Reset",
                                self.callbacks.get("reset"))

        self.slider_lr = Slider(0, 0, 100, 36, 0.0001, 1.0, 0.01,
                                label="Learning Rate",
                                callback=self.callbacks.get("set_lr"),
                                fmt="{:.4f}", log_scale=True)

        self.slider_speed = Slider(0, 0, 100, 36, 0.1, 10.0, 1.0,
                                   label="Training Speed",
                                   callback=self.callbacks.get("set_speed"),
                                   fmt="{:.1f}x")

        self.slider_batch = Slider(0, 0, 100, 36, 1, 256, 32,
                                   label="Batch Size",
                                   callback=self.callbacks.get("set_batch_size"),
                                   fmt="{:.0f}")

        self.dropdown_optimizer = Dropdown(0, 0, 100, 28, [
            ("sgd", "SGD"),
            ("sgd_momentum", "SGD + Momentum"),
            ("adam", "Adam"),
        ], selected=2, label="Optimizer",
            callback=self.callbacks.get("set_optimizer"),
            option_tooltips={
                "sgd": (
                    "Stochastic Gradient Descent — atualiza os pesos na direcao "
                    "oposta ao gradiente. Simples e previsivel, mas pode ser lento "
                    "e sensivel ao learning rate."
                ),
                "sgd_momentum": (
                    "SGD com Momentum — acumula velocidade na direcao do gradiente, "
                    "acelerando em direcoes consistentes e amortecendo oscilacoes. "
                    "Convergencia mais rapida que SGD puro."
                ),
                "adam": (
                    "Adaptive Moment Estimation — combina momentum com taxa de "
                    "aprendizado adaptativa por parametro. Geralmente converge rapido "
                    "e e robusto a escolha do learning rate. Recomendado para comecar."
                ),
            })

        self.dropdown_loss = Dropdown(0, 0, 100, 28, [
            ("mse", "MSE"),
            ("binary_cross_entropy", "Binary Cross-Entropy"),
            ("cross_entropy", "Cross-Entropy"),
        ], selected=1, label="Loss Function",
            callback=self.callbacks.get("set_loss"),
            option_tooltips={
                "mse": (
                    "Mean Squared Error — media dos quadrados dos erros. "
                    "Usada em regressao e classificacao binaria simples. "
                    "Pode ter gradientes pequenos quando a saida e sigmoid."
                ),
                "binary_cross_entropy": (
                    "Binary Cross-Entropy (Log Loss) — mede a divergencia entre "
                    "a distribuicao prevista e a real para 2 classes. "
                    "Use com saida sigmoid. Ideal para XOR, Circles e Moons."
                ),
                "cross_entropy": (
                    "Cross-Entropy categorica — para multiplas classes. "
                    "Use com saida softmax. Ideal para Spiral, Gaussian e MNIST."
                ),
            })

        self.dropdown_dataset = Dropdown(0, 0, 100, 28, [
            ("xor", "XOR"),
            ("circles", "Circles"),
            ("moons", "Moons"),
            ("spiral", "Spiral (3 classes)"),
            ("gaussian", "Gaussian (3 classes)"),
            ("mnist", "MNIST Digits"),
        ], selected=0, label="Dataset",
            callback=self.callbacks.get("set_dataset"),
            option_tooltips={
                "xor": (
                    "XOR logico — 4 grupos em (0,0), (0,1), (1,0), (1,1). "
                    "Classico problema nao linearmente separavel. "
                    "Requer ao menos 1 camada oculta para resolver."
                ),
                "circles": (
                    "Circulos concentricos — classe 0 e o anel externo, "
                    "classe 1 e o circulo interno. A fronteira de decisao "
                    "precisa ser curva; uma rede linear nao consegue separar."
                ),
                "moons": (
                    "Duas luas entrelagadas — 2 classes em formato de crescente. "
                    "A fronteira otima tem forma de S. Menos simetrico que circles, "
                    "mais facil que spiral."
                ),
                "spiral": (
                    "3 espirais entrelagadas — problema multi-classe de alta dificuldade. "
                    "A rede precisa aprender fronteiras muito nao lineares. "
                    "Usa Cross-Entropy + Softmax. Recomenda-se redes mais profundas."
                ),
                "gaussian": (
                    "3 grupos gaussianos — os clusters estao bem separados em um circulo. "
                    "Problema multi-classe mais facil, bom para testar otimizadores. "
                    "Usa Cross-Entropy + Softmax."
                ),
                "mnist": (
                    "Digitos manuscritos reais (MNIST) — 784 entradas (imagem 28x28 px), "
                    "10 classes (digitos 0 a 9). Usa 5000 amostras de treino. "
                    "Nao tem visualizacao de fronteira de decisao. "
                    "Requer redes com mais neuronios."
                ),
            })

        self.btn_add_layer = Button(0, 0, 100, 28, "+ Add Hidden Layer",
                                    self.callbacks.get("add_layer"),
                                    color=Colors.BG_TERTIARY,
                                    hover_color=Colors.BG_HOVER)

        self.toggle_pytorch = Toggle(0, 0, label="",
                                     value=False,
                                     callback=self.callbacks.get("toggle_mode"))

        self.toggle_step_mode = Toggle(0, 0, label="",
                                       value=False,
                                       callback=self.callbacks.get("toggle_step_mode"))

        self.btn_language = Button(0, 0, 100, 28, "🇺🇸 English",
                                   self.callbacks.get("toggle_language"),
                                   color=Colors.BG_TERTIARY,
                                   hover_color=Colors.BG_HOVER)

        # ─── Analysis buttons ─────────────────────────────────────────
        self.btn_weights = Button(0, 0, 60, 26, "Pesos [W]",
                                  self.callbacks.get("show_weights"),
                                  color=Colors.BG_TERTIARY, hover_color=Colors.BG_HOVER)
        self.btn_confusion = Button(0, 0, 60, 26, "Confusão [C]",
                                    self.callbacks.get("show_confusion"),
                                    color=Colors.BG_TERTIARY, hover_color=Colors.BG_HOVER)
        self.btn_gradients = Button(0, 0, 60, 26, "Grads [G]",
                                    self.callbacks.get("show_gradients"),
                                    color=Colors.BG_TERTIARY, hover_color=Colors.BG_HOVER)
        self.btn_activations = Button(0, 0, 60, 26, "Ativações [A]",
                                      self.callbacks.get("show_activations"),
                                      color=Colors.BG_TERTIARY, hover_color=Colors.BG_HOVER)
        self.btn_lr_finder = Button(0, 0, 60, 26, "LR Finder [F]",
                                    self.callbacks.get("run_lr_finder"),
                                    color=Colors.BG_TERTIARY, hover_color=Colors.BG_HOVER)

        self._widgets = [
            self.btn_train, self.btn_stop, self.btn_step, self.btn_reset,
            self.slider_lr, self.slider_speed, self.slider_batch,
            self.dropdown_optimizer, self.dropdown_loss, self.dropdown_dataset,
            self.btn_add_layer, self.toggle_pytorch, self.toggle_step_mode,
            self.btn_language,
            self.btn_weights, self.btn_confusion, self.btn_gradients,
            self.btn_activations, self.btn_lr_finder,
        ]

    def build_layer_widgets(self, layer_sizes, layer_activations):
        """Build per-layer neuron inputs and activation dropdowns."""
        self._layer_widgets = []

        activation_options = [
            ("none", "None"), ("relu", "ReLU"), ("leaky_relu", "Leaky ReLU"),
            ("sigmoid", "Sigmoid"), ("tanh", "Tanh"), ("softmax", "Softmax"),
        ]

        for i, (size, act) in enumerate(zip(layer_sizes, layer_activations)):
            is_input = (i == 0)
            is_output = (i == len(layer_sizes) - 1)

            neuron_input = NumberInput(0, 0, 100, 26, value=size,
                                       min_val=1, max_val=MAX_NEURONS_PER_LAYER,
                                       callback=lambda v, idx=i: self.callbacks.get("set_neurons", lambda a, b: None)(idx, v))
            neuron_input.enabled = not is_input

            act_dropdown = Dropdown(0, 0, 100, 26, activation_options,
                                    label="",
                                    callback=lambda v, idx=i: self.callbacks.get("set_activation", lambda a, b: None)(idx, v))
            act_dropdown.set_selected_by_value(act)

            remove_btn = None
            if not is_input and not is_output and len(layer_sizes) > 2:
                remove_btn = Button(0, 0, 22, 22, "✕",
                                    callback=lambda idx=i: self.callbacks.get("remove_layer", lambda a: None)(idx),
                                    color=Colors.BTN_DANGER,
                                    hover_color=Colors.BTN_DANGER_HOVER)

            self._layer_widgets.append({
                "neuron_input": neuron_input,
                "act_dropdown": act_dropdown,
                "remove_btn": remove_btn,
                "is_input": is_input,
                "is_output": is_output,
                "index": i,
            })

    def _layout(self, network_info=None):
        """Compute all widget positions in absolute screen coordinates."""
        px = self.rect.x + 12   # panel content x
        pw = self.rect.w - 24   # panel content width
        y = self.rect.y + 10 - self.scroll_y  # start y with scroll

        t = self.i18n.t
        info = network_info or {}
        btn_w = (pw - 8) // 2

        # Title
        y += 30

        # ─── Controls ────────────────────────────────────────────────
        y += 32  # section header

        is_training = info.get("is_training", False)
        self.btn_train.text = "⏸ " + t("pause") if is_training else "▶ " + t("train")
        self._set_widget_rect(self.btn_train, px, y, btn_w, 34)
        self._set_widget_rect(self.btn_stop, px + btn_w + 8, y, btn_w, 34)
        y += 40

        self._set_widget_rect(self.btn_step, px, y, btn_w, 30)
        self._set_widget_rect(self.btn_reset, px + btn_w + 8, y, btn_w, 30)
        y += 38

        # ─── Info ────────────────────────────────────────────────────
        y += 32
        accuracy = info.get("accuracy", None)
        y += 20  # epoch
        y += 20  # loss
        if accuracy is not None:
            y += 20  # accuracy
        y += 20  # params
        y += 28  # status

        # ─── Training ────────────────────────────────────────────────
        y += 32
        self._set_widget_rect(self.slider_lr, px, y, pw, 36)
        y += 42
        self._set_widget_rect(self.slider_speed, px, y, pw, 36)
        y += 42
        self._set_widget_rect(self.slider_batch, px, y, pw, 36)
        y += 48

        self._set_widget_rect(self.dropdown_optimizer, px, y + 16, pw, 28)
        y += 52
        self._set_widget_rect(self.dropdown_loss, px, y + 16, pw, 28)
        y += 50

        # ─── Dataset ────────────────────────────────────────────────
        y += 32
        self._set_widget_rect(self.dropdown_dataset, px, y + 16, pw, 28)
        y += 50

        # ─── Architecture ────────────────────────────────────────────
        y += 32
        for lw in self._layer_widgets:
            y += 16  # label
            has_remove = lw["remove_btn"] is not None
            remove_space = 28 if has_remove else 0
            self._set_widget_rect(lw["neuron_input"], px, y, 100, 26)
            self._set_widget_rect(lw["act_dropdown"], px + 108, y, pw - 108 - remove_space, 26)
            if lw["remove_btn"]:
                self._set_widget_rect(lw["remove_btn"], px + pw - 24, y, 22, 22)
            y += 32

        self._set_widget_rect(self.btn_add_layer, px, y, pw, 28)
        y += 36

        # ─── Mode ────────────────────────────────────────────────────
        y += 32
        self._set_widget_rect(self.toggle_pytorch, px + pw - 44, y, 44, 22)
        y += 30
        self._set_widget_rect(self.toggle_step_mode, px + pw - 44, y, 44, 22)
        y += 30

        # ─── Analysis ────────────────────────────────────────────────
        y += 32  # section header
        bw3 = (pw - 8) // 3
        bw2 = (pw - 4) // 2
        self._set_widget_rect(self.btn_weights,    px,             y, bw3, 26)
        self._set_widget_rect(self.btn_confusion,  px + bw3 + 4,  y, bw3, 26)
        self._set_widget_rect(self.btn_gradients,  px + 2*(bw3+4), y, bw3, 26)
        y += 32
        self._set_widget_rect(self.btn_activations, px,          y, bw2, 26)
        self._set_widget_rect(self.btn_lr_finder,  px + bw2 + 4, y, bw2, 26)
        y += 34

        # ─── Language ────────────────────────────────────────────────
        y += 32
        lang_text = "🇧🇷 PT-BR" if self.i18n.language == "pt_br" else "🇺🇸 English"
        self.btn_language.text = lang_text
        self._set_widget_rect(self.btn_language, px, y, pw, 28)
        y += 36

        # Help text
        y += 24

        # Track content height
        total_content = y - (self.rect.y - self.scroll_y)
        self._content_height = total_content
        self.max_scroll = max(0, total_content - self.rect.h + 20)

    def _set_widget_rect(self, widget, x, y, w, h):
        """Set widget rect to absolute screen coordinates."""
        widget.rect.x = x
        widget.rect.y = y
        widget.rect.w = w
        widget.rect.h = h
        # Also update sub-rects for sliders, number inputs, etc
        if hasattr(widget, '_track_rect'):
            widget._track_rect = pygame.Rect(x + 8, y + h - 14, w - 16, 8)
        if hasattr(widget, '_btn_minus'):
            widget._btn_minus = pygame.Rect(x, y, h, h)
            widget._btn_plus = pygame.Rect(x + w - h, y, h, h)

    def handle_event(self, event):
        """Handle input events."""
        if event.type == pygame.MOUSEWHEEL:
            if self.rect.collidepoint(pygame.mouse.get_pos()):
                self.scroll_y = max(0, min(self.max_scroll,
                                          self.scroll_y - event.y * 30))
                return True

        # Check if click is inside panel area
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.rect.collidepoint(event.pos):
                # Close any expanded dropdowns when clicking outside
                for w in self._widgets:
                    if isinstance(w, Dropdown):
                        w.expanded = False
                for lw in self._layer_widgets:
                    lw["act_dropdown"].expanded = False
                return False

        # Handle expanded dropdowns first (they render on top)
        for w in reversed(self._widgets):
            if isinstance(w, Dropdown) and w.expanded:
                if w.handle_event(event):
                    return True

        for lw in reversed(self._layer_widgets):
            if lw["act_dropdown"].expanded:
                if lw["act_dropdown"].handle_event(event):
                    return True

        # Then handle all other widgets
        for w in self._widgets:
            if not isinstance(w, Dropdown) or not w.expanded:
                if w.handle_event(event):
                    return True

        for lw in self._layer_widgets:
            for key in ["neuron_input", "act_dropdown", "remove_btn"]:
                widget = lw.get(key)
                if widget and widget.handle_event(event):
                    return True

        return False

    def update(self, mouse_pos):
        """Update hover states."""
        for w in self._widgets:
            w.update(mouse_pos)
        for lw in self._layer_widgets:
            for key in ["neuron_input", "act_dropdown", "remove_btn"]:
                widget = lw.get(key)
                if widget:
                    widget.update(mouse_pos)

    def draw(self, surface, network_info=None):
        """Draw the entire control panel with proper clipping."""
        t = self.i18n.t
        info = network_info or {}

        # Run layout to set all widget positions
        self._layout(network_info)

        # ─── Panel Background ─────────────────────────────────────────
        panel_surf = pygame.Surface((self.rect.w, self.rect.h), pygame.SRCALPHA)
        pygame.draw.rect(panel_surf, (*Colors.BG_PANEL, 245),
                        (0, 0, self.rect.w, self.rect.h))
        surface.blit(panel_surf, (self.rect.x, self.rect.y))
        pygame.draw.line(surface, Colors.BORDER,
                        (self.rect.x, self.rect.y),
                        (self.rect.x, self.rect.bottom), 1)

        # Set clip rect for scrollable content
        old_clip = surface.get_clip()
        surface.set_clip(self.rect)

        px = self.rect.x + 12
        pw = self.rect.w - 24
        y = self.rect.y + 10 - self.scroll_y
        btn_w = (pw - 8) // 2

        # ─── Title ────────────────────────────────────────────────────
        title_surf = pygame.Surface((self.rect.w, 36), pygame.SRCALPHA)
        pygame.draw.rect(title_surf, (88, 166, 255, 18), (0, 0, self.rect.w, 36))
        surface.blit(title_surf, (self.rect.x, y - 4))
        render_text(surface, "⚙ " + t("app_title"), (px, y + 4),
                   Colors.ACCENT_BLUE, size=15, bold=True)
        y += 30

        # ─── Controls Section ──────────────────────────────────────────
        y = self._draw_section(surface, t("section_controls"), px, y, pw)
        self.btn_train.draw(surface)
        self.btn_stop.draw(surface)
        y += 40
        self.btn_step.draw(surface)
        self.btn_reset.draw(surface)
        y += 38

        # ─── Info Section ─────────────────────────────────────────────
        y = self._draw_section(surface, t("section_info"), px, y, pw)

        epoch = info.get("epoch", 0)
        loss = info.get("loss", 0.0)
        accuracy = info.get("accuracy", None)
        params = info.get("total_params", 0)
        status = info.get("status", "idle")

        status_color = {
            "idle": Colors.TEXT_MUTED,
            "training": Colors.ACCENT_GREEN,
            "paused": Colors.ACCENT_YELLOW,
            "done": Colors.ACCENT_BLUE,
        }.get(status, Colors.TEXT_MUTED)

        self._draw_info_row(surface, t("epoch"), str(epoch), px, y, pw)
        y += 20
        loss_color = (Colors.ACCENT_GREEN if loss < 0.1 else
                      Colors.ACCENT_YELLOW if loss < 0.5 else
                      Colors.ACCENT_RED)
        self._draw_info_row(surface, t("loss"), f"{loss:.6f}", px, y, pw, loss_color)
        y += 20
        if accuracy is not None:
            self._draw_info_row(surface, t("accuracy"), f"{accuracy:.1%}", px, y, pw, Colors.ACCENT_GREEN)
            y += 20
        self._draw_info_row(surface, t("total_params"), str(params), px, y, pw)
        y += 20
        # Status badge
        render_text(surface, "Status", (px, y), Colors.TEXT_MUTED, size=12)
        status_label = t(f"status_{status}")
        badge_bg = {
            "idle": Colors.BG_TERTIARY,
            "training": (30, 58, 38),
            "paused": (58, 50, 20),
            "done": (22, 45, 72),
        }.get(status, Colors.BG_TERTIARY)
        font_b = get_font(11, bold=True)
        lw_badge = font_b.size(status_label)[0]
        bx = px + pw - lw_badge - 20
        draw_rounded_rect(surface, badge_bg, (bx, y - 1, lw_badge + 20, 18), radius=9)
        pygame.draw.circle(surface, status_color, (bx + 9, y + 8), 3)
        render_text(surface, status_label, (bx + 16, y), status_color, size=11, bold=True)
        y += 28

        # ─── Training Section ─────────────────────────────────────────
        y = self._draw_section(surface, t("section_training"), px, y, pw)
        self.slider_lr.draw(surface)
        y += 42
        self.slider_speed.draw(surface)
        y += 42
        self.slider_batch.draw(surface)
        y += 48
        self.dropdown_optimizer.draw(surface)
        y += 52
        self.dropdown_loss.draw(surface)
        y += 50

        # ─── Dataset Section ──────────────────────────────────────────
        y = self._draw_section(surface, t("section_dataset"), px, y, pw)
        self.dropdown_dataset.draw(surface)
        y += 50

        # ─── Architecture Section ─────────────────────────────────────
        y = self._draw_section(surface, t("section_architecture"), px, y, pw)

        for lw in self._layer_widgets:
            idx = lw["index"]
            if lw["is_input"]:
                label = t("input_layer")
            elif lw["is_output"]:
                label = t("output_layer")
            else:
                label = t("hidden_layer", n=idx)

            badge_color = (Colors.ACCENT_GREEN if lw["is_input"] else
                           Colors.ACCENT_ORANGE if lw["is_output"] else
                           Colors.ACCENT_PURPLE)
            pygame.draw.rect(surface, badge_color, (px, y + 2, 3, 12), border_radius=2)
            render_text(surface, label, (px + 8, y), Colors.TEXT_SECONDARY, size=11, bold=True)
            y += 16

            lw["neuron_input"].draw(surface)
            lw["act_dropdown"].draw(surface)
            if lw["remove_btn"]:
                lw["remove_btn"].draw(surface)
            y += 32

        self.btn_add_layer.draw(surface)
        y += 36

        # ─── Mode Section ─────────────────────────────────────────────
        y = self._draw_section(surface, t("section_mode"), px, y, pw)

        render_text(surface, "Engine", (px, y + 2), Colors.TEXT_SECONDARY, size=12)
        engine_label = "PyTorch" if self.toggle_pytorch.value else "NumPy"
        engine_color = Colors.ACCENT_ORANGE if self.toggle_pytorch.value else Colors.ACCENT_BLUE
        render_text(surface, engine_label, (px + 56, y + 2), engine_color, size=12, bold=True)
        self.toggle_pytorch.draw(surface)
        y += 30

        render_text(surface, t("step_by_step"), (px, y + 2), Colors.TEXT_SECONDARY, size=12)
        self.toggle_step_mode.draw(surface)
        y += 30

        # ─── Analysis Section ─────────────────────────────────────────
        y = self._draw_section(surface, "Análise", px, y, pw)
        self.btn_weights.draw(surface)
        self.btn_confusion.draw(surface)
        self.btn_gradients.draw(surface)
        y += 32
        self.btn_activations.draw(surface)
        self.btn_lr_finder.draw(surface)
        y += 34

        # ─── Language ─────────────────────────────────────────────────
        y = self._draw_section(surface, t("language"), px, y, pw)
        self.btn_language.draw(surface)
        y += 36

        # ─── Help ─────────────────────────────────────────────────────
        pygame.draw.line(surface, Colors.BORDER, (px, y), (px + pw, y), 1)
        render_text(surface, "⌨  Press [H] for shortcuts", (px, y + 6),
                   Colors.TEXT_MUTED, size=11)
        y += 24

        # Restore clip
        surface.set_clip(old_clip)

        # ─── Expanded Dropdown Overlays (drawn AFTER clip restore, always on top) ──
        all_dropdowns = [w for w in self._widgets if isinstance(w, Dropdown)]
        all_dropdowns += [lw["act_dropdown"] for lw in self._layer_widgets]
        for dd in all_dropdowns:
            dd.draw_expanded_overlay(surface)

        # ─── Scroll Indicator ─────────────────────────────────────────
        if self.max_scroll > 0:
            track_h = self.rect.h - 4
            thumb_h = max(30, int(track_h * self.rect.h / self._content_height))
            thumb_y = self.rect.y + 2 + int((track_h - thumb_h) * self.scroll_y / self.max_scroll)
            thumb_x = self.rect.right - 8

            pygame.draw.rect(surface, Colors.BG_TERTIARY,
                           (thumb_x, self.rect.y + 2, 5, track_h), border_radius=3)
            pygame.draw.rect(surface, Colors.ACCENT_BLUE,
                           (thumb_x, thumb_y, 5, thumb_h), border_radius=3)

    # ─── Helper Drawing ──────────────────────────────────────────────────

    def _draw_section(self, surface, title, x, y, w):
        """Draw a section header with left accent bar. Returns new y."""
        # Left accent bar
        pygame.draw.rect(surface, Colors.ACCENT_BLUE, (x, y + 5, 3, 18), border_radius=2)
        # Uppercase small label
        render_text(surface, title.upper(), (x + 10, y + 7), Colors.TEXT_MUTED, size=10, bold=True)
        # Separator line to the right of the title
        font = get_font(10, bold=True)
        title_w = font.size(title.upper())[0]
        sep_x = x + 10 + title_w + 8
        if sep_x < x + w:
            pygame.draw.line(surface, Colors.BORDER, (sep_x, y + 16), (x + w, y + 16), 1)
        y += 32
        return y

    def _draw_info_row(self, surface, label, value, x, y, w, value_color=None):
        """Draw a label: value row with right-aligned value."""
        render_text(surface, label, (x, y), Colors.TEXT_MUTED, size=12)
        # Right-align value text
        font = get_font(12, bold=True)
        val_surface = font.render(str(value), True, value_color or Colors.TEXT_PRIMARY)
        val_x = x + w - val_surface.get_width()
        surface.blit(val_surface, (val_x, y))

# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# UI Widgets — Buttons, Sliders, Dropdowns, Toggles
# ==============================================================================

import math
import pygame
from config import Colors
from visualization.theme import render_text, get_font, draw_rounded_rect


class Widget:
    """Base widget class."""

    def __init__(self, x, y, w, h):
        self.rect = pygame.Rect(x, y, w, h)
        self.visible = True
        self.enabled = True
        self.hovered = False

    def handle_event(self, event):
        pass

    def update(self, mouse_pos):
        if self.visible:
            self.hovered = self.rect.collidepoint(mouse_pos)

    def draw(self, surface):
        pass

    def set_pos(self, x, y):
        self.rect.x = x
        self.rect.y = y


class Button(Widget):
    """Styled button with hover effect and click callback."""

    def __init__(self, x, y, w, h, text, callback=None,
                 color=None, hover_color=None, text_color=None, icon=None):
        super().__init__(x, y, w, h)
        self.text = text
        self.callback = callback
        self.color = color or Colors.BTN_SECONDARY
        self.hover_color = hover_color or Colors.BTN_SECONDARY_HOVER
        self.text_color = text_color or Colors.TEXT_PRIMARY
        self.icon = icon
        self._press_anim = 0

    def handle_event(self, event):
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self._press_anim = 3
                if self.callback:
                    self.callback()
                return True
        return False

    def draw(self, surface):
        if not self.visible:
            return

        color = self.hover_color if self.hovered else self.color
        if not self.enabled:
            color = Colors.BG_TERTIARY

        r = self.rect.copy()
        if self._press_anim > 0:
            r.inflate_ip(-2, -2)
            self._press_anim -= 1

        # Border for secondary buttons
        border_col = (None if not self.enabled
                      else Colors.BORDER_LIGHT if color == Colors.BTN_SECONDARY or color == Colors.BTN_SECONDARY_HOVER
                      else None)
        if border_col:
            draw_rounded_rect(surface, color, (r.x, r.y, r.w, r.h),
                             radius=6, border=1, border_color=border_col)
        else:
            draw_rounded_rect(surface, color, (r.x, r.y, r.w, r.h), radius=6)

        text_color = self.text_color if self.enabled else Colors.TEXT_MUTED
        render_text(surface, self.text, r.center, text_color, size=13, center=True, bold=True)


class Slider(Widget):
    """Horizontal slider with value display."""

    def __init__(self, x, y, w, h, min_val, max_val, value, label="",
                 callback=None, fmt="{:.4f}", log_scale=False):
        super().__init__(x, y, w, h)
        self.min_val = min_val
        self.max_val = max_val
        self.value = value
        self.label = label
        self.callback = callback
        self.fmt = fmt
        self.log_scale = log_scale
        self.dragging = False
        self._track_rect = pygame.Rect(x + 8, y + h - 14, w - 16, 8)

    def set_pos(self, x, y):
        super().set_pos(x, y)
        self._track_rect = pygame.Rect(x + 8, y + self.rect.h - 14, self.rect.w - 16, 8)

    def handle_event(self, event):
        if not self.visible or not self.enabled:
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            expanded = self._track_rect.inflate(10, 16)
            if expanded.collidepoint(event.pos):
                self.dragging = True
                self._update_value(event.pos[0])
                return True

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True

        elif event.type == pygame.MOUSEMOTION:
            if self.dragging:
                self._update_value(event.pos[0])
                return True

        return False

    def _update_value(self, mouse_x):
        t = (mouse_x - self._track_rect.x) / self._track_rect.w
        t = max(0.0, min(1.0, t))

        if self.log_scale:
            log_min = math.log10(max(self.min_val, 1e-10))
            log_max = math.log10(self.max_val)
            self.value = 10 ** (log_min + t * (log_max - log_min))
        else:
            self.value = self.min_val + t * (self.max_val - self.min_val)

        if self.callback:
            self.callback(self.value)

    def draw(self, surface):
        if not self.visible:
            return

        # Label and value (right-aligned)
        render_text(surface, self.label, (self.rect.x, self.rect.y),
                   Colors.TEXT_SECONDARY, size=12)
        val_text = self.fmt.format(self.value)
        font = get_font(12, bold=True)
        val_surf = font.render(val_text, True, Colors.ACCENT_CYAN)
        surface.blit(val_surf, (self.rect.right - val_surf.get_width(), self.rect.y))

        # Track
        self._track_rect.x = self.rect.x + 8
        self._track_rect.y = self.rect.y + self.rect.h - 14
        self._track_rect.w = self.rect.w - 16

        pygame.draw.rect(surface, Colors.BG_TERTIARY,
                        self._track_rect, border_radius=4)

        # Fill
        if self.log_scale:
            log_min = math.log10(max(self.min_val, 1e-10))
            log_max = math.log10(self.max_val)
            t = (math.log10(max(self.value, 1e-10)) - log_min) / (log_max - log_min + 1e-10)
        else:
            t = (self.value - self.min_val) / (self.max_val - self.min_val + 1e-10)
        t = max(0.0, min(1.0, t))

        fill_w = int(t * self._track_rect.w)
        if fill_w > 0:
            pygame.draw.rect(surface, Colors.ACCENT_BLUE,
                           (self._track_rect.x, self._track_rect.y, fill_w, 8),
                           border_radius=4)

        # Knob
        knob_x = self._track_rect.x + fill_w
        knob_y = self._track_rect.y + 4
        mouse_pos = pygame.mouse.get_pos()
        is_hover = self.dragging or self._track_rect.inflate(10, 16).collidepoint(mouse_pos)
        knob_color = Colors.TEXT_PRIMARY if self.dragging else Colors.ACCENT_BLUE
        if is_hover:
            glow = pygame.Surface((22, 22), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*knob_color, 55), (11, 11), 11)
            surface.blit(glow, (knob_x - 11, knob_y - 11))
        pygame.draw.circle(surface, knob_color, (knob_x, knob_y), 8 if is_hover else 6)
        pygame.draw.circle(surface, Colors.BG_PRIMARY, (knob_x, knob_y), 4 if is_hover else 3)


class Dropdown(Widget):
    """Click-to-expand dropdown selector."""

    def __init__(self, x, y, w, h, options, selected=0, label="", callback=None,
                 option_tooltips=None):
        super().__init__(x, y, w, h)
        self.options = options  # list of (value, display_text) tuples
        self.selected = selected
        self.label = label
        self.callback = callback
        self.expanded = False
        self._option_rects = []
        self.option_tooltips = option_tooltips or {}  # {value: description_text}

    def handle_event(self, event):
        if not self.visible or not self.enabled:
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.expanded:
                # Check option clicks
                for i, orect in enumerate(self._option_rects):
                    if orect.collidepoint(event.pos):
                        self.selected = i
                        self.expanded = False
                        if self.callback:
                            self.callback(self.options[i][0])
                        return True
                self.expanded = False
                return True
            elif self.rect.collidepoint(event.pos):
                self.expanded = True
                return True

        return False

    @property
    def selected_value(self):
        if 0 <= self.selected < len(self.options):
            return self.options[self.selected][0]
        return None

    @property
    def selected_text(self):
        if 0 <= self.selected < len(self.options):
            return self.options[self.selected][1]
        return ""

    def set_selected_by_value(self, value):
        for i, (v, _) in enumerate(self.options):
            if v == value:
                self.selected = i
                return

    def draw(self, surface):
        """Draw the dropdown base (label + box + arrow). Never draws the expanded list inline."""
        if not self.visible:
            return

        # Label
        if self.label:
            render_text(surface, self.label, (self.rect.x, self.rect.y - 16),
                       Colors.TEXT_SECONDARY, size=11)

        # Main box
        border_color = Colors.ACCENT_BLUE if self.expanded else Colors.BORDER
        draw_rounded_rect(surface, Colors.BG_TERTIARY,
                         (self.rect.x, self.rect.y, self.rect.w, self.rect.h),
                         radius=6, border=1, border_color=border_color)

        # Selected text
        render_text(surface, self.selected_text,
                   (self.rect.x + 10, self.rect.y + (self.rect.h - 13) // 2),
                   Colors.TEXT_PRIMARY, size=13)

        # Arrow
        arrow_x = self.rect.right - 18
        arrow_y = self.rect.y + self.rect.h // 2
        if self.expanded:
            points = [(arrow_x - 4, arrow_y + 2), (arrow_x, arrow_y - 3), (arrow_x + 4, arrow_y + 2)]
        else:
            points = [(arrow_x - 4, arrow_y - 2), (arrow_x, arrow_y + 3), (arrow_x + 4, arrow_y - 2)]
        pygame.draw.polygon(surface, Colors.TEXT_MUTED, points)

    def draw_expanded_overlay(self, surface):
        """Draw the expanded option list. Must be called AFTER all other widgets and outside any clip rect."""
        if not self.visible or not self.expanded:
            return

        self._option_rects = []
        opt_y = self.rect.bottom + 2

        panel_h = len(self.options) * 28 + 4

        # Shadow
        shadow = pygame.Surface((self.rect.w + 8, panel_h + 8), pygame.SRCALPHA)
        pygame.draw.rect(shadow, (0, 0, 0, 80), (4, 4, self.rect.w, panel_h), border_radius=8)
        surface.blit(shadow, (self.rect.x - 4, opt_y - 4))

        # Background panel
        panel_surf = pygame.Surface((self.rect.w, panel_h), pygame.SRCALPHA)
        pygame.draw.rect(panel_surf, (28, 33, 40, 252), (0, 0, self.rect.w, panel_h), border_radius=8)
        pygame.draw.rect(panel_surf, (*Colors.ACCENT_BLUE, 120), (0, 0, self.rect.w, panel_h),
                        1, border_radius=8)
        surface.blit(panel_surf, (self.rect.x, opt_y))

        mouse_pos = pygame.mouse.get_pos()
        hovered_tooltip = None

        for i, (val, text) in enumerate(self.options):
            orect = pygame.Rect(self.rect.x, opt_y + 2 + i * 28, self.rect.w, 28)
            self._option_rects.append(orect)

            if orect.collidepoint(mouse_pos):
                pygame.draw.rect(surface, Colors.BG_HOVER,
                               (orect.x + 4, orect.y + 1, orect.w - 8, orect.h - 2),
                               border_radius=5)
                if val in self.option_tooltips:
                    hovered_tooltip = (self.option_tooltips[val], orect)

            # Tooltip indicator dot
            if val in self.option_tooltips:
                pygame.draw.circle(surface, Colors.TEXT_MUTED,
                                  (orect.x + 6, orect.y + 14), 2)

            color = Colors.ACCENT_BLUE if i == self.selected else Colors.TEXT_PRIMARY
            render_text(surface, text, (orect.x + 14, orect.y + 7), color, size=13)
            if i == self.selected:
                render_text(surface, "✓", (orect.right - 22, orect.y + 7),
                           Colors.ACCENT_BLUE, size=12, bold=True)

        # Draw tooltip for hovered option
        if hovered_tooltip:
            self._draw_option_tooltip(surface, hovered_tooltip[0], hovered_tooltip[1])

    def _draw_option_tooltip(self, surface, text, anchor_rect):
        """Draw a description tooltip to the left of the expanded list."""
        font = get_font(12)
        sw = surface.get_width()

        # Word-wrap text at ~220px
        max_w = 230
        words = text.split()
        lines = []
        current = ""
        for word in words:
            test = (current + " " + word).strip()
            if font.size(test)[0] <= max_w - 16:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)

        pad = 10
        line_h = 17
        box_w = max(font.size(l)[0] for l in lines) + pad * 2
        box_h = len(lines) * line_h + pad * 2

        # Position: to the left of the dropdown, vertically aligned with anchor row
        tx = anchor_rect.x - box_w - 8
        ty = anchor_rect.y + (anchor_rect.h - box_h) // 2

        # Clamp vertically
        screen_h = surface.get_height()
        ty = max(4, min(screen_h - box_h - 4, ty))

        # Clamp horizontally (if too far left, show to the right instead)
        if tx < 4:
            tx = anchor_rect.right + 8

        # Shadow
        sh_surf = pygame.Surface((box_w + 6, box_h + 6), pygame.SRCALPHA)
        pygame.draw.rect(sh_surf, (0, 0, 0, 70), (3, 3, box_w, box_h), border_radius=8)
        surface.blit(sh_surf, (tx - 3, ty - 3))

        # Box
        tip_surf = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        pygame.draw.rect(tip_surf, (18, 24, 34, 248), (0, 0, box_w, box_h), border_radius=8)
        pygame.draw.rect(tip_surf, (*Colors.ACCENT_BLUE, 100), (0, 0, box_w, box_h), 1, border_radius=8)
        surface.blit(tip_surf, (tx, ty))

        for i, line in enumerate(lines):
            color = Colors.TEXT_SECONDARY if i > 0 else Colors.TEXT_PRIMARY
            render_text(surface, line, (tx + pad, ty + pad + i * line_h), color, size=12)


class Toggle(Widget):
    """On/Off toggle switch."""

    def __init__(self, x, y, label="", value=False, callback=None):
        super().__init__(x, y, 44, 22)
        self.label = label
        self.value = value
        self.callback = callback
        self._anim_t = 1.0 if value else 0.0

    def handle_event(self, event):
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.value = not self.value
                if self.callback:
                    self.callback(self.value)
                return True
        return False

    def draw(self, surface):
        if not self.visible:
            return

        # Animate
        target = 1.0 if self.value else 0.0
        self._anim_t += (target - self._anim_t) * 0.3

        # Label
        if self.label:
            render_text(surface, self.label, (self.rect.x, self.rect.y - 16),
                       Colors.TEXT_SECONDARY, size=11)

        # Track
        track_color = Colors.ACCENT_GREEN if self.value else Colors.BG_TERTIARY
        pygame.draw.rect(surface, track_color,
                        (self.rect.x, self.rect.y, 44, 22), border_radius=11)

        # Knob
        knob_x = self.rect.x + 4 + int(self._anim_t * 22)
        pygame.draw.circle(surface, Colors.TEXT_PRIMARY, (knob_x, self.rect.y + 11), 8)


class NumberInput(Widget):
    """Numeric input with +/- buttons."""

    def __init__(self, x, y, w, h, value=1, min_val=1, max_val=999,
                 label="", callback=None):
        super().__init__(x, y, w, h)
        self.value = value
        self.min_val = min_val
        self.max_val = max_val
        self.label = label
        self.callback = callback
        self._btn_minus = pygame.Rect(x, y, h, h)
        self._btn_plus = pygame.Rect(x + w - h, y, h, h)

    def set_pos(self, x, y):
        super().set_pos(x, y)
        self._btn_minus = pygame.Rect(x, y, self.rect.h, self.rect.h)
        self._btn_plus = pygame.Rect(x + self.rect.w - self.rect.h, y, self.rect.h, self.rect.h)

    def handle_event(self, event):
        if not self.visible or not self.enabled:
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._btn_minus.collidepoint(event.pos):
                self.value = max(self.min_val, self.value - 1)
                if self.callback:
                    self.callback(self.value)
                return True
            elif self._btn_plus.collidepoint(event.pos):
                self.value = min(self.max_val, self.value + 1)
                if self.callback:
                    self.callback(self.value)
                return True
        return False

    def draw(self, surface):
        if not self.visible:
            return

        self._btn_minus.topleft = (self.rect.x, self.rect.y)
        self._btn_plus.topleft = (self.rect.right - self.rect.h, self.rect.y)

        # Label
        if self.label:
            render_text(surface, self.label, (self.rect.x, self.rect.y - 16),
                       Colors.TEXT_SECONDARY, size=11)

        # Background
        draw_rounded_rect(surface, Colors.BG_TERTIARY,
                         (self.rect.x, self.rect.y, self.rect.w, self.rect.h), radius=6)

        # Minus button
        mouse_pos = pygame.mouse.get_pos()
        minus_color = Colors.BG_HOVER if self._btn_minus.collidepoint(mouse_pos) else Colors.BG_TERTIARY
        draw_rounded_rect(surface, minus_color,
                         (self._btn_minus.x, self._btn_minus.y, self._btn_minus.w, self._btn_minus.h),
                         radius=6)
        render_text(surface, "−", self._btn_minus.center, Colors.TEXT_PRIMARY, size=16, center=True, bold=True)

        # Plus button
        plus_color = Colors.BG_HOVER if self._btn_plus.collidepoint(mouse_pos) else Colors.BG_TERTIARY
        draw_rounded_rect(surface, plus_color,
                         (self._btn_plus.x, self._btn_plus.y, self._btn_plus.w, self._btn_plus.h),
                         radius=6)
        render_text(surface, "+", self._btn_plus.center, Colors.TEXT_PRIMARY, size=16, center=True, bold=True)

        # Value
        render_text(surface, str(self.value), self.rect.center, Colors.ACCENT_CYAN, size=15, center=True, bold=True)

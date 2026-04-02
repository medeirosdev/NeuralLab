# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Theme & Color Utilities
# ==============================================================================

import pygame
from config import Colors


def lerp_color(c1, c2, t):
    """Linearly interpolate between two RGB colors. t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def activation_color(value, vmin=-1.0, vmax=1.0):
    """Map an activation value to a color (blue → white → orange)."""
    t = (value - vmin) / (vmax - vmin + 1e-8)
    t = max(0.0, min(1.0, t))

    if t < 0.5:
        # Blue to white
        return lerp_color(Colors.NEURON_INACTIVE, (220, 220, 230), t * 2)
    else:
        # White to orange
        return lerp_color((220, 220, 230), Colors.NEURON_ACTIVE, (t - 0.5) * 2)


def weight_color(value, wmax=1.0):
    """Map a weight value to a color (red for negative, blue for positive)."""
    if abs(wmax) < 1e-8:
        return Colors.WEIGHT_ZERO
    t = value / (wmax + 1e-8)
    t = max(-1.0, min(1.0, t))

    if t > 0:
        return lerp_color(Colors.WEIGHT_ZERO, Colors.WEIGHT_POSITIVE, t)
    else:
        return lerp_color(Colors.WEIGHT_ZERO, Colors.WEIGHT_NEGATIVE, -t)


def weight_width(value, wmax=1.0):
    """Map weight magnitude to line width."""
    from config import CONNECTION_WIDTH_MIN, CONNECTION_WIDTH_MAX
    if abs(wmax) < 1e-8:
        return CONNECTION_WIDTH_MIN
    t = abs(value) / (wmax + 1e-8)
    t = min(1.0, t)
    return CONNECTION_WIDTH_MIN + (CONNECTION_WIDTH_MAX - CONNECTION_WIDTH_MIN) * t


def alpha_surface(surface, alpha):
    """Create a copy of surface with given alpha."""
    s = surface.copy()
    s.set_alpha(int(alpha * 255))
    return s


def draw_rounded_rect(surface, color, rect, radius=8, border=0, border_color=None):
    """Draw a rounded rectangle."""
    x, y, w, h = rect
    radius = min(radius, w // 2, h // 2)

    if border > 0 and border_color:
        pygame.draw.rect(surface, border_color, (x, y, w, h), border_radius=radius)
        inner = (x + border, y + border, w - 2 * border, h - 2 * border)
        pygame.draw.rect(surface, color, inner, border_radius=max(1, radius - border))
    else:
        pygame.draw.rect(surface, color, (x, y, w, h), border_radius=radius)


def draw_glow_circle(surface, color, center, radius, glow_radius=None, alpha=40):
    """Draw a circle with a glow effect."""
    if glow_radius is None:
        glow_radius = radius + 8

    # Glow
    glow_surf = pygame.Surface((glow_radius * 2 + 4, glow_radius * 2 + 4), pygame.SRCALPHA)
    for r in range(glow_radius, radius, -2):
        a = int(alpha * (1 - (r - radius) / (glow_radius - radius + 1)))
        pygame.draw.circle(glow_surf, (*color[:3], a), (glow_radius + 2, glow_radius + 2), r)
    surface.blit(glow_surf, (center[0] - glow_radius - 2, center[1] - glow_radius - 2))

    # Main circle
    pygame.draw.circle(surface, color[:3], center, radius)


# ─── Font Manager ─────────────────────────────────────────────────────────────

_fonts = {}


def get_font(size, bold=False):
    """Get or create a pygame font of the given size."""
    key = (size, bold)
    if key not in _fonts:
        try:
            # Try to load a nice font
            font_name = pygame.font.match_font("inter,segoeui,roboto,arial,sans")
            if font_name:
                _fonts[key] = pygame.font.Font(font_name, size)
            else:
                _fonts[key] = pygame.font.SysFont("arial", size, bold=bold)
        except Exception:
            _fonts[key] = pygame.font.SysFont(None, size, bold=bold)
        _fonts[key].set_bold(bold)
    return _fonts[key]


def render_text(surface, text, pos, color=Colors.TEXT_PRIMARY, size=15, bold=False, center=False):
    """Render text on a surface."""
    font = get_font(size, bold)
    text_surface = font.render(str(text), True, color)
    if center:
        rect = text_surface.get_rect(center=pos)
        surface.blit(text_surface, rect)
    else:
        surface.blit(text_surface, pos)
    return text_surface.get_rect(topleft=pos if not center else rect.topleft)

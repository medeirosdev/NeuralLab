# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Animation Controller — Forward/Backward Pass Animations
# ==============================================================================

import time
import numpy as np
import pygame
from config import Colors, PARTICLE_COUNT, PARTICLE_SPEED, PULSE_DURATION


class Particle:
    """A single particle that travels along a connection."""

    def __init__(self, start, end, color, speed=4.0, size=3):
        self.start = np.array(start, dtype=float)
        self.end = np.array(end, dtype=float)
        self.color = color
        self.speed = speed
        self.size = size
        self.t = 0.0  # progress 0→1
        self.alive = True

    @property
    def pos(self):
        return self.start + (self.end - self.start) * self.t

    def update(self, dt):
        self.t += self.speed * dt
        if self.t >= 1.0:
            self.alive = False

    def draw(self, surface):
        if not self.alive:
            return
        pos = self.pos
        alpha = int(255 * (1.0 - abs(self.t - 0.5) * 2))
        alpha = max(50, min(255, alpha))
        s = max(1, int(self.size * (1.0 - abs(self.t - 0.5))))

        glow_surf = pygame.Surface((s * 6, s * 6), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (*self.color[:3], alpha // 3), (s * 3, s * 3), s * 3)
        pygame.draw.circle(glow_surf, (*self.color[:3], alpha), (s * 3, s * 3), s)
        surface.blit(glow_surf, (int(pos[0]) - s * 3, int(pos[1]) - s * 3))


class AnimationController:
    """Manages forward/backward pass animations and step-by-step mode."""

    def __init__(self):
        self.particles = []
        self.active = False
        self.animation_type = None  # "forward" or "backward"
        self.current_layer = 0
        self.total_layers = 0
        self.layer_timer = 0.0
        self.layer_duration = 0.6  # seconds per layer
        self.speed_multiplier = 1.0

        # Step-by-step
        self.step_mode = False
        self.step_waiting = False  # waiting for user to press "next"

        # Layer glow effect
        self.active_layer_glow = -1
        self.glow_alpha = 0.0

        # Pulse effect for weight updates
        self.pulse_layers = set()
        self.pulse_timer = 0.0

    def start_forward(self, network_view, n_layers):
        """Start forward pass animation."""
        self.active = True
        self.animation_type = "forward"
        self.current_layer = 0
        self.total_layers = n_layers - 1  # connections between layers
        self.layer_timer = 0.0
        self.particles = []
        self.active_layer_glow = 0

    def start_backward(self, network_view, n_layers):
        """Start backward pass animation."""
        self.active = True
        self.animation_type = "backward"
        self.current_layer = n_layers - 2  # start from last connection
        self.total_layers = n_layers - 1
        self.layer_timer = 0.0
        self.particles = []
        self.active_layer_glow = n_layers - 1

    def stop(self):
        """Stop animation."""
        self.active = False
        self.particles = []
        self.active_layer_glow = -1
        self.pulse_layers.clear()

    def advance_step(self):
        """Advance one step in step-by-step mode."""
        self.step_waiting = False

    def spawn_particles(self, network_view, layer_from, layer_to):
        """Spawn particles between two layers."""
        if layer_from >= len(network_view.neuron_positions) or \
           layer_to >= len(network_view.neuron_positions):
            return

        positions_from = network_view.neuron_positions[layer_from]
        positions_to = network_view.neuron_positions[layer_to]

        color = Colors.PARTICLE_FORWARD if self.animation_type == "forward" \
            else Colors.PARTICLE_BACKWARD

        # Spawn particles on random connections
        n_spawn = min(PARTICLE_COUNT, len(positions_from) * len(positions_to))
        for _ in range(n_spawn):
            pf = positions_from[np.random.randint(len(positions_from))]
            pt = positions_to[np.random.randint(len(positions_to))]

            if pf.get("truncated") or pt.get("truncated"):
                continue

            start = (pf["x"], pf["y"])
            end = (pt["x"], pt["y"])

            speed = PARTICLE_SPEED * self.speed_multiplier
            self.particles.append(Particle(start, end, color, speed=speed))

    def update(self, dt, network_view):
        """Update animation state."""
        if not self.active:
            return

        # Update existing particles
        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.alive]

        # Step mode: wait for user
        if self.step_mode and self.step_waiting:
            return

        # Advance layer timer
        self.layer_timer += dt * self.speed_multiplier

        if self.layer_timer >= self.layer_duration:
            self.layer_timer = 0.0

            if self.animation_type == "forward":
                # Spawn particles for current connection
                self.spawn_particles(network_view, self.current_layer, self.current_layer + 1)
                self.active_layer_glow = self.current_layer + 1
                self.current_layer += 1

                if self.step_mode:
                    self.step_waiting = True

                if self.current_layer >= self.total_layers:
                    if not self.step_mode:
                        self.active = False
                        self.active_layer_glow = -1

            elif self.animation_type == "backward":
                self.spawn_particles(network_view, self.current_layer + 1, self.current_layer)
                self.active_layer_glow = self.current_layer
                self.pulse_layers.add(self.current_layer)
                self.current_layer -= 1

                if self.step_mode:
                    self.step_waiting = True

                if self.current_layer < 0:
                    if not self.step_mode:
                        self.active = False
                        self.active_layer_glow = -1

        # Update pulse
        if self.pulse_layers:
            self.pulse_timer += dt
            if self.pulse_timer > PULSE_DURATION:
                self.pulse_layers.clear()
                self.pulse_timer = 0.0

        # Update glow
        if self.active_layer_glow >= 0:
            self.glow_alpha = min(1.0, self.glow_alpha + dt * 4)
        else:
            self.glow_alpha = max(0.0, self.glow_alpha - dt * 4)

    def draw(self, surface, network_view):
        """Draw animation effects."""
        # Draw layer glow
        if self.active_layer_glow >= 0 and self.active_layer_glow < len(network_view.neuron_positions):
            positions = network_view.neuron_positions[self.active_layer_glow]
            for pos in positions:
                if pos.get("truncated"):
                    continue
                center = (int(pos["x"]), int(pos["y"]))
                glow_color = Colors.PARTICLE_FORWARD if self.animation_type == "forward" \
                    else Colors.PARTICLE_BACKWARD
                alpha = int(40 * self.glow_alpha)
                glow_surf = pygame.Surface((60, 60), pygame.SRCALPHA)
                pygame.draw.circle(glow_surf, (*glow_color, alpha), (30, 30), 28)
                surface.blit(glow_surf, (center[0] - 30, center[1] - 30))

        # Draw particles
        for p in self.particles:
            p.draw(surface)

        # Draw step-by-step info
        if self.step_mode and self.active and self.step_waiting:
            info_text = f"Layer {self.current_layer} → Press [S] for next step"
            font = pygame.font.SysFont("arial", 16, bold=True)
            text_surf = font.render(info_text, True, Colors.ACCENT_YELLOW)
            rect = text_surf.get_rect(center=(surface.get_width() // 2, 30))

            # Background bar
            bg = pygame.Surface((rect.width + 40, rect.height + 16), pygame.SRCALPHA)
            pygame.draw.rect(bg, (22, 27, 34, 210), (0, 0, rect.width + 40, rect.height + 16),
                           border_radius=8)
            surface.blit(bg, (rect.x - 20, rect.y - 8))
            surface.blit(text_surf, rect)

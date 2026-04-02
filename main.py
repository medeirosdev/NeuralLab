# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
#!/usr/bin/env python3
# ==============================================================================
# Neural Network Simulator — Entry Point
# ==============================================================================
#
# A professional, educational neural network simulator with:
#   - Real-time visualization of network architecture
#   - Interactive controls for layers, neurons, activations
#   - Forward/backward pass animations
#   - Step-by-step mode with math tooltips
#   - NumPy (from scratch) and PyTorch engines
#   - Multiple datasets (XOR, Circles, Moons, Spiral, MNIST)
#   - Bilingual interface (English / Português BR)
#
# Usage:
#   python main.py
#
# Keyboard Shortcuts:
#   Space  — Train / Pause
#   S      — Single Step
#   R      — Reset Weights
#   L      — Toggle Language
#   M      — Toggle NumPy / PyTorch
#   H      — Show Help
#   Esc    — Close Modal
# ==============================================================================

import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame
from config import WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE, RESIZABLE, MIN_WIDTH, MIN_HEIGHT


def main():
    """Initialize Pygame and launch the application."""
    pygame.init()
    pygame.display.set_caption(WINDOW_TITLE)

    flags = pygame.RESIZABLE if RESIZABLE else 0
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), flags)

    # Set minimum window size
    # (pygame doesn't have native min size, we handle in event loop)

    # Set icon (simple neural network icon)
    try:
        icon = pygame.Surface((32, 32), pygame.SRCALPHA)
        # Draw a simple network icon
        pygame.draw.circle(icon, (88, 166, 255), (8, 8), 4)
        pygame.draw.circle(icon, (88, 166, 255), (8, 24), 4)
        pygame.draw.circle(icon, (240, 136, 62), (24, 16), 4)
        pygame.draw.line(icon, (100, 100, 140), (12, 8), (20, 16), 1)
        pygame.draw.line(icon, (100, 100, 140), (12, 24), (20, 16), 1)
        pygame.display.set_icon(icon)
    except Exception:
        pass

    # Launch app
    from app import App

    try:
        app = App(screen)
        app.run()
    except KeyboardInterrupt:
        print("\nShutdown by user.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n❌ Error: {e}")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()

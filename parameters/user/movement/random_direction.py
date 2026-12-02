"""Equivalente a parameters.user.movement.RandomDirection (Vienna 5G SL Simulator).

Usuários se movem em direção aleatória.
"""
from .parameters import Parameters
from .._stubs import MovementFunctions


class RandomDirection(Parameters):
    """Movimento em direção aleatória."""

    def __init__(self):
        # handle da função de movimento
        self.movementFunction = MovementFunctions.set_movement_random_direction

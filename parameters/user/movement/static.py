"""Equivalente a parameters.user.movement.Static (Vienna 5G SL Simulator).

Usuários parados durante toda a simulação.
"""
from .parameters import Parameters
from .._stubs import MovementFunctions


class Static(Parameters):
    """Movimento estático."""

    def __init__(self):
        # handle da função de movimento
        self.movementFunction = MovementFunctions.set_movement_static

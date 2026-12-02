"""Equivalente a parameters.user.movement.RandomWalk (Vienna 5G SL Simulator).

Usuários se movem segundo um passeio aleatório com correlação entre passos.
"""
from .parameters import Parameters
from .._stubs import MovementFunctions


class RandomWalk(Parameters):
    """Movimento de passeio aleatório."""

    def __init__(self):
        # handle da função de movimento
        self.movementFunction = MovementFunctions.set_movement_random_walk

        # correlação entre direções consecutivas (-1 ... 1)
        self.correlation = 0

    def check_parameters(self, _params=None):
        """Verifica a correlação do passeio aleatório."""
        if self.correlation < -1 or self.correlation > 1:
            raise ValueError("err:RWcorr - Random walk correlation has to be between -1 and 1.")

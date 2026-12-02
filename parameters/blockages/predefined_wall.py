"""Equivalente a parameters.blockages.PredefinedWall (Vienna 5G SL Simulator).

Parâmetros de criação de paredes. Adicionar estes parâmetros a
parameters.Parameters.wallParameters cria paredes com as propriedades
indicadas na simulação.
Ver também parameters.Parameters.wallParameters, blockages.WallBlockage.
"""
import numpy as np

from ._stubs import WallBlockage


class PredefinedWall:
    """Parâmetros de paredes predefinidas."""

    def __init__(self):
        # perda das paredes em dB
        self.loss = None

        # cantos das paredes
        # [1 x nWalls] struct com campo corners [3 x nCorners]
        self.cornerList = None

        # posições predefinidas
        # [3 x nWall] posições das paredes
        self.positions = None

        # (SetAccess = private)
        # handle da função de geração de paredes
        self.createWallFunction = WallBlockage.generate_predefined_positions

        # índices das paredes realizadas na lista de paredes
        self.indicesWalls = None

    def set_indices(self, firstIndex, lastIndex):
        """Define os índices das paredes geradas (firstIndex:1:lastIndex, inclusivo).

        Os índices são guardados como recebidos (o chamador deve passá-los 0-based).
        """
        self.indicesWalls = np.arange(firstIndex, lastIndex + 1)

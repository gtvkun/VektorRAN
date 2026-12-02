"""Equivalente a parameters.blockages.PredefinedBuilding (Vienna 5G SL Simulator).

Gera prédios com posições predefinidas e dimensões fixas.
Ver também parameters.Parameters.buildingParameters, blockages.Building.
"""
import numpy as np

from ._stubs import Building


class PredefinedBuilding:
    """Parâmetros de prédios predefinidos."""

    def __init__(self):
        # perda da parede em dB
        self.loss = None

        # altura do prédio em metros
        self.height = None

        # planta do prédio
        # [2 x nCorners] coordenadas (x;y) dos cantos
        self.floorPlan = None

        # posições predefinidas
        # [2 x nBuildings] posições (x;y) dos prédios
        self.positions = None

        # (SetAccess = private)
        # handle da função de criação de prédios
        self.createBuildingsFunction = Building.generate_predefined_positions

        # índices das realizações
        # [1 x nBuildings] índices dos prédios deste tipo
        self.indices = None

    def set_indices(self, firstIndex, lastIndex):
        """Define os índices das realizações (firstIndex:1:lastIndex, inclusivo).

        Os índices são guardados como recebidos (o chamador deve passá-los 0-based).
        """
        self.indices = np.arange(firstIndex, lastIndex + 1)

    def copy_private(self, old):
        """Copia o objeto old para este objeto (apenas createBuildingsFunction, como no Vienna)."""
        self.createBuildingsFunction = old.createBuildingsFunction

    def get_estimated_building_count(self, _params=None):
        """Estima o número de prédios: size(positions, 2)."""
        if self.positions is None:
            return 0
        positions = np.asarray(self.positions)
        if positions.ndim < 2:
            return 1 if positions.size > 0 else 0
        return positions.shape[1]

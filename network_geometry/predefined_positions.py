"""Equivalente a networkGeometry.PredefinedPositions (Vienna 5G SL Simulator).

Retorna as posições dadas na mesma estrutura das outras distribuições.
"""
from types import SimpleNamespace

import numpy as np

from .node_distribution import NodeDistribution, _param


class PredefinedPositions(NodeDistribution):
    """Posições predefinidas [3 x nPositions] (ou [2 x nPositions])."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)
        self.positions = np.asarray(_param(GridParameters, 'positions'), dtype=float)
        # self._transpose_locations_if_necessary()  (comentado no original)
        self.check_location_range(self.positions)

    def get_locations(self):
        """Retorna Locations.locationMatrix = positions."""
        return SimpleNamespace(locationMatrix=self.positions)

    def _transpose_locations_if_necessary(self):
        """Transpõe positions se o formato for [nPositions x 2/3]."""
        s = self.positions.shape
        if (s[0] != 2 and s[1] == 2) or (s[0] != 3 and s[1] == 3):
            self.positions = self.positions.T

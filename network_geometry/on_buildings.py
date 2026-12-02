"""Equivalente a networkGeometry.OnBuildings (Vienna 5G SL Simulator).

Gera nós no topo de prédios retangulares (numa aresta, com margem).
Pelo menos um nó é sempre gerado.
"""
from types import SimpleNamespace

import numpy as np

from .node_distribution import NodeDistribution, _param


class OnBuildings(NodeDistribution):
    """Nós no topo dos prédios (blockages.Building)."""

    def __init__(self, placementRegion, GridParameters):
        super().__init__(placementRegion)
        # propriedades privadas no MATLAB
        self._occupationProbability = _param(GridParameters, 'occupationProbability')
        self._margin = _param(GridParameters, 'margin')
        self._buildingList = list(_param(GridParameters, 'buildingList'))

    def get_locations(self):
        """Retorna Locations.locationMatrix [3 x nPositions] (x;y;z)."""
        buList = self._buildingList
        nBuildings = len(buList)

        # decide quais prédios terão nós
        buildingsMask = np.random.rand(nBuildings) < self._occupationProbability

        # pelo menos um nó num prédio aleatório
        if not np.any(buildingsMask):
            buildingsMask[np.random.randint(0, len(buildingsMask))] = True

        selectedBuildings = [b for b, m in zip(buList, buildingsMask) if m]
        nPositions = len(selectedBuildings)

        positions = np.zeros((3, nPositions))
        for iPos, bu in enumerate(selectedBuildings):
            # probabilidade de aplicar margem no lado x
            p = bu.xSize / (bu.xSize + bu.ySize)
            marginOnX = np.random.rand() < p
            if marginOnX:
                xDeviation = min(bu.xSize, self._margin)
                yDeviation = 0
            else:
                xDeviation = 0
                yDeviation = min(bu.ySize, self._margin)

            # posiciona o nó em um dos cantos
            x = bu.x + (bu.xSize / 2 - xDeviation) * np.sign(np.random.rand() - 0.5)
            y = bu.y + (bu.ySize / 2 - yDeviation) * np.sign(np.random.rand() - 0.5)

            positions[:, iPos] = [x, y, bu.height]

        return SimpleNamespace(locationMatrix=positions)

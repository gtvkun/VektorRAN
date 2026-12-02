"""Equivalente a blockages.ManhattanCity (Vienna 5G SL Simulator).

Cidade estilo Manhattan com prédios retangulares e ruas.
"""
import numpy as np

from network_geometry.manhattan_grid import ManhattanGrid

from .building import Building
from .city import City, _get, _is_empty
from .street_system import StreetSystem


class ManhattanCity(City):
    """Cidade Manhattan."""

    def __init__(self, cityParameter, interferenceRegion):
        super().__init__(cityParameter, interferenceRegion)

        self.xSize = _get(cityParameter, 'xSize')
        self.ySize = _get(cityParameter, 'ySize')
        self.streetWidth = _get(cityParameter, 'streetWidth')
        self.minBuildingHeight = _get(cityParameter, 'minBuildingHeight')
        self.maxBuildingHeight = _get(cityParameter, 'maxBuildingHeight')

        gridParams = {
            'xSize': self.xSize,
            'ySize': self.ySize,
            'streetWidth': self.streetWidth,
        }

        if not _is_empty(self.loadFile):
            self.load_city_from_file()
        else:
            posGenerator = ManhattanGrid(interferenceRegion, gridParams)
            lTemp = posGenerator.get_locations()
            positionBuildings = lTemp.locationMatrix

            wallLossdB = _get(cityParameter, 'wallLossdB')
            regularX = np.array([-1, 1, 1, -1, -1])
            regularY = np.array([-1, -1, 1, 1, -1])
            for iBuild in range(positionBuildings.shape[1]):
                center = positionBuildings[:, iBuild]
                height = (self.randomHeightStream.random_sample()
                          * (self.maxBuildingHeight - self.minBuildingHeight) + self.minBuildingHeight)

                wallPathX = center[0] + self.xSize / 2 * regularX
                wallPathY = center[1] + self.ySize / 2 * regularY
                floorPlan = np.vstack((wallPathX, wallPathY))
                self.buildings.append(Building(floorPlan, height, wallLossdB))

            if self.makeStreets:
                self.streetSystem = StreetSystem(lTemp.streetLocationMatrix,
                                                 lTemp.connectionMatrix, lTemp.labels, self.streetWidth)

        if not _is_empty(self.saveFile):
            self.save_city_to_file()

    @staticmethod
    def get_city(cityParameter, params):
        """Gera a cidade na região de interferência."""
        return ManhattanCity(cityParameter, params.regionOfInterest.interferenceRegion)

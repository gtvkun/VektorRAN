"""Equivalente a blockages.City (Vienna 5G SL Simulator).

Superclasse das cidades (prédios + sistema de ruas), com salvamento e
carregamento em JSON.

NOTA: o formato JSON é compatível com o do MATLAB — ``labels`` são
gravados 1-based no arquivo e convertidos para 0-based ao carregar.
"""
import json

import numpy as np

from tools.hidden_handle import HiddenHandle

from .building import Building
from .street_system import StreetSystem


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return len(value) == 0
    return np.size(value) == 0


class City(HiddenHandle):
    """Superclasse para cidades."""

    def __init__(self, cityParameter, interferenceRegion):
        # SetAccess = protected no MATLAB
        self.streetSystem = None
        self.buildings = []
        self.origin2D = np.asarray(interferenceRegion.origin2D, dtype=float).ravel()
        self.saveFile = _get(cityParameter, 'saveFile')
        self.loadFile = _get(cityParameter, 'loadFile')
        self.heightRandomSeed = _get(cityParameter, 'heightRandomSeed')
        self.makeStreets = _get(cityParameter, 'makeStreets')

        # RandStream('mt19937ar', 'Seed', seed) -> RandomState (MT19937)
        self.randomHeightStream = np.random.RandomState(self.heightRandomSeed)

    def plot(self, buildingscolour, ax=None):
        """Desenha a cidade inteira (ruas e prédios)."""
        if self.streetSystem is not None:
            self.streetSystem.plot(ax=ax)
        for building in self.buildings:
            building.plot(buildingscolour, 0.5, ax=ax)

    def save_city_to_file(self):
        """Salva prédios e sistema de ruas num arquivo JSON (saveFile)."""
        buildingsData = []
        for b in self.buildings:
            buildingsData.append({
                'name': str(b.name),
                'floorPlan': np.asarray(b.floorPlan).tolist(),
                'height': float(b.height),
                'loss': float(b.wallList[0].loss),
            })

        if self.streetSystem is not None:
            ss = self.streetSystem
            streetSystemData = {
                'nodeLocations': np.asarray(ss.nodeLocations).tolist(),
                'connectionMatrix': np.asarray(ss.connectionMatrix).tolist(),
                'labels': (np.asarray(ss.labels) + 1).tolist(),  # 1-based no arquivo (compatível com MATLAB)
                'streetWidth': float(ss.streetWidth),
            }
        else:
            streetSystemData = []

        cityData = {'buildings': buildingsData, 'streetSystem': streetSystemData}
        try:
            with open(self.saveFile, 'w') as fID:
                json.dump(cityData, fID)
        except OSError as e:
            raise RuntimeError(f'Error saving City to file: {e}') from e

    def load_city_from_file(self):
        """Carrega prédios e sistema de ruas de um arquivo JSON (loadFile)."""
        with open(self.loadFile, 'r') as f:
            decodedJSON = json.load(f)

        fileBuildings = decodedJSON['buildings']
        if isinstance(fileBuildings, dict):  # jsonencode de struct 1x1
            fileBuildings = [fileBuildings]
        fileStreetSystem = decodedJSON.get('streetSystem')

        self.buildings = []
        for b in fileBuildings:
            floorPlan = np.asarray(b['floorPlan'], dtype=float)
            if floorPlan.ndim == 1:
                floorPlan = floorPlan.reshape(2, -1)
            self.buildings.append(Building(floorPlan, b['height'], b['loss'], b['name']))

        if self.makeStreets:
            labels = np.asarray(fileStreetSystem['labels'], dtype=int).ravel() - 1  # -> 0-based
            self.streetSystem = StreetSystem(
                np.asarray(fileStreetSystem['nodeLocations'], dtype=float),
                np.asarray(fileStreetSystem['connectionMatrix'], dtype=float),
                labels,
                fileStreetSystem['streetWidth'])

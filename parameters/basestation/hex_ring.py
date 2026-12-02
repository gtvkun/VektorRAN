"""Equivalente a parameters.basestation.HexRing (Vienna 5G SL Simulator).

Estações base posicionadas em anéis de uma grade hexagonal (flat topped).
Cria a quantidade especificada de anéis de BSs.
"""
import warnings

import numpy as np

from .parameters import Parameters
from ._stubs import HexGridRing


class HexRing(Parameters):
    """BSs posicionadas em anéis de uma grade hexagonal."""

    def __init__(self):
        super().__init__()
        # distância entre duas BSs vizinhas em metros
        self.interBSdistance = 150

        # número de anéis de BSs
        # 0 -> apenas uma BS no centro da ROI; 1 -> centro + 6 BSs em anel; ...
        self.nRing = 1

    def create_base_stations(self, params, _buildingList=None):
        """Cria elementos de rede BS a partir destes parâmetros.

        input:
            params: parameters.Parameters
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """
        # obtém posições
        positionCreator = HexGridRing(params.regionOfInterest.interferenceRegion, self)
        locationStruct = positionCreator.get_locations()
        positions = np.array(locationStruct.locationMatrix, dtype=float, copy=True)

        # ordena posições por raio (sort do MATLAB é estável)
        r = np.hypot(positions[0, :], positions[1, :])
        sortIndices = np.argsort(r, kind="stable")
        positions = positions[:, sortIndices]
        # número de BSs regulares
        nRegularBS = sum(range(1, self.nRing + 1)) * 6 + 1

        # cria apenas as BSs regulares
        return self.create_base_stations_common(positions[:, :nRegularBS], params)

    def get_estimated_base_station_count(self, _params=None):
        """Estima a quantidade de estações base."""
        return 6 * self.nRing + 1

    def check_parameters(self, params):
        """Verifica parâmetros das estações base.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        self.check_parameters_superclass(params)

        # verifica distância entre BSs
        if self.interBSdistance <= 0:
            warnings.warn("interBSdist:small - The inter base station distance is too small to generate a realistic network.")

        # verifica se o número de anéis é sensato
        if self.nRing <= 0:
            warnings.warn("nRingBS:small - At most one base station of type HexRing will be positioned in the network.")

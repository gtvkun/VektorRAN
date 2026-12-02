"""Equivalente a parameters.basestation.PredefinedPositions (Vienna 5G SL Simulator).

Cenário de estações base com posições predefinidas.
"""
import warnings

import numpy as np

from .parameters import Parameters
from ._stubs import PredefinedPositionsGeometry


class PredefinedPositions(Parameters):
    """BSs com posições predefinidas."""

    def __init__(self):
        super().__init__()
        # posições 2D predefinidas em metros
        # [2 x nBaseStations] coordenadas (x;y). A altura é definida nos
        # parâmetros de antena.
        self.positions = None

    def create_base_stations(self, params, _buildingList=None):
        """Cria as BSs necessárias para suportar esta estrutura de antenas.

        input:
            params: parameters.Parameters
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """
        # obtém posições
        positionCreator = PredefinedPositionsGeometry(params.regionOfInterest.interferenceRegion, self)
        locationStruct = positionCreator.get_locations()
        calculatedPositions = locationStruct.locationMatrix

        return self.create_base_stations_common(calculatedPositions, params)

    def get_estimated_base_station_count(self, _params=None):
        """Estima a quantidade de estações base: size(positions, 2)."""
        if self.positions is None:
            return 0
        positions = np.asarray(self.positions)
        if positions.ndim < 2:
            return 1 if positions.size > 0 else 0
        return positions.shape[1]

    def check_parameters(self, params):
        """Verifica parâmetros das estações base.

        input:
            params: parameters.Parameters
        """
        # verifica parâmetros da superclasse
        self.check_parameters_superclass(params)

        # verifica dimensão das posições: size(positions, 1) ~= 2
        positions = np.asarray(self.positions if self.positions is not None else np.zeros((0, 0)))
        nRows = positions.shape[0] if positions.ndim >= 2 else (1 if positions.size > 0 else 0)
        if nRows != 2:
            warnings.warn("bsPosition:dimension - The predefined base station positions should be of dimension [2 x nBaseStations].")

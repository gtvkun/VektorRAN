"""Stubs para dependências de parameters.basestation ainda não portadas.

NÃO IMPLEMENTAM COMPORTAMENTO REAL (exceto wrap_angle_to_180, que é trivial).
Existem apenas para permitir importar parameters.basestation.* enquanto as
dependências reais são portadas. Substituir os imports por os módulos reais
quando existirem.
"""
from types import SimpleNamespace

import numpy as np


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
def wrap_angle_to_180(angle_degree):
    """STUB: portar tools.wrapAngleTo180 (implementação idêntica ao Vienna).

    angle_180 = mod(angle_degree + 180, 360) - 180
    """
    return np.mod(np.asarray(angle_degree, dtype=float) + 180, 360) - 180


# ---------------------------------------------------------------------------
# parameters.precoders
# ---------------------------------------------------------------------------
class LteDL:
    """STUB: portar parameters.precoders.LteDL."""

    def generate_precoder(self, transmissionParameters, baseStations):
        raise NotImplementedError("Portar parameters.precoders.LteDL.generatePrecoder.")


# ---------------------------------------------------------------------------
# networkElements.bs
# ---------------------------------------------------------------------------
class BaseStation:
    """STUB: portar networkElements.bs.BaseStation."""

    def __init__(self):
        self.antennaList = []
        self.precoder = SimpleNamespace(DL=None)


class CompositeBsTech(BaseStation):
    """STUB: portar networkElements.bs.compositeBsTyps.CompositeBsTech."""

    def __init__(self, baseStation=None):
        super().__init__()
        if baseStation is not None:
            self.antennaList = baseStation.antennaList
            self.precoder = baseStation.precoder


class _AntennaStub:
    """Base comum dos stubs de antenas (networkElements.bs.Antenna)."""

    def set_generic_parameters(self, antennaParameters, positionList, params):
        raise NotImplementedError("Portar networkElements.bs.Antenna.setGenericParameters.")


class AntennaArrayElement(_AntennaStub):
    """STUB: portar networkElements.bs.antennas.AntennaArray."""


class OmnidirectionalElement(_AntennaStub):
    """STUB: portar networkElements.bs.antennas.Omnidirectional."""


class SectorElement(_AntennaStub):
    """STUB: portar networkElements.bs.antennas.Sector."""


# ---------------------------------------------------------------------------
# networkGeometry
# ---------------------------------------------------------------------------
class _NodeDistributionStub:
    """Base comum dos stubs de networkGeometry.NodeDistribution.

    getLocations retorna struct com campo locationMatrix (e clusterCentres
    para distribuições em cluster) -> aqui SimpleNamespace.
    """

    def __init__(self, region, parameters):
        self.region = region
        self.parameters = parameters

    def get_locations(self):
        raise NotImplementedError(f"Portar networkGeometry.{type(self).__name__}.getLocations.")


class HexagonalGrid(_NodeDistributionStub):
    """STUB: portar networkGeometry.HexagonalGrid."""


class HexGridRing(_NodeDistributionStub):
    """STUB: portar networkGeometry.HexGridRing."""


class InterferenceRegionUniform(_NodeDistributionStub):
    """STUB: portar networkGeometry.InterferenceRegionUniform."""


class OnBuildings(_NodeDistributionStub):
    """STUB: portar networkGeometry.OnBuildings."""


class UniformDistribution(_NodeDistributionStub):
    """STUB: portar networkGeometry.UniformDistribution."""


class PredefinedPositionsGeometry(_NodeDistributionStub):
    """STUB: portar networkGeometry.PredefinedPositions."""

"""Equivalente a networkGeometry.InterferenceRegionUniform (Vienna 5G SL Simulator).

PPP homogêneo com número fixo de elementos na região de interferência
(fora da ROI).
"""
from types import SimpleNamespace
import math

import numpy as np

from .node_distribution import NodeDistribution, _param


class InterferenceRegionUniform(NodeDistribution):
    """Distribuição uniforme na região de interferência (excluindo a ROI)."""

    def __init__(self, ROI, GridParameters):
        # NOTA: ROI é a Region Of Interest, não a região de interferência
        super().__init__(ROI)

        self.nElements = int(_param(GridParameters, 'nElements'))
        self.interferenceRegionFactor = ROI.interferenceRegionFactor

    def get_locations(self):
        """Retorna Locations.locationMatrix [2 x nElements]."""
        # retângulo com tamanho da região de interferência (sem a ROI)
        xArray = (np.random.rand(self.nElements) - 0.5) * (self.xSpan * (self.interferenceRegionFactor - 1))
        yArray = (np.random.rand(self.nElements) - 0.5) * (self.ySpan * (self.interferenceRegionFactor - 1))

        # cart2pol
        theta = np.arctan2(yArray, xArray)
        rho = np.hypot(xArray, yArray)

        # ângulos que delimitam as regiões
        alpha1 = math.atan(self.ySpan / self.xSpan)
        alpha0 = -1 * alpha1
        alpha2 = math.pi - alpha1
        alpha3 = -1 * alpha2
        region1 = ((theta > alpha0) & (theta < 0)) | ((theta <= alpha1) & (theta >= 0))
        region2 = (theta > alpha1) & (theta <= alpha2)
        region3 = (theta > alpha2) | (theta <= alpha3)
        region4 = (theta > alpha3) & (theta <= alpha0)
        # empurra pontos para a região de interferência
        rho[region1] = rho[region1] + (self.xSpan / 2) / np.cos(theta[region1])
        rho[region2] = rho[region2] + (self.ySpan / 2) / np.cos(math.pi / 2 - theta[region2])
        rho[region3] = rho[region3] + (self.xSpan / 2) / np.cos(math.pi - theta[region3])
        rho[region4] = rho[region4] + (self.ySpan / 2) / np.cos(3 * math.pi / 2 - theta[region4])

        # pol2cart
        xArray = rho * np.cos(theta) + self.origin2D[0]
        yArray = rho * np.sin(theta) + self.origin2D[1]
        return SimpleNamespace(locationMatrix=np.vstack((xArray, yArray)))

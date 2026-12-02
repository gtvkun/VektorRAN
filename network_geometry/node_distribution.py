"""Equivalente a networkGeometry.NodeDistribution (Vienna 5G SL Simulator).

Superclasse que cria posições 2D para diferentes distribuições espaciais.
As posições são guardadas numa matriz [2 x nPositions] (linha 0 = x,
linha 1 = y). Para posições predefinidas a matriz é [3 x nPositions].

O "struct" Locations do MATLAB é retornado como ``types.SimpleNamespace``
(acesso por atributo: ``Locations.locationMatrix``).
"""
from abc import ABC, abstractmethod
import warnings

import numpy as np

from tools.hidden_handle import HiddenHandle


def _param(params, name, default=None):
    """Lê um campo de um struct/objeto de parâmetros (aceita dict ou objeto)."""
    if isinstance(params, dict):
        return params.get(name, default)
    return getattr(params, name, default)


def _is_empty(value) -> bool:
    """Equivalente a ``isempty`` do MATLAB."""
    if value is None:
        return True
    if isinstance(value, str):
        return len(value) == 0
    return np.size(value) == 0


class NodeDistribution(HiddenHandle, ABC):
    """Cria posições 2D para diferentes distribuições espaciais."""

    def __init__(self, placementRegion):
        # dimensões da região
        self.origin2D = np.asarray(placementRegion.origin2D, dtype=float).ravel()
        self.xSpan = placementRegion.xSpan
        self.ySpan = placementRegion.ySpan
        self.xMin = placementRegion.xMin
        self.xMax = placementRegion.xMax
        self.yMin = placementRegion.yMin
        self.yMax = placementRegion.yMax
        self.area = None

        # protected
        self.coord2zeroCenter = None
        self.set_coord2zero_center()

    @abstractmethod
    def get_locations(self):
        """Retorna as posições dos elementos de rede distribuídos."""

    # --- métodos "protected" ---
    def set_coord2zero_center(self):
        """Calcula coord2zeroCenter ([x; y] do canto inferior esquerdo)."""
        self.coord2zeroCenter = np.array([self.xMin, self.yMin], dtype=float)

    def set_area(self):
        """Calcula a área da região."""
        self.area = self.xSpan * self.ySpan

    def get_number_of_elements(self, density):
        """Número de elementos ~ Poisson(density * area), mínimo 1."""
        return max(int(np.random.poisson(density * self.area)), 1)

    def check_location_range(self, locationMatrix):
        """Verifica se as coordenadas estão dentro da ROI."""
        locationMatrix = np.asarray(locationMatrix)
        if locationMatrix.ndim != 2 or locationMatrix.shape[0] not in (2, 3):
            raise ValueError('error:notValidPosition - Network elements coordinates have the wrong structure, they are not a [3 x n] matrix.')

        if locationMatrix.shape[1] == 0:
            return

        if np.max(locationMatrix[0, :]) > self.xMax or np.min(locationMatrix[0, :]) < self.xMin:
            warnings.warn('warning:positionOutOfRoi - Network elements coordinates are outside of the map.')

        if np.max(locationMatrix[1, :]) > self.yMax or np.min(locationMatrix[1, :]) < self.yMin:
            warnings.warn('warning:positionOutOfRoi - Network elements coordinates are outside of the map.')

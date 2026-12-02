"""Equivalente a parameters.user.movement.Predefined (Vienna 5G SL Simulator).

Posições dos usuários predefinidas para cada slot.
"""
import warnings

import numpy as np

from .parameters import Parameters
from .._stubs import MovementFunctions


class Predefined(Parameters):
    """Movimento predefinido."""

    def __init__(self):
        # handle da função de movimento
        self.movementFunction = MovementFunctions.set_movement_predefined

        # lista de posições dos usuários
        # [3 x nSlotsTotal x nUsers]
        self.positionList = None

    def check_parameters(self, params):
        """Verifica dimensões e posições predefinidas.

        input:
            params: parameters.Parameters
        """
        positionList = np.asarray(self.positionList if self.positionList is not None else np.zeros((0, 0)))
        # [nDims, nSlots, nUsers] = size(positionList) (dimensões finais singleton -> 1)
        shape = tuple(positionList.shape) + (1,) * max(0, 3 - positionList.ndim)
        nDims, nSlots = shape[0], shape[1]
        nUsers = int(np.prod(shape[2:]))
        if nDims != 3 or nSlots != params.time.nSlotsTotal or nUsers <= 0:
            raise ValueError("err:userPosDim - Invalid user position dimensions. "
                             "Expected dimensions: [3 x nSlotsTotal x nUsers].")

        placementRegion = params.regionOfInterest.placementRegion
        allPositions = positionList.reshape(3, -1, order="F")
        if (np.any(allPositions[0, :] < placementRegion.xMin) or np.any(allPositions[0, :] > placementRegion.xMax)
                or np.any(allPositions[1, :] < placementRegion.yMin) or np.any(allPositions[1, :] > placementRegion.yMax)):
            warnings.warn("warn:outsideROI - Some of the predefined user positions are outside of the user placement region.")

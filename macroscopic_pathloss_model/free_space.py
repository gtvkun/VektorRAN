"""Equivalente a macroscopicPathlossModel.FreeSpace (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.constants import Constants
from .pathloss_model import PathlossModel
from ._stubs import to_db


class FreeSpace(PathlossModel):
    """Path loss de espaço livre com expoente alpha."""

    def __init__(self, alpha):
        # [1x1]double expoente de path loss (deve ser >= 2)
        self.alpha = alpha

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm=None, antennaHeightm=None, *args):
        frequencyGHz = np.asarray(frequencyGHz, dtype=float)
        distance3Dm = np.asarray(distance3Dm, dtype=float)
        pathlossdB = self.alpha * to_db(4 * np.pi * distance3Dm * frequencyGHz * 1e9 / Constants.SPEED_OF_LIGHT())
        # path loss deve ser maior que 0 dB
        return np.maximum(pathlossdB, 0)
